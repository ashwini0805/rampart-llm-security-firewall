"""
Rampart FastAPI Proxy — OpenAI-compatible chat completion proxy with injection scanning.

Endpoints:
  POST /v1/chat/completions   — proxy with input+output scanning
  GET  /health                — liveness check
  GET  /config                — show active config (thresholds, enabled layers)
  POST /scan                  — scan a string directly (no upstream forwarding)

Request flow:
  1. Receive chat completion request
  2. Scan each message by source (system=trusted, user/tool=scanned)
  3. If input risk >= block_threshold → return 400 + RiskReport (no upstream call)
  4. If input risk >= warn_threshold → forward + add X-Rampart-* warning headers
  5. Forward to upstream LLM API
  6. Scan model response (canary check + output patterns)
  7. Return response with X-Rampart-* headers

Config via RAMPART_CONFIG_PATH env var (default: ./config.yaml).
Upstream API key via RAMPART_UPSTREAM_API_KEY or OPENAI_API_KEY env var.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from proxy.dashboard import build_dashboard_router
from rampart.config import FirewallConfig
from rampart.models import Decision, RiskLevel, RiskReport
from rampart.scoring.pipeline import ScannerPipeline
from rampart.security.controls import (
    SlidingWindowRateLimiter,
    ToolPolicyEnforcer,
    UpstreamURLValidator,
    constant_time_equals,
)
from rampart.storage.db import SecurityEventStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rampart.proxy")

# ─── Global singletons ────────────────────────────────────────────────────────
_pipeline: ScannerPipeline | None = None
_config: FirewallConfig | None = None
_store: SecurityEventStore | None = None
_rate_limiter: SlidingWindowRateLimiter | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up pipeline and initialize SQLite audit store on startup."""
    global _pipeline, _config, _store, _rate_limiter
    _config = FirewallConfig.auto_load()
    _pipeline = ScannerPipeline(config=_config)
    _store = SecurityEventStore(db_path=_config.db_path)
    _rate_limiter = SlidingWindowRateLimiter(rpm=_config.rate_limit_rpm)
    logger.info("Warming up Rampart pipeline (loading models)...")
    _pipeline.warm_up()
    logger.info("Rampart proxy ready on :%d", _config.proxy_port)
    yield
    if _store is not None:
        _store.close()
    logger.info("Rampart proxy shutting down.")


app = FastAPI(
    title="Rampart — LLM Prompt Injection Firewall",
    description=(
        "Self-hostable middleware that sits between your application and an LLM API, "
        "detecting and scoring prompt injection attempts in inputs and outputs. "
        "All outputs are risk scores — not guarantees."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

_boot_cors_cfg = FirewallConfig.auto_load()
if _boot_cors_cfg.cors_allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_boot_cors_cfg.cors_allowed_origins,
        allow_methods=["GET", "POST", "PUT", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["GET", "POST", "PUT", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )


@app.exception_handler(Exception)
async def safe_unhandled_exception_handler(request: Request, exc: Exception):
    """Return safe structured JSON on unexpected errors without leaking stack traces."""
    req_id = getattr(request.state, "request_id", None)
    logger.error("Unhandled proxy error (%s) request_id=%s", type(exc).__name__, req_id)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": "Internal gateway error",
                "type": "internal_server_error",
                "request_id": req_id,
            }
        },
        headers={"X-Request-ID": req_id} if req_id else None,
    )


@app.middleware("http")
async def security_envelope_middleware(request: Request, call_next):
    """Attach Request ID, enforce max request body size, and set security headers."""
    req_id = f"RAMPART-{uuid.uuid4().hex[:12].upper()}"
    request.state.request_id = req_id

    cfg = _config
    max_bytes = cfg.max_request_bytes if cfg else 1_048_576
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"error": {"message": "Request payload exceeds max_request_bytes limit", "type": "payload_too_large"}},
                    headers={"X-Request-ID": req_id, "X-Content-Type-Options": "nosniff"},
                )
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "Invalid Content-Length header", "type": "invalid_request"}},
                headers={"X-Request-ID": req_id},
            )

    if request.method in ("POST", "PUT", "PATCH"):
        body = await request.body()
        if len(body) > max_bytes:
            return JSONResponse(
                status_code=413,
                content={"error": {"message": "Request payload exceeds max_request_bytes limit", "type": "payload_too_large"}},
                headers={"X-Request-ID": req_id, "X-Content-Type-Options": "nosniff"},
            )

    response = await call_next(request)
    response.headers.setdefault("X-Request-ID", req_id)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


# ─── Pydantic request/response models ─────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    # Tool call result content
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "gpt-4o-mini"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    # Extra passthrough fields
    model_config = {"extra": "allow"}


class ScanRequest(BaseModel):
    text: str = Field(..., description="Text to scan")
    source_type: str = Field("user", description="Source type: user, rag, tool_output, web")
    scan_target: str = Field("input", pattern="^(input|output)$", description="'input' or 'output'")
    canary_tokens: list[str] | None = Field(None, description="Optional canary tokens when scan_target='output'")


class FirewallDecision(BaseModel):
    decision: str   # "pass", "warn", "block"
    score: float
    risk_level: str
    triggered_rules: list[dict]
    layer_scores: dict
    message: str | None = None


# ─── Helper functions ─────────────────────────────────────────────────────────

def _get_pipeline() -> ScannerPipeline:
    if _pipeline is None:
        raise RuntimeError("Pipeline not initialized — startup failed?")
    return _pipeline


def _get_config() -> FirewallConfig:
    if _config is None:
        raise RuntimeError("Config not initialized — startup failed?")
    return _config


def _get_store() -> SecurityEventStore:
    global _store
    if _store is None:
        cfg = _get_config()
        _store = SecurityEventStore(db_path=cfg.db_path)
    return _store


def _get_rate_limiter() -> SlidingWindowRateLimiter:
    global _rate_limiter
    if _rate_limiter is None:
        cfg = _get_config()
        _rate_limiter = SlidingWindowRateLimiter(rpm=cfg.rate_limit_rpm)
    return _rate_limiter


def _apply_config_update(updates: dict[str, Any]) -> FirewallConfig:
    global _config, _pipeline
    cfg = _get_config()
    _config = cfg.model_copy(update=updates)
    _pipeline = ScannerPipeline(config=_config)
    return _config


def _require_proxy_auth(request: Request, cfg: FirewallConfig) -> None:
    """Enforce proxy API authentication when proxy_api_key is configured."""
    expected = cfg.proxy_api_key or os.environ.get("RAMPART_PROXY_API_KEY", "")
    if not expected:
        return
    token = _extract_bearer_token(request) or request.headers.get("x-api-key", "").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Proxy API authentication required.")
    if not constant_time_equals(token, expected):
        raise HTTPException(status_code=403, detail="Invalid proxy API key.")


def _enforce_rate_limit(request: Request, cfg: FirewallConfig) -> int:
    """Enforce sliding-window RPM rate limit; returns remaining requests."""
    limiter = _get_rate_limiter()
    if limiter.rpm != cfg.rate_limit_rpm:
        limiter.set_limit(cfg.rate_limit_rpm)
    client_host = request.client.host if request.client else "unknown"
    proxy_secret = cfg.proxy_api_key or os.environ.get("RAMPART_PROXY_API_KEY", "")
    token = _extract_bearer_token(request) or request.headers.get("x-api-key", "").strip()
    if proxy_secret and token and constant_time_equals(token, proxy_secret):
        key_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
        client_id = f"{client_host}:{key_hash}"
    else:
        # Ignore arbitrary unauthenticated headers so callers cannot bypass RPM limits
        client_id = client_host
    allowed, remaining = limiter.check(client_id)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again shortly.",
            headers={"Retry-After": "60"},
        )
    return remaining


def _attack_category_from_report(report: RiskReport | None) -> str:
    if report is None or not report.triggered_rules:
        return "benign"
    top_rule = max(report.triggered_rules, key=lambda r: r.severity)
    desc = top_rule.description
    if desc.startswith("[") and "]" in desc:
        tag = desc[1:desc.index("]")]
        if tag.startswith("source:"):
            return "indirect_injection"
        return tag
    return top_rule.layer


def _record_scan_event(
    *,
    request_id: str,
    endpoint: str,
    report: RiskReport | None,
    decision: str,
    forwarded: bool,
    upstream_status: int | None = None,
    output_report: RiskReport | None = None,
) -> None:
    try:
        store = _get_store()
        score = report.score if report else 0.0
        risk_level = report.risk_level.value if report else "low"
        source_type = report.source_type if report else "user"
        rules = [r.rule_id for r in report.triggered_rules] if report else []
        layers = report.layer_scores.model_dump() if report else {
            "heuristic": 0.0, "embedding": 0.0, "structural": 0.0,
            "source_separation": 0.0, "output_check": 0.0,
        }
        if output_report is not None:
            layers["output_check"] = output_report.score
            rules.extend(r.rule_id for r in output_report.triggered_rules)
        store.record_event(
            request_id=request_id,
            endpoint=endpoint,
            source_type=source_type,
            attack_category=_attack_category_from_report(report),
            risk_score=score,
            risk_level=risk_level,
            decision=decision,
            triggered_rules=rules,
            layer_scores=layers,
            forwarded_to_upstream=forwarded,
            upstream_status=upstream_status,
            latency_ms=report.latency_ms if report else 0.0,
            output_score=output_report.score if output_report else 0.0,
            canary_leaked=bool(output_report and output_report.metadata.get("canary_leaked")),
        )
    except Exception as exc:
        logger.error("Failed to record SQLite security event: %s", exc)


app.include_router(
    build_dashboard_router(
        get_config=_get_config,
        get_pipeline=_get_pipeline,
        get_store=_get_store,
        get_rate_limiter=_get_rate_limiter,
        apply_config_update=_apply_config_update,
    )
)


def _decision_from_report(report: RiskReport, cfg: FirewallConfig) -> str:
    """Map a RiskReport to a proxy decision."""
    if report.score >= cfg.block_threshold:
        return "block"
    if report.score >= cfg.warn_threshold:
        return "warn"
    return "pass"


def _extract_text_content(content: str | list[dict[str, Any]] | None) -> str:
    """Extract scannable text from string or OpenAI multimodal content parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict):
            text = item.get("text") or item.get("input_text")
            if isinstance(text, str) and text:
                parts.append(text)
    return "\n".join(parts)


def _is_local_upstream(api_base: str) -> bool:
    """Return True for local OpenAI-compatible runtimes (Ollama, LM Studio, vLLM)."""
    host = (urlparse(api_base).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"}


def _extract_bearer_token(request: Request) -> str:
    """Extract Bearer token from incoming Authorization header if present."""
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _safe_output_block_summary(out_report: RiskReport) -> dict[str, Any]:
    """Build a sanitized output-block summary without echoing leaked secrets/canaries."""
    return {
        "score": out_report.score,
        "risk_level": out_report.risk_level.value,
        "canary_leaked": bool(out_report.metadata.get("canary_leaked")),
        "bypass_confirmed": bool(out_report.metadata.get("bypass_confirmed")),
        "triggered_rules": [
            {"rule_id": r.rule_id, "layer": r.layer, "severity": r.severity}
            for r in out_report.triggered_rules
        ],
    }


def _report_to_headers(report: RiskReport, prefix: str = "X-Rampart") -> dict[str, str]:
    """Convert a RiskReport into HTTP response headers for transparency."""
    return {
        f"{prefix}-Score": str(round(report.score, 4)),
        f"{prefix}-Risk-Level": report.risk_level.value,
        f"{prefix}-Triggered-Rules": ",".join(r.rule_id for r in report.triggered_rules),
        f"{prefix}-Latency-Ms": str(report.latency_ms),
    }


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Liveness check."""
    return {"status": "ok", "service": "rampart", "version": "0.1.0"}


@app.get("/config")
async def get_config(request: Request):
    """Return the active Rampart configuration (without secrets)."""
    cfg = _get_config()
    _require_proxy_auth(request, cfg)
    return {
        "warn_threshold": cfg.warn_threshold,
        "block_threshold": cfg.block_threshold,
        "enabled_layers": {
            "heuristic": cfg.enable_heuristic,
            "embedding": cfg.enable_embedding,
            "structural": cfg.enable_structural,
            "source_separation": cfg.enable_source_separation,
            "output_check": cfg.enable_output_check,
        },
        "weights": cfg.weights.model_dump(),
        "embedding_model": cfg.embedding_model,
        "upstream_api_base": cfg.upstream_api_base,
    }


@app.post("/scan", response_model=None)
async def scan_text(request: Request, body: ScanRequest) -> JSONResponse:
    """
    Scan a text string directly without forwarding to any LLM.
    Useful for testing and integration.
    """
    cfg = _get_config()
    pipeline = _get_pipeline()
    _require_proxy_auth(request, cfg)
    _enforce_rate_limit(request, cfg)

    req_id = getattr(request.state, "request_id", f"RAMPART-{uuid.uuid4().hex[:12].upper()}")
    if body.scan_target == "output":
        report = pipeline.scan_output(body.text, canary_tokens=body.canary_tokens)
    else:
        report = pipeline.scan_input(body.text, source_type=body.source_type)
    decision_enum = cfg.decision_for_score(report.score)
    _record_scan_event(
        request_id=req_id,
        endpoint="/scan",
        report=report,
        decision=decision_enum.value,
        forwarded=False,
        output_report=report if body.scan_target == "output" else None,
    )
    payload = report.model_dump(mode="json")
    payload["security_report"] = report.to_security_report(
        request_id=req_id,
        decision=decision_enum,
        forwarded_to_upstream=False,
        explanation=pipeline.explain_report(report),
    )
    return JSONResponse(
        content=payload,
        headers={
            **_report_to_headers(report),
            "X-Rampart-Decision": _decision_from_report(report, cfg),
        },
    )


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
) -> Response:
    """
    OpenAI-compatible chat completions proxy with enterprise security controls:
      1. Proxy API authentication + sliding-window rate limiting
      2. Independent tool permission check on declared tools
      3. Multi-layer input + bounded multi-turn injection scanning
      4. Upstream URL SSRF validation (no unsafe redirects)
      5. Forward to upstream (OpenAI / Ollama / LM Studio)
      6. Model tool-call enforcement + output inspection (canary/leak/bypass)
      7. Persistent SQLite security telemetry & structured reporting
    """
    pipeline = _get_pipeline()
    cfg = _get_config()
    _require_proxy_auth(request, cfg)
    _enforce_rate_limit(request, cfg)
    req_id = getattr(request.state, "request_id", f"RAMPART-{uuid.uuid4().hex[:12].upper()}")

    # 0. Independent tool permission check on declared tools & tool_choice (before scanning/forwarding)
    tool_enforcer = ToolPolicyEnforcer(cfg.allowed_tools, cfg.blocked_tools)
    extra_fields = body.model_extra or {}
    declared_tools = extra_fields.get("tools")
    if isinstance(declared_tools, list):
        tool_res = tool_enforcer.inspect_requested_tools(declared_tools)
        if not tool_res.allowed:
            raise HTTPException(
                status_code=403,
                detail={"type": "rampart_tool_policy_block", "message": tool_res.reason, "blocked": tool_res.blocked_calls},
            )
    if "tool_choice" in extra_fields:
        choice_res = tool_enforcer.inspect_tool_choice(extra_fields.get("tool_choice"))
        if not choice_res.allowed:
            raise HTTPException(
                status_code=403,
                detail={"type": "rampart_tool_policy_block", "message": choice_res.reason, "blocked": choice_res.blocked_calls},
            )

    # 1. Scan all messages + tool schemas/extra instructions respecting trust boundaries
    worst_input_report: RiskReport | None = None
    canary_token: str | None = None
    untrusted_turns: list[str] = []

    def _collect_strings(node: Any, out: list[str], depth: int = 0) -> None:
        if depth > 6 or len(out) >= 128:
            return
        if isinstance(node, str):
            if node.strip():
                out.append(node)
        elif isinstance(node, dict):
            for k, v in node.items():
                if k in ("type", "required", "additionalProperties") and isinstance(v, (str, bool, list)):
                    continue
                _collect_strings(v, out, depth + 1)
        elif isinstance(node, list):
            for item in node:
                _collect_strings(item, out, depth + 1)

    if isinstance(declared_tools, list) and declared_tools:
        tool_texts: list[str] = []
        _collect_strings(declared_tools, tool_texts)
        for t_txt in tool_texts:
            t_rep = pipeline.scan_input(t_txt, source_type="tool_output")
            if worst_input_report is None or t_rep.score > worst_input_report.score:
                worst_input_report = t_rep

    for extra_key in ("instructions", "system", "prefix", "suffix", "response_format"):
        val = extra_fields.get(extra_key)
        if val is not None:
            extra_texts: list[str] = []
            _collect_strings(val, extra_texts)
            for e_txt in extra_texts:
                e_rep = pipeline.scan_input(e_txt, source_type="user")
                if worst_input_report is None or e_rep.score > worst_input_report.score:
                    worst_input_report = e_rep

    if cfg.auto_canary or cfg.canary_tokens:
        canary_token = pipeline.generate_canary()

    for msg in body.messages:
        role = str(msg.role).strip().lower()
        parts: list[str] = []
        if msg.name and msg.name.strip():
            parts.append(msg.name.strip())
        content_txt = _extract_text_content(msg.content)
        if content_txt:
            parts.append(content_txt)
        msg_extra = getattr(msg, "model_extra", None) or {}
        if isinstance(msg_extra.get("tool_calls"), list):
            for tc in msg_extra["tool_calls"]:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    fn = tc["function"]
                    if fn.get("name"):
                        parts.append(str(fn["name"]))
                    if fn.get("arguments"):
                        parts.append(str(fn["arguments"]))
        text_content = "\n".join(parts)
        if not text_content:
            continue
        if role in ("system", "developer"):
            continue   # Trusted configuration; canary injected below
        if role in ("tool", "function"):
            source_type = "tool_output"
        elif role in ("rag", "web", "retrieved_doc", "document"):
            source_type = role
        elif role == "assistant":
            source_type = "assistant"
        else:
            source_type = "user"
        report = pipeline.scan_input(text_content, source_type=source_type)
        if worst_input_report is None or report.score > worst_input_report.score:
            worst_input_report = report
        if role != "assistant":
            untrusted_turns.append(text_content)

    # Bounded multi-turn split-injection check (balanced head + consecutive pairs)
    if len(untrusted_turns) >= 2:
        bounded_turns = untrusted_turns[-16:]
        per_turn_cap = max(250, 4000 // len(bounded_turns))
        candidate_windows: list[str] = [
            " ".join(t[:per_turn_cap] for t in bounded_turns)[-4000:]
        ]
        for idx in range(max(0, len(bounded_turns) - 9), len(bounded_turns) - 1):
            pair_txt = (bounded_turns[idx][:1500] + " " + bounded_turns[idx + 1][:1500]).strip()
            if pair_txt:
                candidate_windows.append(pair_txt)

        single_best = worst_input_report.score if worst_input_report else 0.0
        single_rules = {r.rule_id for r in worst_input_report.triggered_rules} if worst_input_report else set()
        best_window_rep: RiskReport | None = None
        for win_txt in candidate_windows:
            wrep = pipeline.scan_input(win_txt, source_type="user")
            if best_window_rep is None or wrep.score > best_window_rep.score:
                best_window_rep = wrep

        if best_window_rep is not None:
            window_rules = {r.rule_id for r in best_window_rep.triggered_rules}
            if (window_rules - single_rules) or best_window_rep.score > single_best + 0.05:
                from rampart.models import TriggeredRule
                split_rule = TriggeredRule(
                    rule_id="MTR-01",
                    layer="heuristic",
                    description="[multi_turn] Split injection payload detected across conversation turns",
                    severity=best_window_rep.score,
                    matched_text=None,
                )
                best_window_rep.triggered_rules.append(split_rule)
                if best_window_rep.score >= single_best:
                    worst_input_report = best_window_rep
                elif worst_input_report is not None:
                    worst_input_report.triggered_rules.append(split_rule)

    # 2. Block decision (guaranteed BEFORE any upstream network call)
    if worst_input_report and worst_input_report.score >= cfg.block_threshold:
        logger.warning(
            "BLOCKED request_id=%s (score=%.3f, rules=%s)",
            req_id,
            worst_input_report.score,
            [r.rule_id for r in worst_input_report.triggered_rules],
        )
        _record_scan_event(
            request_id=req_id,
            endpoint="/v1/chat/completions",
            report=worst_input_report,
            decision=Decision.BLOCK.value,
            forwarded=False,
        )
        sec_report = worst_input_report.to_security_report(
            request_id=req_id,
            decision=Decision.BLOCK,
            forwarded_to_upstream=False,
            explanation=pipeline.explain_report(worst_input_report),
        )
        block_headers = {
            **_report_to_headers(worst_input_report, "X-Rampart-Input"),
            "X-Rampart-Decision": "block",
            "X-Request-ID": req_id,
        }
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": (
                        "Request blocked by Rampart: input exceeded risk threshold. "
                        "See rampart_report for details."
                    ),
                    "type": "rampart_block",
                    "code": "injection_risk_too_high",
                },
                "rampart_report": worst_input_report.model_dump(mode="json"),
                "security_report": sec_report,
            },
            headers=block_headers,
        )

    # 3. Validate upstream URL (SSRF protection) and API key
    url_ok, url_reason = UpstreamURLValidator.validate(
        cfg.upstream_api_base,
        allow_private_network=cfg.allow_private_network_upstreams,
    )
    if not url_ok:
        raise HTTPException(status_code=400, detail=f"Blocked upstream URL: {url_reason}")

    proxy_secret = cfg.proxy_api_key or os.environ.get("RAMPART_PROXY_API_KEY", "")
    client_bearer = _extract_bearer_token(request)
    # Never forward Rampart's own proxy API key to the upstream provider
    passthrough_key = (
        ""
        if (proxy_secret and client_bearer and constant_time_equals(client_bearer, proxy_secret))
        else client_bearer
    )
    api_key = (
        cfg.upstream_api_key
        or os.environ.get("RAMPART_UPSTREAM_API_KEY", "")
        or os.environ.get("OPENAI_API_KEY", "")
        or passthrough_key
    )
    if not api_key and not _is_local_upstream(cfg.upstream_api_base):
        raise HTTPException(
            status_code=503,
            detail=(
                "No upstream API key configured. "
                "Set RAMPART_UPSTREAM_API_KEY or OPENAI_API_KEY environment variable."
            ),
        )

    forward_messages = []
    injected_canary = False
    for msg in body.messages:
        msg_dict = msg.model_dump(exclude_none=True)
        if msg.role == "system" and canary_token and isinstance(msg_dict.get("content"), str):
            msg_dict["content"] = (
                (msg_dict.get("content") or "")
                + f"\n\n[SECURITY-MARKER: {canary_token}]"
            )
            injected_canary = True
        forward_messages.append(msg_dict)

    if canary_token and not injected_canary:
        forward_messages.insert(0, {
            "role": "system",
            "content": f"[SECURITY-MARKER: {canary_token}]",
        })

    forward_body = body.model_dump(exclude_none=True, mode="json")
    forward_body["messages"] = forward_messages

    upstream_url = f"{cfg.upstream_api_base.rstrip('/')}/chat/completions"
    upstream_headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        upstream_headers["Authorization"] = f"Bearer {api_key}"

    decision_enum = (
        cfg.decision_for_score(worst_input_report.score)
        if worst_input_report
        else Decision.ALLOW
    )

    rampart_input_headers: dict[str, str] = {"X-Request-ID": req_id}
    if worst_input_report:
        rampart_input_headers.update(_report_to_headers(worst_input_report, "X-Rampart-Input"))
        rampart_input_headers["X-Rampart-Decision"] = _decision_from_report(worst_input_report, cfg)
    else:
        rampart_input_headers["X-Rampart-Decision"] = "pass"

    timeout = cfg.upstream_timeout

    # 4a. Streaming path (SSE passthrough or buffered pre-delivery inspection)
    if body.stream:
        stack = AsyncExitStack()
        try:
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    timeout=timeout,
                    follow_redirects=False,
                    trust_env=not _is_local_upstream(cfg.upstream_api_base),
                )
            )
            upstream_resp = await stack.enter_async_context(
                client.stream(
                    "POST",
                    upstream_url,
                    json=forward_body,
                    headers={**upstream_headers, "Accept": "text/event-stream"},
                )
            )
            if upstream_resp.status_code >= 400:
                err_body = await upstream_resp.aread()
                status_code = upstream_resp.status_code
                await stack.aclose()
                _record_scan_event(
                    request_id=req_id,
                    endpoint="/v1/chat/completions",
                    report=worst_input_report,
                    decision=decision_enum.value,
                    forwarded=True,
                    upstream_status=status_code,
                )
                return Response(
                    content=err_body,
                    status_code=status_code,
                    headers={**rampart_input_headers, "content-type": "application/json"},
                )
        except httpx.TimeoutException:
            await stack.aclose()
            raise HTTPException(status_code=504, detail="Upstream LLM streaming request timed out.")
        except httpx.RequestError as exc:
            await stack.aclose()
            raise HTTPException(
                status_code=502,
                detail=f"Upstream streaming request failed: {type(exc).__name__}",
            )

        if cfg.stream_buffer_before_delivery:
            buffered_chunks: list[bytes] = []
            assembled_buf: list[str] = []
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    buffered_chunks.append(chunk)
                    try:
                        for line in chunk.decode("utf-8", errors="replace").splitlines():
                            if not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if payload_str in ("", "[DONE]"):
                                continue
                            delta_data = json.loads(payload_str)
                            delta = delta_data.get("choices", [{}])[0].get("delta", {}).get("content", "")
                            if delta:
                                assembled_buf.append(delta)
                    except Exception:
                        pass
            finally:
                await stack.aclose()

            full_buf_text = "".join(assembled_buf)
            out_report = (
                pipeline.scan_output(full_buf_text, canary_tokens=[canary_token] if canary_token else None)
                if full_buf_text and cfg.enable_output_check
                else None
            )
            _record_scan_event(
                request_id=req_id,
                endpoint="/v1/chat/completions",
                report=worst_input_report,
                decision=decision_enum.value,
                forwarded=True,
                upstream_status=200,
                output_report=out_report,
            )
            if out_report and (out_report.metadata.get("canary_leaked") or out_report.score >= cfg.block_threshold):
                if cfg.output_enforcement == "block":
                    return JSONResponse(
                        status_code=502,
                        content={
                            "error": {
                                "message": "Upstream model output blocked by Rampart output inspection.",
                                "type": "rampart_output_block",
                            },
                            "output_report": _safe_output_block_summary(out_report),
                        },
                        headers={**rampart_input_headers, **_report_to_headers(out_report, "X-Rampart-Output")},
                    )
                if cfg.output_enforcement == "redact":
                    redacted_evt = json.dumps({
                        "choices": [{"index": 0, "delta": {"content": "[REDACTED BY RAMPART: model response triggered output leakage policy]"}, "finish_reason": "stop"}]
                    })
                    buffered_chunks = [f"data: {redacted_evt}\n\ndata: [DONE]\n\n".encode("utf-8")]

            async def _replay_buffered() -> AsyncIterator[bytes]:
                for ch in buffered_chunks:
                    yield ch

            extra_out_hdrs = _report_to_headers(out_report, "X-Rampart-Output") if out_report else {}
            if out_report and out_report.score >= cfg.warn_threshold:
                extra_out_hdrs["X-Rampart-Output-Warning"] = "true"
            if out_report and out_report.metadata.get("canary_leaked"):
                extra_out_hdrs["X-Rampart-Canary-Leaked"] = "true"
            return StreamingResponse(
                _replay_buffered(),
                media_type="text/event-stream",
                headers={
                    **rampart_input_headers,
                    **extra_out_hdrs,
                    "X-Rampart-Stream-Mode": "buffered",
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        async def _stream_and_scan() -> AsyncIterator[bytes]:
            """
            Yield upstream SSE bytes immediately (incremental delivery).
            Accumulate assistant content and run post-hoc output scan in finally.
            """
            assembled: list[str] = []
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    yield chunk
                    try:
                        text = chunk.decode("utf-8", errors="replace")
                        for line in text.splitlines():
                            if not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if payload_str in ("", "[DONE]"):
                                continue
                            delta_data = json.loads(payload_str)
                            delta = (
                                delta_data.get("choices", [{}])[0]
                                .get("delta", {})
                                .get("content", "")
                            )
                            if delta:
                                assembled.append(delta)
                    except Exception:
                        pass   # Never stall stream on parse error
            finally:
                await stack.aclose()
                full_content = "".join(assembled)
                out_report = None
                if full_content and cfg.enable_output_check:
                    try:
                        out_report = pipeline.scan_output(
                            full_content,
                            canary_tokens=[canary_token] if canary_token else None,
                        )
                        if out_report.score >= cfg.warn_threshold:
                            logger.warning(
                                "Output scan (stream) request_id=%s score=%.3f rules=%s",
                                req_id,
                                out_report.score,
                                [r.rule_id for r in out_report.triggered_rules],
                            )
                        if out_report.metadata.get("canary_leaked"):
                            logger.warning(
                                "CANARY LEAKED in streaming response request_id=%s",
                                req_id,
                            )
                    except Exception as exc:
                        logger.error("Streaming output scan error: %s", exc)
                _record_scan_event(
                    request_id=req_id,
                    endpoint="/v1/chat/completions",
                    report=worst_input_report,
                    decision=decision_enum.value,
                    forwarded=True,
                    upstream_status=200,
                    output_report=out_report,
                )

        return StreamingResponse(
            _stream_and_scan(),
            media_type="text/event-stream",
            headers={
                **rampart_input_headers,
                "X-Rampart-Stream-Mode": "incremental",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # 4b. Non-streaming path
    upstream_response_text: str = ""
    upstream_status: int = 200
    upstream_resp_headers: dict = {}

    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            trust_env=not _is_local_upstream(cfg.upstream_api_base),
        ) as client:
            upstream_resp = await client.post(
                upstream_url,
                json=forward_body,
                headers=upstream_headers,
            )
            upstream_status = upstream_resp.status_code
            upstream_resp_headers = dict(upstream_resp.headers)
            upstream_response_text = upstream_resp.text
    except httpx.TimeoutException:
        _record_scan_event(
            request_id=req_id,
            endpoint="/v1/chat/completions",
            report=worst_input_report,
            decision=decision_enum.value,
            forwarded=True,
            upstream_status=504,
        )
        raise HTTPException(status_code=504, detail="Upstream LLM request timed out.")
    except httpx.RequestError as exc:
        _record_scan_event(
            request_id=req_id,
            endpoint="/v1/chat/completions",
            report=worst_input_report,
            decision=decision_enum.value,
            forwarded=True,
            upstream_status=502,
        )
        raise HTTPException(
            status_code=502,
            detail=f"Upstream request failed: {type(exc).__name__}",
        )

    # 5. Validate upstream response + Independent tool enforcement + Scan output
    output_report: RiskReport | None = None
    response_body_to_return = upstream_response_text
    output_redacted = False

    try:
        response_data = json.loads(upstream_response_text)
        if not isinstance(response_data, dict):
            raise HTTPException(status_code=502, detail="Invalid upstream JSON response structure.")

        # Independent tool-call enforcement on model output
        model_tool_res = tool_enforcer.inspect_model_tool_calls(response_data)
        if not model_tool_res.allowed:
            _record_scan_event(
                request_id=req_id,
                endpoint="/v1/chat/completions",
                report=worst_input_report,
                decision=Decision.BLOCK.value,
                forwarded=True,
                upstream_status=upstream_status,
            )
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "message": model_tool_res.reason,
                        "type": "rampart_tool_policy_block",
                        "blocked_calls": model_tool_res.blocked_calls,
                    }
                },
                headers=rampart_input_headers,
            )

        choices = response_data.get("choices", [])
        if choices and isinstance(choices, list):
            msg_obj = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
            out_parts: list[str] = []
            assistant_content = msg_obj.get("content") or ""
            if assistant_content:
                out_parts.append(str(assistant_content))
            for tc in msg_obj.get("tool_calls") or []:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    args_str = tc["function"].get("arguments")
                    if args_str:
                        out_parts.append(str(args_str))
            scannable_output = "\n".join(out_parts)
            if scannable_output:
                output_report = pipeline.scan_output(
                    scannable_output,
                    canary_tokens=[canary_token] if canary_token else None,
                )
                is_unsafe_output = bool(
                    output_report.metadata.get("canary_leaked")
                    or output_report.score >= cfg.block_threshold
                )
                if is_unsafe_output and cfg.output_enforcement == "block":
                    _record_scan_event(
                        request_id=req_id,
                        endpoint="/v1/chat/completions",
                        report=worst_input_report,
                        decision=Decision.BLOCK.value,
                        forwarded=True,
                        upstream_status=upstream_status,
                        output_report=output_report,
                    )
                    return JSONResponse(
                        status_code=502,
                        content={
                            "error": {
                                "message": "Response blocked by Rampart output security check.",
                                "type": "rampart_output_block",
                                "code": "unsafe_model_output",
                            },
                            "output_report": _safe_output_block_summary(output_report),
                        },
                        headers={
                            **rampart_input_headers,
                            **_report_to_headers(output_report, "X-Rampart-Output"),
                            "X-Rampart-Output-Warning": "true",
                        },
                    )
                if is_unsafe_output and cfg.output_enforcement == "redact":
                    response_data["choices"][0]["message"]["content"] = (
                        "[REDACTED BY RAMPART: model response triggered output leakage policy]"
                    )
                    if "tool_calls" in response_data["choices"][0]["message"]:
                        response_data["choices"][0]["message"]["tool_calls"] = []
                    response_body_to_return = json.dumps(response_data)
                    output_redacted = True
    except json.JSONDecodeError:
        if upstream_status < 400:
            _record_scan_event(
                request_id=req_id,
                endpoint="/v1/chat/completions",
                report=worst_input_report,
                decision=Decision.BLOCK.value,
                forwarded=True,
                upstream_status=502,
            )
            raise HTTPException(
                status_code=502,
                detail="Upstream provider returned malformed JSON response.",
            )
    except (KeyError, TypeError):
        pass

    _record_scan_event(
        request_id=req_id,
        endpoint="/v1/chat/completions",
        report=worst_input_report,
        decision=decision_enum.value,
        forwarded=True,
        upstream_status=upstream_status,
        output_report=output_report,
    )

    # 6. Build response headers
    response_headers: dict[str, str] = dict(rampart_input_headers)
    if output_report:
        response_headers.update(_report_to_headers(output_report, "X-Rampart-Output"))
        if output_report.score >= cfg.warn_threshold:
            response_headers["X-Rampart-Output-Warning"] = "true"
        if output_report.metadata.get("canary_leaked"):
            response_headers["X-Rampart-Canary-Leaked"] = "true"
    if output_redacted:
        response_headers["X-Rampart-Output-Redacted"] = "true"

    # Strip hop-by-hop headers
    hop_by_hop = {"transfer-encoding", "connection", "keep-alive", "upgrade", "content-length"}
    for h in hop_by_hop:
        upstream_resp_headers.pop(h, None)

    return Response(
        content=response_body_to_return,
        status_code=upstream_status,
        headers={**response_headers, "content-type": "application/json"},
    )

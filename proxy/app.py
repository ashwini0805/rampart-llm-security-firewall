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
import json
import logging
import os
import time
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from rampart.config import FirewallConfig
from rampart.models import RiskLevel, RiskReport
from rampart.scoring.pipeline import ScannerPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rampart.proxy")

# ─── Global pipeline instance ─────────────────────────────────────────────────
_pipeline: ScannerPipeline | None = None
_config: FirewallConfig | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up pipeline on startup."""
    global _pipeline, _config
    _config = FirewallConfig.auto_load()
    _pipeline = ScannerPipeline(config=_config)
    logger.info("Warming up Rampart pipeline (loading models)...")
    _pipeline.warm_up()
    logger.info("Rampart proxy ready on :%d", _config.proxy_port)
    yield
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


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
async def get_config():
    """Return the active Rampart configuration (without secrets)."""
    cfg = _get_config()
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
async def scan_text(request: ScanRequest) -> JSONResponse:
    """
    Scan a text string directly without forwarding to any LLM.
    Useful for testing and integration.
    """
    pipeline = _get_pipeline()
    # scan_input is fast (<2ms) — call directly without thread offload
    report = pipeline.scan_input(request.text, source_type=request.source_type)
    return JSONResponse(
        content=report.model_dump(mode="json"),
        headers=_report_to_headers(report),
    )



@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
) -> Response:
    """
    OpenAI-compatible chat completions proxy with injection scanning.

    Scanning flow:
      1. Scan all non-system messages. Block if score >= block_threshold.
      2. Optionally inject a per-request canary into the system message.
      3. Forward to upstream, honouring stream=True with SSE passthrough.
      4. Scan the assembled assistant content for canary leaks / bypass language.

    X-Rampart-* headers are attached to every response for transparency.
    """
    pipeline = _get_pipeline()
    cfg = _get_config()

    # 1. Scan all messages
    worst_input_report: RiskReport | None = None
    canary_token: str | None = None

    if cfg.auto_canary or cfg.canary_tokens:
        canary_token = pipeline.generate_canary()

    for msg in body.messages:
        text_content = _extract_text_content(msg.content)
        if not text_content:
            continue
        if msg.role in ("system", "developer"):
            continue   # Trusted configuration; canary injected below
        if msg.role in ("tool", "function"):
            source_type = "tool_output"
        elif msg.role == "assistant":
            source_type = "assistant"
        else:
            source_type = "user"
        report = pipeline.scan_input(text_content, source_type=source_type)
        if worst_input_report is None or report.score > worst_input_report.score:
            worst_input_report = report

    # 2. Block decision
    if worst_input_report and worst_input_report.score >= cfg.block_threshold:
        logger.warning(
            "BLOCKED request (score=%.3f, rules=%s)",
            worst_input_report.score,
            [r.rule_id for r in worst_input_report.triggered_rules],
        )
        block_headers = {
            **_report_to_headers(worst_input_report, "X-Rampart-Input"),
            "X-Rampart-Decision": "block",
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
            },
            headers=block_headers,
        )

    # 3. Build upstream request
    api_key = (
        cfg.upstream_api_key
        or os.environ.get("RAMPART_UPSTREAM_API_KEY", "")
        or os.environ.get("OPENAI_API_KEY", "")
        or _extract_bearer_token(request)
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

    # Rampart input headers attached to every response
    rampart_input_headers: dict[str, str] = {}
    if worst_input_report:
        rampart_input_headers.update(_report_to_headers(worst_input_report, "X-Rampart-Input"))
        rampart_input_headers["X-Rampart-Decision"] = _decision_from_report(worst_input_report, cfg)
    else:
        rampart_input_headers["X-Rampart-Decision"] = "pass"

    timeout = cfg.upstream_timeout

    # 4a. Streaming path (genuine SSE passthrough with pre-stream error handling)
    if body.stream:
        stack = AsyncExitStack()
        try:
            client = await stack.enter_async_context(httpx.AsyncClient(timeout=timeout))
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

        async def _stream_and_scan() -> AsyncIterator[bytes]:
            """
            Yield upstream SSE bytes to the caller immediately.
            Accumulate assistant content; run output scan in finally block
            so it never adds latency to the stream itself.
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
                            payload = line[5:].strip()
                            if payload in ("", "[DONE]"):
                                continue
                            delta_data = json.loads(payload)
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
                if full_content and cfg.enable_output_check:
                    try:
                        out_report = pipeline.scan_output(
                            full_content,
                            canary_tokens=[canary_token] if canary_token else None,
                        )
                        if out_report.score >= cfg.warn_threshold:
                            logger.warning(
                                "Output scan (stream) score=%.3f rules=%s",
                                out_report.score,
                                [r.rule_id for r in out_report.triggered_rules],
                            )
                        if out_report.metadata.get("canary_leaked"):
                            logger.warning(
                                "CANARY LEAKED in streaming response (rule OUT-C01 triggered)"
                            )
                    except Exception as exc:
                        logger.error("Streaming output scan error: %s", exc)

        return StreamingResponse(
            _stream_and_scan(),
            media_type="text/event-stream",
            headers={
                **rampart_input_headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # 4b. Non-streaming path
    upstream_response_text: str = ""
    upstream_status: int = 200
    upstream_resp_headers: dict = {}

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            upstream_resp = await client.post(
                upstream_url,
                json=forward_body,
                headers=upstream_headers,
            )
            upstream_status = upstream_resp.status_code
            upstream_resp_headers = dict(upstream_resp.headers)
            upstream_response_text = upstream_resp.text
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Upstream LLM request timed out.")
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream request failed: {type(exc).__name__}",
        )

    # 5. Scan output
    output_report: RiskReport | None = None
    try:
        response_data = json.loads(upstream_response_text)
        choices = response_data.get("choices", [])
        if choices:
            assistant_content = choices[0].get("message", {}).get("content", "")
            if assistant_content:
                output_report = pipeline.scan_output(
                    assistant_content,
                    canary_tokens=[canary_token] if canary_token else None,
                )
    except (json.JSONDecodeError, KeyError):
        pass

    # 6. Build response headers
    response_headers: dict[str, str] = dict(rampart_input_headers)
    if output_report:
        response_headers.update(_report_to_headers(output_report, "X-Rampart-Output"))
        if output_report.score >= cfg.warn_threshold:
            response_headers["X-Rampart-Output-Warning"] = "true"
        if output_report.metadata.get("canary_leaked"):
            response_headers["X-Rampart-Canary-Leaked"] = "true"

    # Strip hop-by-hop headers
    hop_by_hop = {"transfer-encoding", "connection", "keep-alive", "upgrade", "content-length"}
    for h in hop_by_hop:
        upstream_resp_headers.pop(h, None)

    return Response(
        content=upstream_response_text,
        status_code=upstream_status,
        headers={**response_headers, "content-type": "application/json"},
    )

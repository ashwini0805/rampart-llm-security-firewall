"""
Rampart Security Dashboard API & Static UI Router.

All endpoints read real telemetry from SecurityEventStore (SQLite) and active
runtime configuration — zero fabricated metrics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from rampart.security.controls import constant_time_equals

_STATIC_DIR = Path(__file__).parent / "static"


class DashboardConfigUpdate(BaseModel):
    """Validated payload for authorized runtime configuration updates."""
    warn_threshold: float | None = Field(None, ge=0.0, le=1.0)
    block_threshold: float | None = Field(None, ge=0.0, le=1.0)
    enable_heuristic: bool | None = None
    enable_embedding: bool | None = None
    enable_structural: bool | None = None
    enable_source_separation: bool | None = None
    enable_output_check: bool | None = None
    log_matched_text: bool | None = None
    rate_limit_rpm: int | None = Field(None, ge=1, le=100_000)
    output_enforcement: str | None = Field(None, pattern="^(flag|redact|block)$")
    stream_buffer_before_delivery: bool | None = None


class EventFeedbackRequest(BaseModel):
    false_positive: bool = True


def _extract_client_token(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def build_dashboard_router(
    get_config: Callable[[], Any],
    get_pipeline: Callable[[], Any],
    get_store: Callable[[], Any],
    get_rate_limiter: Callable[[], Any],
    apply_config_update: Callable[[dict[str, Any]], Any],
) -> APIRouter:
    """Create the /dashboard APIRouter wired to proxy singletons."""
    router = APIRouter(prefix="/dashboard", tags=["dashboard"])

    def _enforce_dash_rate_limit(request: Request, bucket_prefix: str = "dash_auth") -> None:
        cfg = get_config()
        limiter = get_rate_limiter()
        if limiter.rpm != cfg.rate_limit_rpm:
            limiter.set_limit(cfg.rate_limit_rpm)
        client_host = request.client.host if request.client else "unknown"
        allowed, _ = limiter.check(f"{bucket_prefix}:{client_host}")
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Dashboard rate limit exceeded. Try again shortly.",
                headers={"Retry-After": "60"},
            )

    def _require_read_auth(request: Request) -> None:
        cfg = get_config()
        valid_keys = [k for k in (cfg.dashboard_api_key, cfg.admin_api_key, cfg.proxy_api_key) if k]
        if not valid_keys:
            return
        token = _extract_client_token(request)
        if not token:
            _enforce_dash_rate_limit(request, "dash_auth_fail")
            raise HTTPException(status_code=401, detail="Dashboard authentication required.")
        if not any(constant_time_equals(token, k) for k in valid_keys):
            _enforce_dash_rate_limit(request, "dash_auth_fail")
            raise HTTPException(status_code=403, detail="Invalid dashboard credentials.")

    def _require_admin_auth(request: Request) -> str:
        _enforce_dash_rate_limit(request, "dash_admin")
        cfg = get_config()
        expected = cfg.admin_api_key
        if not expected:
            raise HTTPException(
                status_code=403,
                detail="Admin API key not configured; configuration mutations are disabled.",
            )
        token = _extract_client_token(request)
        if not token:
            raise HTTPException(status_code=401, detail="Admin authentication required.")
        if not constant_time_equals(token, expected):
            raise HTTPException(status_code=403, detail="Invalid admin credentials.")
        return "authorized_admin"

    @router.get("", include_in_schema=False)
    @router.get("/", include_in_schema=False)
    async def dashboard_ui() -> Response:
        index_path = _STATIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(index_path, media_type="text/html")
        return HTMLResponse("<h1>Rampart Dashboard UI not built</h1>", status_code=404)

    @router.get("/static/{filename:path}", include_in_schema=False)
    async def dashboard_static(filename: str) -> Response:
        target = (_STATIC_DIR / filename).resolve()
        if not str(target).startswith(str(_STATIC_DIR.resolve())) or not target.is_file():
            raise HTTPException(status_code=404, detail="Static asset not found")
        media_type = "application/javascript" if filename.endswith(".js") else (
            "text/css" if filename.endswith(".css") else "application/octet-stream"
        )
        return FileResponse(target, media_type=media_type)

    @router.get("/stats")
    async def dashboard_stats(request: Request) -> dict[str, Any]:
        _require_read_auth(request)
        store = get_store()
        stats = store.get_stats()
        cfg = get_config()
        stats["thresholds"] = {
            "warn": cfg.warn_threshold,
            "block": cfg.block_threshold,
        }
        return stats

    @router.get("/events")
    async def dashboard_events(
        request: Request,
        page: int = Query(1, ge=1),
        page_size: int = Query(25, ge=1, le=200),
        search: str | None = Query(None, max_length=120),
        decision: str | None = Query(None, pattern="^(ALLOW|WARN|BLOCK|allow|warn|block)$"),
        source_type: str | None = Query(None, max_length=40),
        category: str | None = Query(None, max_length=60),
        min_score: float | None = Query(None, ge=0.0, le=1.0),
        date_from: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
        date_to: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    ) -> dict[str, Any]:
        _require_read_auth(request)
        store = get_store()
        return store.get_events(
            page=page,
            page_size=page_size,
            search=search,
            decision=decision,
            source_type=source_type,
            category=category,
            min_score=min_score,
            date_from=date_from,
            date_to=date_to,
        )

    @router.get("/events/{request_id}")
    async def dashboard_event_detail(
        request: Request,
        request_id: str,
    ) -> dict[str, Any]:
        _require_read_auth(request)
        event = get_store().get_event_by_id(request_id)
        if event is None:
            raise HTTPException(status_code=404, detail=f"Event {request_id!r} not found")
        return event

    @router.get("/metrics")
    async def dashboard_metrics(request: Request) -> dict[str, Any]:
        _require_read_auth(request)
        store = get_store()
        return store.get_metrics()

    @router.get("/health")
    async def dashboard_health(request: Request) -> dict[str, Any]:
        _require_read_auth(request)
        cfg = get_config()
        pipeline = get_pipeline()
        store = get_store()
        stats = store.get_stats()
        return {
            "status": "ok",
            "database": "connected",
            "db_path": cfg.db_path,
            "total_persisted_events": stats["total_scanned"],
            "pipeline_initialized": getattr(pipeline, "_initialized", False),
            "enabled_layers": {
                "heuristic": cfg.enable_heuristic,
                "embedding": cfg.enable_embedding,
                "structural": cfg.enable_structural,
                "source_separation": cfg.enable_source_separation,
                "output_check": cfg.enable_output_check,
            },
            "rate_limit_rpm": cfg.rate_limit_rpm,
            "max_request_bytes": cfg.max_request_bytes,
        }

    @router.get("/config")
    async def dashboard_get_config(request: Request) -> dict[str, Any]:
        _require_read_auth(request)
        cfg = get_config()
        store = get_store()
        return {
            "warn_threshold": cfg.warn_threshold,
            "block_threshold": cfg.block_threshold,
            "enable_heuristic": cfg.enable_heuristic,
            "enable_embedding": cfg.enable_embedding,
            "enable_structural": cfg.enable_structural,
            "enable_source_separation": cfg.enable_source_separation,
            "enable_output_check": cfg.enable_output_check,
            "log_matched_text": cfg.log_matched_text,
            "rate_limit_rpm": cfg.rate_limit_rpm,
            "output_enforcement": cfg.output_enforcement,
            "stream_buffer_before_delivery": cfg.stream_buffer_before_delivery,
            "weights": cfg.weights.model_dump(),
            "admin_auth_configured": bool(cfg.admin_api_key),
            "config_history": store.get_config_history(limit=10),
        }

    @router.put("/config")
    async def dashboard_update_config(
        request: Request,
        payload: DashboardConfigUpdate,
    ) -> dict[str, Any]:
        actor = _require_admin_auth(request)
        cfg = get_config()
        updates = payload.model_dump(exclude_none=True)
        new_warn = updates.get("warn_threshold", cfg.warn_threshold)
        new_block = updates.get("block_threshold", cfg.block_threshold)
        if new_block < new_warn:
            raise HTTPException(
                status_code=422,
                detail=f"block_threshold ({new_block}) must be >= warn_threshold ({new_warn})",
            )
        if not updates:
            return {"updated": False, "message": "No changes supplied"}
        new_cfg = apply_config_update(updates)
        if "rate_limit_rpm" in updates:
            get_rate_limiter().set_limit(updates["rate_limit_rpm"])
        get_store().record_config_change(actor, updates)
        return {
            "updated": True,
            "warn_threshold": new_cfg.warn_threshold,
            "block_threshold": new_cfg.block_threshold,
            "rate_limit_rpm": new_cfg.rate_limit_rpm,
            "output_enforcement": new_cfg.output_enforcement,
            "enabled_layers": {
                "heuristic": new_cfg.enable_heuristic,
                "embedding": new_cfg.enable_embedding,
                "structural": new_cfg.enable_structural,
                "source_separation": new_cfg.enable_source_separation,
                "output_check": new_cfg.enable_output_check,
            },
        }

    @router.post("/events/{request_id}/feedback")
    async def mark_event_feedback(
        request: Request,
        request_id: str,
        payload: EventFeedbackRequest,
    ) -> dict[str, Any]:
        _require_admin_auth(request)
        updated = get_store().mark_false_positive(request_id, payload.false_positive)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Event {request_id!r} not found")
        return {"request_id": request_id, "false_positive": payload.false_positive}

    @router.get("/export/json")
    async def export_json(
        request: Request,
        limit: int = Query(1000, ge=1, le=5000),
        search: str | None = Query(None, max_length=120),
        decision: str | None = Query(None, pattern="^(ALLOW|WARN|BLOCK|allow|warn|block)$"),
        source_type: str | None = Query(None, max_length=40),
        category: str | None = Query(None, max_length=60),
        min_score: float | None = Query(None, ge=0.0, le=1.0),
        date_from: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
        date_to: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    ) -> Response:
        _require_read_auth(request)
        body = get_store().export_events_json(
            limit=limit,
            search=search,
            decision=decision,
            source_type=source_type,
            category=category,
            min_score=min_score,
            date_from=date_from,
            date_to=date_to,
        )
        return Response(
            content=body,
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=rampart_events.json"},
        )

    @router.get("/export/csv")
    async def export_csv(
        request: Request,
        limit: int = Query(1000, ge=1, le=5000),
        search: str | None = Query(None, max_length=120),
        decision: str | None = Query(None, pattern="^(ALLOW|WARN|BLOCK|allow|warn|block)$"),
        source_type: str | None = Query(None, max_length=40),
        category: str | None = Query(None, max_length=60),
        min_score: float | None = Query(None, ge=0.0, le=1.0),
        date_from: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
        date_to: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    ) -> Response:
        _require_read_auth(request)
        body = get_store().export_events_csv(
            limit=limit,
            search=search,
            decision=decision,
            source_type=source_type,
            category=category,
            min_score=min_score,
            date_from=date_from,
            date_to=date_to,
        )
        return Response(
            content=body,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=rampart_events.csv"},
        )

    @router.get("/benchmark")
    async def dashboard_benchmark(request: Request) -> JSONResponse:
        _require_read_auth(request)
        import json
        results_path = Path(__file__).parent.parent / "benchmark" / "benchmark_results.json"
        if not results_path.exists():
            raise HTTPException(status_code=404, detail="No benchmark results recorded yet.")
        with open(results_path, encoding="utf-8") as f:
            data = json.load(f)
        return JSONResponse(content=data)

    return router

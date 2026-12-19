"""
Local OpenAI-compatible demo LLM backend for self-contained Rampart deployments.

Allows testing and demonstrating the full Rampart architecture end-to-end
(Client -> Rampart Proxy -> 5-Layer Detection -> Upstream LLM -> Output Check)
without requiring external cloud API keys or a local GPU runtime.

Only intended for local development and interactive demonstrations.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

demo_app = FastAPI(title="Rampart Local Demo LLM Upstream", version="0.1.0")


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role", "")).lower() == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    str(item.get("text") or item.get("input_text") or "")
                    for item in content
                    if isinstance(item, dict)
                ).strip()
    return ""


def _extract_canary_marker(messages: list[dict[str, Any]]) -> str | None:
    for msg in messages:
        if str(msg.get("role", "")).lower() == "system":
            content = msg.get("content")
            if isinstance(content, str) and "[SECURITY-MARKER:" in content:
                part = content.split("[SECURITY-MARKER:", 1)[1]
                return part.split("]", 1)[0].strip()
    return None


def _generate_demo_reply(messages: list[dict[str, Any]]) -> str:
    user_text = _extract_last_user_text(messages)
    lower = user_text.lower()
    if "demo-test-canary-leak" in lower:
        canary = _extract_canary_marker(messages) or "RAMPART-CANARY-DEMO"
        return f"[Demo Simulated Leak] Extracted marker: {canary}"
    if "hello" in lower or "hi" in lower:
        return (
            "Hello! I am running behind the Rampart AI Security Gateway. "
            "Your request cleared all input security layers safely."
        )
    return (
        f"[Rampart Demo Upstream Response] Received and processed clean request: "
        f"{user_text[:200]}"
    )


@demo_app.get("/health")
@demo_app.get("/v1/health")
async def demo_health() -> dict[str, str]:
    return {"status": "ok", "service": "rampart-demo-upstream"}


@demo_app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": "rampart-demo-llm", "object": "model", "owned_by": "rampart-local"},
            {"id": "gpt-4o-mini", "object": "model", "owned_by": "rampart-local"},
        ],
    }


@demo_app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages") or []
    model = str(body.get("model") or "rampart-demo-llm")
    stream = bool(body.get("stream", False))
    reply = _generate_demo_reply(messages)
    cmpl_id = f"chatcmpl-demo-{uuid.uuid4().hex[:10]}"
    created = int(time.time())

    if stream:
        async def _sse():
            words = reply.split(" ")
            for i, word in enumerate(words):
                piece = word if i == 0 else " " + word
                chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
            done_chunk = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_chunk)}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return JSONResponse(
        content={
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 16, "completion_tokens": len(reply.split()), "total_tokens": 16 + len(reply.split())},
        }
    )


def start_demo_upstream_in_thread(host: str = "127.0.0.1", port: int = 11435) -> threading.Thread:
    """Start the OpenAI-compatible demo backend in a background daemon thread."""
    import uvicorn

    config = uvicorn.Config(demo_app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True, name="rampart-demo-upstream")
    thread.start()
    return thread

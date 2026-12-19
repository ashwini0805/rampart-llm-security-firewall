# Security Policy

## Threat Model & Scope

Rampart is a **defense-in-depth AI Security Gateway** designed to detect, score, and mitigate prompt injection, jailbreak attempts, indirect RAG/tool poisoning, and system-prompt/credential leakage between applications and LLM APIs.

### What Rampart Protects Against
- Direct prompt injection and instruction overrides
- Indirect injection hidden in retrieved RAG chunks, webpages, HTML/Markdown comments, and tool JSON outputs
- Bounded encoded/obfuscated attacks (Base64, URL encoding, HTML entities, hex, zero-width & NFKC Unicode)
- Multi-turn split injection payloads across bounded conversation windows
- Unauthorized tool declarations and dangerous LLM-generated `tool_calls` (via independent `ToolPolicyEnforcer`)
- SSRF via unsafe upstream URL schemes or cloud metadata IPs
- Proxy API abuse (optional bearer/API key auth, sliding-window rate limiting, request body size caps)
- Canary token, credential, and system-prompt leakage in model responses

### Known Limitations
- No heuristic, embedding, or structural classifier guarantees 100% recall against novel adaptive adversaries.
- Incremental SSE streaming (`stream_buffer_before_delivery: false`) delivers chunks to the client as they arrive and performs output inspection post-hoc; enable `stream_buffer_before_delivery: true` + `output_enforcement: "block"` when strict pre-delivery output enforcement is required.
- Always pair Rampart with least-privilege backend permissions, strict tool authorization, and strong system-prompt isolation.

## Secret & Credential Handling
- Never commit `.env` files or API keys.
- Set `RAMPART_UPSTREAM_API_KEY`, `RAMPART_PROXY_API_KEY`, `RAMPART_DASHBOARD_API_KEY`, and `RAMPART_ADMIN_API_KEY` via environment variables or secret managers.
- `Authorization` headers are never logged or returned in `/config` or `/dashboard/config`.
- Set `log_matched_text: false` in `config.yaml` in regulated/PII environments.

## Reporting a Vulnerability
If you discover a security vulnerability in Rampart, please open a private security advisory or contact the repository maintainers directly with reproduction steps rather than disclosing active exploit payloads publicly prior to a fix.

# Rampart — Security Design & Threat Model (`SECURITY_DESIGN.md`)

---

## 1. Security Architecture & Trust Boundaries

Rampart enforces explicit separation between **Configuration Trust**, **Prompt Content Trust**, and **Execution Privilege**:

| Boundary | Components | Policy |
|---|---|---|
| **Control Plane RBAC** | `proxy_api_key`, `dashboard_api_key`, `admin_api_key` | Strict least-privilege separation: `PUT /dashboard/config` and `POST /dashboard/events/{id}/feedback` strictly require `admin_api_key` (never fall back to `dashboard_api_key` or `proxy_api_key`). Setting any key protects `/dashboard/*` reads. `GET /config` requires `proxy_api_key` when set. |
| **Upstream Credential Isolation** | `upstream_api_key` vs `proxy_api_key` | `proxy_api_key` is verified in constant time (`hmac.compare_digest`) and NEVER forwarded as upstream `Authorization` if `upstream_api_key` is unset. Plaintext canary/credential values are redacted in output warnings and `ScannerPipeline` audit logs (`OUT-C01`, `OUT-S01`). |
| **Content Trust Zones** | `system`/`developer` vs `user`/`assistant` vs `rag`/`tool_output`/`web` | `system`/`developer` instructions are treated as operator configuration. Untrusted `rag`/`tool_output`/`web`/`tool`/`function` content triggers strict `SourceSeparationScanner` scrutiny and preserves `[source:<type>/untrusted]` attribution. Client `tools[]` descriptions and extra prompt fields (`instructions`, `system`, `response_format`) are also scanned. |
| **Execution Authority** | `ToolPolicyEnforcer` | Independent of classifier scores: enforces tool allowlists/denylists on declared `tools`, `tool_choice`, and LLM-returned `tool_calls`, plus regex checks blocking shell chaining (`\| bash`, `; rm -rf`), path traversal (`../../`, `..\..\`), `os.system`/`subprocess`/`eval`/`exec`, destructive SQL, and cloud IMDS URLs in arguments. |

---

## 2. Network, SSRF & HTTP Hardening

- **CORS Policy (`proxy/app.py`):** Wildcard `*` origins are disabled by default. Unless explicit `cors_allowed_origins` are configured, CORS is restricted to `^https?://(localhost|127\.0\.0\.1)(:\d+)?$` with explicit methods (`GET`, `POST`, `PUT`, `OPTIONS`).
- **SSRF Defense (`UpstreamURLValidator`):**
  - Restricts schemes strictly to `http` and `https`.
  - Disables HTTP redirects (`follow_redirects=False`) on upstream `httpx.AsyncClient` requests.
  - Bypasses OS `HTTP_PROXY` (`trust_env=False`) exclusively for verified local loopback runtimes (`localhost`, `127.0.0.1`, `::1`, `host.docker.internal`).
  - Blocks cloud metadata targets (`169.254.169.254`, `169.254.170.2`, `100.100.100.200`, `fd00:ec2::254`, `metadata.*`) and link-local/multicast IPs **even when `allow_private_network_upstreams=true`**, normalizing trailing dots, decimal/hex/octal IPv4 encodings (`2852039166`, `0xa9fea9fe`, `0251.0376.0251.0376`), and IPv4-mapped IPv6 addresses (`::ffff:169.254.169.254`).
- **Abuse & DoS Bounds:**
  - `SlidingWindowRateLimiter` protects `/scan`, `/v1/chat/completions`, dashboard admin mutations, and failed dashboard auth attempts; ignores arbitrary unauthenticated `Authorization`/`X-API-Key` header variation and bounds the bucket table to `10,000` entries.
  - `max_request_bytes` (default `1 MB`) enforced in HTTP middleware before downstream JSON parsing (`413`).
  - Bounded non-executing decoding in `encoding.py` (`100 KB` head+tail window, max `16` candidates, `2 KB` decoded cap, zero dynamic execution/`eval`).
  - **Fail-Closed Scanner Guarantee (`fail_closed_on_scanner_error=True`, default):** Unexpected runtime errors inside enabled core scanners (`heuristic`, `embedding`, `structural`, `source_separation`, `output_check`) log only the exception class name (never raw exception text that could contain internal paths or secrets), emit an explicit `SYS-ERR-*` rule, record the exception type in `metadata["scanner_errors"]`, and enforce `score >= block_threshold` (`BLOCK`). When `fail_closed_on_scanner_error=False` (fail-open degraded mode), the failing layer contributes `0.0` while remaining healthy layers continue scoring; if all enabled layers fail or no healthy layer flags risk, `score` degrades to `0.0` (`ALLOW`).

---

## 3. Streaming Security Tradeoff & Known Limitations

- **Incremental SSE Streaming (`stream_buffer_before_delivery: false`, default):** Tokens are streamed directly to the caller as received (`X-Rampart-Stream-Mode: incremental`), and output inspection runs when the stream completes. **Limitation:** Already-delivered tokens cannot be recalled if a leak occurs mid-stream.
- **Buffered SSE Streaming (`stream_buffer_before_delivery: true`):** Buffers complete upstream SSE chunks server-side (`X-Rampart-Stream-Mode: buffered`) and enforces `output_enforcement` (`block` -> `502`, `redact` -> redacted payload, `flag` -> headers) **before** delivering tokens to the caller.
- **Adaptive / Paraphrased Injections:** Subtle non-imperative social-engineering attacks below `embedding_threshold` (`0.55`) remain harder to detect without a fine-tuned transformer classifier.
- **Single-Node Rate Limiter:** `SlidingWindowRateLimiter` tracks sliding windows per worker process; multi-replica clusters should enforce shared rate limits at an ingress gateway or Redis layer.

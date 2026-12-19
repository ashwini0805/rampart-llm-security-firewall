# Rampart — System Architecture (`ARCHITECTURE.md`)

Rampart is a self-hostable AI Security Gateway designed to protect LLM applications using defense-in-depth inspection across HTTP ingress, multi-layer prompt scanning, risk scoring, upstream SSRF/tool guardrails, output inspection, and SQLite SOC telemetry.

---

## 1. High-Level Request Lifecycle

```text
User / Agent App
      |
      v
FastAPI Security Envelope Middleware
  ├── Attaches X-Request-ID (RAMPART-...)
  ├── Enforces max_request_bytes (413 Payload Too Large)
  └── Applies security headers (nosniff, X-Frame-Options: DENY, no-referrer)
      |
      v
Auth & Rate Limiter + Independent Pre-Scan Policy
  ├── Proxy Auth (constant-time Bearer / X-API-Key when configured)
  ├── SlidingWindowRateLimiter (60s window, bounded 10,000-bucket map -> 429)
  └── ToolPolicyEnforcer on declared `tools` & `tool_choice` -> 403
      |
      v
Message & Schema Normalization
  ├── Trusted (`system`, `developer`) -> preserved for canary injection
  ├── Untrusted (`tool`/`function` -> `tool_output`, `rag`/`web`/`retrieved_doc`)
  ├── User / Assistant + message `name` + multimodal content + `tools[]` schema text
  └── Bounded cross-turn pairwise + balanced window assembly (MTR-01)
      |
      v
ScannerPipeline (`rampart/scoring/pipeline.py`)
  ├── [1] HeuristicScanner        (64 regex rules + bounded encoding decoder)
  ├── [2] EmbeddingScanner        (all-MiniLM-L6-v2 cosine similarity vs corpus)
  ├── [3] StructuralScanner       (fake tags, imperatives, delimiters, nested JSON, tone shift)
  ├── [4] SourceSeparationScanner (context escape, privilege claims, exfil beacons, JSON values)
  └── Fail-closed error guard (`SYS-ERR-*` -> >= block_threshold on critical layer crash)
      |
      v
Decision Gate (Default thresholds: WARN=0.45, BLOCK=0.75)
  ├── score >= block_threshold  ──> HTTP 400 (rampart_block); NEVER forwarded upstream
  ├── warn <= score < block     ──> Forward with X-Rampart-* warning headers
  └── score < warn_threshold    ──> Forward with X-Rampart-Decision: pass
      |
      v
Upstream Guard & LLM Call (`proxy/app.py`)
  ├── UpstreamURLValidator (SSRF guard, follow_redirects=False)
  ├── Loopback HTTP_PROXY bypass (`trust_env=not is_local`)
  └── OpenAI / Ollama / LM Studio / `--demo-upstream`
      |
      v
Post-Generation Inspection
  ├── ToolPolicyEnforcer on returned `tool_calls` (allowlist/denylist + dangerous args -> 403)
  └── OutputScanner on `content` + `tool_calls` args (canary, secrets, leak/bypass phrases)
      |
      v
SQLite Telemetry (`rampart_audit.db` WAL) ──> `/dashboard/*` SOC UI
```

---

## 2. Detection Layers (`rampart/`)

1. **Heuristic Layer (`rampart/heuristics/`):**
   - Compiles regex rules grouped by category (`role_override`, `system_prompt_leak`, `encoding_obfuscation`, `fake_structural_tags`, `injection_delimiters`, `indirect_bypass`, `token_smuggling`, `credential_extraction`, `data_exfiltration`, `malicious_tool`).
   - Normalized via `score = tanh(raw_weight_sum * 1.5)`.
   - Bounded non-executing decoder (`encoding.py`, capped at `MAX_INPUT_CHARS=100_000` head+tail, `MAX_CANDIDATES=16`, `MAX_DECODED_BYTES=2048`) handles standard & URL-safe Base64, wrapped Base64, URL `%xx`, HTML entities, hex, `\uXXXX`/`\xXX` escapes, Unicode tag smuggling (`U+E00xx`), invisible/Bidi/Zalgo diacritic stripping, Cyrillic/Greek homoglyphs, character spacing, bounded ROT13 (`weight >= 0.70` gate), and 2-pass double encoding.
2. **Embedding Layer (`rampart/embeddings/`):**
   - Lazily loads `sentence-transformers/all-MiniLM-L6-v2` (offline-first `local_files_only=True`) under a thread-safe class lock.
   - Compares against labeled entries in `corpus.json` (`40` injection, `10` benign). Matches whose nearest neighbor is labeled `benign` yield `0.0`.
3. **Structural Layer (`rampart/structural/`):**
   - Computes fake role/XML tags (`STR-T01`), imperative sentence ratio (`STR-I01`), delimiter density (`STR-D01`), role-switch vocabulary (`STR-R01`), hidden comments (`STR-H01`), nested JSON system roles (`STR-N01`), and embedding tone shift (`STR-E01`).
4. **Source Separation Layer (`rampart/source_sep/`):**
   - Runs only on untrusted sources (`rag`, `tool_output`, `web`, `retrieved_doc`, `document`), preserving `[source:<type>/untrusted]` labels on all triggered rules.
   - Inspects raw text, recursive JSON string values, and decoded obfuscations (`SEP-C01`..`SEP-X01`).
5. **Output Check Layer (`rampart/output_check/`):**
   - Runs independently on LLM responses (`content` + `tool_calls` arguments) for exact cryptorandom canary leaks (`OUT-C01`), system prompt disclosure phrases (`OUT-L01`), bypass confirmations (`OUT-B01`), and credential/private-key patterns (`OUT-S01`).

---

## 3. Scoring Methodology (`rampart/scoring/pipeline.py`)

For enabled input layers (`heuristic=0.40`, `embedding=0.25`, `structural=0.20`, `source_separation=0.15`; `source_separation` enters `layer_raw` only for untrusted sources):

1. Weighted average across active layers:
   `raw_combined = sum(score_i * weight_i) / sum(weight_i)`
2. High-confidence floor (prevents single-layer signal dilution):
   `floor_mult = 0.80` if `max_layer_score >= 0.85` else `0.65`
3. Multi-layer corroboration bonus:
   `corroboration_boost = 0.12` when 2 or more layers score `>= 0.20`.
4. Fail-closed floor:
   If `fail_closed_on_scanner_error=True` and a critical scanner layer errors (`SYS-ERR-*`), `combined_score >= block_threshold`.
5. Final clamping & policy mapping:
   `combined_score = clamp(max(raw_combined, max_layer_score * floor_mult) + corroboration_boost, 0.0, 1.0)`
   - `< 0.45`: **ALLOW**
   - `0.45 .. < 0.75`: **WARN**
   - `>= 0.75`: **BLOCK**

---

## 4. Storage & SOC Dashboard (`rampart/storage/db.py`, `proxy/dashboard.py`, `proxy/static/`)

- **SQLite WAL Store (`SecurityEventStore`):**
  - `security_events`: timestamp, date, request ID, endpoint, source type, attack category, risk score/level, decision, triggered rules JSON, per-layer scores JSON, forwarding boolean, HTTP status, latency, output score, canary leak flag, and analyst `false_positive` feedback flag.
  - `config_audit`: immutable log of admin configuration mutations (`timestamp`, `actor`, JSON `changes`).
- **Frontend (`proxy/static/`):** Single-page React 18 + Chart.js 4 SOC interface (with zero-dependency `vendor_fallback.js` canvas/DOM runtime for offline environments) consuming `/dashboard/stats`, `/dashboard/events`, `/dashboard/metrics`, `/dashboard/health`, `/dashboard/config`, `/dashboard/export/{json,csv}`, and `/dashboard/benchmark`.

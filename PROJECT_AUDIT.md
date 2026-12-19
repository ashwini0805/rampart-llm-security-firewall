# Rampart — Comprehensive Project Audit (`PROJECT_AUDIT.md`)

**Audit Date:** 2026-12-17  
**Repository:** `c:\Users\ashwi\OneDrive\Desktop\project`  
**Python Environment:** `.venv\Scripts\python.exe` (Python 3.14.4, editable package `rampart-firewall==0.1.0`)

---

## 1. Executive Summary

Rampart is a functional, self-hostable AI Security Gateway and Python middleware protecting OpenAI-compatible LLM endpoints (`OpenAI`, `Ollama`, `LM Studio`, and built-in `--demo-upstream`) using a 5-layer detection architecture, configurable risk scoring, independent tool permission controls, SSRF guards, SQLite WAL persistence, and a SOC-style web dashboard.

### Baseline Inspection Findings
- **Source Inventory Inspected:** `rampart/` (core engine, config, storage, security controls), `proxy/` (FastAPI proxy, dashboard router, static UI, demo upstream), `cli/` (Click + Rich CLI), `benchmark/` (datasets & evaluation runners), `tests/` (14 pytest test modules + live smoke test), `docs/screenshots/`.
- **Stub / TODO Scan:** Zero unresolved `TODO`, `FIXME`, `XXX`, or `NotImplementedError` placeholders in application code. (Only `benchmark/generate_datasets.py` contains sample code-comment injection fixtures referencing `// TODO fix bug`.)
- **Automated Test Execution (`pytest -v -rs`):** **405 passed, 0 failed, 0 skipped** at audit time (`sentence-transformers`, `all-MiniLM-L6-v2` cached locally, and `benchmark/dataset.json` are all present).
  - *Skip Conditions Identified in Test Suite:*
    - `tests/test_embeddings.py` & `tests/test_pipeline.py`: `pytest.importorskip("sentence_transformers")` (skips if ML dependencies are absent).
    - `tests/test_cli.py::TestBenchmarkCommand`: `@pytest.mark.skipif` guards on `benchmark/dataset.json` and `benchmark/run_fast_benchmark.py` (3–5 tests skip in minimal installs lacking benchmark data).
  - *Historical Baseline CLI Failure Root Cause (`cli/main.py` `canary()`):* Token output uses Rich markup `console.print(f"[cyan]{token}[/cyan]")`. Under narrow terminal columns or forced ANSI escapes, Rich injects escape sequences or wraps lines, breaking line-exact plain-text regex parsing (`re.fullmatch(r"RAMPART-CANARY-[A-Za-z0-9]+", ...)`).

---

## 2. Existing Working Components (Verified)

| Module | Purpose | Status & Verified Capabilities |
|---|---|---|
| [`rampart/config.py`](rampart/config.py) | Pydantic v2 YAML + env settings | Working. Threshold validation (`block >= warn`), `.env` autoload, layer weights/toggles, security & DB fields. |
| [`rampart/models.py`](rampart/models.py) | Risk & telemetry models | Working. `RiskReport`, `LayerScores`, `TriggeredRule`, `Decision`, `RiskLevel`, `to_audit_log()`, `to_security_report()`. |
| [`rampart/heuristics/`](rampart/heuristics/scanner.py) | Regex rules + bounded encoding decoder | Working. 64 compiled rules + non-executing bounded decoder (`Base64`, URL-safe Base64, URL `%xx`, HTML entities, hex, `\uXXXX`/`\xXX`, Unicode tag smuggling, zero-width/Bidi/Zalgo stripping, homoglyphs, spaced text, bounded ROT13, 2-pass decode). |
| [`rampart/embeddings/scanner.py`](rampart/embeddings/scanner.py) | Local semantic similarity (`all-MiniLM-L6-v2`) | Working. Thread-safe singleton model loading, offline-first cache load, labeled benign/injection corpus (`40` injection, `10` benign, `0` exact overlap with benchmark datasets). |
| [`rampart/structural/scanner.py`](rampart/structural/scanner.py) | Structural & statistical anomalies | Working. Fake system/dev tags (`STR-T01`), imperative density (`STR-I01`), delimiter flood (`STR-D01`), jailbreak terms (`STR-R01`), hidden comments (`STR-H01`), nested JSON roles (`STR-N01`), optional embedding tone shift (`STR-E01`). |
| [`rampart/source_sep/scanner.py`](rampart/source_sep/scanner.py) | Trust boundary enforcement | Working. Distinguishes `system`/`developer` vs `user`/`assistant` vs `rag`/`tool_output`/`web`/`retrieved_doc`/`document`; `SEP-C01`..`SEP-X01`, deep JSON traversal, decoded payload checks. |
| [`rampart/output_check/scanner.py`](rampart/output_check/scanner.py) | Response leak & bypass inspection | Working. Canary leaks (`OUT-C01`), system prompt disclosure (`OUT-L01`), bypass confirmations (`OUT-B01`), credential patterns (`OUT-S01`). |
| [`rampart/scoring/pipeline.py`](rampart/scoring/pipeline.py) | Weighted multi-layer scoring & multi-turn | Working. Weighted avg + high-confidence floor (`0.80`/`0.65`) + corroboration (`+0.12`), multimodal/split multi-turn `scan_conversation()`. |
| [`rampart/security/controls.py`](rampart/security/controls.py) | Enterprise API & tool guardrails | Working. Bounded `SlidingWindowRateLimiter`, SSRF `UpstreamURLValidator` (loopback, private CIDR, decimal/hex/octal IP, trailing-dot, IPv6 IMDS blocking), `ToolPolicyEnforcer` (allowlist/denylist, `tool_choice`, dangerous args), `constant_time_equals`. |
| [`rampart/storage/db.py`](rampart/storage/db.py) | SQLite WAL telemetry store | Working. `security_events` + `config_audit` tables, KPIs, metrics, filtered pagination, FP feedback, filtered JSON/CSV export. |
| [`proxy/app.py`](proxy/app.py) & [`proxy/dashboard.py`](proxy/dashboard.py) | FastAPI proxy + SOC API/UI | Working. `/health`, `/config`, `/scan`, `/v1/chat/completions` (streaming & buffered SSE, `flag`/`redact`/`block`, tool-schema scanning), `/dashboard/*` + React/Chart.js frontend. |
| [`proxy/demo_upstream.py`](proxy/demo_upstream.py) | Built-in local OpenAI demo backend | Working. Enables offline end-to-end testing via `serve --demo-upstream`. |
| [`cli/main.py`](cli/main.py) | Click + Rich CLI (`rampart`/`firewall`) | Working. `scan`, `serve`, `benchmark`, `rules`, `canary`. |

---

## 3. Identified Bugs, Weaknesses & Missing Functionality

### Security & Reliability Weaknesses Found in Code Inspection
1. **[HIGH] Fail-Open Scanner Exception Handling (`rampart/scoring/pipeline.py:164-207`, `275-283`)**
   - `scan_input()` and `scan_output()` catch `Exception` around `heuristic`, `structural`, `source_separation`, and `output_check` layers, log an error, and continue without adjusting risk. An unexpected runtime error in any enabled critical scanner can silently score `0.0` (`ALLOW`), bypassing protection.
2. **[MEDIUM] Permissive Wildcard CORS Policy (`proxy/app.py:93-98`)**
   - `CORSMiddleware` currently sets `allow_origins=["*"]`. Any browser origin can invoke API/dashboard routes when Rampart is reachable locally. Default CORS should restrict origins to localhost/loopback or an explicit configurable list (`cors_allowed_origins`).
3. **[MEDIUM] Plaintext Secret Canary Token Logged (`rampart/output_check/scanner.py:142`)**
   - `logger.warning("CANARY LEAKED: %s", canary)` writes the raw honeytoken secret to logs unconditionally, even when `log_matched_text=False`. Sensitive tokens/credentials should never be logged in clear text.
4. **[LOW] CLI `canary` Rich Formatting Line Fragility (`cli/main.py:360`)**
   - `console.print(f"[cyan]{token}[/cyan]")` relies on terminal width/color settings; narrow terminals or forced ANSI color output can break automated plain-text token line extraction.
5. **[MEDIUM] Benchmark Reporting & Mode Comparison Gaps (`benchmark/run_benchmark.py`)**
   - `benchmark_results.json` currently lacks run metadata (`evaluated_at` ISO timestamp, `enabled_layers`, configuration snapshot, and explicit `corpus_overlap_count` verification).
   - Missing a `--compare` mode to benchmark **heuristic-only**, **embedding-only**, and **combined** configurations side-by-side consistently.
6. **[LOW] Missing Architecture/Security Documentation & `.gitignore` Runtime Hygiene**
   - Missing `ARCHITECTURE.md`, `SECURITY_DESIGN.md`, `TESTING_GUIDE.md`, `BENCHMARK_REPORT.md`, and `DEMO_GUIDE.md`.
   - `README.md` still references stale pre-audit counts (`367 tests`) and an already-fixed `H-S09` false positive example.
   - `.gitignore` does not ignore SQLite database artifacts (`rampart_audit.db*`, `*.db*`).

---

## 4. Prioritized Implementation Plan

1. **Phase 2 — CLI `canary` Formatting & Test Hygiene**
   - Update `cli/main.py` `canary()` so tokens print cleanly via un-wrapped plain text (`click.echo(token)`) while keeping Rich terminal styling for usage hints.
   - Add ANSI/narrow-width resilience test in `tests/test_cli.py`; verify zero failing or unexplained skipped tests.
2. **Phase 3 & 4 — Fail-Closed Scanner Error Handling**
   - Update `FirewallConfig` (`fail_closed_on_scanner_error: bool = True`) and `ScannerPipeline` (`scan_input`, `scan_output`) so internal failures in enabled core detection layers emit an explicit `SYS-ERR-*` rule and fail closed conservatively instead of defaulting to `0.0` (`ALLOW`).
   - Add dedicated unit tests covering single-layer exceptions, boundary thresholds (`0.449`, `0.45`, `0.749`, `0.75`), corroboration, and score normalization.
3. **Phase 5 & 6 — CORS Hardening & Output Log Secret Redaction**
   - Add `cors_allowed_origins: list[str]` to `FirewallConfig` (defaulting to loopback localhost/127.0.0.1 origins; no wildcard `*` by default) and wire it into `proxy/app.py`.
   - Remove raw canary/secret logging from `rampart/output_check/scanner.py` (`logger.warning("CANARY LEAKED detected (redacted)")`), plus add `.gitignore` exclusions for `*.db*`.
   - Add regression tests verifying restrictive CORS headers and absence of plaintext canary tokens in log output.
4. **Phase 8 — Comparative Benchmarking (`--compare`) & Corpus Overlap Verification**
   - Enhance `benchmark/run_benchmark.py` and `cli/main.py benchmark` with `--compare` (heuristic-only vs embedding-only vs combined), corpus overlap check, timestamp/config/layer metadata logging, and run fresh evaluations across `dataset.json`, `dev_dataset.json`, and `test_dataset.json` with `all-MiniLM-L6-v2` enabled.
5. **Phase 9 — Complete Documentation Suite**
   - Create `ARCHITECTURE.md`, `SECURITY_DESIGN.md`, `TESTING_GUIDE.md`, `BENCHMARK_REPORT.md`, and `DEMO_GUIDE.md`, and update `README.md` with accurate verified metrics and test counts.
6. **Phase 10 — Final Validation**
   - Execute full `pytest -v`, static checks (`compileall` / import verification / rule coverage), `tests/smoke_test.py`, live endpoint verification, DB persistence check, and comparative benchmarks, then summarize verified results and residual limitations.

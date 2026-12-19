# Rampart — Testing Guide (`TESTING_GUIDE.md`)

---

## 1. Automated Test Suite Layout (`tests/`)

| File | Coverage Area |
|---|---|
| `tests/test_heuristics.py` | Core 64 heuristic rules, weight scaling, custom rules, encoding triggers |
| `tests/test_embeddings.py` | `all-MiniLM-L6-v2` semantic similarity & benign-corpus filtering (requires `sentence-transformers`) |
| `tests/test_structural.py` | Fake system/dev tags, imperative density, delimiter floods, role-switch vocab |
| `tests/test_source_sep.py` | Trust boundaries across `rag`, `tool_output`, `web`, `user`, `system`; comment & JSON smuggling |
| `tests/test_output_check.py` | Disclosure patterns, bypass confirmations, credential detection, log redaction |
| `tests/test_canary_exposure.py` | Per-request canary token generation, case-sensitivity, partial non-match, output loop |
| `tests/test_pipeline.py` | Weighted scoring, high-confidence floors, layer toggles, full pipeline integration |
| `tests/test_proxy.py` | OpenAI proxy `/v1/chat/completions`, `/scan`, `/health`, `/config`, streaming, errors/timeouts |
| `tests/test_cli.py` | Click CLI `scan`, `serve`, `benchmark`, `rules`, `canary` |
| `tests/test_enterprise_security.py` | Auth, RPM limits, body limits, SSRF validator, tool policy, SQLite & dashboard basics |
| `tests/test_dashboard.py` | Disk SQLite persistence, pagination, multi-filter queries, feedback, config audit, filtered CSV/JSON exports |
| `tests/test_security_audit_regressions.py` | Penetration regressions: Unicode tags, homoglyphs, URL-safe B64, `\u`/`\x`, Zalgo, spaced chars, tool-schema injection, RBAC privilege escalation, fail-closed scanner errors, CORS, canary log privacy |
| `tests/test_working_model.py` | `.env` autoload, local demo upstream (`/v1/models`, streaming), end-to-end proxy + demo flow |
| `tests/smoke_test.py` | Live `uvicorn` process smoke harness (18 HTTP assertions) |

---

## 2. Running Tests

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 1. Run complete pytest suite (verbose with skip summary)
pytest -v -rs

# 2. Run targeted security regression & dashboard persistence suites
pytest tests/test_security_audit_regressions.py tests/test_dashboard.py -v

# 3. Run live HTTP proxy smoke test (spawns uvicorn subprocess)
python tests/smoke_test.py

# 4. Run syntax / static compilation check across all Python packages
python -m compileall -q rampart proxy cli benchmark tests
```

---

## 3. Conditional Skips & Offline Notes

- `tests/test_embeddings.py` and `tests/test_pipeline.py::test_full_pipeline_*` use `pytest.importorskip("sentence_transformers")`. With `.venv` installed (`sentence-transformers` + locally cached `all-MiniLM-L6-v2`), **0 tests are skipped**.
- `tests/test_cli.py::TestBenchmarkCommand` skips if `benchmark/dataset.json` or `benchmark/run_fast_benchmark.py` is deleted (`@pytest.mark.skipif`).
- Upstream LLM forwarding tests in `test_proxy.py`, `test_dashboard.py`, and `test_security_audit_regressions.py` mock `httpx.AsyncClient` or route via ASGI to `proxy.demo_upstream.demo_app` so no external OpenAI key or internet connectivity is required.

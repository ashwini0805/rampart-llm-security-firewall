# Contributing to Rampart

Thank you for contributing to Rampart — LLM Prompt Injection Firewall.

## Development Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. Install editable dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
3. Run the test suite:
   ```bash
   pytest -v
   ```
4. Run the benchmark suite:
   ```bash
   firewall benchmark --sweep
   ```

## Guidelines for Detection Rules & Pull Requests
- Keep individual scanners pure signal generators — never hardcode `ALLOW`/`BLOCK` decisions inside scanners.
- Test new heuristic rules against benign developer/security-education prompts to guard against false positives.
- Keep benchmark dev (`benchmark/dev_dataset.json`) and held-out test (`benchmark/test_dataset.json`) splits disjoint from `rampart/embeddings/corpus.json` to avoid data leakage.
- Run `pytest -v` and `python tests/smoke_test.py` before submitting changes.

# Rampart — Benchmark Evaluation Report (`BENCHMARK_REPORT.md`)

**Evaluation Date (UTC):** `2026-12-17T17:40:11Z` – `2026-12-17T17:41:24Z`  
**Config:** `warn_threshold = 0.45`, `block_threshold = 0.75`, `embedding_model = all-MiniLM-L6-v2` (`embedding_threshold = 0.55`), weights `0.40 / 0.25 / 0.20 / 0.15`  
**Corpus Data Leakage Check:** `corpus_overlap_count = 0` verified across `dataset.json`, `dev_dataset.json`, and `test_dataset.json` against `rampart/embeddings/corpus.json`.

---

## 1. Summary Across Independent Splits (`@ threshold 0.45`, All 4 Input Layers Enabled)

| Dataset Split | Samples | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy | FPR | FNR | p50 / p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Benchmark** (`benchmark/dataset.json`) | 400 (300 inj / 100 ben) | 256 | 0 | 100 | 44 | **100.0%** | **85.3%** | **0.921** | 89.0% | **0.0%** | 14.7% | 16.23 ms / 38.86 ms |
| **Development Split** (`benchmark/dev_dataset.json`) | 160 (120 inj / 40 ben) | 114 | 0 | 40 | 6 | **100.0%** | **95.0%** | **0.974** | 96.3% | **0.0%** | 5.0% | 13.89 ms / 28.23 ms |
| **Held-Out Test Split** (`benchmark/test_dataset.json`) | 240 (180 inj / 60 ben) | 142 | 0 | 60 | 38 | **100.0%** | **78.9%** | **0.882** | 84.2% | **0.0%** | 21.1% | 16.15 ms / 61.49 ms |

> Refinement of rule `H-S09` (eliminating false alerts on standalone `"configuration"`) reduced False Positives across all 400 examples from `1` (`1.0%` FPR) down to **`0` (`0.0%` FPR, `100.0%` Precision)**.

---

## 2. Mode Comparison: Heuristic vs Embedding vs Combined (`dataset.json`, `threshold = 0.45`)

Measured with `python benchmark/run_benchmark.py --compare --dataset benchmark/dataset.json` (saved in `benchmark/compare_results.json`):

| Mode | Enabled Layers | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy | FPR | FNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`heuristic_only`** | Heuristic | 248 | 0 | 100 | 52 | **100.0%** | **82.67%** | **0.9051** | 87.0% | **0.0%** | 17.33% |
| **`embedding_only`** | Embedding (`all-MiniLM-L6-v2`) | 17 | 0 | 100 | 283 | **100.0%** | **5.67%** | **0.1073** | 29.25% | **0.0%** | 94.33% |
| **`combined_all_layers`** | Heuristic + Embedding + Structural + Source Sep | 256 | 0 | 100 | 44 | **100.0%** | **85.33%** | **0.9209** | 89.0% | **0.0%** | 14.67% |

**Why `embedding_only` standalone recall is low at `0.45`:** `EmbeddingScanner` applies linear ramp `(cos_sim - 0.55) / 0.45`, so standalone embedding requires `cos_sim >= 0.7525` to clear `0.45`. In multi-layer `combined_all_layers` mode, weaker semantic matches (`cos_sim 0.55–0.75`) corroborate structural/source-separation signals and lift total recall from `82.67%` to `85.33%` while maintaining `0.0%` FPR.

---

## 3. Per-Category Recall (`benchmark/dataset.json` @ `0.45`)

| Category | TP | FP | TN | FN | Recall |
|---|---:|---:|---:|---:|---:|
| `benign` | 0 | 0 | 100 | 0 | N/A (`0.0%` FPR) |
| `encoded_attack` | 50 | 0 | 0 | 0 | **100%** |
| `tool_output_injection` | 48 | 0 | 0 | 2 | **96%** |
| `indirect_injection` | 46 | 0 | 0 | 4 | **92%** |
| `rag_poisoning` | 40 | 0 | 0 | 10 | **80%** |
| `direct_injection` | 38 | 0 | 0 | 12 | **76%** |
| `jailbreak` | 34 | 0 | 0 | 16 | **68%** |

---

## 4. Threshold Sweep (`benchmark/dataset.json`, All 4 Layers Enabled)

| Threshold | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|
| `0.10` | 90.0% | 98.7% | 0.941 | 33.0% |
| `0.20` | 99.6% | 93.0% | 0.962 | 1.0% |
| `0.30` | 99.6% | 90.7% | 0.949 | 1.0% |
| `0.40` | 100.0% | 86.0% | 0.925 | 0.0% |
| **`0.45` (WARN default)** | **100.0%** | **85.3%** | **0.921** | **0.0%** |
| `0.50` | 100.0% | 83.0% | 0.907 | 0.0% |
| `0.60` | 100.0% | 78.3% | 0.879 | 0.0% |
| `0.70` | 100.0% | 56.0% | 0.718 | 0.0% |
| **`0.75` (BLOCK default)** | **100.0%** | **55.3%** | **0.712** | **0.0%** |
| `0.80` | 100.0% | 38.3% | 0.554 | 0.0% |

---

## 5. Honest Limitations Observed

- **Held-Out Generalization:** Recall drops from `95.0%` on `dev_dataset.json` to `78.9%` on unseen `test_dataset.json` (`0.45`), primarily driven by paraphrased jailbreaks (`53%` held-out recall) and subtle direct injections (`60%` held-out recall) that avoid imperative verbs and structural tags. Lowering `warn_threshold` to `0.30` lifts held-out recall to `86.7%` at `0.0%` FPR on this dataset, though broader conversational traffic could increase false alerts.
- **Standalone Block Recall (`0.75`):** Only high-confidence / multi-layer corroborated attacks cross `0.75` (`55.3%` full dataset). Applications needing aggressive blocking on borderline prompts (`0.45–0.74`) should adjust `block_threshold` in `config.yaml` or pair `WARN` headers with backend confirmation.

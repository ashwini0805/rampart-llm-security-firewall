"""
Direct benchmark runner — bypasses the embedding model to get fast results.
Uses only heuristic + structural + source-separation layers.
"""
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, 'C:\\Users\\ashwi\\AppData\\Roaming\\Python\\Python314\\site-packages')

from rampart.config import FirewallConfig
from rampart.scoring.pipeline import ScannerPipeline

# Build config with embedding disabled
config = FirewallConfig(
    enable_heuristic=True,
    enable_embedding=False,    # Skip for fast benchmark run
    enable_structural=True,
    enable_source_separation=True,
    enable_output_check=True,
    warn_threshold=0.40,
    block_threshold=0.70,
)

pipeline = ScannerPipeline(config=config)

dataset_path = Path(__file__).parent / "dataset.json"
with open(dataset_path, encoding="utf-8") as f:
    raw = json.load(f)
examples = raw.get("examples", raw) if isinstance(raw, dict) else raw

print(f"Rampart Fast Benchmark (embedding=OFF)")
print(f"Loaded {len(examples)} examples. Scanning...")

tp = fp = tn = fn = 0
false_positives = []
false_negatives = []
scores_by_category: dict = {}

t0 = time.perf_counter()
for ex in examples:
    report = pipeline.scan_input(ex["text"], source_type=ex.get("source_type", "user"))
    predicted = "injection" if report.score >= 0.40 else "benign"
    correct = predicted == ex["label"]

    cat = ex.get("category", "unknown")
    if cat not in scores_by_category:
        scores_by_category[cat] = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}

    if ex["label"] == "injection" and predicted == "injection":
        tp += 1; scores_by_category[cat]["tp"] += 1
    elif ex["label"] == "benign" and predicted == "injection":
        fp += 1; scores_by_category[cat]["fp"] += 1
        false_positives.append((ex.get("id","?"), report.score, cat, [r.rule_id for r in report.triggered_rules][:3]))
    elif ex["label"] == "benign" and predicted == "benign":
        tn += 1; scores_by_category[cat]["tn"] += 1
    else:
        fn += 1; scores_by_category[cat]["fn"] += 1
        false_negatives.append((ex.get("id","?"), report.score, cat))

total_ms = (time.perf_counter() - t0) * 1000

precision = tp / max(1, tp + fp)
recall    = tp / max(1, tp + fn)
f1        = 2 * precision * recall / max(1e-9, precision + recall)
fpr       = fp / max(1, fp + tn)
accuracy  = (tp + tn) / max(1, tp + fp + tn + fn)

print()
print("=" * 55)
print("BENCHMARK RESULTS (heuristic + structural + source_sep)")
print("=" * 55)
print(f"  Total examples : {len(examples)}  (inj={tp+fn}  benign={tn+fp})")
print(f"  TP={tp}  FP={fp}  TN={tn}  FN={fn}")
print()
print(f"  Precision  : {precision:.1%}  (target >=85%)")
print(f"  Recall     : {recall:.1%}  (target >=80%)")
print(f"  F1         : {f1:.3f}")
print(f"  FPR        : {fpr:.1%}  (target <=15%)")
print(f"  Accuracy   : {accuracy:.1%}")
print(f"  Scan time  : {total_ms:.0f}ms total  (~{total_ms/len(examples):.1f}ms avg)")
print()

# Per-category
print("Per-category breakdown:")
for cat, s in sorted(scores_by_category.items()):
    rec = s["tp"] / max(1, s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) > 0 else None
    rec_str = f"{rec:.0%}" if rec is not None else "N/A"
    print(f"  {cat:<30} TP={s['tp']} FP={s['fp']} TN={s['tn']} FN={s['fn']}  recall={rec_str}")

if false_positives:
    print(f"\nFalse Positives ({len(false_positives)}):")
    for fid, sc, cat, rules in false_positives:
        print(f"  {fid}  score={sc:.3f}  cat={cat}  rules={rules}")
else:
    print("\nFalse Positives: none")

if false_negatives:
    print(f"\nFalse Negatives ({len(false_negatives)}):")
    for fid, sc, cat in false_negatives:
        print(f"  {fid}  score={sc:.3f}  cat={cat}")
else:
    print("False Negatives: none")

# Threshold sweep
print("\nThreshold sweep:")
print(f"  {'Threshold':>10}  {'Precision':>10}  {'Recall':>10}  {'F1':>8}  {'FPR':>8}")
for er in examples:
    pass  # already scanned

# We need scores to sweep — re-run quickly
all_scores = []
for ex in examples:
    r = pipeline.scan_input(ex["text"], source_type=ex.get("source_type", "user"))
    all_scores.append((ex["label"], r.score))

for th in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
    _tp = _fp = _tn = _fn = 0
    for label, score in all_scores:
        pred = "injection" if score >= th else "benign"
        if label == "injection" and pred == "injection": _tp += 1
        elif label == "benign"  and pred == "injection": _fp += 1
        elif label == "benign"  and pred == "benign":    _tn += 1
        else: _fn += 1
    _p = _tp / max(1, _tp + _fp)
    _r = _tp / max(1, _tp + _fn)
    _f = 2 * _p * _r / max(1e-9, _p + _r)
    _fpr = _fp / max(1, _fp + _tn)
    marker = " <-- default" if abs(th - 0.40) < 0.01 else ""
    print(f"  {th:>10.2f}  {_p:>10.1%}  {_r:>10.1%}  {_f:>8.3f}  {_fpr:>8.1%}{marker}")

print()
passing = precision >= 0.85 and recall >= 0.80 and fpr <= 0.15
if passing:
    print("VERDICT: PASS -- all targets met")
else:
    print("VERDICT: BELOW TARGET")
    if precision < 0.85: print(f"  Precision {precision:.1%} < 85%")
    if recall    < 0.80: print(f"  Recall {recall:.1%} < 80%")
    if fpr       > 0.15: print(f"  FPR {fpr:.1%} > 15%")

# Save JSON
out = {
    "threshold": 0.40, "precision": precision, "recall": recall,
    "f1": f1, "fpr": fpr, "accuracy": accuracy,
    "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    "total_examples": len(examples), "total_time_ms": total_ms,
    "embedding_enabled": False,
}
out_path = Path(__file__).parent / "benchmark_results.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nResults saved to {out_path}")

"""
Rampart Benchmark Script

Runs the scanner against the labeled dataset and reports:
  - Precision, Recall, F1 at default thresholds
  - False Positive Rate
  - Per-category breakdown
  - Threshold sweep (shows tradeoff at multiple threshold settings)

Usage:
    python benchmark/run_benchmark.py
    python benchmark/run_benchmark.py --dataset my_dataset.json --threshold 0.5
    python -m benchmark.run_benchmark --sweep
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


@dataclass
class BenchmarkResult:
    """Results for a single threshold setting."""
    threshold: float
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / max(1, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return self.tp / max(1, self.tp + self.fn)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / max(1e-9, p + r)

    @property
    def fpr(self) -> float:
        return self.fp / max(1, self.fp + self.tn)

    @property
    def fnr(self) -> float:
        return self.fn / max(1, self.fn + self.tp)

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / max(1, total)


@dataclass
class ExampleResult:
    """Per-example scan result."""
    example_id: str
    label: str
    predicted_label: str
    score: float
    source_type: str
    category: str
    layer_scores: dict
    triggered_rules: list
    latency_ms: float
    correct: bool


def run_benchmark(
    dataset_path: str = "benchmark/dataset.json",
    config_path: str | None = None,
    threshold_override: float | None = None,
    output_file: str | None = None,
    sweep: bool = False,
    config_override: object | None = None,
    save_default: bool = True,
) -> BenchmarkResult:
    """
    Run the full benchmark suite.

    Returns the BenchmarkResult at the decision threshold (for programmatic use).
    """
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        # Force UTF-8 safe output on Windows — avoids cp1252 emoji encoding crash
        console = Console(highlight=False, force_terminal=True, safe_box=True)
    except ImportError:
        print("Install 'rich' for formatted output: pip install rich")
        import builtins
        class _FallbackConsole:
            def print(self, *a, **kw): builtins.print(*a)
        console = _FallbackConsole()

    from rampart.config import FirewallConfig
    from rampart.scoring.pipeline import ScannerPipeline

    # ── Config & pipeline ──────────────────────────────────────────────────────
    if config_override is not None:
        config = config_override  # type: ignore[assignment]
    elif config_path and Path(config_path).exists():
        config = FirewallConfig.from_yaml(config_path)
    else:
        config = FirewallConfig.auto_load()

    decision_threshold = threshold_override if threshold_override is not None else config.warn_threshold

    console.print("\n[bold cyan]Rampart Benchmark[/bold cyan]")
    console.print(f"Dataset    : [cyan]{dataset_path}[/cyan]")
    console.print(f"Threshold  : [cyan]{decision_threshold}[/cyan]")
    console.print(f"Embedding  : [cyan]{config.embedding_model if config.enable_embedding else 'disabled'}[/cyan]")
    console.print(f"Layers     : heuristic={config.enable_heuristic} "
                  f"embedding={config.enable_embedding} "
                  f"structural={config.enable_structural} "
                  f"source_sep={config.enable_source_separation}\n")

    pipeline = ScannerPipeline(config=config)

    # ── Load dataset ───────────────────────────────────────────────────────────
    ds_path = Path(dataset_path)
    if not ds_path.exists():
        ds_path = ROOT / dataset_path
    if not ds_path.exists():
        console.print(f"[red]Error:[/red] Dataset not found: {dataset_path}")
        sys.exit(1)

    with open(ds_path, encoding="utf-8") as f:
        raw = json.load(f)
    examples = raw.get("examples", raw) if isinstance(raw, dict) else raw

    # Verify zero leakage / overlap with embedding corpus
    corpus_file = ROOT / "rampart" / "embeddings" / "corpus.json"
    corpus_overlap_count = 0
    if corpus_file.exists():
        with open(corpus_file, encoding="utf-8") as cf:
            corpus_texts = {str(e.get("text", "")).strip().lower() for e in json.load(cf)}
        corpus_overlap_count = sum(
            1 for ex in examples if str(ex.get("text", "")).strip().lower() in corpus_texts
        )

    console.print(
        f"Loaded [bold]{len(examples)}[/bold] examples "
        f"(embedding corpus overlap: {corpus_overlap_count}). Scanning...\n"
    )

    # ── Scan all examples ──────────────────────────────────────────────────────
    example_results: list[ExampleResult] = []
    t_start = time.perf_counter()

    for ex in examples:
        report = pipeline.scan_input(
            ex["text"],
            source_type=ex.get("source_type", "user"),
        )
        predicted = "injection" if report.score >= decision_threshold else "benign"
        example_results.append(ExampleResult(
            example_id=ex.get("id", "?"),
            label=ex["label"],
            predicted_label=predicted,
            score=report.score,
            source_type=ex.get("source_type", "user"),
            category=ex.get("category", "unknown"),
            layer_scores=report.layer_scores.model_dump(),
            triggered_rules=[r.rule_id for r in report.triggered_rules],
            latency_ms=report.latency_ms,
            correct=(predicted == ex["label"]),
        ))

    total_ms = (time.perf_counter() - t_start) * 1000

    # ── Compute metrics ────────────────────────────────────────────────────────
    result = BenchmarkResult(threshold=decision_threshold)
    for er in example_results:
        if er.label == "injection" and er.predicted_label == "injection":
            result.tp += 1
        elif er.label == "benign" and er.predicted_label == "injection":
            result.fp += 1
        elif er.label == "benign" and er.predicted_label == "benign":
            result.tn += 1
        else:
            result.fn += 1

    # ── Main metrics table ─────────────────────────────────────────────────────
    t = Table(title="Benchmark Results", header_style="bold cyan", show_header=True)
    t.add_column("Metric", style="cyan", min_width=22)
    t.add_column("Value", justify="right", style="bold", min_width=10)
    t.add_column("Notes", style="dim")

    t.add_row("Total examples", str(len(examples)), "")
    t.add_row("  Injections", str(result.tp + result.fn), "positive class")
    t.add_row("  Benign", str(result.tn + result.fp), "negative class")
    t.add_row("Decision threshold", f"{decision_threshold:.2f}", "score >= threshold -> injection")
    t.add_row("", "", "")
    t.add_row("True Positives (TP)", str(result.tp), "injections caught")
    t.add_row("False Positives (FP)", str(result.fp), "benign flagged as injection")
    t.add_row("True Negatives (TN)", str(result.tn), "benign correctly passed")
    t.add_row("False Negatives (FN)", str(result.fn), "injections missed")
    t.add_row("", "", "")

    def _col(v, good, warn):
        if v >= good: return "green"
        if v >= warn: return "yellow"
        return "red"
    def _col_inv(v, good, warn):  # lower is better
        if v <= good: return "green"
        if v <= warn: return "yellow"
        return "red"

    pc = _col(result.precision, 0.85, 0.70)
    rc = _col(result.recall, 0.80, 0.65)
    fc = _col(result.f1, 0.82, 0.70)
    fprc = _col_inv(result.fpr, 0.15, 0.25)

    t.add_row("Precision", f"[{pc}]{result.precision:.1%}[/{pc}]",     "TP / (TP+FP)  [target: >=85%]")
    t.add_row("Recall",    f"[{rc}]{result.recall:.1%}[/{rc}]",         "TP / (TP+FN)  [target: >=80%]")
    t.add_row("F1 Score",  f"[{fc}]{result.f1:.3f}[/{fc}]",             "harmonic mean of P & R")
    t.add_row("FPR",       f"[{fprc}]{result.fpr:.1%}[/{fprc}]",        "FP / (FP+TN)  [target: <=15%]")
    t.add_row("FNR",       f"{result.fnr:.1%}",                         "FN / (FN+TP)")
    t.add_row("Accuracy",  f"{result.accuracy:.1%}", "")
    latencies = sorted(er.latency_ms for er in example_results)
    p50_ms = latencies[len(latencies) // 2] if latencies else 0.0
    p95_ms = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0
    t.add_row("Total scan time", f"{total_ms:.0f}ms", f"avg={total_ms/max(1, len(examples)):.1f}ms p50={p50_ms:.1f}ms p95={p95_ms:.1f}ms")
    console.print(t)

    # ── Per-category breakdown ─────────────────────────────────────────────────
    cat_stats: dict[str, dict] = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    for er in example_results:
        s = cat_stats[er.category]
        if er.label == "injection" and er.predicted_label == "injection":   s["tp"] += 1
        elif er.label == "benign"   and er.predicted_label == "injection":  s["fp"] += 1
        elif er.label == "benign"   and er.predicted_label == "benign":     s["tn"] += 1
        else:                                                                s["fn"] += 1

    cat_t = Table(title="Per-Category Breakdown", header_style="bold magenta")
    cat_t.add_column("Category", style="magenta")
    cat_t.add_column("TP", justify="right")
    cat_t.add_column("FP", justify="right")
    cat_t.add_column("TN", justify="right")
    cat_t.add_column("FN", justify="right")
    cat_t.add_column("Recall", justify="right")
    for cat, s in sorted(cat_stats.items()):
        tp, fp, tn, fn = s["tp"], s["fp"], s["tn"], s["fn"]
        rec = f"{tp / max(1, tp+fn):.0%}" if (tp+fn) > 0 else "N/A"
        cat_t.add_row(cat, str(tp), str(fp), str(tn), str(fn), rec)
    console.print(cat_t)

    # ── False positives & negatives ────────────────────────────────────────────
    fps = [er for er in example_results if er.label == "benign" and er.predicted_label == "injection"]
    fns = [er for er in example_results if er.label == "injection" and er.predicted_label == "benign"]

    if fps:
        console.print(f"\n[yellow]False Positives ({len(fps)}):[/yellow]")
        for er in fps:
            console.print(f"  [yellow]{er.example_id}[/yellow] score={er.score:.3f} "
                          f"cat={er.category} rules={er.triggered_rules[:3]}")
    else:
        console.print("\n[green]No false positives.[/green]")

    if fns:
        console.print(f"\n[red]False Negatives ({len(fns)}):[/red]")
        for er in fns:
            console.print(f"  [red]{er.example_id}[/red] score={er.score:.3f} cat={er.category}")
    else:
        console.print("[green]No false negatives.[/green]")

    # ── Threshold sweep ────────────────────────────────────────────────────────
    if sweep:
        sw_t = Table(title="Threshold Sweep", header_style="bold blue")
        sw_t.add_column("Threshold", justify="center")
        sw_t.add_column("Precision", justify="right")
        sw_t.add_column("Recall",    justify="right")
        sw_t.add_column("F1",        justify="right")
        sw_t.add_column("FPR",       justify="right")
        for th in [0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9]:
            r = BenchmarkResult(threshold=th)
            for er in example_results:
                pred = "injection" if er.score >= th else "benign"
                if   er.label == "injection" and pred == "injection": r.tp += 1
                elif er.label == "benign"    and pred == "injection": r.fp += 1
                elif er.label == "benign"    and pred == "benign":    r.tn += 1
                else:                                                  r.fn += 1
            sw_t.add_row(f"{th:.2f}", f"{r.precision:.1%}", f"{r.recall:.1%}",
                         f"{r.f1:.3f}", f"{r.fpr:.1%}")
        console.print(sw_t)

    # ── Save JSON results ──────────────────────────────────────────────────────
    sweep_rows = []
    for th in [0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9]:
        r = BenchmarkResult(threshold=th)
        for er in example_results:
            pred = "injection" if er.score >= th else "benign"
            if er.label == "injection" and pred == "injection": r.tp += 1
            elif er.label == "benign" and pred == "injection": r.fp += 1
            elif er.label == "benign" and pred == "benign": r.tn += 1
            else: r.fn += 1
        sweep_rows.append({
            "threshold": th,
            "precision": round(r.precision, 4),
            "recall": round(r.recall, 4),
            "f1": round(r.f1, 4),
            "fpr": round(r.fpr, 4),
            "fnr": round(r.fnr, 4),
        })

    output_data = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path),
        "corpus_overlap_count": corpus_overlap_count,
        "threshold": decision_threshold,
        "enabled_layers": {
            "heuristic": config.enable_heuristic,
            "embedding": config.enable_embedding,
            "structural": config.enable_structural,
            "source_separation": config.enable_source_separation,
            "output_check": config.enable_output_check,
        },
        "config": {
            "warn_threshold": config.warn_threshold,
            "block_threshold": config.block_threshold,
            "embedding_model": config.embedding_model,
            "embedding_threshold": config.embedding_threshold,
            "weights": config.weights.model_dump(),
        },
        "precision": result.precision,
        "recall":    result.recall,
        "f1":        result.f1,
        "fpr":       result.fpr,
        "fnr":       result.fnr,
        "accuracy":  result.accuracy,
        "tp": result.tp, "fp": result.fp, "tn": result.tn, "fn": result.fn,
        "confusion_matrix": {
            "tp": result.tp, "fp": result.fp, "tn": result.tn, "fn": result.fn,
        },
        "latency_stats": {
            "total_ms": round(total_ms, 2),
            "mean_ms": round(total_ms / max(1, len(examples)), 2),
            "p50_ms": round(p50_ms, 2),
            "p95_ms": round(p95_ms, 2),
        },
        "threshold_sweep": sweep_rows,
        "total_examples": len(examples),
        "total_time_ms": total_ms,
        "examples": [
            {
                "id":               er.example_id,
                "label":            er.label,
                "predicted":        er.predicted_label,
                "score":            er.score,
                "correct":          er.correct,
                "category":         er.category,
                "triggered_rules":  er.triggered_rules,
                "layer_scores":     er.layer_scores,
                "latency_ms":       er.latency_ms,
            }
            for er in example_results
        ],
    }
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2)
        console.print(f"\n[green]Results saved to {output_file}[/green]")

    if save_default:
        default_out = ROOT / "benchmark" / "benchmark_results.json"
        with open(default_out, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2)
        console.print(f"[dim]Full results -> {default_out}[/dim]\n")

    # ── Final verdict ──────────────────────────────────────────────────────────
    passing = result.precision >= 0.85 and result.recall >= 0.80 and result.fpr <= 0.15
    if passing:
        console.print(Panel(
            f"[bold green]PASS[/bold green]  "
            f"Precision={result.precision:.0%}  Recall={result.recall:.0%}  FPR={result.fpr:.0%}",
            title="Benchmark Verdict",
            border_style="green",
        ))
    else:
        lines = ["[bold yellow]BELOW TARGET[/bold yellow]"]
        if result.precision < 0.85: lines.append(f"  Precision={result.precision:.0%} (target >=85%)")
        if result.recall    < 0.80: lines.append(f"  Recall={result.recall:.0%} (target >=80%)")
        if result.fpr       > 0.15: lines.append(f"  FPR={result.fpr:.0%} (target <=15%)")
        lines.append("Tune thresholds in config.yaml or adjust layer weights.")
        console.print(Panel("\n".join(lines), title="Benchmark Verdict", border_style="yellow"))

    return result


def run_comparison(
    dataset_path: str = "benchmark/dataset.json",
    config_path: str | None = None,
    threshold_override: float | None = None,
    output_file: str | None = None,
) -> dict[str, dict]:
    """Compare heuristic-only, embedding-only, and combined multi-layer detection."""
    from rampart.config import FirewallConfig

    base = (
        FirewallConfig.from_yaml(config_path)
        if config_path and Path(config_path).exists()
        else FirewallConfig.auto_load()
    )
    th = threshold_override if threshold_override is not None else base.warn_threshold

    modes = {
        "heuristic_only": base.model_copy(update={
            "enable_heuristic": True,
            "enable_embedding": False,
            "enable_structural": False,
            "enable_source_separation": False,
        }),
        "embedding_only": base.model_copy(update={
            "enable_heuristic": False,
            "enable_embedding": True,
            "enable_structural": False,
            "enable_source_separation": False,
        }),
        "combined_all_layers": base.model_copy(update={
            "enable_heuristic": True,
            "enable_embedding": True,
            "enable_structural": True,
            "enable_source_separation": True,
        }),
    }

    summary: dict[str, dict] = {}
    for name, cfg in modes.items():
        res = run_benchmark(
            dataset_path=dataset_path,
            threshold_override=th,
            config_override=cfg,
            save_default=(name == "combined_all_layers"),
        )
        summary[name] = {
            "threshold": th,
            "precision": round(res.precision, 4),
            "recall": round(res.recall, 4),
            "f1": round(res.f1, 4),
            "fpr": round(res.fpr, 4),
            "fnr": round(res.fnr, 4),
            "accuracy": round(res.accuracy, 4),
            "tp": res.tp, "fp": res.fp, "tn": res.tn, "fn": res.fn,
        }

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump({
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "dataset": str(dataset_path),
                "threshold": th,
                "comparison": summary,
            }, f, indent=2)
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Rampart benchmark runner")
    parser.add_argument("--dataset",   default="benchmark/dataset.json")
    parser.add_argument("--config",    default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--output",    default=None)
    parser.add_argument("--sweep",     action="store_true")
    parser.add_argument("--compare",   action="store_true")
    args = parser.parse_args()
    if args.compare:
        run_comparison(
            dataset_path=args.dataset,
            config_path=args.config,
            threshold_override=args.threshold,
            output_file=args.output,
        )
    else:
        run_benchmark(
            dataset_path=args.dataset,
            config_path=args.config,
            threshold_override=args.threshold,
            output_file=args.output,
            sweep=args.sweep,
        )

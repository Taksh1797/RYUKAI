"""Experiment comparator for RYUKAI Mark 2."""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict


@dataclass
class ComparisonResult:
    """Result of comparing two experiments."""
    baseline_run_id: str
    comparison_run_id: str
    baseline_metrics: Dict[str, Any]
    comparison_metrics: Dict[str, Any]
    differences: Dict[str, Any]
    winner: Optional[str] = None  # "baseline", "comparison", or None for tie
    summary: str = ""


def compute_differences(
    baseline: Dict[str, Any],
    comparison: Dict[str, Any],
    metrics: List[str] = None,
) -> Dict[str, Any]:
    """Compute differences between two metric dictionaries."""
    if metrics is None:
        metrics = [
            "final_val_loss",
            "final_train_loss",
            "perplexity",
            "tokens_per_sec",
            "samples_per_sec",
            "total_time_sec",
            "total_steps",
            "total_samples",
            "total_tokens",
        ]

    differences = {}

    for metric in metrics:
        b_val = baseline.get(metric)
        c_val = comparison.get(metric)

        if b_val is None or c_val is None:
            differences[metric] = {
                "baseline": b_val,
                "comparison": c_val,
                "absolute_diff": None,
                "relative_diff": None,
                "improved": None,
            }
            continue

        abs_diff = c_val - b_val
        rel_diff = abs_diff / b_val if b_val != 0 else None

        # Determine if improved (lower is better for loss/perplexity/time)
        if metric in ["final_val_loss", "final_train_loss", "perplexity", "total_time_sec"]:
            improved = c_val < b_val
        else:
            # Higher is better for throughput metrics
            improved = c_val > b_val

        differences[metric] = {
            "baseline": b_val,
            "comparison": c_val,
            "absolute_diff": abs_diff,
            "relative_diff": rel_diff,
            "improved": improved,
        }

    return differences


def compare_runs(
    baseline_run_dir: Union[str, Path],
    comparison_run_dir: Union[str, Path],
) -> ComparisonResult:
    """
    Compare two experiment runs.

    Args:
        baseline_run_dir: Path to baseline run directory
        comparison_run_dir: Path to comparison run directory

    Returns:
        ComparisonResult with detailed differences
    """
    baseline_path = Path(baseline_run_dir)
    comparison_path = Path(comparison_run_dir)

    # Load metadata
    baseline_meta = {}
    comparison_meta = {}

    for path, target in [(baseline_path / "metadata.json", baseline_meta),
                         (comparison_path / "metadata.json", comparison_meta)]:
        if path.exists():
            with open(path, 'r') as f:
                target.update(json.load(f))

    # Load summary
    baseline_summary = {}
    comparison_summary = {}

    for path, target in [(baseline_path / "summary.json", baseline_summary),
                         (comparison_path / "summary.json", comparison_summary)]:
        if path.exists():
            with open(path, 'r') as f:
                target.update(json.load(f))

    # Merge metadata and summary (summary takes precedence)
    baseline_metrics = {**baseline_meta, **baseline_summary}
    comparison_metrics = {**comparison_meta, **comparison_summary}

    # Compatibility check: use compatibility_fingerprint (not config_hash)
    # Fingerprint covers arch/datasets/eval; config_hash distinguishes full configs
    incompatibility_reasons = []
    b_fp = baseline_metrics.get("compatibility_fingerprint")
    c_fp = comparison_metrics.get("compatibility_fingerprint")
    if not b_fp or not c_fp:
        incompatibility_reasons.append("missing compatibility_fingerprint")
    elif b_fp != c_fp:
        # Enumerate exactly which fields differ by re-computing from stored hashes
        diff_parts = []
        for key in ["train_dataset", "val_dataset", "model"]:
            b_v = baseline_metrics.get(key)
            c_v = comparison_metrics.get(key)
            if b_v != c_v:
                diff_parts.append(f"{key} mismatch")
        if diff_parts:
            incompatibility_reasons.append("; ".join(diff_parts))
        else:
            incompatibility_reasons.append("fingerprint mismatch")

    if incompatibility_reasons:
        reason = "; ".join(incompatibility_reasons)
        differences = compute_differences(baseline_metrics, comparison_metrics)
        return ComparisonResult(
            baseline_run_id=baseline_path.name,
            comparison_run_id=comparison_path.name,
            baseline_metrics=baseline_metrics,
            comparison_metrics=comparison_metrics,
            differences=differences,
            winner=None,
            summary=f"incompatible: {reason}",
        )

    # Compute differences
    differences = compute_differences(baseline_metrics, comparison_metrics)

    # Determine overall winner
    key_metrics = ["final_val_loss", "perplexity", "tokens_per_sec"]
    baseline_wins = 0
    comparison_wins = 0

    for metric in key_metrics:
        diff = differences.get(metric, {})
        if diff.get("improved") is True:
            if metric in ["final_val_loss", "perplexity"]:
                comparison_wins += 1  # Lower is better
            else:
                comparison_wins += 1  # Higher is better (throughput)
        elif diff.get("improved") is False:
            if metric in ["final_val_loss", "perplexity"]:
                baseline_wins += 1
            else:
                baseline_wins += 1  # Higher is better (throughput)

    if comparison_wins > baseline_wins:
        winner = "comparison"
    elif baseline_wins > comparison_wins:
        winner = "baseline"
    else:
        winner = None

    # Generate summary
    summary_parts = []
    for metric, diff in differences.items():
        if diff["relative_diff"] is not None:
            pct = diff["relative_diff"] * 100
            direction = "improved" if diff["improved"] else "regressed"
            summary_parts.append(f"{metric}: {pct:+.1f}% ({direction})")

    summary = "; ".join(summary_parts) if summary_parts else "No comparable metrics"

    return ComparisonResult(
        baseline_run_id=baseline_path.name,
        comparison_run_id=comparison_path.name,
        baseline_metrics=baseline_metrics,
        comparison_metrics=comparison_metrics,
        differences=differences,
        winner=winner,
        summary=summary,
    )


def compare_multiple(
    baseline_run_dir: Union[str, Path],
    comparison_run_dirs: List[Union[str, Path]],
) -> List[ComparisonResult]:
    """Compare baseline against multiple runs."""
    results = []
    for comp_dir in comparison_run_dirs:
        results.append(compare_runs(baseline_run_dir, comp_dir))
    return results


def format_comparison_table(results: List[ComparisonResult]) -> str:
    """Format comparison results as a markdown table."""
    if not results:
        return "No comparisons to display"

    # Get all unique metrics
    all_metrics = set()
    for r in results:
        all_metrics.update(r.differences.keys())

    metrics = sorted(all_metrics)

    # Build table
    lines = []
    lines.append("| Metric | " + " | ".join([f"{r.comparison_run_id[:8]}" for r in results]) + " |")
    lines.append("|--------|" + "|".join(["----------" for _ in results]) + "|")

    for metric in metrics:
        row = [metric]
        for r in results:
            diff = r.differences.get(metric, {})
            if diff.get("relative_diff") is not None:
                pct = diff["relative_diff"] * 100
                marker = "+" if diff["improved"] else "-"
                row.append(f"{diff['comparison']:.4f} ({pct:+.1f}% {marker})")
            else:
                row.append("N/A")
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def generate_comparison_report(
    baseline_run_dir: Union[str, Path],
    comparison_run_dirs: List[Union[str, Path]],
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Generate comprehensive comparison report."""
    results = compare_multiple(baseline_run_dir, comparison_run_dirs)

    report = {
        "baseline": baseline_run_dir.name if isinstance(baseline_run_dir, Path) else Path(baseline_run_dir).name,
        "comparisons": [],
    }

    for r in results:
        report["comparisons"].append({
            "run_id": r.comparison_run_id,
            "winner": r.winner,
            "summary": r.summary,
            "differences": r.differences,
        })

    if output_path:
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)

    return report
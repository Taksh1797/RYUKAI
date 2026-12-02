"""Experiment evaluator for RYUKAI Mark 2."""

import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class EvaluationMetrics:
    """Metrics computed from an experiment run."""
    final_train_loss: Optional[float] = None
    final_val_loss: Optional[float] = None
    perplexity: Optional[float] = None
    total_steps: int = 0
    total_samples: int = 0
    total_tokens: int = 0
    total_time_sec: float = 0.0
    samples_per_sec: float = 0.0
    tokens_per_sec: float = 0.0
    convergence_step: Optional[int] = None
    loss_at_convergence: Optional[float] = None


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from loss, with overflow protection."""
    if loss is None or loss == float('inf') or loss <= 0:
        return float('inf')
    try:
        return math.exp(min(loss, 20))
    except OverflowError:
        return float('inf')


def compute_convergence_step(
    metrics_path: Path,
    threshold: float = 0.01,
    window: int = 5
) -> Optional[int]:
    """
    Detect convergence step where loss improvement falls below threshold.

    Args:
        metrics_path: Path to metrics.jsonl
        threshold: Minimum relative improvement to continue
        window: Number of steps to average over

    Returns:
        Step number where convergence detected, or None
    """
    if not metrics_path.exists():
        return None

    losses = []
    steps = []

    with open(metrics_path, 'r') as f:
        for line in f:
            try:
                record = json.loads(line)
                steps.append(record['step'])
                losses.append(record['loss'])
            except Exception:
                continue

    if len(losses) < window * 2:
        return None

    # Compute moving average
    for i in range(window, len(losses)):
        recent_avg = sum(losses[i-window:i]) / window
        prev_avg = sum(losses[i-2*window:i-window]) / window

        if prev_avg == 0:
            continue

        relative_improvement = (prev_avg - recent_avg) / prev_avg

        if relative_improvement < threshold:
            return steps[i]

    return None


def evaluate_experiment(run_dir: Path) -> EvaluationMetrics:
    """
    Compute comprehensive metrics from an experiment run directory.

    Args:
        run_dir: Path to experiment run directory

    Returns:
        EvaluationMetrics with all computed values
    """
    metadata_path = run_dir / "metadata.json"
    summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.jsonl"

    # Load metadata and summary
    metadata = {}
    summary = {}

    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

    if summary_path.exists():
        with open(summary_path, 'r') as f:
            summary = json.load(f)

    # Extract basic metrics — use explicit None checks to preserve valid 0.0 values
    final_train_loss = metadata.get("final_train_loss") if metadata.get("final_train_loss") is not None else summary.get("final_train_loss")
    final_val_loss = metadata.get("final_val_loss") if metadata.get("final_val_loss") is not None else summary.get("final_val_loss")
    total_steps = metadata.get("total_steps") if metadata.get("total_steps") is not None else summary.get("total_steps", 0)
    total_samples = metadata.get("total_samples") if metadata.get("total_samples") is not None else summary.get("total_samples", 0)
    total_tokens = metadata.get("total_tokens") if metadata.get("total_tokens") is not None else summary.get("total_tokens", 0)
    total_time_sec = metadata.get("total_time_sec") if metadata.get("total_time_sec") is not None else summary.get("total_time_sec", 0.0)

    # Compute derived metrics
    samples_per_sec = total_samples / total_time_sec if total_time_sec > 0 else 0.0
    tokens_per_sec = total_tokens / total_time_sec if total_time_sec > 0 else 0.0

    # Perplexity
    perplexity = compute_perplexity(final_val_loss) if final_val_loss is not None else None

    # Convergence detection
    convergence_step = compute_convergence_step(metrics_path) if metrics_path.exists() else None
    loss_at_convergence = None
    if convergence_step and metrics_path.exists():
        with open(metrics_path, 'r') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    if record['step'] == convergence_step:
                        loss_at_convergence = record['loss']
                        break
                except Exception:
                    continue

    return EvaluationMetrics(
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
        perplexity=perplexity,
        total_steps=total_steps,
        total_samples=total_samples,
        total_tokens=total_tokens,
        total_time_sec=total_time_sec,
        samples_per_sec=samples_per_sec,
        tokens_per_sec=tokens_per_sec,
        convergence_step=convergence_step,
        loss_at_convergence=loss_at_convergence,
    )


def evaluate_from_logs(run_dir: Path) -> Dict[str, Any]:
    """
    Evaluate experiment from training logs (metrics.jsonl).

    Returns detailed loss curve analysis.
    """
    metrics_path = run_dir / "metrics.jsonl"

    if not metrics_path.exists():
        return {"error": "No metrics.jsonl found"}

    steps = []
    losses = []
    lrs = []
    memory = []

    with open(metrics_path, 'r') as f:
        for line in f:
            try:
                record = json.loads(line)
                steps.append(record['step'])
                losses.append(record['loss'])
                lrs.append(record.get('learning_rate', 0))
                memory.append(record.get('memory_mb', 0))
            except Exception:
                continue

    if not losses:
        return {"error": "No valid metrics found"}

    # Compute statistics
    initial_loss = losses[0] if losses else None
    final_loss = losses[-1] if losses else None
    min_loss = min(losses) if losses else None
    max_loss = max(losses) if losses else None
    avg_loss = sum(losses) / len(losses) if losses else None

    # Loss reduction
    loss_reduction = None
    if initial_loss is not None and final_loss is not None and initial_loss > 0:
        loss_reduction = (initial_loss - final_loss) / initial_loss

    # Smoothness (variance of loss differences)
    loss_diffs = [losses[i+1] - losses[i] for i in range(len(losses)-1)]
    loss_variance = None
    if loss_diffs:
        mean_diff = sum(loss_diffs) / len(loss_diffs)
        loss_variance = sum((d - mean_diff) ** 2 for d in loss_diffs) / len(loss_diffs)

    return {
        "num_steps": len(steps),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "min_loss": min_loss,
        "max_loss": max_loss,
        "avg_loss": avg_loss,
        "loss_reduction": loss_reduction,
        "loss_variance": loss_variance,
        "final_lr": lrs[-1] if lrs else None,
        "peak_memory_mb": max(memory) if memory else None,
        "avg_memory_mb": sum(memory) / len(memory) if memory else None,
    }


def compare_runs(run_dirs: List[Path], baseline_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Compare multiple experiment runs.

    Args:
        run_dirs: List of run directories to compare
        baseline_dir: Optional baseline run directory

    Returns:
        Comparison results
    """
    results = {}

    for run_dir in run_dirs:
        metrics = evaluate_experiment(run_dir)
        log_analysis = evaluate_from_logs(run_dir)
        run_id = run_dir.name

        results[run_id] = {
            "metrics": asdict(metrics),
            "log_analysis": log_analysis,
        }

    # If baseline provided, compute relative improvements
    if baseline_dir and baseline_dir.name in results:
        baseline = results[baseline_dir.name]["metrics"]
        for run_id, data in results.items():
            if run_id == baseline_dir.name:
                continue

            curr = data["metrics"]
            comparison = {}

            for key in ["final_val_loss", "perplexity", "tokens_per_sec", "samples_per_sec"]:
                if baseline.get(key) and curr.get(key):
                    if key in ["final_val_loss", "perplexity"]:
                        # Lower is better
                        comparison[key] = {
                            "value": curr[key],
                            "baseline": baseline[key],
                            "relative_change": (baseline[key] - curr[key]) / baseline[key] if baseline[key] != 0 else None,
                            "improved": curr[key] < baseline[key],
                        }
                    else:
                        # Higher is better
                        comparison[key] = {
                            "value": curr[key],
                            "baseline": baseline[key],
                            "relative_change": (curr[key] - baseline[key]) / baseline[key] if baseline[key] != 0 else None,
                            "improved": curr[key] > baseline[key],
                        }

            data["comparison"] = comparison

    return results
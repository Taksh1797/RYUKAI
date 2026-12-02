"""CLI for RYUKAI Mark 2 research platform."""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional, List

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.research import (
    ExperimentConfig,
    create_baseline_config,
    ExperimentRunner,
    run_experiment,
    ExperimentRegistry,
    create_registry,
    evaluate_experiment,
    compare_runs as compare_runs_fn,
    compare_multiple,
    format_comparison_table,
    generate_comparison_report,
    VersionManager,
    create_version_manager,
)


def cmd_init(args: argparse.Namespace) -> int:
    """Initialize a new experiment configuration."""
    config = create_baseline_config(
        experiment_name=args.name,
        train_path=args.train_data,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        f.write(config.to_json())

    print(f"Created experiment config: {output_path}")
    print(f"Experiment: {config.experiment_name}")
    print(f"Train data: {config.dataset.train_path}")
    print(f"Validation data: {config.dataset.validation_path or 'None'}")
    print(f"Config hash: {config.config_hash()}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run an experiment from configuration."""
    # Load config
    config = ExperimentConfig.from_file(args.config)

    print(f"Running experiment: {config.experiment_name}")
    print(f"Config hash: {config.config_hash()}")
    print(f"Max steps: {config.training.max_steps}")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Threads: {config.training.num_threads}")

    # Run experiment
    result = run_experiment(config, args.runs_dir)

    print(f"\nExperiment completed!")
    print(f"Run ID: {result['run_id']}")
    print(f"Status: {result['status']}")
    print(f"Run directory: {result['run_dir']}")

    if result['status'] == "COMPLETED":
        # Load summary
        summary_path = Path(result['run_dir']) / "summary.json"
        if summary_path.exists():
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            print(f"Final val loss: {summary.get('final_val_loss', 'N/A'):.4f}")
            print(f"Tokens/sec: {summary.get('tokens_per_sec', 'N/A'):.0f}")
            print(f"Total time: {summary.get('total_time_sec', 'N/A'):.1f}s")

    return 0 if result['status'] == "COMPLETED" else 1


def cmd_list(args: argparse.Namespace) -> int:
    """List experiment runs."""
    registry = create_registry(args.runs_dir)
    registry.scan_all()

    runs = registry.list_runs(
        experiment_name=args.experiment,
        status=args.status,
        limit=args.limit,
        sort_by=args.sort,
        ascending=args.ascending,
    )

    if not runs:
        print("No runs found.")
        return 0

    print(f"{'Run ID':<10} {'Experiment':<20} {'Status':<12} {'Val Loss':<10} {'Tokens/s':<10} {'Time':<8}")
    print("-" * 80)

    for r in runs:
        val_loss = f"{r.final_val_loss:.4f}" if r.final_val_loss else "N/A"
        tok_s = f"{r.tokens_per_sec:.0f}" if r.tokens_per_sec else "N/A"
        time_s = f"{r.total_time_sec:.1f}s" if r.total_time_sec else "N/A"

        print(f"{r.run_id:<10} {r.experiment_name:<20} {r.status:<12} {val_loss:<10} {tok_s:<10} {time_s:<8}")

    return 0


def cmd_show(args: argparse.Namespace) -> int:
    """Show detailed run information."""
    registry = create_registry(args.runs_dir)
    run = registry.get_run(args.run_id)

    if not run:
        print(f"Run not found: {args.run_id}")
        return 1

    # Load full metadata
    metadata_path = Path(run.run_dir) / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {}

    print(f"Run ID: {run.run_id}")
    print(f"Experiment: {run.experiment_name}")
    print(f"Config Hash: {run.config_hash}")
    print(f"Status: {run.status}")
    print(f"Created: {metadata.get('start_time', 'N/A')}")
    print(f"Completed: {metadata.get('end_time', 'N/A')}")
    print(f"Total Time: {run.total_time_sec:.1f}s" if run.total_time_sec else "Total Time: N/A")
    print(f"Total Steps: {run.total_steps}")
    print(f"Total Samples: {run.total_samples}")
    print(f"Total Tokens: {run.total_tokens}")
    print(f"Final Train Loss: {run.final_train_loss:.4f}" if run.final_train_loss else "Final Train Loss: N/A")
    print(f"Final Val Loss: {run.final_val_loss:.4f}" if run.final_val_loss else "Final Val Loss: N/A")
    print(f"Perplexity: {run.perplexity:.2f}" if run.perplexity else "Perplexity: N/A")
    print(f"Tokens/sec: {run.tokens_per_sec:.0f}" if run.tokens_per_sec else "Tokens/sec: N/A")
    print(f"Samples/sec: {run.samples_per_sec:.0f}" if run.samples_per_sec else "Samples/sec: N/A")
    print(f"Run Dir: {run.run_dir}")

    if run.tags:
        print(f"Tags: {', '.join(run.tags)}")
    if run.notes:
        print(f"Notes: {run.notes}")

    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a run and show metrics."""
    run_dir = Path(args.runs_dir) / args.run_id

    if not run_dir.exists():
        print(f"Run directory not found: {run_dir}")
        return 1

    metrics = evaluate_experiment(run_dir)

    print(f"Evaluation: {args.run_id}")
    print("=" * 50)
    print(f"Final Train Loss: {metrics.final_train_loss:.4f}" if metrics.final_train_loss else "Final Train Loss: N/A")
    print(f"Final Val Loss: {metrics.final_val_loss:.4f}" if metrics.final_val_loss else "Final Val Loss: N/A")
    print(f"Perplexity: {metrics.perplexity:.2f}" if metrics.perplexity else "Perplexity: N/A")
    print(f"Total Steps: {metrics.total_steps}")
    print(f"Total Samples: {metrics.total_samples}")
    print(f"Total Tokens: {metrics.total_tokens}")
    print(f"Total Time: {metrics.total_time_sec:.1f}s")
    print(f"Samples/sec: {metrics.samples_per_sec:.2f}")
    print(f"Tokens/sec: {metrics.tokens_per_sec:.2f}")
    print(f"Convergence Step: {metrics.convergence_step}" if metrics.convergence_step else "Convergence Step: Not detected")
    print(f"Loss at Convergence: {metrics.loss_at_convergence:.4f}" if metrics.loss_at_convergence else "Loss at Convergence: N/A")

    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare two or more runs."""
    baseline_dir = Path(args.runs_dir) / args.baseline
    comparison_dirs = [Path(args.runs_dir) / rid for rid in args.comparisons]

    if not baseline_dir.exists():
        print(f"Baseline run not found: {baseline_dir}")
        return 1

    for d in comparison_dirs:
        if not d.exists():
            print(f"Comparison run not found: {d}")
            return 1

    results = compare_multiple(baseline_dir, comparison_dirs)

    if args.format == "table":
        print(format_comparison_table(results))
    else:
        for r in results:
            print(f"\nComparison: {r.baseline_run_id} vs {r.comparison_run_id}")
            print(f"Winner: {r.winner or 'Tie'}")
            print(f"Summary: {r.summary}")
            print("Differences:")
            for metric, diff in r.differences.items():
                if diff["relative_diff"] is not None:
                    pct = diff["relative_diff"] * 100
                    marker = "+" if diff["improved"] else "-"
                    print(f"  {metric}: {diff['baseline']:.4f} -> {diff['comparison']:.4f} ({pct:+.1f}% {marker})")

    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    """Promote a run to a version."""
    registry = create_registry(args.runs_dir)
    version_manager = create_version_manager(args.versions_dir, registry)

    run_dir = Path(args.runs_dir) / args.run_id
    if not run_dir.exists():
        print(f"Run directory not found: {run_dir}")
        return 1

    version = version_manager.promote(
        run_dir,
        version_name=args.name,
        tags=args.tags.split(",") if args.tags else None,
        notes=args.notes,
        promoted_by="manual",
    )

    print(f"Promoted run {args.run_id} to version {version.version_id}")
    print(f"Version directory: {version.target_path}")

    if args.alias:
        version_manager.set_alias(args.alias, version.version_id)
        print(f"Created alias: {args.alias} -> {version.version_id}")

    return 0


def cmd_versions(args: argparse.Namespace) -> int:
    """List promoted versions."""
    registry = create_registry(args.runs_dir)
    version_manager = create_version_manager(args.versions_dir, registry)

    versions = version_manager.list_versions(
        experiment_name=args.experiment,
        limit=args.limit,
    )

    if not versions:
        print("No versions found.")
        return 0

    print(f"{'Version ID':<25} {'Experiment':<20} {'Val Loss':<10} {'Tokens/s':<10} {'Tags':<20}")
    print("-" * 90)

    for v in versions:
        val_loss = f"{v.final_val_loss:.4f}" if v.final_val_loss else "N/A"
        tok_s = f"{v.tokens_per_sec:.0f}" if v.tokens_per_sec else "N/A"
        tags = ", ".join(v.tags[:3]) if v.tags else ""

        print(f"{v.version_id:<25} {v.experiment_name:<20} {val_loss:<10} {tok_s:<10} {tags:<20}")

    # Show aliases
    aliases = version_manager.list_aliases()
    if aliases:
        print("\nAliases:")
        for alias, vid in aliases.items():
            print(f"  {alias} -> {vid}")

    return 0


def cmd_auto_promote(args: argparse.Namespace) -> int:
    """Auto-promote best run for an experiment."""
    registry = create_registry(args.runs_dir)
    version_manager = create_version_manager(args.versions_dir, registry)

    version = version_manager.auto_promote_best(
        args.experiment,
        metric=args.metric,
        minimize=not args.maximize,
        tags=["auto", "best"],
    )

    if version:
        print(f"Auto-promoted best run to version: {version.version_id}")
        print(f"Metric ({args.metric}): {getattr(version, args.metric):.4f}")
    else:
        print(f"No completed runs found for experiment: {args.experiment}")
        return 1

    return 0


def cmd_config_hash(args: argparse.Namespace) -> int:
    """Compute config hash for a configuration file."""
    config = ExperimentConfig.from_file(args.config)
    print(f"Config hash: {config.config_hash()}")
    return 0


def cmd_validate_config(args: argparse.Namespace) -> int:
    """Validate an experiment configuration."""
    try:
        config = ExperimentConfig.from_file(args.config)
        print(f"Configuration valid!")
        print(f"Experiment: {config.experiment_name}")
        print(f"Config hash: {config.config_hash()}")
        print(f"Train data exists: {os.path.exists(config.dataset.train_path)}")
        if config.dataset.validation_path:
            print(f"Val data exists: {os.path.exists(config.dataset.validation_path)}")
        return 0
    except Exception as e:
        print(f"Configuration invalid: {e}")
        return 1


def main():
    parser = argparse.ArgumentParser(
        prog="ryukai",
        description="RYUKAI Mark 2 - Research & Experimentation Platform",
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Global options
    parser.add_argument("--runs-dir", default="experiments/runs", help="Runs directory")
    parser.add_argument("--versions-dir", default="experiments/versions", help="Versions directory")

    # init
    p_init = subparsers.add_parser("init", help="Create new experiment config")
    p_init.add_argument("--name", required=True, help="Experiment name")
    p_init.add_argument("--train-data", default="data/train.txt", help="Training data path")
    p_init.add_argument("--output", default="configs/experiment.json", help="Output config path")
    p_init.set_defaults(func=cmd_init)

    # run
    p_run = subparsers.add_parser("run", help="Run experiment from config")
    p_run.add_argument("config", help="Experiment config file")
    p_run.set_defaults(func=cmd_run)

    # list
    p_list = subparsers.add_parser("list", help="List experiment runs")
    p_list.add_argument("--experiment", help="Filter by experiment name")
    p_list.add_argument("--status", help="Filter by status (COMPLETED, FAILED)")
    p_list.add_argument("--limit", type=int, default=20, help="Max results")
    p_list.add_argument("--sort", default="created_at", help="Sort field")
    p_list.add_argument("--ascending", action="store_true", help="Ascending order")
    p_list.set_defaults(func=cmd_list)

    # show
    p_show = subparsers.add_parser("show", help="Show run details")
    p_show.add_argument("run_id", help="Run ID")
    p_show.set_defaults(func=cmd_show)

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate a run")
    p_eval.add_argument("run_id", help="Run ID")
    p_eval.set_defaults(func=cmd_evaluate)

    # compare
    p_compare = subparsers.add_parser("compare", help="Compare runs")
    p_compare.add_argument("baseline", help="Baseline run ID")
    p_compare.add_argument("comparisons", nargs="+", help="Comparison run IDs")
    p_compare.add_argument("--format", choices=["table", "detail"], default="table")
    p_compare.set_defaults(func=cmd_compare)

    # promote
    p_promote = subparsers.add_parser("promote", help="Promote run to version")
    p_promote.add_argument("run_id", help="Run ID to promote")
    p_promote.add_argument("--name", help="Custom version name")
    p_promote.add_argument("--tags", help="Comma-separated tags")
    p_promote.add_argument("--notes", default="", help="Version notes")
    p_promote.add_argument("--alias", help="Create alias for version")
    p_promote.set_defaults(func=cmd_promote)

    # versions
    p_versions = subparsers.add_parser("versions", help="List promoted versions")
    p_versions.add_argument("--experiment", help="Filter by experiment name")
    p_versions.add_argument("--limit", type=int, default=20, help="Max results")
    p_versions.set_defaults(func=cmd_versions)

    # auto-promote
    p_auto = subparsers.add_parser("auto-promote", help="Auto-promote best run")
    p_auto.add_argument("experiment", help="Experiment name")
    p_auto.add_argument("--metric", default="final_val_loss", help="Metric to optimize")
    p_auto.add_argument("--maximize", action="store_true", help="Maximize metric (default: minimize)")
    p_auto.set_defaults(func=cmd_auto_promote)

    # config-hash
    p_hash = subparsers.add_parser("config-hash", help="Compute config hash")
    p_hash.add_argument("config", help="Config file")
    p_hash.set_defaults(func=cmd_config_hash)

    # validate-config
    p_validate = subparsers.add_parser("validate-config", help="Validate config file")
    p_validate.add_argument("config", help="Config file")
    p_validate.set_defaults(func=cmd_validate_config)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
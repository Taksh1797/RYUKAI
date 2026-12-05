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

from src.research.sweep import (
    SweepParam, SweepDefinition,
    create_study, load_study, run_study, cancel_study,
)

from src.research.ablation import (
    create_ablation_study, ablation_defs_from_spec,
)

from src.research.selection import recommend_best_candidate
from src.research.reports import generate_report
from src.research.promotion import (
    prepare_promotion, inspect_promotion, approve_promotion,
)
from src.research.timeline import build_study_timeline
from src.research.checkpoint import CheckpointError, resume_from_checkpoint
from src.research.rsi import RSISpec, create_session, run_rsi_session


def _resolve_study(args) -> Path:
    """Find the study manifest by ID or manifest filename under runs_dir/studies."""
    base = Path(args.runs_dir) / "studies"
    name = args.study if not args.study.endswith(".json") else args.study
    for cand in (name, name + ".json"):
        if (base / cand).exists():
            return base / cand
    print(f"Study not found: {args.study}")
    return None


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
            val_loss = summary.get('final_val_loss')
            print(f"Final val loss: {val_loss:.4f}" if val_loss else "Final val loss: N/A")
            tok_s = summary.get('tokens_per_sec')
            print(f"Tokens/sec: {tok_s:.0f}" if tok_s else "Tokens/sec: N/A")
            total_time = summary.get('total_time_sec')
            print(f"Total time: {total_time:.1f}s" if total_time else "Total time: N/A")

    return 0 if result['status'] == "COMPLETED" else 1


def cmd_resume(args: argparse.Namespace) -> int:
    """Resume training from a validated checkpoint (explicit selection)."""
    try:
        config = ExperimentConfig.from_file(args.config)
    except Exception as e:
        print(f"Config error: {e}")
        return 1
    try:
        result = resume_from_checkpoint(config, args.checkpoint,
                                         runs_dir=args.runs_dir)
    except CheckpointError as e:
        print(f"Resume rejected: {e}")
        return 1
    print(f"Resumed {Path(args.checkpoint).name} "
          f"(from step {result['resumed_from_step']}) -> "
          f"run {result['run_id']}: {result['status']} ({result['run_dir']})")
    return 0 if result["status"] == "COMPLETED" else 1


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


def cmd_study_create(args: argparse.Namespace) -> int:
    """Create a study from a baseline config + sweep definition JSON."""
    baseline = ExperimentConfig.from_file(args.baseline)
    with open(args.sweep) as f:
        spec = json.load(f)
    defn = SweepDefinition(
        name=spec.get("name", "study"),
        baseline=baseline,
        params=[SweepParam(**p) for p in spec.get("params", [])],
        seed=spec.get("seed"),
        selection_strategy=spec.get("selection_strategy", "best_by_val_loss"),
        max_candidates=spec.get("max_candidates"),
        max_runs=spec.get("max_runs"),
        max_total_time_sec=spec.get("max_total_time_sec"),
        max_retries=spec.get("max_retries", 0),
    )
    manifest = create_study(defn, runs_dir=args.runs_dir)
    print(f"Created study: {manifest['study_id']}")
    print(f"Candidates: {len(manifest['candidates'])}")
    print(f"Fingerprint: {manifest['study_fingerprint'][:16]}")
    return 0


def cmd_ablation_create(args: argparse.Namespace) -> int:
    """Create an ablation study from a baseline config + ablations JSON list."""
    try:
        baseline = ExperimentConfig.from_file(args.baseline)
        with open(args.ablations) as f:
            spec = json.load(f)
        defs = ablation_defs_from_spec(spec)
        manifest = create_ablation_study(baseline, defs, runs_dir=args.runs_dir)
    except (ValueError, json.JSONDecodeError, OSError) as e:
        print(f"Cannot create ablation study: {e}")
        return 1
    print(f"Created ablation study: {manifest['study_id']}")
    print(f"Candidates: {len(manifest['candidates'])}")
    print(f"Fingerprint: {manifest['study_fingerprint'][:16]}")
    return 0


def cmd_study_run(args: argparse.Namespace) -> int:
    """Run (or resume/retry) a study sequentially."""
    manifest_path = _resolve_study(args)
    if manifest_path is None:
        return 1
    try:
        m = run_study(str(manifest_path))
    except json.JSONDecodeError as e:
        print(f"Study manifest is corrupt: {manifest_path} ({e})")
        return 1
    print(f"Study {m['study_id']}: {m['status']}")
    for c in m["candidates"]:
        print(f"  {c['candidate_id']}: {c['status']} (run_id={c.get('run_id')})")
    return 0


def cmd_study_inspect(args: argparse.Namespace) -> int:
    """Show study manifest status and candidates."""
    manifest_path = _resolve_study(args)
    if manifest_path is None:
        return 1
    try:
        m = load_study(str(manifest_path))
    except json.JSONDecodeError as e:
        print(f"Study manifest is corrupt: {manifest_path} ({e})")
        return 1
    print(f"Study: {m['study_id']}")
    print(f"Name: {m.get('name')}")
    print(f"Status: {m['status']}")
    print(f"Selection strategy: {m.get('selection_strategy')}")
    for c in m["candidates"]:
        print(f"  {c['candidate_id']}: {c['status']} (run_id={c.get('run_id')})")
    s = m.get("summary")
    if s:
        print(f"Best candidate: {s.get('best_candidate_id')}")
        print(f"Counts: {s.get('counts')}")
    return 0


def cmd_study_cancel(args: argparse.Namespace) -> int:
    """Cancel a study (artifacts preserved; execution blocked)."""
    manifest_path = _resolve_study(args)
    if manifest_path is None:
        return 1
    try:
        m = cancel_study(str(manifest_path))
    except json.JSONDecodeError as e:
        print(f"Study manifest is corrupt: {manifest_path} ({e})")
        return 1
    print(f"Study {m['study_id']} cancelled")
    return 0


def cmd_study_recommend(args: argparse.Namespace) -> int:
    """Rank eligible candidates of a study and recommend one (analysis only)."""
    manifest_path = _resolve_study(args)
    if manifest_path is None:
        return 1
    try:
        r = recommend_best_candidate(str(manifest_path), args.metric,
                                     args.tiebreaker)
    except json.JSONDecodeError as e:
        print(f"Study manifest is corrupt: {manifest_path} ({e})")
        return 1
    except ValueError as e:
        print(str(e))
        return 1
    print(f"Study {Path(manifest_path).stem}: {r['evidence_status']}")
    if r["recommended_candidate_id"] is not None:
        print(f"Recommended: {r['recommended_candidate_id']} "
              f"(run {r['recommended_run_id']}), "
              f"{r['metric']} = {r['recommended_metric_value']}")
    else:
        print(r["selection_explanation"])
    return 0


def cmd_study_report(args: argparse.Namespace) -> int:
    """Generate the JSON + Markdown research report for a study."""
    manifest_path = _resolve_study(args)
    if manifest_path is None:
        return 1
    try:
        out = generate_report(str(manifest_path), args.metric,
                              args.tiebreaker)
    except json.JSONDecodeError as e:
        print(f"Study manifest is corrupt: {manifest_path} ({e})")
        return 1
    except ValueError as e:
        print(str(e))
        return 1
    print(f"Report written: {out['json_path']}")
    print(f"Report written: {out['md_path']}")
    return 0


def cmd_study_promotion_propose(args: argparse.Namespace) -> int:
    """Create a PENDING_APPROVAL promotion proposal for the current
    recommendation of a completed study (analysis + proposal only)."""
    manifest_path = _resolve_study(args)
    if manifest_path is None:
        return 1
    study_id = Path(manifest_path).stem
    try:
        req = prepare_promotion(
            args.runs_dir, study_id, args.candidate, args.metric,
            args.version, versions_dir=args.versions_dir,
            tags=args.tags, notes=args.notes)
    except ValueError as e:
        print(str(e))
        return 1
    print(f"Promotion proposal: {req['approval_id']}")
    print(f"  study {req['study_id']}, candidate {req['candidate_id']} "
          f"(run {req['run_id']})")
    print(f"  {req['metric']} = {req['recommended_metric_value']} "
          f"({req['metric_direction']}), evidence {req['evidence_status']}")
    print(f"  version {req['version_name']!r} -> {args.versions_dir}")
    print(f"Approve with: study promotion-approve {req['approval_id']} "
          f"--confirm-run-id {req['run_id']}")
    return 0


def cmd_study_promotion_inspect(args: argparse.Namespace) -> int:
    """Read-only inspection of a promotion proposal and its issues."""
    try:
        info = inspect_promotion(args.runs_dir, args.approval_id)
    except ValueError as e:
        print(str(e))
        return 1
    req = info["request"]
    print(f"Promotion proposal: {req['approval_id']} "
          f"state={info['state']}")
    print(f"  study {req['study_id']}, candidate {req['candidate_id']} "
          f"(run {req['run_id']}), version {req['version_name']!r}")
    print(f"  {req['metric']} = {req['recommended_metric_value']}")
    if info["issues"]:
        for code in info["issues"]:
            extra = info["issues_detail"].get(code)
            print(f"  issue: {code}" + (f" ({extra})" if extra else ""))
    else:
        print("  no issues")
    return 0


def cmd_study_promotion_approve(args: argparse.Namespace) -> int:
    """Explicitly approve a promotion proposal; promotes after revalidation."""
    try:
        res = approve_promotion(args.runs_dir, args.approval_id,
                                args.confirm_run_id,
                                versions_dir=args.versions_dir)
    except ValueError as e:
        print(str(e))
        return 1
    print(f"Promoted: {res['version_id']} "
          f"({res['promotion_result']['target_path']})")
    print(f"Approval: {args.approval_id}, approved_at {res['approved_at']}")
    return 0


def cmd_study_timeline(args: argparse.Namespace) -> int:
    """Reconstruct this study's chronological event history (read-only)."""
    if _resolve_study(args) is None:
        return 1
    try:
        tl = build_study_timeline(args.runs_dir, args.versions_dir,
                                  args.study)
    except ValueError as e:
        print(str(e))
        return 1
    print(f"Study {tl['study_id']}: {len(tl['events'])} event(s)")
    for ev in tl["events"]:
        ts = ev["timestamp"] or "unknown"
        print(f"  {ts:24s}  {ev['event']:<20s}  {ev['description']}")
        print(f"  source: {ev['source']}")
    for w in tl["warnings"]:
        print(f"  warning: {w}")
    return 0


def _resolve_session(args, session_name: str) -> Path:
    """Find an RSI session file by ID or filename under runs_dir/rsi."""
    base = Path(args.runs_dir) / "rsi"
    for cand in (session_name, session_name + ".json"):
        p = base / cand
        if p.exists():
            return p
    print(f"RSI session not found: {session_name}")
    return None


def cmd_rsi_create(args: argparse.Namespace) -> int:
    """Create a bounded RSI session from a baseline config + spec JSON."""
    try:
        baseline = ExperimentConfig.from_file(args.baseline)
        with open(args.spec) as f:
            spec = json.load(f)
        spec_obj = RSISpec(
            name=spec.get("name", "rsi"),
            baseline=baseline,
            params=[SweepParam(**p) for p in spec.get("params", [])],
            metric=spec.get("metric", "final_val_loss"),
            max_iterations=spec.get("max_iterations", 1),
            max_candidates=spec.get("max_candidates"),
            max_runs=spec.get("max_runs"),
            max_total_time_sec=spec.get("max_total_time_sec"),
            tiebreaker=spec.get("tiebreaker"),
            seed=spec.get("seed"),
            baseline_checkpoint=spec.get("baseline_checkpoint"),
        )
        session = create_session(spec_obj, runs_dir=args.runs_dir)
    except (ValueError, json.JSONDecodeError, OSError) as e:
        print(f"Cannot create RSI session: {e}")
        return 1
    print(f"Created RSI session: {session['session_id']}")
    print(f"Max iterations: {session['max_iterations']}")
    return 0


def cmd_rsi_run(args: argparse.Namespace) -> int:
    """Run or resume an RSI session to a terminal status."""
    p = _resolve_session(args, args.session)
    if p is None:
        return 1
    session = run_rsi_session(str(p))
    print(f"RSI session: {session['session_id']}")
    print(f"Status: {session['status']}")
    for i, it in enumerate(session["iterations"], 1):
        w = it["winner"]
        if w:
            print(f"  iter {i}: winner {w['candidate_id']} "
                  f"({session['metric']}={w['metric_value']})")
        else:
            print(f"  iter {i}: no recommendation")
    if session["best"]:
        b = session["best"]
        print(f"Best: iter {b['iteration']} {b['candidate_id']} "
              f"({session['metric']}={b['metric_value']})")
        print("No automatic promotion: use study promotion-propose / "
              "promotion-approve for the Mark 3.4 approval workflow.")
    return 0


def cmd_rsi_status(args: argparse.Namespace) -> int:
    """Show an RSI session's persisted state (read-only)."""
    p = _resolve_session(args, args.session)
    if p is None:
        return 1
    session = json.loads(p.read_text(encoding="utf-8"))
    print(f"RSI session: {session['session_id']}")
    print(f"Status: {session['status']}")
    for i, it in enumerate(session["iterations"], 1):
        w = it["winner"]
        if w:
            print(f"  iter {i}: winner {w['candidate_id']} "
                  f"({session['metric']}={w['metric_value']}, "
                  f"beats_previous={w['beats_previous']})")
        else:
            print(f"  iter {i}: no recommendation")
    if session["best"]:
        b = session["best"]
        print(f"Best: iter {b['iteration']} {b['candidate_id']} "
              f"({session['metric']}={b['metric_value']})")
    return 0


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

    # resume
    p_res = subparsers.add_parser(
        "resume",
        help="Resume training from a validated checkpoint; a failed resume "
             "creates no fresh run and never modifies the source checkpoint")
    p_res.add_argument("checkpoint", help="Path to the checkpoint .pt to resume from")
    p_res.add_argument("--config", required=True,
                       help="Experiment config JSON (must be compatible with the checkpoint)")
    p_res.set_defaults(func=cmd_resume)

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

    # config-hash
    p_hash = subparsers.add_parser("config-hash", help="Compute config hash")
    p_hash.add_argument("config", help="Config file")
    p_hash.set_defaults(func=cmd_config_hash)

    # validate-config
    p_validate = subparsers.add_parser("validate-config", help="Validate config file")
    p_validate.add_argument("config", help="Config file")
    p_validate.set_defaults(func=cmd_validate_config)

    # study (Mark 3.1: manifest + deterministic sweep executor)
    p_study = subparsers.add_parser("study", help="Create/run/inspect/cancel a study")
    study_sub = p_study.add_subparsers(dest="study_command", help="Study operations")

    p_sc = study_sub.add_parser("create", help="Create a study manifest")
    p_sc.add_argument("--baseline", required=True, help="Baseline config JSON")
    p_sc.add_argument("--sweep", required=True, help="Sweep definition JSON")
    p_sc.set_defaults(func=cmd_study_create)

    p_sac = study_sub.add_parser("ablation-create",
                                 help="Create an ablation study (baseline + explicit ablations)")
    p_sac.add_argument("--baseline", required=True, help="Baseline config JSON")
    p_sac.add_argument("--ablations", required=True, help="Ablation definitions JSON (list)")
    p_sac.set_defaults(func=cmd_ablation_create)

    p_sr = study_sub.add_parser("run", help="Run/resume/retry a study")
    p_sr.add_argument("study", help="Study ID or manifest filename")
    p_sr.set_defaults(func=cmd_study_run)

    p_si = study_sub.add_parser("inspect", help="Show study status")
    p_si.add_argument("study", help="Study ID or manifest filename")
    p_si.set_defaults(func=cmd_study_inspect)

    p_sx = study_sub.add_parser("cancel", help="Cancel a study")
    p_sx.add_argument("study", help="Study ID or manifest filename")
    p_sx.set_defaults(func=cmd_study_cancel)

    p_srec = study_sub.add_parser("recommend",
                                  help="Rank eligible candidates and recommend one (analysis only)")
    p_srec.add_argument("study", help="Study ID or manifest filename")
    p_srec.add_argument("--metric", required=True, help="Supported metric to rank by")
    p_srec.add_argument("--tiebreaker", default=None, help="Optional supported tiebreaker metric")
    p_srec.set_defaults(func=cmd_study_recommend)

    p_srp = study_sub.add_parser("report",
                                 help="Generate the JSON + Markdown research report")
    p_srp.add_argument("study", help="Study ID or manifest filename")
    p_srp.add_argument("--metric", required=True, help="Supported metric to rank by")
    p_srp.add_argument("--tiebreaker", default=None, help="Optional supported tiebreaker metric")
    p_srp.set_defaults(func=cmd_study_report)

    p_spp = study_sub.add_parser("promotion-propose",
                                 help="Create a PENDING_APPROVAL promotion proposal")
    p_spp.add_argument("study", help="Study ID or manifest filename")
    p_spp.add_argument("candidate", help="Candidate ID to propose (must be the current recommendation)")
    p_spp.add_argument("metric", help="Supported metric used for the recommendation")
    p_spp.add_argument("version", help="New version name to register on approval")
    p_spp.add_argument("--tags", nargs="+", default=None, help="Optional version tags")
    p_spp.add_argument("--notes", default="", help="Optional version notes")
    p_spp.set_defaults(func=cmd_study_promotion_propose)

    p_spi = study_sub.add_parser("promotion-inspect",
                                 help="Inspect a promotion proposal and its issues (read-only)")
    p_spi.add_argument("approval_id", help="Approval ID of the proposal")
    p_spi.set_defaults(func=cmd_study_promotion_inspect)

    p_sap = study_sub.add_parser("promotion-approve",
                                 help="Explicitly approve a promotion proposal and promote after revalidation")
    p_sap.add_argument("approval_id", help="Approval ID of the proposal")
    p_sap.add_argument("--confirm-run-id", required=True,
                       help="Run ID that must match the proposal's run")
    p_sap.set_defaults(func=cmd_study_promotion_approve)

    p_stl = study_sub.add_parser(
        "timeline",
        help="Reconstruct the study's chronological event history "
             "(read-only, from durable records only)")
    p_stl.add_argument("study", help="Study ID (e.g. study-abc123)")
    p_stl.set_defaults(func=cmd_study_timeline)

    # rsi (Mark 4.0: bounded recursive self-improvement sessions)
    p_rsi = subparsers.add_parser(
        "rsi", help="Create/run/inspect a bounded RSI session")
    rsi_sub = p_rsi.add_subparsers(dest="rsi_command", help="RSI operations")

    p_rc = rsi_sub.add_parser("create", help="Create a bounded RSI session")
    p_rc.add_argument("--baseline", required=True, help="Baseline config JSON")
    p_rc.add_argument("--spec", required=True,
                      help="RSI spec JSON (params, metric, budgets)")
    p_rc.set_defaults(func=cmd_rsi_create)

    p_rr = rsi_sub.add_parser("run", help="Run or resume an RSI session")
    p_rr.add_argument("session", help="Session ID or file name")
    p_rr.set_defaults(func=cmd_rsi_run)

    p_rs = rsi_sub.add_parser("status", help="Show RSI session state (read-only)")
    p_rs.add_argument("session", help="Session ID or file name")
    p_rs.set_defaults(func=cmd_rsi_status)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    if args.command == "study" and not getattr(args, "study_command", None):
        p_study.print_help()
        return 1

    if args.command == "rsi" and not getattr(args, "rsi_command", None):
        p_rsi.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
"""RYUKAI Mark 2 - Research & Experimentation Platform."""

from src.research.config import (
    ExperimentConfig,
    DatasetConfig,
    ModelConfig,
    TrainingConfig,
    EvaluationConfig,
    create_baseline_config,
)

from src.research.runner import (
    ExperimentRunner,
    run_experiment,
)

from src.research.evaluator import (
    evaluate_experiment,
    evaluate_from_logs,
    compare_runs,
)

from src.research.registry import (
    ExperimentRegistry,
    create_registry,
    RunRecord,
)

from src.research.comparator import (
    compare_runs as compare_runs_fn,
    compare_multiple,
    format_comparison_table,
    generate_comparison_report,
)

from src.research.version_manager import (
    VersionManager,
    create_version_manager,
    VersionRecord,
)

__all__ = [
    "ExperimentConfig",
    "DatasetConfig",
    "ModelConfig",
    "TrainingConfig",
    "EvaluationConfig",
    "create_baseline_config",
    "ExperimentRunner",
    "run_experiment",
    "evaluate_experiment",
    "evaluate_from_logs",
    "compare_runs",
    "ExperimentRegistry",
    "create_registry",
    "RunRecord",
    "compare_multiple",
    "format_comparison_table",
    "generate_comparison_report",
    "VersionManager",
    "create_version_manager",
    "VersionRecord",
]
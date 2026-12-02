"""Experiment configuration for RYUKAI Mark 2."""

import json
import hashlib
import os
from dataclasses import dataclass, asdict, field
from typing import Optional, Dict, Any, List
from pathlib import Path


@dataclass
class DatasetConfig:
    """Dataset configuration."""
    train_path: str
    validation_path: Optional[str] = None

    def __post_init__(self):
        if not self.train_path:
            raise ValueError("train_path is required")
        if not os.path.exists(self.train_path):
            raise ValueError(f"Training data not found: {self.train_path}")
        if self.validation_path and not os.path.exists(self.validation_path):
            raise ValueError(f"Validation data not found: {self.validation_path}")


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    vocab_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    block_size: int = 256
    dropout: float = 0.1
    bias: bool = True

    def __post_init__(self):
        if self.vocab_size != 256:
            raise ValueError("vocab_size must be exactly 256")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_layer < 1:
            raise ValueError("n_layer must be >= 1")
        if self.n_head < 1:
            raise ValueError("n_head must be >= 1")
        if self.block_size < 1:
            raise ValueError("block_size must be >= 1")


@dataclass
class TrainingConfig:
    """Training configuration."""
    max_steps: int = 100
    batch_size: int = 4
    gradient_accumulation: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    num_threads: int = 4
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 25
    save_interval: int = 500
    betas: tuple = (0.9, 0.95)

    def __post_init__(self):
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.gradient_accumulation < 1:
            raise ValueError("gradient_accumulation must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.grad_clip < 0:
            raise ValueError("grad_clip must be >= 0")


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    eval_interval: int = 25
    eval_batches: int = 10

    def __post_init__(self):
        if self.eval_interval < 1:
            raise ValueError("eval_interval must be >= 1")
        if self.eval_batches < 1:
            raise ValueError("eval_batches must be >= 1")


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    schema_version: int = 1
    experiment_name: str = ""
    seed: int = 42
    dataset: DatasetConfig = field(default_factory=lambda: DatasetConfig(train_path=""))
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self):
        if not self.experiment_name:
            raise ValueError("experiment_name is required")
        if self.schema_version != 1:
            raise ValueError("Unsupported schema_version")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExperimentConfig':
        """Create from dictionary."""
        # Validate no unknown keys at top level
        known_keys = {"schema_version", "experiment_name", "seed", "dataset", "model", "training", "evaluation"}
        unknown = set(data.keys()) - known_keys
        if unknown:
            raise ValueError(f"Unknown configuration keys: {unknown}")

        # Build nested configs
        dataset = DatasetConfig(**data["dataset"])
        model = ModelConfig(**data["model"])
        training = TrainingConfig(**data["training"])
        evaluation = EvaluationConfig(**data["evaluation"])

        return cls(
            schema_version=data["schema_version"],
            experiment_name=data["experiment_name"],
            seed=data["seed"],
            dataset=dataset,
            model=model,
            training=training,
            evaluation=evaluation,
        )

    @classmethod
    def from_json(cls, json_str: str) -> 'ExperimentConfig':
        """Create from JSON string."""
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def from_file(cls, path: str) -> 'ExperimentConfig':
        """Load configuration from file."""
        with open(path, 'r') as f:
            return cls.from_json(f.read())

    def config_hash(self) -> str:
        """Compute deterministic hash of the configuration."""
        # Use sorted JSON for deterministic hashing
        json_str = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(json_str.encode()).hexdigest()[:16]

    def dataset_hash(self, path: str) -> str:
        """Compute SHA-256 hash of a dataset file or directory."""
        import hashlib
        from pathlib import Path
        sha256 = hashlib.sha256()
        p = Path(path)
        if p.is_dir():
            # Hash all .txt files in sorted order for determinism
            for file_path in sorted(p.rglob("*.txt")):
                with open(file_path, 'rb') as f:
                    for chunk in iter(lambda: f.read(8192), b''):
                        sha256.update(chunk)
        else:
            with open(path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    sha256.update(chunk)
        return sha256.hexdigest()

    def compatibility_fingerprint(self) -> str:
        """Deterministic fingerprint for comparison compatibility.

        Covers schema_version, seed, model architecture fields, train/val dataset
        hashes, and evaluation protocol (eval_interval, eval_batches).
        Explicitly excludes learning_rate, weight_decay, batch_size,
        gradient_accumulation, max_steps, num_threads, grad_clip, log_interval,
        save_interval, betas.
        """
        h = hashlib.sha256()
        payload = {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "model": {
                "n_layer": self.model.n_layer,
                "n_head": self.model.n_head,
                "n_embd": self.model.n_embd,
                "vocab_size": self.model.vocab_size,
                "block_size": self.model.block_size,
                "dropout": self.model.dropout,
                "bias": self.model.bias,
            },
            "train_dataset": self.dataset_hash(self.dataset.train_path),
            "val_dataset": self.dataset_hash(self.dataset.validation_path) if self.dataset.validation_path else None,
            "eval_protocol": {
                "eval_interval": self.evaluation.eval_interval,
                "eval_batches": self.evaluation.eval_batches,
            },
        }
        json_str = json.dumps(payload, sort_keys=True, separators=(',', ':'))
        h.update(json_str.encode())
        return h.hexdigest()


def create_baseline_config(experiment_name: str = "baseline", train_path: str = "data/train.txt") -> ExperimentConfig:
    """Create a baseline experiment configuration."""
    return ExperimentConfig(
        experiment_name=experiment_name,
        seed=42,
        dataset=DatasetConfig(train_path=train_path, validation_path=None),
        model=ModelConfig(),
        training=TrainingConfig(),
        evaluation=EvaluationConfig(),
    )
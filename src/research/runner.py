"""Experiment runner for RYUKAI Mark 2."""

import os
import sys
import json
import time
import uuid
import torch
import traceback
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import asdict

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src import (
    create_model,
    create_dataloader,
    create_trainer,
    create_tokenizer,
    load_text_files,
)
from src.research.config import ExperimentConfig, ModelConfig, TrainingConfig, EvaluationConfig
from src.research.checkpoint import load_checkpoint_state


def state_sha256(state_dict: Dict[str, torch.Tensor]) -> str:
    """Deterministic hash of a model state dict: for each key in sorted
    order, the key name, a '|' separator and the raw tensor bytes.
    Used to record weight-level provenance (initialized_from)."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(state_dict):
        h.update(k.encode())
        h.update(b"|")
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_commit() -> str:
    """Get current git commit SHA."""
    try:
        import subprocess
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def get_core_file_hashes() -> Dict[str, str]:
    """Get SHA-256 hashes of core source files."""
    import hashlib
    core_files = [
        "src/model.py",
        "src/tokenizer.py",
        "src/dataset.py",
        "src/train.py",
    ]
    hashes = {}
    for rel_path in core_files:
        abs_path = os.path.join(project_root, rel_path)
        if os.path.exists(abs_path):
            sha256 = hashlib.sha256()
            with open(abs_path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    sha256.update(chunk)
            hashes[rel_path] = sha256.hexdigest()[:16]
    return hashes


def get_system_info() -> Dict[str, Any]:
    """Collect system information for reproducibility."""
    import platform
    return {
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }


class ExperimentRunner:
    """Executes a single training experiment."""

    def __init__(self, config: ExperimentConfig, runs_dir: str = "experiments/runs",
                 parent_checkpoint: Optional[str] = None):
        self.config = config
        self.runs_dir = Path(runs_dir)
        self.run_id = str(uuid.uuid4())[:8]
        self.run_dir = self.runs_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Mark 4.1: optional parent checkpoint whose validated model
        # weights this run initializes from (optimizer state is NOT
        # resumed; the run keeps its own step counter and optimizer).
        self.parent_checkpoint = parent_checkpoint

        # Set CPU threads
        torch.set_num_threads(config.training.num_threads)

        self._trainer = None

    def _write_json_atomic(self, path: Path, data: Dict[str, Any]) -> None:
        """Atomically write JSON file."""
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False, suffix='.tmp') as f:
            json.dump(data, f, indent=2)
            temp_path = f.name
        os.replace(temp_path, path)

    def _append_jsonl(self, path: Path, record: Dict[str, Any]) -> None:
        """Append a JSON line to file."""
        with open(path, 'a') as f:
            f.write(json.dumps(record) + '\n')

    def _load_dataset(self, path: str, tokenizer) -> List[int]:
        """Load and tokenize dataset from file or directory."""
        from pathlib import Path
        p = Path(path)
        if p.is_file():
            # Single file
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            # Directory - use existing function
            text = load_text_files(path)
        tokens = tokenizer.encode(text)
        return tokens

    def run(self) -> Dict[str, Any]:
        """Execute the experiment."""
        start_time = time.time()
        status = "RUNNING"
        error = None
        final_val_loss = None
        step = 0
        epoch = 0
        total_samples = 0
        total_tokens = 0
        accumulated_loss = 0.0
        val_loader = None
        trainer = None
        initial_model_state_sha256 = None

        # Write initial metadata
        metadata = {
            "run_id": self.run_id,
            "experiment_name": self.config.experiment_name,
            "status": "CREATED",
            "start_time": start_time,
            "seed": self.config.seed,
            "config_hash": self.config.config_hash(),
            "config": self.config.to_dict(),
            "git_commit": get_git_commit(),
            "core_file_hashes": get_core_file_hashes(),
            "system_info": get_system_info(),
            "torch_threads": torch.get_num_threads(),
            "train_dataset_hash": self.config.dataset_hash(self.config.dataset.train_path),
            "val_dataset_hash": self.config.dataset_hash(self.config.dataset.validation_path) if self.config.dataset.validation_path else None,
        }
        self._write_json_atomic(self.run_dir / "metadata.json", metadata)

        # Create log file
        log_path = self.run_dir / "logs" / "experiment.log"
        log_path.parent.mkdir(exist_ok=True)

        def log(msg: str):
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(log_path, 'a') as f:
                f.write(f"[{timestamp}] {msg}\n")

        log(f"Starting experiment: {self.config.experiment_name}")
        log(f"Run ID: {self.run_id}")
        log(f"Config hash: {self.config.config_hash()}")

        try:
            # Set seed
            set_seed(self.config.seed)

            # Create tokenizer
            log("Creating tokenizer...")
            tokenizer = create_tokenizer([], vocab_size=self.config.model.vocab_size)

            # Load datasets
            log("Loading training data...")
            train_tokens = self._load_dataset(self.config.dataset.train_path, tokenizer)

            val_tokens = []
            if self.config.dataset.validation_path:
                log("Loading validation data...")
                val_tokens = self._load_dataset(self.config.dataset.validation_path, tokenizer)

            log(f"Train tokens: {len(train_tokens)}, Val tokens: {len(val_tokens)}")

            # Validate training data
            min_train = self.config.model.block_size + 1
            if len(train_tokens) < min_train:
                raise ValueError(
                    f"Training data too short: {len(train_tokens)} tokens, "
                    f"need at least {min_train} (context_length + 1)"
                )

            # Validate training config
            if self.config.training.gradient_accumulation != 1:
                raise ValueError(
                    "gradient_accumulation is not supported. "
                    f"Got {self.config.training.gradient_accumulation}, expected 1."
                )

            # Create dataloaders
            log("Creating dataloaders...")
            train_loader = create_dataloader(
                train_tokens,
                context_length=self.config.model.block_size,
                batch_size=self.config.training.batch_size,
                stride=128,
                shuffle=True,
                num_workers=0,
            )

            val_loader = None
            if val_tokens:
                val_loader = create_dataloader(
                    val_tokens,
                    context_length=self.config.model.block_size,
                    batch_size=self.config.training.batch_size,
                    stride=128,
                    shuffle=False,
                    num_workers=0,
                    allow_empty=True,
                )

            # Create model
            log("Creating model...")
            model = create_model(
                vocab_size=self.config.model.vocab_size,
                n_layer=self.config.model.n_layer,
                n_head=self.config.model.n_head,
                n_embd=self.config.model.n_embd,
                block_size=self.config.model.block_size,
                dropout=self.config.model.dropout,
                bias=self.config.model.bias,
            )
            log(f"Model parameters: {model.get_num_params():,}")

            # Mark 4.1: weight carry-forward. Load the parent checkpoint's
            # weights (validated against this run's model architecture)
            # BEFORE any training step. A missing/corrupt/incompatible
            # parent hard-fails this run — never a silent random-init
            # fallback. The optimizer is deliberately NOT resumed: the run
            # trains fresh from the parent's weights under its own config.
            if self.parent_checkpoint:
                log(f"Loading parent checkpoint weights: {self.parent_checkpoint}")
                ckpt_state = load_checkpoint_state(
                    self.parent_checkpoint,
                    expected_model_config=self.config.model)
                model.load_state_dict(ckpt_state["model_state_dict"])
                initial_model_state_sha256 = state_sha256(model.state_dict())

            # Create trainer
            trainer = create_trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                learning_rate=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
                betas=self.config.training.betas,
                grad_clip=self.config.training.grad_clip,
                log_interval=self.config.training.log_interval,
                eval_interval=self.config.training.eval_interval,
                save_interval=self.config.training.save_interval,
                device="cpu",
                output_dir=str(self.run_dir / "checkpoints"),
            )

            # Training loop
            log(f"Starting training for {self.config.training.max_steps} steps...")
            metrics_path = self.run_dir / "metrics.jsonl"

            step = 0
            epoch = 0
            total_samples = 0
            total_tokens = 0
            accumulated_loss = 0.0

            while step < self.config.training.max_steps:
                epoch += 1

                for batch in train_loader:
                    if step >= self.config.training.max_steps:
                        break

                    loss = trainer.train_step(batch)
                    accumulated_loss += loss
                    step += 1
                    total_samples += self.config.training.batch_size
                    total_tokens += self.config.training.batch_size * self.config.model.block_size

                    # Record metrics
                    self._append_jsonl(metrics_path, {
                        "step": step,
                        "epoch": epoch,
                        "loss": loss,
                        "learning_rate": trainer.optimizer.param_groups[0]['lr'],
                        "memory_mb": trainer._get_memory_mb(),
                    })

                    # Logging
                    if step % self.config.training.log_interval == 0:
                        elapsed = time.time() - start_time
                        tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0
                        log(f"Step {step}/{self.config.training.max_steps} | Loss: {loss:.4f} | LR: {trainer.optimizer.param_groups[0]['lr']:.2e} | {tokens_per_sec:.0f} tok/s")

                    # Evaluation
                    if val_loader and step % self.config.training.eval_interval == 0:
                        val_loss = trainer.evaluate(max_batches=self.config.evaluation.eval_batches)
                        log(f"  Validation loss: {val_loss:.4f}")

            # Final evaluation
            final_val_loss = float('inf')
            if val_loader:
                final_val_loss = trainer.evaluate(max_batches=self.config.evaluation.eval_batches)
                log(f"Final validation loss: {final_val_loss:.4f}")

            # Save final checkpoint
            checkpoint_path = self.run_dir / "checkpoint.pt"
            trainer.save_checkpoint(str(checkpoint_path))
            log(f"Checkpoint saved to {checkpoint_path}")

            status = "COMPLETED"

        except Exception as e:
            status = "FAILED"
            error = traceback.format_exc()
            log(f"Experiment failed: {e}")
            log(error)
            # Persist last completed state so an interrupted/failed run can
            # be resumed (atomic write into this run's own dir; never
            # touches any external checkpoint).
            if trainer is not None:
                try:
                    trainer.save_checkpoint(
                        str(self.run_dir / "checkpoint.pt"))
                    log(f"Interruption checkpoint saved to "
                        f"{self.run_dir / 'checkpoint.pt'}")
                except Exception as ce:
                    log(f"Failed to save interruption checkpoint: {ce}")

        finally:
            end_time = time.time()
            total_time = end_time - start_time

            # Compute perplexity
            perplexity = None
            if final_val_loss is not None and final_val_loss != float('inf') and final_val_loss > 0:
                import math
                try:
                    perplexity = math.exp(min(final_val_loss, 20))  # Cap to avoid overflow
                except OverflowError:
                    perplexity = float('inf')

            # Update metadata
            metadata.update({
                "status": status,
                "end_time": end_time,
                "total_time_sec": total_time,
                "total_steps": step,
                "total_samples": total_samples,
                "total_tokens": total_tokens,
                "final_train_loss": accumulated_loss / max(1, step) if step > 0 else None,
                "final_val_loss": final_val_loss if val_loader else None,
                "perplexity": perplexity,
                "error": error,
                "effective_config": {
                    "model_bias": self.config.model.bias,
                    "weight_decay": self.config.training.weight_decay,
                    "grad_clip": self.config.training.grad_clip,
                    "log_interval": self.config.training.log_interval,
                    "eval_interval": self.config.training.eval_interval,
                    "save_interval": self.config.training.save_interval,
                },
            })
            if self.parent_checkpoint:
                metadata["initialized_from"] = {
                    "checkpoint": str(self.parent_checkpoint),
                    "initial_model_state_sha256": initial_model_state_sha256,
                }
            self._write_json_atomic(self.run_dir / "metadata.json", metadata)

            # Write config snapshot
            self._write_json_atomic(self.run_dir / "config.json", self.config.to_dict())

            # Write summary
            summary = {
                "run_id": self.run_id,
                "experiment_name": self.config.experiment_name,
                "status": status,
                "config_hash": self.config.config_hash(),
                "compatibility_fingerprint": self.config.compatibility_fingerprint(),
                "total_time_sec": total_time,
                "total_steps": step,
                "total_samples": total_samples,
                "total_tokens": total_tokens,
                "samples_per_sec": total_samples / total_time if total_time > 0 else 0,
                "tokens_per_sec": total_tokens / total_time if total_time > 0 else 0,
                "final_train_loss": metadata.get("final_train_loss"),
                "final_val_loss": metadata.get("final_val_loss"),
                "perplexity": perplexity,
                "error": error,
            }
            self._write_json_atomic(self.run_dir / "summary.json", summary)

            log(f"Experiment {status}. Total time: {total_time:.1f}s")

        return {"run_id": self.run_id, "status": status, "run_dir": str(self.run_dir)}


def run_experiment(config: ExperimentConfig, runs_dir: str = "experiments/runs") -> Dict[str, Any]:
    """Convenience function to run an experiment."""
    runner = ExperimentRunner(config, runs_dir)
    return runner.run()
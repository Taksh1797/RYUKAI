"""Mark 3.6: safe checkpoint recovery and explicit resume.

`load_checkpoint_state` validates a checkpoint file (existence, structure,
required fields, model compatibility, optimizer/scheduler state) without
ever mutating it. `resume_from_checkpoint` starts a NEW run from a
validated checkpoint: model weights, optimizer state, and step counters
are restored, then training continues up to `config.training.max_steps`.

Limitations (best-effort resume, not bitwise-deterministic):
- RNG and DataLoader shuffle/sampler state are not persisted; a resumed
  run re-seeds and re-iterates the dataloader, so data ordering differs
  from the original run.
- The research trainer has no scheduler object; if a checkpoint carries
  `scheduler_state_dict` it is accepted structurally but not restored.
"""

import json
import os
import shutil
import tempfile
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src import (
    create_model,
    create_dataloader,
    create_trainer,
    create_tokenizer,
    load_text_files,
)
from src.research.config import ExperimentConfig, ModelConfig


class CheckpointError(ValueError):
    """Checkpoint is missing, corrupt, incomplete, or incompatible."""


_REQUIRED = ("model_state_dict", "step", "epoch", "best_val_loss")
_OPTIMIZER_KEYS = ("optimizer_state_dict", "optimizer")  # latter: historical naming
_ARCH_KEYS = ("vocab_size", "n_layer", "n_head", "n_embd", "block_size")


def _load_validated(path: Path) -> dict:
    """Load and structurally validate one checkpoint file (read-only)."""
    if not path.exists():
        raise CheckpointError(f"Checkpoint not found: {path}")
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        raise CheckpointError(f"corrupt checkpoint {path.name}: {e}") from e
    if not isinstance(data, dict):
        raise CheckpointError(
            f"malformed checkpoint {path.name}: expected a state dict, "
            f"got {type(data).__name__}")
    missing = [k for k in _REQUIRED if k not in data]
    if not any(k in data for k in _OPTIMIZER_KEYS):
        missing.append("optimizer_state_dict|optimizer")
    if missing:
        raise CheckpointError(
            f"checkpoint {path.name} missing required field(s): {', '.join(missing)}")
    if not isinstance(data["model_state_dict"], dict):
        raise CheckpointError(
            f"corrupt checkpoint {path.name}: model_state_dict is not a dict")
    opt = data.get("optimizer_state_dict", data.get("optimizer"))
    if not isinstance(opt, dict) or not isinstance(opt.get("state"), dict):
        raise CheckpointError(f"invalid optimizer state in checkpoint {path.name}")
    if "scheduler_state_dict" in data \
            and not isinstance(data["scheduler_state_dict"], dict):
        raise CheckpointError(f"invalid scheduler state in checkpoint {path.name}")
    return data


def _check_model_compatibility(data: dict, expected: Optional[ModelConfig]) -> None:
    if expected is None:
        return
    saved = data.get("model_config")
    if not isinstance(saved, dict):
        raise CheckpointError(
            "checkpoint has no model_config block; "
            "cannot verify model compatibility")
    for key in _ARCH_KEYS:
        if saved.get(key) != getattr(expected, key):
            raise CheckpointError(
                f"checkpoint model_config incompatible with config: "
                f"{key}={saved.get(key)!r} != {getattr(expected, key)!r}")


def load_checkpoint_state(path,
                          expected_model_config: Optional[ModelConfig] = None) -> Dict[str, Any]:
    """Validate a checkpoint and return its recoverable state.

    Never modifies the file. Raises CheckpointError when the checkpoint
    is missing, corrupt, incomplete, or its model_config disagrees with
    `expected_model_config`. `optimizer_state` is the raw optimizer dict
    under either 'optimizer_state_dict' or the historical 'optimizer'
    key; `scheduler_state_dict` is None when the checkpoint does not
    persist scheduler state (the research trainer never does).
    """
    p = Path(path)
    data = _load_validated(p)
    _check_model_compatibility(data, expected_model_config)
    return {
        "model_state_dict": data["model_state_dict"],
        "optimizer_state": data.get("optimizer_state_dict", data.get("optimizer")),
        "step": int(data["step"]),
        "epoch": int(data["epoch"]),
        "best_val_loss": data["best_val_loss"],
        "train_losses": data.get("train_losses", []),
        "val_losses": data.get("val_losses", []),
        "learning_rates": data.get("learning_rates", []),
        "peak_memory_mb": data.get("peak_memory_mb", 0),
        "scheduler_state_dict": data.get("scheduler_state_dict"),
    }


def _load_dataset(path: str, tokenizer) -> List[int]:
    p = Path(path)
    text = p.read_text(encoding="utf-8") if p.is_file() else load_text_files(path)
    return tokenizer.encode(text)


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump(data, f, indent=2)
        tmp = f.name
    os.replace(tmp, path)


def resume_from_checkpoint(config: ExperimentConfig, checkpoint_path,
                           runs_dir: str = "experiments/runs") -> Dict[str, Any]:
    """Resume training from an explicitly selected checkpoint.

    The checkpoint is validated FIRST: on any failure CheckpointError is
    raised, nothing is created under runs_dir, the source checkpoint is
    untouched, and no fresh run is ever started. On success a new run
    directory is created (the source run is never modified) whose
    metadata records `resumed_from` provenance, and training continues
    from the checkpoint's step up to config.training.max_steps.
    """
    ckpt = Path(checkpoint_path)
    state = load_checkpoint_state(ckpt, expected_model_config=config.model)

    # Restore into fresh objects; the source checkpoint is never touched.
    tokenizer = create_tokenizer([], vocab_size=config.model.vocab_size)
    train_tokens = _load_dataset(config.dataset.train_path, tokenizer)
    val_tokens = []
    if config.dataset.validation_path:
        val_tokens = _load_dataset(config.dataset.validation_path, tokenizer)
    train_loader = create_dataloader(
        train_tokens, context_length=config.model.block_size,
        batch_size=config.training.batch_size, stride=128,
        shuffle=True, num_workers=0)
    val_loader = None
    if val_tokens:
        val_loader = create_dataloader(
            val_tokens, context_length=config.model.block_size,
            batch_size=config.training.batch_size, stride=128,
            shuffle=False, num_workers=0, allow_empty=True)

    model = create_model(
        vocab_size=config.model.vocab_size,
        n_layer=config.model.n_layer,
        n_head=config.model.n_head,
        n_embd=config.model.n_embd,
        block_size=config.model.block_size,
        dropout=config.model.dropout,
        bias=config.model.bias,
    )
    model.load_state_dict(state["model_state_dict"])

    # New run record, created only after validation succeeded.
    run_id = str(uuid.uuid4())[:8]
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    trainer = create_trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=config.training.betas,
        grad_clip=config.training.grad_clip,
        log_interval=config.training.log_interval,
        eval_interval=config.training.eval_interval,
        save_interval=config.training.save_interval,
        device="cpu",
        output_dir=str(run_dir / "checkpoints"),
    )
    try:
        trainer.optimizer.load_state_dict(state["optimizer_state"])
    except Exception as e:
        # Structurally valid but incompatible optimizer state (e.g. no
        # 'param_groups' key or a group-count mismatch): no partial run
        # directory may survive, and the CLI must see a CheckpointError,
        # not a raw traceback. The source checkpoint is never touched.
        shutil.rmtree(run_dir, ignore_errors=True)
        raise CheckpointError(
            f"incompatible optimizer state in checkpoint {ckpt.name}: "
            f"{type(e).__name__}: {e}") from e
    trainer.step = state["step"]
    trainer.epoch = state["epoch"]
    trainer.best_val_loss = state["best_val_loss"]
    trainer.train_losses = list(state["train_losses"])
    trainer.val_losses = list(state["val_losses"])
    trainer.learning_rates = list(state["learning_rates"])
    # Note: scheduler state, if present in the checkpoint, is NOT
    # restored -- the research trainer has no scheduler object.

    torch.set_num_threads(config.training.num_threads)

    status = "COMPLETED"
    error = None
    step = state["step"]
    total_samples = 0
    total_tokens = 0
    accumulated_loss = 0.0
    final_val_loss = None
    start_time = time.time()
    resumed_from = {"checkpoint": str(ckpt), "step": state["step"]}

    try:
        metrics_path = run_dir / "metrics.jsonl"
        while step < config.training.max_steps:
            for batch in train_loader:
                if step >= config.training.max_steps:
                    break
                loss = trainer.train_step(batch)
                accumulated_loss += loss
                step += 1
                total_samples += config.training.batch_size
                total_tokens += config.training.batch_size * config.model.block_size
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(
                        {"step": step, "loss": loss,
                         "learning_rate": trainer.optimizer.param_groups[0]["lr"]}) + "\n")
                if step % config.training.save_interval == 0:
                    trainer.save_checkpoint(str(run_dir / "checkpoint.pt"))
        final_val_loss = float("inf")
        if val_loader:
            final_val_loss = trainer.evaluate(
                max_batches=config.evaluation.eval_batches)
        trainer.save_checkpoint(str(run_dir / "checkpoint.pt"))
    except Exception:
        status = "FAILED"
        error = traceback.format_exc()
        # The partial run record keeps whatever state was last persisted,
        # so the attempt can be retried without touching the source checkpoint.

    end_time = time.time()
    metadata = {
        "run_id": run_id,
        "experiment_name": config.experiment_name,
        "status": status,
        "start_time": start_time,
        "end_time": end_time,
        "total_time_sec": end_time - start_time,
        "seed": config.seed,
        "config_hash": config.config_hash(),
        "config": config.to_dict(),
        "total_steps": step,
        "total_samples": total_samples,
        "total_tokens": total_tokens,
        "final_train_loss": accumulated_loss / max(1, step) if step > 0 else None,
        "final_val_loss": final_val_loss if val_loader else None,
        "error": error,
        "resumed_from": resumed_from,
    }
    _atomic_write_json(run_dir / "metadata.json", metadata)
    _atomic_write_json(run_dir / "summary.json", {
        "run_id": run_id,
        "experiment_name": config.experiment_name,
        "status": status,
        "config_hash": config.config_hash(),
        "compatibility_fingerprint": config.compatibility_fingerprint(),
        "total_time_sec": end_time - start_time,
        "total_steps": step,
        "final_val_loss": metadata["final_val_loss"],
        "error": error,
        "resumed_from": resumed_from,
    })

    return {
        "run_id": run_id,
        "status": status,
        "run_dir": str(run_dir),
        "resumed_from": str(ckpt),
        "resumed_from_step": state["step"],
    }

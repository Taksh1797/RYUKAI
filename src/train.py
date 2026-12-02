"""Training loop for RYUKAI."""

import os
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, List
from pathlib import Path


class Trainer:
    """Minimal trainer for GPT model."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.1,
        betas: tuple = (0.9, 0.95),
        device: str = "cpu",
        grad_clip: float = 1.0,
        log_interval: int = 10,
        eval_interval: int = 100,
        save_interval: int = 500,
        output_dir: str = "checkpoints",
    ):
        # Validate training DataLoader produces at least one batch
        # Checking dataset length alone is insufficient when drop_last=True
        num_batches = len(train_loader)
        if num_batches == 0:
            raise ValueError(
                "Training DataLoader produces zero batches. "
                f"Dataset length: {len(train_loader.dataset)}, "
                f"batch_size: {train_loader.batch_size}, "
                f"drop_last: {getattr(train_loader, 'drop_last', False)}. "
                "Ensure your data has enough tokens for at least one batch."
            )

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.grad_clip = grad_clip
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Move model to device
        self.model.to(device)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
        )

        # Learning rate scheduler (cosine with warmup)
        self.scheduler = None

        # Training state
        self.step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.learning_rates: List[float] = []

        # Memory tracking
        self.peak_memory_mb = 0

    def _get_memory_mb(self) -> float:
        """Get current process memory in MB."""
        import os
        try:
            # Try Linux first
            with open(f'/proc/{os.getpid()}/statm', 'r') as f:
                pages = int(f.read().split()[0])
                return (pages * 4096) / (1024 * 1024)
        except Exception:
            try:
                # Try macOS
                import resource
                usage = resource.getrusage(resource.RUSAGE_SELF)
                return usage.ru_maxrss / 1024
            except Exception:
                try:
                    # Windows via psutil if available
                    import psutil
                    process = psutil.Process(os.getpid())
                    return process.memory_info().rss / (1024 * 1024)
                except Exception:
                    # Fallback: return 0
                    return 0.0

    def _update_peak_memory(self) -> None:
        """Update peak memory usage."""
        current = self._get_memory_mb()
        self.peak_memory_mb = max(self.peak_memory_mb, current)

    def train_step(self, batch: Dict) -> float:
        """Single training step."""
        self.model.train()

        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)

        # Forward pass
        logits, loss = self.model(input_ids, labels)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

        self.optimizer.step()

        self.step += 1

        if self.scheduler:
            self.scheduler.step()

        # Update peak memory
        self._update_peak_memory()

        return loss.item()

    @torch.no_grad()
    def evaluate(self, max_batches: Optional[int] = None) -> float:
        """Evaluate on validation set.

        Args:
            max_batches: If given, evaluate at most this many batches (used by
                EvaluationConfig.eval_batches). Pass None for unlimited.
        """
        if self.val_loader is None:
            return float('inf')

        num_val_batches = len(self.val_loader)
        if num_val_batches == 0:
            return float('inf')

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            _, loss = self.model(input_ids, labels)
            total_loss += loss.item()
            num_batches += 1
            if max_batches is not None and num_batches >= max_batches:
                break

        return total_loss / max(1, num_batches)

    def save_checkpoint(self, path: str, is_best: bool = False) -> None:
        """Save model checkpoint (atomic write via temp file + rename)."""
        import tempfile as _tempfile
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "step": self.step,
            "epoch": self.epoch,
            "best_val_loss": self.best_val_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "learning_rates": self.learning_rates,
            "peak_memory_mb": self.peak_memory_mb,
            "model_config": {
                "vocab_size": self.model.vocab_size,
                "n_layer": self.model.n_layer,
                "n_head": self.model.n_head,
                "n_embd": self.model.n_embd,
                "block_size": self.model.block_size,
            },
        }

        if self.scheduler:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        # Atomic write: save to temp file in same dir, then rename
        dir_name = os.path.dirname(os.path.abspath(path))
        fd, tmp_path = _tempfile.mkstemp(suffix='.pt', dir=dir_name)
        try:
            with os.fdopen(fd, 'wb') as f:
                torch.save(checkpoint, f)
            os.replace(tmp_path, path)  # atomic on POSIX and Windows
        except Exception:
            # Clean up temp file on failure
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        if is_best:
            best_path = self.output_dir / "best_model.pt"
            self.save_checkpoint(str(best_path), is_best=False)  # recursive, no double-is_best

    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.step = checkpoint["step"]
        self.epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.train_losses = checkpoint.get("train_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])
        self.learning_rates = checkpoint.get("learning_rates", [])
        self.peak_memory_mb = checkpoint.get("peak_memory_mb", 0)

        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    def train(self, max_steps: int) -> Dict:
        """Main training loop."""
        print(f"Starting training for {max_steps} steps on {self.device}")
        print(f"Model parameters: {self.model.get_num_params():,}")
        print(f"Peak memory tracking enabled")

        start_time = time.time()
        self._update_peak_memory()

        while self.step < max_steps:
            self.epoch += 1

            for batch in self.train_loader:
                if self.step >= max_steps:
                    break

                # Training step
                loss = self.train_step(batch)
                self.train_losses.append(loss)
                self.learning_rates.append(self.optimizer.param_groups[0]['lr'])
                # self.step is incremented inside train_step()

                # Update peak memory
                self._update_peak_memory()

                # Logging
                if self.step % self.log_interval == 0:
                    elapsed = time.time() - start_time
                    tokens_per_sec = (self.step * self.train_loader.batch_size *
                                     self.train_loader.dataset.context_length) / elapsed
                    print(f"Step {self.step}/{max_steps} | "
                          f"Loss: {loss:.4f} | "
                          f"LR: {self.optimizer.param_groups[0]['lr']:.2e} | "
                          f"Mem: {self._get_memory_mb():.0f}MB | "
                          f"Peak: {self.peak_memory_mb:.0f}MB | "
                          f"{tokens_per_sec:.0f} tok/s")

                # Evaluation
                if self.step % self.eval_interval == 0 and self.val_loader:
                    val_loss = self.evaluate()
                    self.val_losses.append(val_loss)
                    print(f"  Validation loss: {val_loss:.4f}")

                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint(
                            str(self.output_dir / f"step_{self.step}.pt"),
                            is_best=True
                        )

                # Checkpoint saving
                if self.step % self.save_interval == 0:
                    self.save_checkpoint(str(self.output_dir / f"step_{self.step}.pt"))

        # Final checkpoint
        self.save_checkpoint(str(self.output_dir / f"final_step_{self.step}.pt"))

        total_time = time.time() - start_time
        print(f"\nTraining complete!")
        print(f"Total time: {total_time:.1f}s")
        print(f"Peak memory: {self.peak_memory_mb:.0f}MB")
        print(f"Best validation loss: {self.best_val_loss:.4f}")

        return {
            "total_steps": self.step,
            "total_time": total_time,
            "peak_memory_mb": self.peak_memory_mb,
            "best_val_loss": self.best_val_loss,
            "final_train_loss": self.train_losses[-1] if self.train_losses else 0,
        }


def create_trainer(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    learning_rate: float = 3e-4,
    device: str = "cpu",
    output_dir: str = "checkpoints",
    weight_decay: float = 0.1,
    betas: tuple = (0.9, 0.95),
    grad_clip: float = 1.0,
    log_interval: int = 10,
    eval_interval: int = 25,
    save_interval: int = 500,
) -> Trainer:
    """Create a trainer with default settings."""
    return Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
        device=device,
        output_dir=output_dir,
        weight_decay=weight_decay,
        betas=betas,
        grad_clip=grad_clip,
        log_interval=log_interval,
        eval_interval=eval_interval,
        save_interval=save_interval,
    )
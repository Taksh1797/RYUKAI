"""Experiment registry for RYUKAI Mark 2 - filesystem-based storage."""

import os
import json
import shutil
import uuid
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class RunRecord:
    """Single experiment run record."""
    run_id: str
    experiment_name: str
    config_hash: str
    status: str
    created_at: float
    completed_at: Optional[float]
    total_time_sec: Optional[float]
    total_steps: Optional[int]
    final_val_loss: Optional[float]
    final_train_loss: Optional[float]
    perplexity: Optional[float]
    tokens_per_sec: Optional[float]
    samples_per_sec: Optional[float]
    total_samples: Optional[int]
    total_tokens: Optional[int]
    run_dir: str
    tags: List[str] = None
    notes: str = ""
    promoted_version: Optional[str] = None

    def __post_init__(self):
        if self.tags is None:
            self.tags = []


class ExperimentRegistry:
    """Filesystem-based experiment registry."""

    def __init__(self, runs_dir: str = "experiments/runs"):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.runs_dir / "registry_index.json"
        self._index = self._load_index()

    def _load_index(self) -> Dict[str, Any]:
        """Load registry index from disk."""
        if self.index_path.exists():
            try:
                with open(self.index_path, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {"runs": {}, "experiments": {}}

    def _save_index(self) -> None:
        """Atomically save registry index."""
        import tempfile
        with tempfile.NamedTemporaryFile(
            mode='w', dir=self.index_path.parent, delete=False, suffix='.tmp'
        ) as f:
            json.dump(self._index, f, indent=2)
            temp_path = f.name
        os.replace(temp_path, self.index_path)

    def register_run(self, run_dir: Union[str, Path]) -> RunRecord:
        """
        Register a completed run by scanning its directory.

        Args:
            run_dir: Path to run directory

        Returns:
            RunRecord with extracted metadata
        """
        run_path = Path(run_dir)
        if not run_path.exists():
            raise ValueError(f"Run directory not found: {run_dir}")

        run_id = run_path.name

        # Read metadata.json
        metadata_path = run_path / "metadata.json"
        summary_path = run_path / "summary.json"

        metadata = {}
        summary = {}

        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

        if summary_path.exists():
            with open(summary_path, 'r') as f:
                summary = json.load(f)

        # Build record
        record = RunRecord(
            run_id=run_id,
            experiment_name=metadata.get("experiment_name", "unknown"),
            config_hash=metadata.get("config_hash", "unknown"),
            status=metadata.get("status", "UNKNOWN"),
            created_at=metadata.get("start_time", 0),
            completed_at=metadata.get("end_time"),
            total_time_sec=metadata.get("total_time_sec"),
            total_steps=metadata.get("total_steps"),
            final_val_loss=metadata.get("final_val_loss") if metadata.get("final_val_loss") is not None else summary.get("final_val_loss"),
            final_train_loss=metadata.get("final_train_loss") if metadata.get("final_train_loss") is not None else summary.get("final_train_loss"),
            perplexity=metadata.get("perplexity") if metadata.get("perplexity") is not None else summary.get("perplexity"),
            tokens_per_sec=summary.get("tokens_per_sec"),
            samples_per_sec=summary.get("samples_per_sec"),
            total_samples=summary.get("total_samples"),
            total_tokens=summary.get("total_tokens"),
            run_dir=str(run_path),
            tags=[],
            notes="",
        )

        # Update index
        self._index["runs"][run_id] = asdict(record)

        # Group by experiment name
        exp_name = record.experiment_name
        if exp_name not in self._index["experiments"]:
            self._index["experiments"][exp_name] = []
        if run_id not in self._index["experiments"][exp_name]:
            self._index["experiments"][exp_name].append(run_id)

        self._save_index()
        return record

    def get_run(self, run_id: str) -> Optional[RunRecord]:
        """Get run record by ID."""
        if run_id in self._index["runs"]:
            return RunRecord(**self._index["runs"][run_id])
        return None

    def list_runs(
        self,
        experiment_name: Optional[str] = None,
        status: Optional[str] = None,
        tags: Optional[List[str]] = None,
        limit: Optional[int] = None,
        sort_by: str = "created_at",
        ascending: bool = False,
    ) -> List[RunRecord]:
        """
        List runs with optional filtering.

        Args:
            experiment_name: Filter by experiment name
            status: Filter by status (COMPLETED, FAILED, RUNNING)
            tags: Filter by tags (all must match)
            limit: Maximum number of results
            sort_by: Field to sort by (created_at, completed_at, final_val_loss, etc.)
            ascending: Sort order

        Returns:
            List of RunRecords
        """
        runs = []

        for run_id, data in self._index["runs"].items():
            record = RunRecord(**data)

            # Apply filters
            if experiment_name and record.experiment_name != experiment_name:
                continue
            if status and record.status != status:
                continue
            if tags:
                if not all(tag in record.tags for tag in tags):
                    continue

            runs.append(record)

        # Sort
        def sort_key(r):
            val = getattr(r, sort_by, 0)
            return val if val is not None else (float('-inf') if ascending else float('inf'))

        runs.sort(key=sort_key, reverse=not ascending)

        if limit:
            runs = runs[:limit]

        return runs

    def list_experiments(self) -> List[str]:
        """List all experiment names."""
        return sorted(self._index["experiments"].keys())

    def get_experiment_runs(self, experiment_name: str) -> List[RunRecord]:
        """Get all runs for an experiment."""
        run_ids = self._index["experiments"].get(experiment_name, [])
        return [self.get_run(rid) for rid in run_ids if self.get_run(rid)]

    def update_run(self, run_id: str, **updates) -> bool:
        """Update run record fields."""
        if run_id not in self._index["runs"]:
            return False

        record = self._index["runs"][run_id]
        for key, value in updates.items():
            if key in record:
                record[key] = value

        self._save_index()
        return True

    def add_tags(self, run_id: str, tags: List[str]) -> bool:
        """Add tags to a run."""
        if run_id not in self._index["runs"]:
            return False

        record = self._index["runs"][run_id]
        existing = set(record.get("tags", []))
        existing.update(tags)
        record["tags"] = list(existing)

        self._save_index()
        return True

    def set_notes(self, run_id: str, notes: str) -> bool:
        """Set notes for a run."""
        if run_id not in self._index["runs"]:
            return False

        self._index["runs"][run_id]["notes"] = notes
        self._save_index()
        return True

    def delete_run(self, run_id: str, delete_files: bool = False) -> bool:
        """
        Delete a run from registry.

        Args:
            run_id: Run ID to delete
            delete_files: Also delete run directory files

        Returns:
            True if deleted
        """
        if run_id not in self._index["runs"]:
            return False

        # Remove from index
        run_data = self._index["runs"].pop(run_id)

        # Remove from experiment grouping
        exp_name = run_data.get("experiment_name")
        if exp_name and exp_name in self._index["experiments"]:
            if run_id in self._index["experiments"][exp_name]:
                self._index["experiments"][exp_name].remove(run_id)

        self._save_index()

        # Optionally delete files
        if delete_files:
            run_dir = Path(run_data.get("run_dir", ""))
            if run_dir.exists():
                shutil.rmtree(run_dir, ignore_errors=True)

        return True

    def get_best_run(
        self,
        experiment_name: str,
        metric: str = "final_val_loss",
        minimize: bool = True,
    ) -> Optional[RunRecord]:
        """Get best run for an experiment by metric."""
        runs = self.get_experiment_runs(experiment_name)
        completed = [r for r in runs if r.status == "COMPLETED" and getattr(r, metric) is not None]

        if not completed:
            return None

        completed.sort(key=lambda r: getattr(r, metric), reverse=not minimize)
        return completed[0]

    def export_index(self, path: str) -> None:
        """Export registry index to JSON file."""
        with open(path, 'w') as f:
            json.dump(self._index, f, indent=2)

    def scan_all(self) -> int:
        """Scan all run directories and register any missing ones."""
        count = 0
        for run_dir in self.runs_dir.iterdir():
            if run_dir.is_dir() and run_dir.name != "registry_index.json":
                if run_dir.name not in self._index["runs"]:
                    try:
                        self.register_run(run_dir)
                        count += 1
                    except Exception:
                        pass
        return count


def create_registry(runs_dir: str = "experiments/runs") -> ExperimentRegistry:
    """Create and initialize registry."""
    return ExperimentRegistry(runs_dir)
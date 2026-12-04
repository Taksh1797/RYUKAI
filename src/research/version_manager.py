"""Version manager for RYUKAI Mark 2 - checkpoint promotion and versioning."""

import hashlib
import os
import json
import re
import shutil
import uuid
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

try:
    import torch
except ImportError:
    torch = None  # type: ignore
from dataclasses import dataclass, asdict
from datetime import datetime


def _safe_remove(path: Path) -> None:
    """Recursively remove a directory if it exists; swallow errors."""
    try:
        if path.exists():
            shutil.rmtree(path)
    except Exception:
        pass


def _sha256_file(path: Path) -> str:
    """Chunked SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# A version ID must stay a single path component inside versions_dir.
_UNSAFE_VERSION_NAME = re.compile(r"[\\/:*?<>|]")


def _validate_version_name(version_id: str) -> None:
    """Reject empty, traversal or separator-bearing version names."""
    if not isinstance(version_id, str) or not version_id.strip():
        raise ValueError(f"Unsafe version name {version_id!r}: must be non-empty")
    if version_id in (".", ".."):
        raise ValueError(f"Unsafe version name {version_id!r}: path component")
    if _UNSAFE_VERSION_NAME.search(version_id):
        raise ValueError(
            f"Unsafe version name {version_id!r}: must be a single path-safe "
            "component (no \\/:*?<>| or drive specifiers)")


@dataclass
class VersionRecord:
    """A promoted model version."""
    version_id: str
    run_id: str
    experiment_name: str
    config_hash: str
    promoted_at: float
    promoted_by: str  # "auto" or "manual"
    final_val_loss: float
    final_train_loss: Optional[float]
    perplexity: Optional[float]
    tokens_per_sec: float
    total_steps: int
    source_checkpoint: str
    target_path: str
    tags: List[str] = None
    notes: str = ""
    # Mark 3.4 optional provenance; legacy index entries load with None
    approval_id: Optional[str] = None
    study_id: Optional[str] = None
    candidate_id: Optional[str] = None
    metric: Optional[str] = None
    metric_value: Optional[float] = None
    checkpoint_sha256: Optional[str] = None
    registry_sync_error: Optional[str] = None

    def __post_init__(self):
        if self.tags is None:
            self.tags = []


class VersionManager:
    """Manages promoted model versions from experiment runs."""

    def __init__(self, versions_dir: str = "experiments/versions", registry=None):
        self.versions_dir = Path(versions_dir)
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.registry = registry
        self.index_path = self.versions_dir / "versions_index.json"
        self._index = self._load_index()

    def _load_index(self) -> Dict[str, Any]:
        """Load the versions index from disk, failing closed on a corrupt
        or invalid file: the file is preserved for manual inspection and
        never silently replaced with an empty index."""
        if self.index_path.exists():
            try:
                with open(self.index_path, 'r') as f:
                    data = json.load(f)
            except Exception as e:
                raise ValueError(
                    f"Corrupt versions index {self.index_path}: {e}; the "
                    "file was preserved for manual inspection")
            if not isinstance(data, dict) or \
                    "versions" not in data or "aliases" not in data:
                raise ValueError(
                    f"Invalid versions index {self.index_path}: missing "
                    "'versions'/'aliases' keys; preserved for manual "
                    "inspection")
            return data
        return {"versions": {}, "aliases": {}}

    def _save_index(self) -> None:
        """Atomically save versions index."""
        import tempfile
        with tempfile.NamedTemporaryFile(
            mode='w', dir=self.index_path.parent, delete=False, suffix='.tmp'
        ) as f:
            json.dump(self._index, f, indent=2)
            temp_path = f.name
        os.replace(temp_path, self.index_path)

    def promote(
        self,
        run_dir: Union[str, Path],
        version_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        notes: str = "",
        promoted_by: str = "manual",
        approval_id: Optional[str] = None,
        study_id: Optional[str] = None,
        candidate_id: Optional[str] = None,
        metric: Optional[str] = None,
        metric_value: Optional[float] = None,
        checkpoint_sha256: Optional[str] = None,
    ) -> VersionRecord:
        """
        Promote a run's checkpoint to a version.

        Args:
            run_dir: Path to run directory
            version_name: Optional custom version name (defaults to UUID)
            tags: Optional tags
            notes: Optional notes
            promoted_by: "auto" or "manual"; only exactly "manual" is
                accepted for new writes (legacy "auto" records remain
                readable)
            approval_id/study_id/candidate_id/metric/metric_value/
                checkpoint_sha256: optional provenance, recorded in the
                version when supplied

        Returns:
            VersionRecord of the promoted version
        """
        if promoted_by != "manual":
            raise ValueError(
                f"promoted_by must be exactly 'manual' for new writes "
                f"(got {promoted_by!r}); automatic promotion is rejected "
                "for new writes (legacy 'auto' records remain readable); "
                "use the approval-gated manual workflow")
        run_path = Path(run_dir)
        if not run_path.exists():
            raise ValueError(f"Run directory not found: {run_dir}")

        run_id = run_path.name

        # Read metadata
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

        # Verify run completed successfully
        status = metadata.get("status", "UNKNOWN")
        if status != "COMPLETED":
            raise ValueError(f"Cannot promote run with status: {status}")

        # Safety guard: val_loss must be finite
        val_loss = metadata.get("final_val_loss")
        if val_loss is None or not (isinstance(val_loss, (int, float)) and val_loss == val_loss and abs(val_loss) < float('inf')):
            raise ValueError(f"Run has no valid final_val_loss (got {val_loss!r}); cannot promote")

        # Get checkpoint — pre-validate before any filesystem mutations
        source_checkpoint = run_path / "checkpoint.pt"
        if not source_checkpoint.exists():
            raise ValueError(f"Checkpoint not found: {source_checkpoint}")
        required_keys = {"model_state_dict"}  # optimizer/optimizer_state_dict both accepted
        if torch is not None:
            try:
                pre_load = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
            except Exception as exc:
                raise ValueError(f"Corrupt checkpoint at {source_checkpoint}: {exc}") from exc
            state = pre_load if isinstance(pre_load, dict) else getattr(pre_load, "__dict__", {})
            # Require model_state_dict plus at least one optimizer variant
            has_optimizer = bool(set(state.keys()) & {"optimizer", "optimizer_state_dict"})
            if "model_state_dict" not in state or not has_optimizer:
                raise ValueError(
                    f"Checkpoint missing required keys; has {list(state.keys())}"
                )

        # Create version ID (empty string is an invalid name, not "no name")
        if version_name is not None:
            _validate_version_name(version_name)
            version_id = version_name
        else:
            version_id = f"v-{run_id}-{str(uuid.uuid4())[:8]}"

        # Check for duplicate
        if version_id in self._index["versions"]:
            raise ValueError(f"Version already exists: {version_id}")

        # Create version directory and perform the copy + write dance
        version_dir = self.versions_dir / version_id
        # Digest the source BEFORE any filesystem mutation; a supplied
        # expected digest must match it (race protection).
        source_sha = _sha256_file(source_checkpoint)
        if checkpoint_sha256 is not None and checkpoint_sha256 != source_sha:
            raise ValueError(
                "Expected checkpoint SHA-256 mismatch; the source "
                "checkpoint changed since the proposal was validated. "
                "Create a new proposal.")
        # A directory with no index entry is a crash leftover; never
        # overwrite it, report it for safe recovery.
        if version_dir.exists():
            raise ValueError(
                f"Orphaned or partial version directory {version_id!r} "
                "exists without an index entry; not overwriting it. "
                "Inspect it for safe recovery before retrying.")
        version_dir.mkdir(parents=True, exist_ok=True)

        target_checkpoint = version_dir / "checkpoint.pt"
        try:
            shutil.copy2(source_checkpoint, target_checkpoint)
            if _sha256_file(target_checkpoint) != source_sha:
                raise RuntimeError(
                    "Checkpoint integrity check failed: SHA-256 mismatch "
                    "after copy")
            # Post-verify copy integrity
            if torch is not None:
                post_load = torch.load(target_checkpoint, map_location="cpu", weights_only=False)
                ps = post_load if isinstance(post_load, dict) else getattr(post_load, "__dict__", {})
                missing_post = required_keys - set(ps.keys())
                if missing_post:
                    raise RuntimeError(
                        f"Verified checkpoint after copy missing keys {missing_post}"
                    )
        except Exception:
            # Rollback: remove the version dir on any copy/write failure
            # so no partial registration remains in the index
            _safe_remove(version_dir)
            raise

        # Copy metadata as version metadata
        version_metadata = {
            "version_id": version_id,
            "source_run_id": run_id,
            "source_experiment": metadata.get("experiment_name"),
            "source_config_hash": metadata.get("config_hash"),
            "promoted_at": time.time(),
            "promoted_by": promoted_by,
            "final_val_loss": metadata.get("final_val_loss"),
            "final_train_loss": metadata.get("final_train_loss"),
            "perplexity": metadata.get("perplexity"),
            "tokens_per_sec": summary.get("tokens_per_sec"),
            "total_steps": metadata.get("total_steps"),
            "tags": tags or [],
            "notes": notes,
            "approval_id": approval_id,
            "study_id": study_id,
            "candidate_id": candidate_id,
            "metric": metric,
            "metric_value": metric_value,
            "checkpoint_sha256": source_sha,
        }

        # Save version metadata (inside try so it also rolls back on failure)
        try:
            with open(version_dir / "version.json", 'w') as f:
                json.dump(version_metadata, f, indent=2)
        except Exception:
            _safe_remove(version_dir)
            raise

        # Copy config if exists (guarded: a failure must not leave a
        # partially written version directory behind)
        if (run_path / "config.json").exists():
            try:
                shutil.copy2(run_path / "config.json", version_dir / "config.json")
            except Exception:
                _safe_remove(version_dir)
                raise

        # Create record
        record = VersionRecord(
            version_id=version_id,
            run_id=run_id,
            experiment_name=metadata.get("experiment_name", "unknown"),
            config_hash=metadata.get("config_hash", "unknown"),
            promoted_at=version_metadata["promoted_at"],
            promoted_by=promoted_by,
            final_val_loss=metadata.get("final_val_loss", float('inf')),
            final_train_loss=metadata.get("final_train_loss"),
            perplexity=metadata.get("perplexity"),
            tokens_per_sec=summary.get("tokens_per_sec", 0.0),
            total_steps=metadata.get("total_steps", 0),
            source_checkpoint=str(source_checkpoint),
            target_path=str(target_checkpoint),
            tags=tags or [],
            notes=notes,
            approval_id=approval_id,
            study_id=study_id,
            candidate_id=candidate_id,
            metric=metric,
            metric_value=metric_value,
            checkpoint_sha256=source_sha,
        )

        # Update index atomically inside a rollback guard
        try:
            self._index["versions"][version_id] = asdict(record)
            self._save_index()
        except Exception:
            # in-memory rollback so a save failure does not leave a
            # falsely registered version behind
            self._index["versions"].pop(version_id, None)
            _safe_remove(version_dir)
            raise

        # Update registry if available. This runs after the version index
        # is committed: an ancillary registry failure is recorded on the
        # record, not treated as a total promotion failure.
        if self.registry:
            try:
                self.registry.add_tags(run_id, ["promoted"])
                self.registry.update_run(run_id, promoted_version=version_id)
            except Exception as e:
                record.registry_sync_error = \
                    f"registry sync failed after version commit: {e}"
                # Persist the ancillary failure so it survives a fresh load;
                # a persistence failure must not turn the already committed
                # version into a total failure.
                try:
                    entry = self._index["versions"][version_id]
                    entry["registry_sync_error"] = record.registry_sync_error
                    self._save_index()
                    vmeta_path = version_dir / "version.json"
                    vmeta = json.loads(vmeta_path.read_text())
                    vmeta["registry_sync_error"] = record.registry_sync_error
                    with open(vmeta_path, "w") as f:
                        json.dump(vmeta, f, indent=2)
                except Exception:
                    pass

        return record

    def get_version(self, version_id: str) -> Optional[VersionRecord]:
        """Get version record by ID."""
        if version_id in self._index["versions"]:
            return VersionRecord(**self._index["versions"][version_id])
        return None

    def list_versions(
        self,
        experiment_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        limit: Optional[int] = None,
        sort_by: str = "promoted_at",
        ascending: bool = False,
    ) -> List[VersionRecord]:
        """List versions with optional filtering."""
        versions = []

        for vid, data in self._index["versions"].items():
            record = VersionRecord(**data)

            if experiment_name and record.experiment_name != experiment_name:
                continue
            if tags:
                if not all(tag in record.tags for tag in tags):
                    continue

            versions.append(record)

        def sort_key(v):
            val = getattr(v, sort_by, 0)
            return val if val is not None else (float('-inf') if ascending else float('inf'))

        versions.sort(key=sort_key, reverse=not ascending)

        if limit:
            versions = versions[:limit]

        return versions

    def set_alias(self, alias: str, version_id: str) -> bool:
        """Create or update an alias pointing to a version."""
        if version_id not in self._index["versions"]:
            return False

        self._index["aliases"][alias] = version_id
        self._save_index()
        return True

    def get_alias(self, alias: str) -> Optional[VersionRecord]:
        """Resolve an alias to a version."""
        if alias in self._index["aliases"]:
            version_id = self._index["aliases"][alias]
            return self.get_version(version_id)
        return None

    def list_aliases(self) -> Dict[str, str]:
        """List all aliases."""
        return self._index["aliases"].copy()

    def delete_version(self, version_id: str, delete_files: bool = False) -> bool:
        """Delete a version."""
        if version_id not in self._index["versions"]:
            return False

        # Remove aliases pointing to this version
        aliases_to_remove = [
            a for a, v in self._index["aliases"].items() if v == version_id
        ]
        for a in aliases_to_remove:
            del self._index["aliases"][a]

        # Remove from index
        version_data = self._index["versions"].pop(version_id)
        self._save_index()

        # Optionally delete files
        if delete_files:
            version_dir = self.versions_dir / version_id
            if version_dir.exists():
                shutil.rmtree(version_dir, ignore_errors=True)

        return True

    def load_checkpoint(self, version_id: str, device: str = "cpu") -> Dict[str, Any]:
        """Load a promoted checkpoint."""
        import torch

        version = self.get_version(version_id)
        if not version:
            raise ValueError(f"Version not found: {version_id}")

        checkpoint_path = Path(version.target_path)
        if not checkpoint_path.exists():
            raise ValueError(f"Checkpoint file missing: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=device)
        return checkpoint

    def get_best_version(
        self,
        experiment_name: str,
        metric: str = "final_val_loss",
        minimize: bool = True,
    ) -> Optional[VersionRecord]:
        """Get best promoted version for an experiment."""
        versions = self.list_versions(experiment_name=experiment_name)
        valid = [v for v in versions if getattr(v, metric) is not None]

        if not valid:
            return None

        valid.sort(key=lambda v: getattr(v, metric), reverse=not minimize)
        return valid[0]


def create_version_manager(
    versions_dir: str = "experiments/versions",
    registry=None,
) -> VersionManager:
    """Create and initialize version manager."""
    return VersionManager(versions_dir, registry)
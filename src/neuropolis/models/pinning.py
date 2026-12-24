"""
Reproducibility Pinning & Runtime Manifest Builder (`EnvironmentPinning`).

Stamps Git commit SHA, strict JSON config SHA-256, Python/PyTorch/Transformers/CUDA
versions, `CapabilityVerdict`, and explicit `RESULTS_STATUS` into `manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from typing import Any, Dict, Optional
import torch

from neuropolis.core.contracts import CapabilityVerdict, MasterSimulationConfig


class EnvironmentPinning:
    """Captures immutable provenance metadata for every pilot and confirmatory run."""

    @staticmethod
    def resolve_git_sha() -> str:
        try:
            out = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            return out or "unknown"
        except Exception:
            return "unknown"

    @staticmethod
    def hash_config(config: MasterSimulationConfig) -> str:
        canonical = json.dumps(
            config.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def build_runtime_manifest(
        cls,
        config: MasterSimulationConfig,
        verdict: CapabilityVerdict,
        *,
        results_status: str = "NOT_EXECUTED",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            import transformers

            tf_ver = str(getattr(transformers, "__version__", "unknown"))
        except Exception:
            tf_ver = "not_installed"

        manifest: Dict[str, Any] = {
            "results_status": results_status,
            "experiment_id": config.experiment_id,
            "profile_name": config.profile_name,
            "git_commit_sha": cls.resolve_git_sha(),
            "config_sha256": cls.hash_config(config),
            "model_id": config.models.params.model_id,
            "model_revision": config.models.params.revision,
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "cuda_runtime_version": str(torch.version.cuda) if torch.version.cuda else "none",
            "transformers_version": tf_ver,
            "capability_verdict": verdict.model_dump(mode="json"),
        }
        if extra:
            manifest.update(extra)
        return manifest

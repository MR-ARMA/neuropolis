"""
Local model vault resolver supporting both `<local_dir>/config.json` and
`<local_dir>/weights/config.json` layouts plus optional `snapshot_download`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from neuropolis.core.contracts import ModelRuntimeConfig


class ModelVault:
    """Resolves cached local model directories before touching HuggingFace Hub."""

    @staticmethod
    def resolve_local_or_hub(
        model_cfg: ModelRuntimeConfig,
        *,
        auto_download: bool = False,
    ) -> str:
        """
        Checks local directories in strict priority order:
          1. `<local_dir>/config.json`
          2. `<local_dir>/weights/config.json` (matches laptop & Kaggle cache layout)
          3. Optional `huggingface_hub.snapshot_download` when `auto_download=True`
          4. Falls back to `model_cfg.model_id` for Transformers hub resolution.
        """
        local_root = Path(model_cfg.local_dir)
        if local_root.is_dir() and (local_root / "config.json").is_file():
            return str(local_root)

        weights_sub = local_root / "weights"
        if weights_sub.is_dir() and (weights_sub / "config.json").is_file():
            return str(weights_sub)

        if auto_download:
            from huggingface_hub import snapshot_download

            weights_sub.mkdir(parents=True, exist_ok=True)
            downloaded = snapshot_download(
                repo_id=model_cfg.model_id,
                revision=model_cfg.revision,
                local_dir=str(weights_sub),
            )
            return str(downloaded)

        return model_cfg.model_id

    @staticmethod
    def scan_local_vault(vault_root: str | Path = "./models") -> Dict[str, str]:
        """Scans `./models` and returns `{directory_name: resolved_weights_path}`."""
        root = Path(vault_root)
        found: Dict[str, str] = {}
        if not root.is_dir():
            return found
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if (child / "config.json").is_file():
                found[child.name] = str(child)
            elif (child / "weights" / "config.json").is_file():
                found[child.name] = str(child / "weights")
        return found

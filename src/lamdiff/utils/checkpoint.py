"""Model checkpoint persistence with safe EMA shadow-weight and static-buffer handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn


def save_training_checkpoint(
    path: str | Path,
    model: nn.Module,
    stage: str,
    global_step: int,
    ema_state_dict: Optional[Mapping[str, torch.Tensor]] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Serialize model parameters, optional EMA shadow weights, and training metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "stage": stage,
        "global_step": int(global_step),
        "model_state_dict": model.state_dict(),
    }
    if ema_state_dict is not None:
        payload["ema_state_dict"] = dict(ema_state_dict)
    if extra_metadata:
        payload["metadata"] = dict(extra_metadata)
    torch.save(payload, out_path)
    return out_path


def load_model_checkpoint(
    model: nn.Module,
    checkpoint: str | Path | Mapping[str, Any],
    device: Optional[torch.device] = None,
    prefer_ema: bool = True,
) -> Dict[str, Any]:
    """Load model or EMA weights into ``model`` while preserving non-trainable registered buffers.

    Args:
        model: Target PyTorch module.
        checkpoint: Path to ``.pt`` checkpoint file or already-loaded dictionary.
        device: Target device used when reading from disk.
        prefer_ema: When ``True`` and ``ema_state_dict`` is present, overlay EMA shadow weights
            on top of ``model_state_dict`` so inference/next-stage initialization uses smoothed weights.

    Returns:
        Loaded checkpoint dictionary.
    """
    if isinstance(checkpoint, (str, Path)):
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        ckpt_dict: Dict[str, Any] = torch.load(
            ckpt_path,
            map_location=device or "cpu",
            weights_only=False,
        )
    else:
        ckpt_dict = dict(checkpoint)

    buffer_names = {name for name, _ in model.named_buffers()}

    if "model_state_dict" in ckpt_dict:
        missing, unexpected = model.load_state_dict(ckpt_dict["model_state_dict"], strict=False)
        real_missing = [k for k in missing if k not in buffer_names]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Checkpoint model_state_dict mismatch: missing={real_missing}, unexpected={unexpected}"
            )

    if prefer_ema and "ema_state_dict" in ckpt_dict:
        missing, unexpected = model.load_state_dict(ckpt_dict["ema_state_dict"], strict=False)
        real_missing = [k for k in missing if k not in buffer_names]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Checkpoint ema_state_dict mismatch: missing={real_missing}, unexpected={unexpected}"
            )

    return ckpt_dict

"""
Checkpoint helpers for brain weights plus score metadata.

New checkpoints store the state dict alongside the best score they represent.
Legacy plain state-dict checkpoints are still loadable, but they are marked as
unmanaged because no persisted fitness baseline exists for safe overwrite.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BrainCheckpoint:
    state_dict: dict
    best_fitness: float | None
    best_generalization: float | None
    managed: bool


def _coerce_optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_brain_checkpoint(path: str) -> BrainCheckpoint:
    """Load a checkpoint in either the managed or legacy format."""
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        if not isinstance(state_dict, dict):
            raise RuntimeError(f"[CHECKPOINT] Invalid checkpoint payload in '{path}'.")
        return BrainCheckpoint(
            state_dict=state_dict,
            best_fitness=_coerce_optional_float(payload.get("best_fitness")),
            best_generalization=_coerce_optional_float(payload.get("best_generalization")),
            managed=True,
        )

    if not isinstance(payload, dict):
        raise RuntimeError(f"[CHECKPOINT] Unsupported checkpoint format in '{path}'.")

    return BrainCheckpoint(
        state_dict=payload,
        best_fitness=None,
        best_generalization=None,
        managed=False,
    )


def save_brain_checkpoint(path: str, state_dict: dict,
                          best_fitness: float | None = None,
                          best_generalization: float | None = None) -> None:
    """Write the managed checkpoint format."""
    torch.save(
        {
            "state_dict": state_dict,
            "best_fitness": best_fitness,
            "best_generalization": best_generalization,
        },
        path,
    )

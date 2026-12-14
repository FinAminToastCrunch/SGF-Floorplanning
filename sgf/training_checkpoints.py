"""Small save/resume helpers for long floorplanner training runs."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


try:  # pragma: no cover - torch may be absent in lightweight parsing contexts
    import torch
except Exception:  # pragma: no cover
    torch = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("Training checkpoints require torch.")


def checkpoint_filename(planner_name: str, phase: str, index: int) -> str:
    return f"{planner_name}_{phase}_{int(index):06d}.training.pt"


def _replace_checkpoint_with_retries(tmp: Path, target: Path, *, attempts: int = 12) -> None:
    """Replace target on Windows even when scanners briefly hold the old file."""

    last_error: Optional[PermissionError] = None
    for attempt in range(max(1, int(attempts))):
        try:
            os.replace(tmp, target)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt >= attempts // 2 and target.exists():
                try:
                    target.unlink()
                except PermissionError:
                    pass
                except FileNotFoundError:
                    pass
            time.sleep(min(2.0, 0.1 * (attempt + 1)))
    if last_error is not None:
        raise last_error


def save_training_checkpoint(
    path: os.PathLike[str] | str,
    *,
    planner_name: str,
    phase: str,
    index: int,
    planner_state: Any,
    optimizer_states: Optional[Mapping[str, Any]] = None,
    scheduler_states: Optional[Mapping[str, Any]] = None,
    history: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
    rng_state: Optional[Mapping[str, Any]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> str:
    """Atomically write a planner-agnostic training checkpoint."""

    _require_torch()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": "floorplanner_training_checkpoint_v1",
        "created_at": time.time(),
        "planner_name": str(planner_name),
        "phase": str(phase),
        "index": int(index),
        "planner_state": planner_state,
        "optimizer_states": dict(optimizer_states or {}),
        "scheduler_states": dict(scheduler_states or {}),
        "history": dict(history or {}),
        "config": dict(config or {}),
        "rng_state": dict(rng_state or {}),
        "extra": dict(extra or {}),
    }
    tmp = target.with_name(target.name + ".tmp")
    torch.save(payload, tmp)
    _replace_checkpoint_with_retries(tmp, target)
    return str(target)


def load_training_checkpoint(path: os.PathLike[str] | str, *, map_location: Any = None) -> Dict[str, Any]:
    _require_torch()
    try:
        return torch.load(Path(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(Path(path), map_location=map_location)


def latest_training_checkpoint(
    checkpoint_dir: os.PathLike[str] | str,
    *,
    planner_name: Optional[str] = None,
    phase: Optional[str] = None,
) -> Optional[Path]:
    """Return the highest-index matching training checkpoint, if any."""

    directory = Path(checkpoint_dir)
    if not directory.exists():
        return None
    if planner_name and phase:
        pattern = f"{planner_name}_{phase}_*.training.pt"
    elif planner_name:
        pattern = f"{planner_name}_*.training.pt"
    elif phase:
        pattern = f"*_{phase}_*.training.pt"
    else:
        pattern = "*.training.pt"
    candidates = list(directory.glob(pattern))
    if not candidates:
        return None

    def sort_key(path: Path) -> tuple[int, float]:
        stem = path.name.replace(".training.pt", "")
        try:
            index = int(stem.rsplit("_", 1)[-1])
        except ValueError:
            index = -1
        return index, path.stat().st_mtime

    return max(candidates, key=sort_key)

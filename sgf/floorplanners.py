"""SGF actor, critic, graph and grid encoders, offline optimization and placement."""

from __future__ import annotations

import copy
import math
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:  # pragma: no cover - optional ML dependency
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None

try:  # pragma: no cover - optional graph ML dependency
    from torch_geometric.nn import GATConv
except Exception:  # pragma: no cover
    GATConv = None

try:  # pragma: no cover - optional graph partition dependency
    import networkx as nx
except Exception:  # pragma: no cover
    nx = None

try:
    from .fp_env import BIG_NEGATIVE_FLOAT, FloorPlanningEnv, TrajectoryBuffer
    from .training_checkpoints import (
        checkpoint_filename,
        latest_training_checkpoint,
        load_training_checkpoint,
        save_training_checkpoint,
    )
except ImportError:  # pragma: no cover - direct script-style imports
    from fp_env import BIG_NEGATIVE_FLOAT, FloorPlanningEnv, TrajectoryBuffer
    from training_checkpoints import (
        checkpoint_filename,
        latest_training_checkpoint,
        load_training_checkpoint,
        save_training_checkpoint,
    )


DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "runs" / "weights"
INVALID_RTG_ABS = 1.0e6
DEPRECATED_THERMAL_METRIC_KEYS = {
    "thermal_penalty",
    "thermal_hotspot",
    "thermal_average_temperature",
    "thermal_min_temperature",
    "thermal_temperature_rise",
    "thermal_total_power",
    "thermal_proxy_penalty",
    "thermal_proxy_hotspot",
    "thermal_model",
}


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _active_metrics(value: Any) -> Dict[str, Any]:
    metrics = _jsonable(value)
    if isinstance(metrics, dict):
        for key in DEPRECATED_THERMAL_METRIC_KEYS:
            metrics.pop(key, None)
        return metrics
    return {}


def _to_numpy(value: Any) -> np.ndarray:
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _require_torch() -> None:
    if torch is None or nn is None or F is None:
        raise RuntimeError("This planner requires PyTorch, but torch is not available.")


@contextmanager
def _sgf_transformer_inference():
    mha_backend = getattr(torch.backends, "mha", None)
    can_toggle_fastpath = bool(
        mha_backend is not None
        and hasattr(mha_backend, "get_fastpath_enabled")
        and hasattr(mha_backend, "set_fastpath_enabled")
    )
    previous_fastpath = mha_backend.get_fastpath_enabled() if can_toggle_fastpath else None
    if can_toggle_fastpath:
        mha_backend.set_fastpath_enabled(False)
    try:
        inference_context = torch.no_grad() if can_toggle_fastpath else torch.enable_grad()
        with inference_context:
            yield
    finally:
        if can_toggle_fastpath:
            mha_backend.set_fastpath_enabled(previous_fastpath)


def _adamw_parameter_groups(module: Any, weight_decay: float) -> List[Dict[str, Any]]:
    """Apply weight decay only to matrix-like weights, not biases/norms."""

    decay: List[Any] = []
    no_decay: List[Any] = []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if param.ndim < 2 or lname.endswith(".bias") or "norm" in lname or "embedding" in lname:
            no_decay.append(param)
        else:
            decay.append(param)

    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _make_adamw(
    module: Any,
    *,
    learning_rate: float,
    weight_decay: float,
    betas: Tuple[float, float] = (0.9, 0.95),
):
    _require_torch()
    groups = _adamw_parameter_groups(module, weight_decay)
    if not groups:
        raise ValueError("No trainable parameters found for AdamW.")
    return torch.optim.AdamW(groups, lr=float(learning_rate), betas=betas)


class _WarmupCosineLR:
    """Small per-step warmup/cosine scheduler for smoke and full training."""

    def __init__(
        self,
        optimizer: Any,
        *,
        total_steps: int,
        warmup_fraction: float = 0.05,
        min_lr_ratio: float = 0.1,
        base_lrs: Optional[Union[float, Sequence[float]]] = None,
    ):
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = min(
            self.total_steps - 1,
            max(0, int(round(self.total_steps * float(warmup_fraction)))),
        )
        self.min_lr_ratio = float(np.clip(min_lr_ratio, 0.0, 1.0))
        self.step_idx = 0
        if base_lrs is None:
            self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        elif isinstance(base_lrs, (int, float)):
            self.base_lrs = [float(base_lrs) for _group in optimizer.param_groups]
        else:
            self.base_lrs = [float(value) for value in base_lrs]
            if len(self.base_lrs) == 1 and len(optimizer.param_groups) > 1:
                self.base_lrs = self.base_lrs * len(optimizer.param_groups)
            if len(self.base_lrs) != len(optimizer.param_groups):
                raise ValueError("base_lrs must be a scalar or match optimizer.param_groups")
        self._apply_scale(self._scale_for_step(0))

    def _scale_for_step(self, step_idx: int) -> float:
        if self.total_steps <= 1:
            return 1.0
        if self.warmup_steps > 0 and step_idx < self.warmup_steps:
            return max(self.min_lr_ratio, float(step_idx + 1) / float(self.warmup_steps))
        decay_steps = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, (step_idx - self.warmup_steps) / decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def _apply_scale(self, scale: float) -> None:
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * float(scale)

    def step(self) -> None:
        self.step_idx += 1
        self._apply_scale(self._scale_for_step(self.step_idx))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "step_idx": int(self.step_idx),
            "base_lrs": list(self.base_lrs),
            "total_steps": int(self.total_steps),
            "warmup_steps": int(self.warmup_steps),
            "min_lr_ratio": float(self.min_lr_ratio),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.step_idx = int(state.get("step_idx", self.step_idx))
        if "base_lrs" in state:
            self.base_lrs = [float(value) for value in state["base_lrs"]]
        self._apply_scale(self._scale_for_step(self.step_idx))


def _training_steps(num_items: int, batch_size: int, epochs: int) -> int:
    batches = int(math.ceil(max(0, int(num_items)) / max(1, int(batch_size))))
    return max(1, batches * max(1, int(epochs)))


def _tensor_stats(value: Any) -> Dict[str, float]:
    if torch is not None and isinstance(value, torch.Tensor):
        arr = value.detach().float()
        if arr.numel() == 0:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        return {
            "mean": float(arr.mean().cpu().item()),
            "std": float(arr.std(unbiased=False).cpu().item()) if arr.numel() > 1 else 0.0,
            "min": float(arr.min().cpu().item()),
            "max": float(arr.max().cpu().item()),
        }
    arr_np = np.asarray(value, dtype=np.float32)
    if arr_np.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(arr_np)),
        "std": float(np.std(arr_np)),
        "min": float(np.min(arr_np)),
        "max": float(np.max(arr_np)),
    }


def _optimizer_lr(optimizer: Any) -> float:
    if optimizer is None or not getattr(optimizer, "param_groups", None):
        return 0.0
    return float(optimizer.param_groups[0].get("lr", 0.0))


def _format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, sec = divmod(int(round(seconds)), 60)
    hours, minute = divmod(minutes, 60)
    if hours:
        return f"{hours:d}h{minute:02d}m{sec:02d}s"
    if minutes:
        return f"{minute:d}m{sec:02d}s"
    return f"{sec:d}s"


def _progress_every(total: int, *, env_var: str, default: int = 1) -> int:
    raw = os.environ.get(env_var) or os.environ.get("FLOORPLANNER_PROGRESS_EVERY")
    if raw is not None:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return max(1, min(max(1, int(total)), int(default)))


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)


def _pad_trajectory_batches(
    state_batch: Sequence[Sequence[Any]],
    action_batch: Sequence[Sequence[Any]],
    rtg_batch: Optional[Sequence[Sequence[Any]]] = None,
) -> Tuple[List[List[Any]], np.ndarray, Optional[np.ndarray]]:
    """Pad ragged trajectory minibatches after incomplete rollouts.

    The shared environment can terminate a rollout before all modules are
    placed. Those trajectories are valid training examples, but mixed complete
    and incomplete trajectories produce ragged action/RTG lists. Padded actions
    use the existing invalid-action convention, so model losses ignore them.
    """

    lengths: List[int] = []
    lengths.extend(len(seq) for seq in state_batch)
    lengths.extend(len(seq) for seq in action_batch)
    if rtg_batch is not None:
        lengths.extend(len(seq) for seq in rtg_batch)
    max_len = max(1, max(lengths) if lengths else 1)
    invalid_action = np.asarray([-1, -1, -1, -1, -1], dtype=np.float32)
    zero_rtg = np.zeros(3, dtype=np.float32)

    padded_states: List[List[Any]] = []
    padded_actions: List[List[np.ndarray]] = []
    padded_rtgs: Optional[List[List[np.ndarray]]] = [] if rtg_batch is not None else None

    for idx, states_raw in enumerate(state_batch):
        states = list(states_raw)
        if not states:
            continue
        state_pad = states[-1]
        padded_states.append(states + [state_pad] * (max_len - len(states)))

        actions_raw = list(action_batch[idx]) if idx < len(action_batch) else []
        actions = [np.asarray(action, dtype=np.float32) for action in actions_raw]
        padded_actions.append(actions + [invalid_action.copy() for _ in range(max_len - len(actions))])

        if padded_rtgs is not None:
            rtgs_raw = list(rtg_batch[idx]) if rtg_batch is not None and idx < len(rtg_batch) else []
            rtgs = [np.asarray(rtg, dtype=np.float32).reshape(-1)[:3] for rtg in rtgs_raw]
            padded_rtgs.append(rtgs + [zero_rtg.copy() for _ in range(max_len - len(rtgs))])

    actions_np = np.asarray(padded_actions, dtype=np.float32)
    rtgs_np = None if padded_rtgs is None else np.asarray(padded_rtgs, dtype=np.float32)
    return padded_states, actions_np, rtgs_np


def _pad_reward_batch(reward_batch: Sequence[Sequence[Any]], seq_len: int) -> np.ndarray:
    zero_reward = np.zeros(3, dtype=np.float32)
    padded: List[List[np.ndarray]] = []
    for rewards_raw in reward_batch:
        rewards = []
        for reward in list(rewards_raw)[:seq_len]:
            reward_arr = np.asarray(reward, dtype=np.float32).reshape(-1)[:3]
            if reward_arr.size < 3:
                reward_arr = np.pad(reward_arr, (0, 3 - reward_arr.size), constant_values=0.0).astype(np.float32)
            rewards.append(reward_arr)
        rewards.extend([zero_reward.copy() for _ in range(seq_len - len(rewards))])
        padded.append(rewards)
    return np.asarray(padded, dtype=np.float32)


def _process_memory_label() -> str:
    try:
        import psutil  # type: ignore

        info = psutil.Process(os.getpid()).memory_info()
        return f" rss={info.rss / (1024 ** 3):.2f}GB vms={info.vms / (1024 ** 3):.2f}GB"
    except Exception:
        return ""


def _env_training_config(env: Optional[FloorPlanningEnv]) -> Dict[str, Any]:
    if env is None:
        return {}
    module_names = getattr(env, "modNamesIDX", None)
    return {
        "dataset": getattr(env, "dataset_name", None),
        "grid_size": getattr(env, "gridSize", None),
        "layers": getattr(env, "fp_layers", None),
        "num_modules": 0 if module_names is None else len(module_names),
        "max_steps": getattr(env, "maxSteps", None),
    }


def _rng_training_state(planner: Any = None) -> Dict[str, Any]:
    state: Dict[str, Any] = {"numpy_global": np.random.get_state()}
    rng = getattr(planner, "rng", None)
    if rng is not None and hasattr(rng, "bit_generator"):
        state["numpy_generator"] = rng.bit_generator.state
    if torch is not None:
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_training_state(planner: Any, state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "numpy_global" in state:
        try:
            np.random.set_state(state["numpy_global"])
        except Exception:
            pass
    if "numpy_generator" in state and getattr(planner, "rng", None) is not None:
        try:
            planner.rng.bit_generator.state = state["numpy_generator"]
        except Exception:
            pass
    if torch is not None and "torch" in state:
        try:
            torch.set_rng_state(state["torch"])
        except Exception:
            pass
    if torch is not None and torch.cuda.is_available() and "torch_cuda" in state:
        try:
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        except Exception:
            pass


def _checkpoint_path(
    checkpoint_dir: Optional[os.PathLike[str] | str],
    planner_name: str,
    phase: str,
    index: int,
    *,
    latest_only: bool = False,
) -> Optional[Path]:
    if checkpoint_dir is None:
        return None
    if latest_only:
        return Path(checkpoint_dir) / f"{planner_name}_{phase}_latest.training.pt"
    return Path(checkpoint_dir) / checkpoint_filename(planner_name, phase, int(index))


def _load_resume_checkpoint(
    planner: Any,
    *,
    checkpoint_dir: Optional[os.PathLike[str] | str],
    planner_name: str,
    phase: str,
) -> Optional[Dict[str, Any]]:
    if checkpoint_dir is None:
        return None
    path = latest_training_checkpoint(checkpoint_dir, planner_name=planner_name, phase=phase)
    if path is None:
        return None
    payload = load_training_checkpoint(path, map_location="cpu")
    if payload.get("planner_state") is not None:
        planner.load_state_dict(payload["planner_state"])
    _restore_rng_training_state(planner, payload.get("rng_state"))
    print(f"[{planner_name}] resume {phase} checkpoint={path} index={payload.get('index')}", flush=True)
    return payload


def _save_resume_checkpoint(
    planner: Any,
    *,
    checkpoint_dir: Optional[os.PathLike[str] | str],
    planner_name: str,
    phase: str,
    index: int,
    optimizer_states: Optional[Dict[str, Any]] = None,
    scheduler_states: Optional[Dict[str, Any]] = None,
    history: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
    latest_only: bool = False,
) -> Optional[str]:
    path = _checkpoint_path(checkpoint_dir, planner_name, phase, index, latest_only=latest_only)
    if path is None:
        return None
    merged_config = {**_env_training_config(getattr(planner, "env", None)), **(config or {})}
    saved = save_training_checkpoint(
        path,
        planner_name=planner_name,
        phase=phase,
        index=index,
        planner_state=planner.state_dict(),
        optimizer_states=optimizer_states or {},
        scheduler_states=scheduler_states or {},
        history=history or {},
        config=merged_config,
        rng_state=_rng_training_state(planner),
        extra=extra or {},
    )
    print(f"[{planner_name}] checkpoint phase={phase} index={index} path={saved}", flush=True)
    return saved


def _unwrap_graph(graph: Any) -> Any:
    current = graph
    while isinstance(current, list) and current:
        current = current[0]
    return current


def graph_summary_features(graphs: Any, batch_size: int, seq_len: int, feature_dim: int = 4) -> np.ndarray:
    """Legacy mean-pool graph summary kept for quick non-neural diagnostics."""

    out = np.zeros((batch_size, seq_len, feature_dim), dtype=np.float32)
    if graphs is None:
        return out

    for b in range(batch_size):
        batch_graphs = graphs[b] if b < len(graphs) else []
        if not isinstance(batch_graphs, list):
            batch_graphs = [batch_graphs]
        for t in range(seq_len):
            graph = _unwrap_graph(batch_graphs[t] if t < len(batch_graphs) else None)
            x = getattr(graph, "x", None)
            if x is None:
                continue
            arr = _to_numpy(x).astype(np.float32)
            if arr.size == 0:
                continue
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            summary = np.nan_to_num(arr.mean(axis=0), nan=0.0, posinf=0.0, neginf=0.0)
            n = min(feature_dim, summary.shape[0])
            out[b, t, :n] = summary[:n]
    return out


def infer_stop_reason(env: FloorPlanningEnv) -> str:
    if env.Nplaced == 0:
        return "all_modules_placed"
    if env.numSteps >= env.maxSteps:
        return "max_steps"
    if env.get_num_legal_actions() == 0:
        return "no_legal_action"
    return "done"


def flatten_xyz(x: int, y: int, z: int, grid_size: int, layers: int) -> int:
    return int(np.ravel_multi_index((int(x), int(y), int(z)), (grid_size, grid_size, layers)))


def unflatten_xyz(flat: int, grid_size: int, layers: int) -> Tuple[int, int, int]:
    x, y, z = np.unravel_index(int(flat), (grid_size, grid_size, layers))
    return int(x), int(y), int(z)


def actions_to_flat_xyz(actions: np.ndarray, grid_size: int, layers: int) -> np.ndarray:
    """Convert SGF action vectors ``[module, orient, x, y, z]`` to xyz indices.

    The notebook trajectories store x/y/z scaled to [0, 1].  Dummy actions use
    negative values; those map to the null token ``grid_size*grid_size*layers``.
    """

    arr = np.asarray(actions, dtype=np.float32)
    out_shape = arr.shape[:-1]
    flat = np.full(out_shape, grid_size * grid_size * layers, dtype=np.int64)
    if arr.size == 0:
        return flat

    xyz = arr[..., 2:5]
    valid = np.all(xyz >= 0.0, axis=-1)
    if not np.any(valid):
        return flat

    x = np.rint(xyz[..., 0] * max(1, grid_size - 1)).astype(np.int64)
    y = np.rint(xyz[..., 1] * max(1, grid_size - 1)).astype(np.int64)
    z = np.rint(xyz[..., 2] * max(1, layers - 1)).astype(np.int64)
    x = np.clip(x, 0, grid_size - 1)
    y = np.clip(y, 0, grid_size - 1)
    z = np.clip(z, 0, layers - 1)
    flat[valid] = np.ravel_multi_index((x[valid], y[valid], z[valid]), (grid_size, grid_size, layers))
    return flat


def flat_xyz_to_scaled(flat_xyz: int, grid_size: int, layers: int) -> np.ndarray:
    x, y, z = unflatten_xyz(flat_xyz, grid_size, layers)
    return np.asarray(
        [
            x / max(1, grid_size - 1),
            y / max(1, grid_size - 1),
            z / max(1, layers - 1),
        ],
        dtype=np.float32,
    )


def compose_total_action(env: FloorPlanningEnv, selected: Tuple[int, int], xyz_scaled: Sequence[float]) -> int:
    module_idx, orientation = int(selected[0]), int(selected[1])
    if module_idx < 0 or orientation < 0:
        return -1
    x = int(round(float(xyz_scaled[0]) * max(1, env.gridSize - 1)))
    y = int(round(float(xyz_scaled[1]) * max(1, env.gridSize - 1)))
    z = int(round(float(xyz_scaled[2]) * max(1, env.fp_layers - 1)))
    x = max(0, min(env.gridSize - 1, x))
    y = max(0, min(env.gridSize - 1, y))
    z = max(0, min(env.fp_layers - 1, z))
    return env.tuple_to_action(module_idx, orientation, x, y, z)


@dataclass
class PlannerResult:
    planner: str
    done: bool
    stop_reason: str
    score: np.ndarray
    actions: List[int] = field(default_factory=list)
    rewards: List[np.ndarray] = field(default_factory=list)
    trajectory: Optional[List[dict]] = None
    placements: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class NormalizationStats:
    """Environment-derived normalization used before model inputs.

    The networks receive
    stable normalized grids, module features, graph summaries, actions, and RTGs,
    while the env still computes reportable raw metrics.
    """

    grid_size: int
    layers: int
    module_feature_scale: np.ndarray
    wire_scale: float
    graph_feature_scale: np.ndarray
    rtg_scale: np.ndarray

    @classmethod
    def from_env(cls, env: FloorPlanningEnv) -> "NormalizationStats":
        module_scales = getattr(env, "feature_scales", None)
        if module_scales is None:
            module_scales = np.ones(4, dtype=np.float32)
        module_scales = np.asarray(module_scales, dtype=np.float32)
        module_scales = np.maximum(module_scales, 1.0)

        wire_count = float(np.max(np.abs(env.modMat))) if getattr(env, "modMat", None) is not None else 1.0
        wire_scale = max(1.0, wire_count * max(1.0, float(env.max_dist)))
        num_placeable = max(1.0, float(len(getattr(env, "placeable_names", [])) or getattr(env, "N_modules", 1)))
        return cls(
            grid_size=int(env.gridSize),
            layers=int(env.fp_layers),
            module_feature_scale=module_scales,
            wire_scale=wire_scale,
            graph_feature_scale=np.maximum(module_scales, 1.0),
            rtg_scale=np.asarray([num_placeable, num_placeable, num_placeable], dtype=np.float32),
        )

    def normalize_grid(self, grid: np.ndarray) -> np.ndarray:
        arr = np.asarray(grid, dtype=np.float32).copy()
        if arr.shape[-4] < 2:
            return arr
        arr[..., 0, :, :, :] = np.clip(arr[..., 0, :, :, :], 0.0, 1.0)
        wire = arr[..., 1, :, :, :]
        denom = math.log1p(max(1.0, float(self.wire_scale)))
        arr[..., 1, :, :, :] = np.sign(wire) * np.log1p(np.abs(wire)) / denom
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        return arr

    def normalize_module_features(self, features: np.ndarray) -> np.ndarray:
        arr = np.asarray(features, dtype=np.float32)
        scale = self.module_feature_scale.reshape((1,) * (arr.ndim - 1) + (-1,))
        return np.nan_to_num(arr / scale, nan=0.0, posinf=1.0, neginf=-1.0)

    def normalize_graph_features(self, features: np.ndarray) -> np.ndarray:
        arr = np.asarray(features, dtype=np.float32)
        scale = self.graph_feature_scale.reshape((1,) * (arr.ndim - 1) + (-1,))
        return np.nan_to_num(arr / scale, nan=0.0, posinf=1.0, neginf=-1.0)

    def normalize_rtg(self, rtg: Optional[np.ndarray], batch_size: int, seq_len: int) -> np.ndarray:
        if rtg is None:
            return np.zeros((batch_size, seq_len, 3), dtype=np.float32)
        arr = np.asarray(rtg, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.reshape(batch_size, seq_len, -1)
        scale = self.rtg_scale.reshape(1, 1, -1)
        return np.nan_to_num(arr[..., :3] / scale, nan=0.0, posinf=1.0, neginf=-1.0)

    def legal_binary(self, legal_action_mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(legal_action_mask, dtype=np.float32)
        return (mask > BIG_NEGATIVE_FLOAT / 10.0).astype(np.float32)


def prepare_online_state(state: Sequence[Any], normalizer: Optional[NormalizationStats] = None):
    grids = np.asarray([[_to_numpy(state[0])]], dtype=np.float32)
    mod_feats = np.asarray([[_to_numpy(state[2])]], dtype=np.float32)
    legal_masks = np.asarray([[_to_numpy(state[3])]], dtype=np.float32)
    action_reps = np.asarray([[_to_numpy(state[4])]], dtype=np.float32)
    if normalizer is not None:
        grids = normalizer.normalize_grid(grids)
        mod_feats = normalizer.normalize_module_features(mod_feats)
    return grids, [[state[1]]], mod_feats, legal_masks, action_reps, [[state[5]]]


class BaseFloorplanner:
    name = "base"

    def select_action(self, env: FloorPlanningEnv, state: Sequence[Any], **kwargs) -> int:
        raise NotImplementedError

    def place(
        self,
        env: FloorPlanningEnv,
        *,
        seed: Optional[int] = None,
        collect_trajectory: bool = False,
        verbose: bool = False,
        **kwargs,
    ) -> PlannerResult:
        state = env.hard_reset(seed=seed)
        done = False
        score = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
        actions: List[int] = []
        rewards: List[np.ndarray] = []
        trajectory: Optional[List[dict]] = [] if collect_trajectory else None
        start = time.time()
        stop_reason = "done"

        if trajectory is not None:
            trajectory.append(
                {
                    "time_step": 0.0,
                    "state": copy.deepcopy(state),
                    "grid_diff": np.asarray(state[0]).copy(),
                    "action": np.asarray([-1, -1, -1, -1, -1], dtype=np.float32),
                    "reward": score.copy(),
                    "done": 0.0,
                    "metrics": _active_metrics(env.last_metrics),
                }
            )

        while not done:
            previous_grid = np.asarray(state[0]).copy()
            action = self.select_action(env, state, **kwargs)
            if action < 0:
                done = True
                stop_reason = "planner_returned_no_action"
                break
            next_state, reward, done, info = env.step(action)
            reward_arr = np.asarray(reward, dtype=np.float32)
            score += reward_arr
            actions.append(int(action))
            rewards.append(reward_arr)

            if trajectory is not None:
                diff_grid = np.asarray(next_state[0]) - previous_grid
                trajectory.append(
                    {
                        "time_step": float(env.numSteps),
                        "state": copy.deepcopy(next_state),
                        "grid_diff": diff_grid.copy(),
                        "action": np.asarray(env.oneDtoND(action, scaled=True), dtype=np.float32),
                        "reward": reward_arr,
                        "done": 1.0 if done else 0.0,
                        "metrics": _active_metrics(info.get("metrics", env.last_metrics)),
                    }
                )
            state = next_state
            if done:
                stop_reason = infer_stop_reason(env)
            if verbose:
                print(
                    f"[{self.name}] step={env.numSteps} reward={reward_arr.tolist()} "
                    f"hpwl={env.last_metrics.hpwl:.3f}",
                    flush=True,
                )

        placements = {
            name: (placement.orientation, placement.x, placement.y, placement.z)
            for name, placement in env.placements.items()
        }
        if trajectory is not None:
            trajectory[0]["reward"] = score.copy()
        return PlannerResult(
            planner=self.name,
            done=bool(done),
            stop_reason=stop_reason,
            score=score,
            actions=actions,
            rewards=rewards,
            trajectory=trajectory,
            placements=placements,
            metrics=_active_metrics(env.last_metrics),
            elapsed_sec=time.time() - start,
        )


if torch is not None:

    def _first_graph(graphs: Any) -> Any:
        current = graphs
        while isinstance(current, list) and current:
            current = current[0]
        return current


    def _normalize_graph_nodes(normalizer: NormalizationStats, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.size == 0:
            return arr
        max_abs = float(np.nanmax(np.abs(arr))) if np.isfinite(arr).any() else 0.0
        if max_abs <= 2.0:
            return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        return normalizer.normalize_graph_features(arr)


    def _graph_to_tensors(
        graph: Any,
        *,
        normalizer: NormalizationStats,
        input_dim: int,
        device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        graph = _unwrap_graph(graph)
        if graph is None or not hasattr(graph, "x"):
            return None, None

        x_np = _to_numpy(getattr(graph, "x")).astype(np.float32)
        if x_np.ndim == 1:
            x_np = x_np.reshape(1, -1)
        if x_np.shape[1] < input_dim:
            pad = np.zeros((x_np.shape[0], input_dim - x_np.shape[1]), dtype=np.float32)
            x_np = np.concatenate((x_np, pad), axis=1)
        elif x_np.shape[1] > input_dim:
            x_np = x_np[:, :input_dim]
        x_np = _normalize_graph_nodes(normalizer, x_np)

        edge_index = getattr(graph, "edge_index", None)
        if edge_index is None:
            edge_t = torch.empty((2, 0), dtype=torch.long, device=device)
        else:
            edge_t = torch.as_tensor(_to_numpy(edge_index), dtype=torch.long, device=device)
            if edge_t.ndim != 2 or edge_t.shape[0] != 2:
                edge_t = torch.empty((2, 0), dtype=torch.long, device=device)

        x_t = torch.as_tensor(x_np, dtype=torch.float32, device=device)
        return x_t, edge_t


    def _dense_adj_from_edge_index(edge_index: torch.Tensor, num_nodes: int, device: torch.device) -> torch.Tensor:
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=device)
        if edge_index is not None and edge_index.numel() > 0:
            src = edge_index[0].long().clamp(0, max(0, num_nodes - 1))
            dst = edge_index[1].long().clamp(0, max(0, num_nodes - 1))
            adj[src, dst] = 1.0
        adj = torch.maximum(adj, adj.t())
        adj.fill_diagonal_(1.0)
        deg_inv_sqrt = torch.pow(adj.sum(dim=1).clamp(min=1.0), -0.5)
        return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]


    class DenseGraphConv(nn.Module):
        """Small GCN-style layer used when PyG GATConv is unavailable."""

        def __init__(self, in_dim: int, out_dim: int, activation=F.relu):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
            self.activation = activation
            nn.init.xavier_uniform_(self.weight)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            adj = _dense_adj_from_edge_index(edge_index, x.shape[0], x.device)
            out = adj @ x @ self.weight
            return self.activation(out) if self.activation is not None else out


    class VGAEGraphEncoder(nn.Module):
        """VGAE-style GCN encoder from the SGF graph encoder."""

        def __init__(self, input_dim: int = 4, hidden_dim: int = 32, out_dim: int = 32):
            super().__init__()
            self.base_gcn = DenseGraphConv(input_dim, hidden_dim, activation=F.relu)
            self.gcn_mean = DenseGraphConv(hidden_dim, out_dim, activation=None)
            self.gcn_logstd = DenseGraphConv(hidden_dim, out_dim, activation=None)

        def encode(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            *,
            sample: bool = False,
            return_stats: bool = False,
        ):
            hidden = self.base_gcn(x, edge_index)
            mean = self.gcn_mean(hidden, edge_index)
            logstd = torch.clamp(self.gcn_logstd(hidden, edge_index), min=-20.0, max=20.0)
            if sample:
                z = torch.randn_like(mean) * torch.exp(logstd) + mean
            else:
                z = mean
            if return_stats:
                return z, mean, logstd
            return z

        @staticmethod
        def dot_product_decode(z: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(z @ z.t())

        def reconstruction_loss(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            z, mean, logstd = self.encode(x, edge_index, sample=True, return_stats=True)
            adj_pred = self.dot_product_decode(z)
            adj_label = _dense_adj_from_edge_index(edge_index, x.shape[0], x.device)
            adj_label = (adj_label > 0.0).float()
            positives = adj_label.sum().clamp(min=1.0)
            negatives = (adj_label.numel() - positives).clamp(min=1.0)
            weight = torch.ones_like(adj_label)
            weight[adj_label > 0.0] = negatives / positives
            recon = F.binary_cross_entropy(adj_pred.reshape(-1), adj_label.reshape(-1), weight=weight.reshape(-1))
            kl = -0.5 * torch.mean(1.0 + 2.0 * logstd - mean.pow(2) - torch.exp(2.0 * logstd))
            return recon + kl


    class GraphSequenceEncoder(nn.Module):
        """Encode SGF graph states over time."""

        def __init__(
            self,
            *,
            normalizer: NormalizationStats,
            out_dim: int,
            input_dim: int = 4,
            mode: str = "gat_delta",
            heads: int = 4,
            dropout: float = 0.1,
            reference_graph: Any = None,
            pool: str = "sum",
        ):
            super().__init__()
            self.normalizer = normalizer
            self.out_dim = int(out_dim)
            self.input_dim = int(input_dim)
            self.mode = mode
            self.reference_graph = reference_graph
            self.pool = pool

            hidden_dim = max(32, self.out_dim)
            if mode.startswith("vgae"):
                self.encoder = VGAEGraphEncoder(input_dim=input_dim, hidden_dim=hidden_dim, out_dim=self.out_dim)
                self.post = nn.Sequential(
                    nn.Linear(self.out_dim, max(self.out_dim, 64)),
                    nn.ReLU(),
                    nn.Linear(max(self.out_dim, 64), self.out_dim),
                    nn.Tanh(),
                )
            elif GATConv is not None:
                self.encoder = GATConv(
                    in_channels=input_dim,
                    out_channels=self.out_dim,
                    heads=heads,
                    concat=False,
                    dropout=dropout,
                    add_self_loops=True,
                )
                self.post = nn.Sequential(nn.LayerNorm(self.out_dim), nn.Tanh())
            else:
                self.encoder = DenseGraphConv(input_dim, self.out_dim, activation=torch.tanh)
                self.post = nn.Sequential(nn.LayerNorm(self.out_dim), nn.Tanh())

        def _device(self) -> torch.device:
            return next(self.parameters()).device

        def _encode_nodes(self, graph: Any) -> Optional[torch.Tensor]:
            x, edge_index = _graph_to_tensors(
                graph,
                normalizer=self.normalizer,
                input_dim=self.input_dim,
                device=self._device(),
            )
            if x is None or edge_index is None:
                return None
            if self.mode.startswith("vgae"):
                return self.encoder.encode(x, edge_index, sample=False)
            return self.encoder(x, edge_index)

        def _pool_nodes(self, nodes: torch.Tensor) -> torch.Tensor:
            if nodes.numel() == 0:
                return torch.zeros(self.out_dim, dtype=torch.float32, device=self._device())
            if self.pool == "mean" or self.mode.startswith("vgae"):
                return nodes.mean(dim=0)
            return nodes.sum(dim=0)

        def _fallback_graph(self, graphs: Any) -> Any:
            return self.reference_graph if self.reference_graph is not None else _first_graph(graphs)

        def forward(self, graphs: Any, batch_size: int, seq_len: int) -> torch.Tensor:
            device = self._device()
            encoded_cache: Dict[int, Optional[torch.Tensor]] = {}

            def encode_cached(graph: Any) -> Optional[torch.Tensor]:
                key = id(graph)
                if key not in encoded_cache:
                    encoded_cache[key] = self._encode_nodes(graph)
                return encoded_cache[key]

            fallback_graph = self._fallback_graph(graphs)
            if self.mode.startswith("vgae_static"):
                nodes = encode_cached(fallback_graph)
                pooled = torch.zeros(self.out_dim, dtype=torch.float32, device=device) if nodes is None else self._pool_nodes(nodes)
                pooled = self.post(pooled.reshape(1, -1)).reshape(-1)
                return pooled.reshape(1, 1, -1).repeat(batch_size, seq_len, 1)

            reference_nodes = encode_cached(fallback_graph)
            if isinstance(graphs, list) and len(graphs) == 1 and batch_size > 1:
                graph_batches: Any = [graphs[0]] * batch_size
            else:
                graph_batches = graphs
            embeddings: List[torch.Tensor] = []
            for b in range(batch_size):
                batch_graphs = graph_batches[b] if isinstance(graph_batches, list) and b < len(graph_batches) else graph_batches
                if not isinstance(batch_graphs, list):
                    batch_graphs = [batch_graphs] * seq_len
                timestep_embeddings: List[torch.Tensor] = []
                for t in range(seq_len):
                    graph = batch_graphs[t] if t < len(batch_graphs) else fallback_graph
                    nodes = encode_cached(graph)
                    if nodes is None:
                        pooled = torch.zeros(self.out_dim, dtype=torch.float32, device=device)
                    elif reference_nodes is not None and reference_nodes.shape == nodes.shape:
                        pooled = self._pool_nodes(nodes - reference_nodes)
                    else:
                        pooled = self._pool_nodes(nodes)
                    timestep_embeddings.append(self.post(pooled.reshape(1, -1)).reshape(-1))
                embeddings.append(torch.stack(timestep_embeddings, dim=0))
            return torch.stack(embeddings, dim=0)

        def reconstruction_loss(self, graph: Any = None) -> Optional[torch.Tensor]:
            if not self.mode.startswith("vgae"):
                return None
            graph = graph if graph is not None else self.reference_graph
            x, edge_index = _graph_to_tensors(
                graph,
                normalizer=self.normalizer,
                input_dim=self.input_dim,
                device=self._device(),
            )
            if x is None or edge_index is None:
                return None
            return self.encoder.reconstruction_loss(x, edge_index)

        def train_reconstruction(
            self,
            *,
            graph: Any = None,
            num_epochs: int = 100,
            learning_rate: float = 1e-3,
            weight_decay: float = 0.01,
            warmup_fraction: float = 0.05,
        ) -> List[float]:
            """Train the VGAE-style graph encoder with SGF notebook reconstruction loss."""

            losses: List[float] = []
            if self.reconstruction_loss(graph) is None:
                return losses
            optimizer = _make_adamw(self, learning_rate=learning_rate, weight_decay=weight_decay)
            scheduler = _WarmupCosineLR(
                optimizer,
                total_steps=max(1, int(num_epochs)),
                warmup_fraction=warmup_fraction,
            )
            self.train()
            for _epoch in range(num_epochs):
                loss = self.reconstruction_loss(graph)
                if loss is None:
                    break
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach().cpu().item()))
            return losses

        def set_frozen(self, frozen: bool = True) -> "GraphSequenceEncoder":
            for param in self.parameters():
                param.requires_grad_(not frozen)
            if frozen:
                self.eval()
            return self

        def save_pretrained(
            self,
            path: os.PathLike[str] | str,
            *,
            metadata: Optional[Dict[str, Any]] = None,
        ) -> str:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "graph_encoder": self.state_dict(),
                "config": {
                    "input_dim": self.input_dim,
                    "out_dim": self.out_dim,
                    "mode": self.mode,
                    "pool": self.pool,
                },
                "normalizer": asdict(self.normalizer),
                "metadata": _jsonable(metadata or {}),
            }
            torch.save(payload, target)
            return str(target)

        def load_pretrained(
            self,
            path: os.PathLike[str] | str,
            *,
            freeze: bool = True,
            strict: bool = True,
        ) -> Dict[str, Any]:
            payload = torch.load(path, map_location=self._device())
            state = payload.get("graph_encoder", payload.get("state_dict", payload))
            self.load_state_dict(state, strict=strict)
            if freeze:
                self.set_frozen(True)
            return payload


    class _GridEncoder(nn.Module):
        def __init__(self, in_channels: int, out_dim: int, pool_hw: int = 6):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv3d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool3d((1, pool_hw, pool_hw)),
                nn.Flatten(),
                nn.Linear(32 * pool_hw * pool_hw, out_dim),
                nn.Tanh(),
            )

        def forward(self, x):
            return self.net(x)


    class SGFActorNet(nn.Module):
        """Actor that proposes continuous normalized xyz actions."""

        def __init__(
            self,
            env: FloorPlanningEnv,
            normalizer: NormalizationStats,
            d_model: int = 200,
            n_layers: int = 3,
            n_heads: int = 4,
            dropout: float = 0.1,
            graph_encoder_mode: str = "gat_delta",
        ):
            super().__init__()
            self.env = env
            self.normalizer = normalizer
            self.grid_size = env.gridSize
            self.layers = env.fp_layers
            part = d_model // 5
            self.grid_encoder = _GridEncoder(3, part)
            self.graph_encoder = GraphSequenceEncoder(
                normalizer=normalizer,
                out_dim=part,
                mode=graph_encoder_mode,
                heads=n_heads,
                dropout=dropout,
                reference_graph=getattr(env, "fp_graph", None),
                pool="sum",
            )
            self.mod_encoder = nn.Sequential(nn.Linear(4, part), nn.Tanh())
            self.action_encoder = nn.Sequential(
                nn.Linear(5, part),
                nn.LayerNorm(part),
                nn.GELU(),
            )
            self.rtg_encoder = nn.Sequential(nn.Linear(3, part), nn.Tanh())
            token_dim = part * 5
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=token_dim,
                nhead=n_heads,
                dim_feedforward=token_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 3), nn.Sigmoid())

        def forward(self, grid, graphs, mod_feats, actions, rtgs=None, targets=None):
            device = next(self.parameters()).device
            grid_np = self.normalizer.normalize_grid(np.asarray(grid, dtype=np.float32))
            mod_np = self.normalizer.normalize_module_features(np.asarray(mod_feats, dtype=np.float32))
            actions_np = np.asarray(actions, dtype=np.float32)
            batch_size, seq_len = grid_np.shape[0], grid_np.shape[1]
            rtg_np = self.normalizer.normalize_rtg(rtgs, batch_size, seq_len)

            grid_t = torch.as_tensor(grid_np, dtype=torch.float32, device=device)
            mod_t = torch.as_tensor(mod_np, dtype=torch.float32, device=device)
            actions_t = torch.as_tensor(np.nan_to_num(actions_np), dtype=torch.float32, device=device)
            rtg_t = torch.as_tensor(rtg_np, dtype=torch.float32, device=device)

            # No legal-mask channel is stored in this actor call, so use ones.
            legal_channel = torch.ones(
                (batch_size, seq_len, 1, self.layers, self.grid_size, self.grid_size),
                dtype=torch.float32,
                device=device,
            )
            state_grid = torch.cat((grid_t, legal_channel), dim=2)
            grid_emb = self.grid_encoder(state_grid.reshape(batch_size * seq_len, 3, self.layers, self.grid_size, self.grid_size))
            grid_emb = grid_emb.reshape(batch_size, seq_len, -1)

            tokens = torch.cat(
                (
                    self.graph_encoder(graphs, batch_size, seq_len),
                    grid_emb,
                    self.mod_encoder(mod_t),
                    self.action_encoder(actions_t),
                    self.rtg_encoder(rtg_t),
                ),
                dim=-1,
            )
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
            )
            hidden = self.transformer(tokens, mask=causal_mask)
            pred_xyz = self.head(hidden)

            loss = None
            if targets is not None and seq_len > 1:
                targets_t = torch.as_tensor(np.asarray(targets, dtype=np.float32)[..., 2:5], dtype=torch.float32, device=device)
                pred = pred_xyz[:, :-1, :]
                target = targets_t[:, 1:, :]
                valid = torch.all(target >= 0.0, dim=-1)
                if torch.any(valid):
                    loss = F.mse_loss(pred[valid], target[valid])
                else:
                    loss = pred.sum() * 0.0
            return pred_xyz, loss


    class SGFCriticNet(nn.Module):
        """Autoregressive SGF critic that predicts normalized RTG vectors."""

        def __init__(
            self,
            env: FloorPlanningEnv,
            normalizer: NormalizationStats,
            d_model: int = 200,
            n_layers: int = 3,
            n_heads: int = 4,
            dropout: float = 0.1,
            graph_encoder_mode: str = "gat_delta",
            immediate_reward_head: bool = False,
            action_residual_head: bool = False,
        ):
            super().__init__()
            self.env = env
            self.normalizer = normalizer
            self.grid_size = env.gridSize
            self.layers = env.fp_layers
            self.immediate_reward_head_enabled = bool(immediate_reward_head)
            self.action_residual_head_enabled = bool(action_residual_head)
            part = d_model // 5
            token_dim = part * 5
            self.grid_encoder = _GridEncoder(3, part)
            self.graph_encoder = GraphSequenceEncoder(
                normalizer=normalizer,
                out_dim=part,
                mode=graph_encoder_mode,
                heads=n_heads,
                dropout=dropout,
                reference_graph=getattr(env, "fp_graph", None),
                pool="sum",
            )
            self.mod_encoder = nn.Sequential(nn.Linear(4, part), nn.Tanh())
            self.action_encoder = nn.Sequential(
                nn.Linear(5, part),
                nn.LayerNorm(part),
                nn.GELU(),
            )
            self.rtg_encoder = nn.Sequential(nn.Linear(3, part), nn.Tanh())
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=token_dim,
                nhead=n_heads,
                dim_feedforward=token_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 3))
            self.reward_head = (
                nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 3))
                if self.immediate_reward_head_enabled
                else None
            )
            self.action_residual_head = (
                nn.Sequential(
                    nn.Linear(5, part),
                    nn.LayerNorm(part),
                    nn.GELU(),
                    nn.Linear(part, 3),
                )
                if self.action_residual_head_enabled
                else None
            )

        def forward(
            self,
            grid,
            graphs,
            mod_feats,
            actions,
            rtgs=None,
            targets=None,
            shared_state: bool = False,
            return_reward: bool = False,
        ):
            device = next(self.parameters()).device
            grid_np = self.normalizer.normalize_grid(np.asarray(grid, dtype=np.float32))
            mod_np = self.normalizer.normalize_module_features(np.asarray(mod_feats, dtype=np.float32))
            actions_np = np.asarray(actions, dtype=np.float32)
            batch_size, seq_len = grid_np.shape[0], grid_np.shape[1]
            rtg_np = self.normalizer.normalize_rtg(rtgs, batch_size, seq_len)

            grid_t = torch.as_tensor(grid_np, dtype=torch.float32, device=device)
            mod_t = torch.as_tensor(mod_np, dtype=torch.float32, device=device)
            actions_t = torch.as_tensor(np.nan_to_num(actions_np), dtype=torch.float32, device=device)
            rtg_t = torch.as_tensor(rtg_np, dtype=torch.float32, device=device)

            legal_channel = torch.ones(
                (batch_size, seq_len, 1, self.layers, self.grid_size, self.grid_size),
                dtype=torch.float32,
                device=device,
            )
            state_grid = torch.cat((grid_t, legal_channel), dim=2)
            if shared_state and batch_size > 1:
                shared_grid = state_grid[:1]
                grid_emb = self.grid_encoder(shared_grid.reshape(seq_len, 3, self.layers, self.grid_size, self.grid_size))
                grid_emb = grid_emb.reshape(1, seq_len, -1).repeat(batch_size, 1, 1)
                graph_input = [graphs[0]] if isinstance(graphs, list) and len(graphs) > 0 else graphs
                graph_emb = self.graph_encoder(graph_input, 1, seq_len).repeat(batch_size, 1, 1)
                mod_emb = self.mod_encoder(mod_t[:1]).repeat(batch_size, 1, 1)
                rtg_emb = self.rtg_encoder(rtg_t[:1]).repeat(batch_size, 1, 1)
            else:
                grid_emb = self.grid_encoder(state_grid.reshape(batch_size * seq_len, 3, self.layers, self.grid_size, self.grid_size))
                grid_emb = grid_emb.reshape(batch_size, seq_len, -1)
                graph_emb = self.graph_encoder(graphs, batch_size, seq_len)
                mod_emb = self.mod_encoder(mod_t)
                rtg_emb = self.rtg_encoder(rtg_t)
            tokens = torch.cat(
                (
                    graph_emb,
                    grid_emb,
                    mod_emb,
                    self.action_encoder(actions_t),
                    rtg_emb,
                ),
                dim=-1,
            )
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
            )
            hidden = self.transformer(tokens, mask=causal_mask)
            if return_reward:
                if self.reward_head is None:
                    raise RuntimeError("SGFCriticNet was created without immediate_reward_head=True.")
                pred_reward = self.reward_head(hidden)
                if self.action_residual_head is not None:
                    pred_reward = pred_reward + self.action_residual_head(actions_t)
                return pred_reward, None
            pred_rtg = self.head(hidden)

            loss = None
            if targets is not None and seq_len > 1:
                target_np = self.normalizer.normalize_rtg(np.asarray(targets, dtype=np.float32), batch_size, seq_len)
                target_t = torch.as_tensor(target_np, dtype=torch.float32, device=device)
                pred = pred_rtg[:, :-1, :]
                target = target_t[:, 1:, :]
                candidate_xyz = torch.as_tensor(actions_np[:, :-1, 2:5], dtype=torch.float32, device=device)
                valid = torch.all(candidate_xyz >= 0.0, dim=-1)
                if torch.any(valid):
                    loss = F.l1_loss(pred[valid], target[valid])
                else:
                    loss = pred.sum() * 0.0
            return pred_rtg, loss


    class SGFValueNet(nn.Module):
        """Autoregressive state-value net that predicts normalized remaining RTG."""

        def __init__(
            self,
            env: FloorPlanningEnv,
            normalizer: NormalizationStats,
            d_model: int = 200,
            n_layers: int = 3,
            n_heads: int = 4,
            dropout: float = 0.1,
            graph_encoder_mode: str = "gat_delta",
        ):
            super().__init__()
            self.env = env
            self.normalizer = normalizer
            self.grid_size = env.gridSize
            self.layers = env.fp_layers
            part = d_model // 4
            token_dim = part * 4
            self.grid_encoder = _GridEncoder(3, part)
            self.graph_encoder = GraphSequenceEncoder(
                normalizer=normalizer,
                out_dim=part,
                mode=graph_encoder_mode,
                heads=n_heads,
                dropout=dropout,
                reference_graph=getattr(env, "fp_graph", None),
                pool="sum",
            )
            self.mod_encoder = nn.Sequential(nn.Linear(4, part), nn.Tanh())
            self.action_encoder = nn.Sequential(
                nn.Linear(5, part),
                nn.LayerNorm(part),
                nn.GELU(),
            )
            self.rtg_encoder = nn.Sequential(
                nn.Linear(3, part),
                nn.LayerNorm(part),
                nn.GELU(),
            )
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=token_dim,
                nhead=n_heads,
                dim_feedforward=token_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 3))

        def forward(self, grid, graphs, mod_feats, actions, rtgs=None, targets=None, shared_state: bool = False):
            device = next(self.parameters()).device
            grid_np = self.normalizer.normalize_grid(np.asarray(grid, dtype=np.float32))
            mod_np = self.normalizer.normalize_module_features(np.asarray(mod_feats, dtype=np.float32))
            actions_np = np.asarray(actions, dtype=np.float32)
            batch_size, seq_len = grid_np.shape[0], grid_np.shape[1]
            if rtgs is None:
                rtg_np = np.zeros((batch_size, seq_len, 3), dtype=np.float32)
            else:
                rtg_np = self.normalizer.normalize_rtg(rtgs, batch_size, seq_len)

            grid_t = torch.as_tensor(grid_np, dtype=torch.float32, device=device)
            mod_t = torch.as_tensor(mod_np, dtype=torch.float32, device=device)
            actions_t = torch.as_tensor(np.nan_to_num(actions_np), dtype=torch.float32, device=device)
            rtg_t = torch.as_tensor(rtg_np, dtype=torch.float32, device=device)

            legal_channel = torch.ones(
                (batch_size, seq_len, 1, self.layers, self.grid_size, self.grid_size),
                dtype=torch.float32,
                device=device,
            )
            state_grid = torch.cat((grid_t, legal_channel), dim=2)
            if shared_state and batch_size > 1:
                shared_grid = state_grid[:1]
                grid_emb = self.grid_encoder(shared_grid.reshape(seq_len, 3, self.layers, self.grid_size, self.grid_size))
                grid_emb = grid_emb.reshape(1, seq_len, -1).repeat(batch_size, 1, 1)
                graph_input = [graphs[0]] if isinstance(graphs, list) and len(graphs) > 0 else graphs
                graph_emb = self.graph_encoder(graph_input, 1, seq_len).repeat(batch_size, 1, 1)
                mod_emb = self.mod_encoder(mod_t[:1]).repeat(batch_size, 1, 1)
            else:
                grid_emb = self.grid_encoder(state_grid.reshape(batch_size * seq_len, 3, self.layers, self.grid_size, self.grid_size))
                grid_emb = grid_emb.reshape(batch_size, seq_len, -1)
                graph_emb = self.graph_encoder(graphs, batch_size, seq_len)
                mod_emb = self.mod_encoder(mod_t)
            action_prompt_emb = self.action_encoder(actions_t) + self.rtg_encoder(rtg_t)
            tokens = torch.cat(
                (
                    graph_emb,
                    grid_emb,
                    mod_emb,
                    action_prompt_emb,
                ),
                dim=-1,
            )
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
            )
            hidden = self.transformer(tokens, mask=causal_mask)
            pred_value = self.head(hidden)

            loss = None
            if targets is not None and seq_len > 1:
                target_np = self.normalizer.normalize_rtg(np.asarray(targets, dtype=np.float32), batch_size, seq_len)
                target_t = torch.as_tensor(target_np, dtype=torch.float32, device=device)
                pred = pred_value[:, 1:, :]
                target = target_t[:, 1:, :]
                action_xyz = torch.as_tensor(actions_np[:, 1:, 2:5], dtype=torch.float32, device=device)
                valid = torch.all(action_xyz >= 0.0, dim=-1)
                if torch.any(valid):
                    loss = F.l1_loss(pred[valid], target[valid])
                else:
                    loss = pred.sum() * 0.0
            return pred_value, loss

        def forward_candidate_suffix(
            self,
            *,
            prefix_grid,
            prefix_graphs,
            prefix_mod_feats,
            prefix_actions,
            prefix_rtgs=None,
            candidate_grid,
            candidate_graphs,
            candidate_mod_feats,
            candidate_actions,
            candidate_rtgs=None,
        ) -> torch.Tensor:
            """Evaluate candidate final tokens while sharing the common prefix.

            This is equivalent to running ``forward`` on ``k`` full sequences
            made from ``prefix + candidate_i`` in eval mode, but avoids
            re-encoding the identical grid/graph/module/action prefix for every
            candidate. The transformer width is unchanged; the RTG prompt is
            folded into the action stream.
            """

            device = next(self.parameters()).device
            prefix_grid_np = self.normalizer.normalize_grid(np.asarray(prefix_grid, dtype=np.float32))
            prefix_mod_np = self.normalizer.normalize_module_features(np.asarray(prefix_mod_feats, dtype=np.float32))
            prefix_actions_np = np.asarray(prefix_actions, dtype=np.float32)
            candidate_grid_np = self.normalizer.normalize_grid(np.asarray(candidate_grid, dtype=np.float32))
            candidate_mod_np = self.normalizer.normalize_module_features(np.asarray(candidate_mod_feats, dtype=np.float32))
            candidate_actions_np = np.asarray(candidate_actions, dtype=np.float32)

            if prefix_grid_np.shape[0] != 1:
                raise ValueError("forward_candidate_suffix expects a single shared prefix batch")
            batch_size = int(candidate_grid_np.shape[0])
            prefix_len = int(prefix_grid_np.shape[1])
            candidate_len = int(candidate_grid_np.shape[1])
            if candidate_len != 1:
                raise ValueError("forward_candidate_suffix expects one candidate suffix token per batch item")
            if prefix_rtgs is None:
                prefix_rtg_np = np.zeros((1, prefix_len, 3), dtype=np.float32)
            else:
                prefix_rtg_np = self.normalizer.normalize_rtg(prefix_rtgs, 1, prefix_len)
            if candidate_rtgs is None:
                candidate_rtg_np = np.zeros((batch_size, candidate_len, 3), dtype=np.float32)
            else:
                candidate_rtg_np = self.normalizer.normalize_rtg(candidate_rtgs, batch_size, candidate_len)

            prefix_grid_t = torch.as_tensor(prefix_grid_np, dtype=torch.float32, device=device)
            prefix_mod_t = torch.as_tensor(prefix_mod_np, dtype=torch.float32, device=device)
            prefix_actions_t = torch.as_tensor(np.nan_to_num(prefix_actions_np), dtype=torch.float32, device=device)
            prefix_rtg_t = torch.as_tensor(prefix_rtg_np, dtype=torch.float32, device=device)
            candidate_grid_t = torch.as_tensor(candidate_grid_np, dtype=torch.float32, device=device)
            candidate_mod_t = torch.as_tensor(candidate_mod_np, dtype=torch.float32, device=device)
            candidate_actions_t = torch.as_tensor(np.nan_to_num(candidate_actions_np), dtype=torch.float32, device=device)
            candidate_rtg_t = torch.as_tensor(candidate_rtg_np, dtype=torch.float32, device=device)

            prefix_legal = torch.ones(
                (1, prefix_len, 1, self.layers, self.grid_size, self.grid_size),
                dtype=torch.float32,
                device=device,
            )
            prefix_state_grid = torch.cat((prefix_grid_t, prefix_legal), dim=2)
            prefix_grid_emb = self.grid_encoder(
                prefix_state_grid.reshape(prefix_len, 3, self.layers, self.grid_size, self.grid_size)
            ).reshape(1, prefix_len, -1)
            prefix_grid_emb = prefix_grid_emb.repeat(batch_size, 1, 1)
            prefix_graph_emb = self.graph_encoder(prefix_graphs, 1, prefix_len).repeat(batch_size, 1, 1)
            prefix_mod_emb = self.mod_encoder(prefix_mod_t).repeat(batch_size, 1, 1)
            prefix_action_emb = (
                self.action_encoder(prefix_actions_t) + self.rtg_encoder(prefix_rtg_t)
            ).repeat(batch_size, 1, 1)

            candidate_legal = torch.ones(
                (batch_size, candidate_len, 1, self.layers, self.grid_size, self.grid_size),
                dtype=torch.float32,
                device=device,
            )
            candidate_state_grid = torch.cat((candidate_grid_t, candidate_legal), dim=2)
            candidate_grid_emb = self.grid_encoder(
                candidate_state_grid.reshape(batch_size * candidate_len, 3, self.layers, self.grid_size, self.grid_size)
            ).reshape(batch_size, candidate_len, -1)
            candidate_graph_emb = self.graph_encoder(candidate_graphs, batch_size, candidate_len)
            candidate_mod_emb = self.mod_encoder(candidate_mod_t)
            candidate_action_emb = self.action_encoder(candidate_actions_t) + self.rtg_encoder(candidate_rtg_t)

            prefix_tokens = torch.cat(
                (
                    prefix_graph_emb,
                    prefix_grid_emb,
                    prefix_mod_emb,
                    prefix_action_emb,
                ),
                dim=-1,
            )
            candidate_tokens = torch.cat(
                (
                    candidate_graph_emb,
                    candidate_grid_emb,
                    candidate_mod_emb,
                    candidate_action_emb,
                ),
                dim=-1,
            )
            tokens = torch.cat((prefix_tokens, candidate_tokens), dim=1)
            seq_len = int(tokens.shape[1])
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
            )
            hidden = self.transformer(tokens, mask=causal_mask)
            return self.head(hidden)


class TorchPlannerMixin:
    def save_model(self, path: os.PathLike[str] | str) -> str:
        _require_torch()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), target)
        return str(target)

    def load_model(self, path: os.PathLike[str] | str):
        _require_torch()
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.load_state_dict(state)
        return self


class SGFPlanner(BaseFloorplanner, TorchPlannerMixin):
    """Actor + nearest-legal-action planner inspired by the SGF notebooks."""

    name = "sgf"

    def __init__(
        self,
        env: FloorPlanningEnv,
        *,
        normalizer: Optional[NormalizationStats] = None,
        d_model: int = 200,
        n_layers: int = 3,
        n_heads: int = 4,
        learning_rate: float = 5e-4,
        critic_learning_rate: float = 5e-4,
        weight_decay: float = 0.05,
        critic_weight_decay: float = 0.01,
        warmup_fraction: float = 0.05,
        k_nearest: int = 16,
        critic_distance_weights: Optional[Sequence[float]] = None,
        critic_min_improvement: float = 0.0,
        critic_target_mode: str = "next_rtg",
        critic_selection_mode: str = "distance",
        critic_objective_weights: Optional[Sequence[float]] = None,
        critic_reward_aux_weight: float = 0.0,
        critic_reward_aux_dims: Optional[Sequence[float]] = None,
        critic_immediate_reward_head: bool = False,
        critic_action_residual: bool = False,
        train_value_head: Optional[bool] = None,
        use_critic_after_training: bool = True,
        graph_encoder_mode: str = "gat_delta",
        graph_encoder_path: Optional[os.PathLike[str] | str] = None,
        freeze_loaded_graph_encoder: bool = True,
        device: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        _require_torch()
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.env = env
        self.normalizer = normalizer or NormalizationStats.from_env(env)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if critic_selection_mode == "immediate_reward":
            critic_immediate_reward_head = True
        self.actor = SGFActorNet(
            env,
            self.normalizer,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            graph_encoder_mode=graph_encoder_mode,
        ).to(self.device)
        self.critic = SGFCriticNet(
            env,
            self.normalizer,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            graph_encoder_mode=graph_encoder_mode,
            immediate_reward_head=critic_immediate_reward_head,
            action_residual_head=critic_action_residual,
        ).to(self.device)
        self.value_net = SGFValueNet(
            env,
            self.normalizer,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            graph_encoder_mode=graph_encoder_mode,
        ).to(self.device)
        if graph_encoder_path is not None:
            self.load_graph_encoder(graph_encoder_path, freeze=freeze_loaded_graph_encoder)
        self.learning_rate = float(learning_rate)
        self.critic_learning_rate = float(critic_learning_rate)
        self.weight_decay = float(weight_decay)
        self.critic_weight_decay = float(critic_weight_decay)
        self.warmup_fraction = float(warmup_fraction)
        self.actor_optimizer = _make_adamw(
            self.actor,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        self.critic_optimizer = _make_adamw(
            self.critic,
            learning_rate=self.critic_learning_rate,
            weight_decay=self.critic_weight_decay,
        )
        self.value_optimizer = _make_adamw(
            self.value_net,
            learning_rate=self.critic_learning_rate,
            weight_decay=self.critic_weight_decay,
        )
        self.k_nearest = int(k_nearest)
        distance_weights = np.asarray(
            critic_distance_weights if critic_distance_weights is not None else [1.0, 1.0, 1.0],
            dtype=np.float32,
        ).reshape(-1)
        if distance_weights.size < 3:
            distance_weights = np.pad(distance_weights, (0, 3 - distance_weights.size), constant_values=1.0)
        self.critic_distance_weights = distance_weights[:3]
        self.critic_min_improvement = float(critic_min_improvement)
        if critic_target_mode not in {"current_rtg", "next_rtg"}:
            raise ValueError("critic_target_mode must be 'current_rtg' or 'next_rtg'")
        self.critic_target_mode = critic_target_mode
        if critic_selection_mode not in {"distance", "objective", "value_lookahead", "immediate_reward"}:
            raise ValueError("critic_selection_mode must be 'distance', 'objective', 'value_lookahead', or 'immediate_reward'")
        self.critic_selection_mode = critic_selection_mode
        self.train_value_head = bool(critic_selection_mode == "value_lookahead" if train_value_head is None else train_value_head)
        self.critic_reward_aux_weight = float(critic_reward_aux_weight)
        reward_dims = np.asarray(
            critic_reward_aux_dims if critic_reward_aux_dims is not None else [1.0, 1.0, 0.0],
            dtype=np.float32,
        ).reshape(-1)
        if reward_dims.size < 3:
            reward_dims = np.pad(reward_dims, (0, 3 - reward_dims.size), constant_values=0.0)
        self.critic_reward_aux_dims = reward_dims[:3]
        self.critic_immediate_reward_head = bool(critic_immediate_reward_head)
        self.critic_action_residual = bool(critic_action_residual)
        objective_weights = np.asarray(
            critic_objective_weights if critic_objective_weights is not None else [1.0, -1.0, 0.0],
            dtype=np.float32,
        ).reshape(-1)
        if objective_weights.size < 3:
            objective_weights = np.pad(objective_weights, (0, 3 - objective_weights.size), constant_values=0.0)
        self.critic_objective_weights = objective_weights[:3]
        self.use_critic_after_training = bool(use_critic_after_training)
        self.critic_trained = False
        self.value_trained = False
        self.previous_action = np.asarray([-1, -1, -1, -1, -1], dtype=np.float32)
        self.target_reward = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
        self.decision_trace: List[Dict[str, Any]] = []

    def state_dict(self):
        state = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "normalizer": asdict(self.normalizer),
            "critic_trained": self.critic_trained,
            "critic_immediate_reward_head": self.critic_immediate_reward_head,
            "critic_action_residual": self.critic_action_residual,
            "critic_reward_aux_weight": self.critic_reward_aux_weight,
            "critic_reward_aux_dims": self.critic_reward_aux_dims,
        }
        if self.train_value_head or self.value_trained or self.critic_selection_mode == "value_lookahead":
            state["value"] = self.value_net.state_dict()
            state["value_trained"] = self.value_trained
            state["train_value_head"] = self.train_value_head
        return state

    def _prepare_legacy_sequence_state(self, module, module_state, *, label: str):
        prepared = dict(module_state)
        current_keys = set(module.state_dict().keys())
        legacy_action_encoder = (
            "action_encoder.0.weight" in prepared
            and "action_encoder.1.weight" not in prepared
            and "action_encoder.1.weight" in current_keys
        )
        if legacy_action_encoder:
            module.action_encoder = nn.Sequential(
                module.action_encoder[0],
                nn.Tanh(),
            ).to(self.device)

        legacy_gat_keys = [key for key in prepared if key.endswith(".lin_src.weight")]
        for source_key in legacy_gat_keys:
            destination_key = source_key.replace(".lin_src.weight", ".lin_dst.weight")
            current_key = source_key.replace(".lin_src.weight", ".lin.weight")
            if current_key not in current_keys:
                continue
            source_weight = prepared[source_key]
            destination_weight = prepared.get(destination_key)
            if destination_weight is not None and not torch.equal(source_weight, destination_weight):
                raise RuntimeError(
                    f"Cannot migrate legacy SGF {label} GAT weights because "
                    f"{source_key} and {destination_key} differ."
                )
            prepared[current_key] = source_weight
            prepared.pop(source_key)
            prepared.pop(destination_key, None)

        if legacy_action_encoder or legacy_gat_keys:
            print(
                f"[sgf] loading legacy-compatible {label} checkpoint "
                f"action_encoder={'tanh' if legacy_action_encoder else 'current'} "
                f"gat_keys_migrated={len(legacy_gat_keys)}",
                flush=True,
            )
        return prepared

    def load_state_dict(self, state):
        normalizer_state = state.get("normalizer")
        if normalizer_state is not None:
            self.normalizer = NormalizationStats(
                grid_size=int(normalizer_state["grid_size"]),
                layers=int(normalizer_state["layers"]),
                module_feature_scale=np.asarray(normalizer_state["module_feature_scale"], dtype=np.float32),
                wire_scale=float(normalizer_state["wire_scale"]),
                graph_feature_scale=np.asarray(normalizer_state["graph_feature_scale"], dtype=np.float32),
                rtg_scale=np.asarray(normalizer_state["rtg_scale"], dtype=np.float32),
            )
            self.actor.normalizer = self.normalizer
            self.critic.normalizer = self.normalizer
            self.value_net.normalizer = self.normalizer
        critic_state = state.get("critic")
        if critic_state is not None:
            critic_keys = set(critic_state.keys())
            if any(key.startswith("net.") for key in critic_keys) and not any(
                key.startswith("transformer.") for key in critic_keys
            ):
                raise RuntimeError(
                    "This SGF checkpoint contains the legacy scalar MLP critic. "
                    "Retrain SGF with the current vector RTG critic before using critic-guided evaluation."
                )
        actor_state = self._prepare_legacy_sequence_state(
            self.actor,
            state["actor"],
            label="actor",
        )
        critic_state = self._prepare_legacy_sequence_state(
            self.critic,
            state["critic"],
            label="critic",
        )
        self.actor.load_state_dict(actor_state)
        critic_result = self.critic.load_state_dict(critic_state, strict=False)
        allowed_missing = {
            key
            for key in self.critic.state_dict().keys()
            if key.startswith("reward_head.") or key.startswith("action_residual_head.")
        }
        bad_missing = [key for key in critic_result.missing_keys if key not in allowed_missing]
        bad_unexpected = [
            key
            for key in critic_result.unexpected_keys
            if not (key.startswith("reward_head.") or key.startswith("action_residual_head."))
        ]
        if bad_missing or bad_unexpected:
            raise RuntimeError(
                "Incompatible SGF critic checkpoint. "
                f"missing={bad_missing} unexpected={bad_unexpected}"
            )
        if "value" in state:
            value_result = self.value_net.load_state_dict(state["value"], strict=False)
            allowed_missing = {
                key
                for key in self.value_net.state_dict().keys()
                if key.startswith("rtg_encoder.")
            }
            bad_missing = [key for key in value_result.missing_keys if key not in allowed_missing]
            bad_unexpected = list(value_result.unexpected_keys)
            if bad_missing or bad_unexpected:
                raise RuntimeError(
                    "Incompatible SGF value-head checkpoint. "
                    f"missing={bad_missing} unexpected={bad_unexpected}"
                )
        self.critic_trained = bool(state.get("critic_trained", True))
        self.value_trained = bool(state.get("value_trained", "value" in state))

    def freeze_graph_encoder(self, frozen: bool = True) -> "SGFPlanner":
        self.actor.graph_encoder.set_frozen(frozen)
        self.critic.graph_encoder.set_frozen(frozen)
        self.value_net.graph_encoder.set_frozen(frozen)
        return self

    def save_graph_encoder(
        self,
        path: Optional[os.PathLike[str] | str] = None,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        target = Path(path) if path is not None else DEFAULT_MODEL_DIR / f"{self.name}_graph_encoder.pt"
        return self.actor.graph_encoder.save_pretrained(
            target,
            metadata={
                "planner": self.name,
                "dataset": getattr(self.env, "dataset_name", None),
                **(metadata or {}),
            },
        )

    def load_graph_encoder(
        self,
        path: os.PathLike[str] | str,
        *,
        freeze: bool = True,
        strict: bool = True,
    ) -> Dict[str, Any]:
        payload = self.actor.graph_encoder.load_pretrained(path, freeze=freeze, strict=strict)
        self.critic.graph_encoder.load_pretrained(path, freeze=freeze, strict=strict)
        self.value_net.graph_encoder.load_pretrained(path, freeze=freeze, strict=strict)
        return payload

    def pretrain_graph_encoder(
        self,
        num_epochs: int = 100,
        learning_rate: float = 1e-3,
        *,
        save_path: Optional[os.PathLike[str] | str] = None,
        freeze_after: bool = True,
    ) -> List[float]:
        losses = self.actor.graph_encoder.train_reconstruction(
            num_epochs=num_epochs,
            learning_rate=learning_rate,
        )
        if save_path is not None:
            self.save_graph_encoder(save_path, metadata={"num_epochs": num_epochs, "final_loss": losses[-1] if losses else None})
        if freeze_after and losses:
            self.freeze_graph_encoder(True)
        return losses

    def fit_rtg_scale_from_trajectories(self, trajectories) -> np.ndarray:
        """Use the offline RTG distribution for SGF prompt/critic normalization."""

        rtg_values: List[np.ndarray] = []
        skipped = 0
        for trajectory in getattr(trajectories, "trajectories", []):
            for step in trajectory:
                if "reward_to_go" not in step:
                    continue
                value = np.asarray(step["reward_to_go"], dtype=np.float32).reshape(-1)[:3]
                if value.size < 3:
                    value = np.pad(value, (0, 3 - value.size), constant_values=0.0).astype(np.float32)
                if (not np.all(np.isfinite(value))) or np.max(np.abs(value)) >= INVALID_RTG_ABS:
                    skipped += 1
                    continue
                rtg_values.append(value)
        if not rtg_values:
            return self.normalizer.rtg_scale
        scale = np.max(np.abs(np.asarray(rtg_values, dtype=np.float32)), axis=0)
        scale = np.maximum(scale, 1.0).astype(np.float32)
        self.normalizer.rtg_scale = scale
        self.actor.normalizer = self.normalizer
        self.critic.normalizer = self.normalizer
        self.value_net.normalizer = self.normalizer
        if skipped:
            print(f"[sgf] ignored {skipped} invalid RTG values while fitting rtg_scale={scale.tolist()}", flush=True)
        else:
            print(f"[sgf] fitted rtg_scale={scale.tolist()}", flush=True)
        return scale

    def _nearest_legal_candidates(
        self,
        env: FloorPlanningEnv,
        state: Sequence[Any],
        proposed_xyz: Sequence[float],
        k: Optional[int] = None,
    ) -> List[Tuple[int, np.ndarray, float]]:
        selected_module, orientation = state[-1]
        if selected_module is None or int(selected_module) < 0:
            return []
        mask = np.asarray(state[3], dtype=np.float32)
        legal = np.argwhere(mask > BIG_NEGATIVE_FLOAT / 10.0)
        if legal.size == 0:
            return []
        target = np.asarray(proposed_xyz, dtype=np.float32).reshape(1, 3)
        reps = np.asarray(
            [
                [
                    x / max(1, env.gridSize - 1),
                    y / max(1, env.gridSize - 1),
                    z / max(1, env.fp_layers - 1),
                ]
                for x, y, z in legal
            ],
            dtype=np.float32,
        )
        distances = np.linalg.norm(reps - target, axis=1)
        order = np.argsort(distances)[: max(1, int(k or self.k_nearest))]
        candidates = []
        for idx in order:
            x, y, z = legal[idx]
            total_action = env.tuple_to_action(int(selected_module), int(orientation), int(x), int(y), int(z))
            candidates.append((int(total_action), reps[idx], float(distances[idx])))
        return candidates

    def train_offline(
        self,
        trajectories,
        num_epochs: int = 5,
        batch_size: int = 4,
        *,
        schedule_epochs: Optional[int] = None,
        checkpoint_dir: Optional[os.PathLike[str] | str] = None,
        resume: bool = False,
        checkpoint_every: int = 1,
        checkpoint_metadata: Optional[Dict[str, Any]] = None,
        checkpoint_keep_latest_only: bool = False,
    ) -> Dict[str, List[float]]:
        trajectories.compute_reward_to_go()
        loaded_resume = False
        actor_losses: List[float] = []
        critic_losses: List[float] = []
        critic_reward_losses: List[float] = []
        value_losses: List[float] = []
        actor_output_stats: List[Dict[str, Any]] = []
        critic_output_stats: List[Dict[str, Any]] = []
        value_output_stats: List[Dict[str, Any]] = []
        traj_size = len(trajectories.trajectories)
        # Stop at the reported checkpoint without shortening the cosine schedule.
        horizon = num_epochs if schedule_epochs is None else schedule_epochs
        if horizon < num_epochs:
            raise ValueError("The schedule must cover all requested training epochs.")
        total_steps = _training_steps(traj_size, batch_size, horizon)
        actor_scheduler = _WarmupCosineLR(
            self.actor_optimizer,
            total_steps=total_steps,
            warmup_fraction=self.warmup_fraction,
        )
        critic_scheduler = _WarmupCosineLR(
            self.critic_optimizer,
            total_steps=total_steps,
            warmup_fraction=self.warmup_fraction,
        )
        train_value = bool(self.train_value_head)
        value_scheduler = (
            _WarmupCosineLR(
                self.value_optimizer,
                total_steps=total_steps,
                warmup_fraction=self.warmup_fraction,
            )
            if train_value
            else None
        )
        total_epochs = max(1, int(num_epochs))
        start_epoch = 0
        if resume:
            payload = _load_resume_checkpoint(
                self,
                checkpoint_dir=checkpoint_dir,
                planner_name=self.name,
                phase="offline",
            )
            if payload is not None:
                optimizer_states = payload.get("optimizer_states", {})
                if optimizer_states.get("actor") is not None:
                    self.actor_optimizer.load_state_dict(optimizer_states["actor"])
                if optimizer_states.get("critic") is not None:
                    self.critic_optimizer.load_state_dict(optimizer_states["critic"])
                if train_value and optimizer_states.get("value") is not None:
                    self.value_optimizer.load_state_dict(optimizer_states["value"])
                scheduler_states = payload.get("scheduler_states", {})
                if scheduler_states.get("actor") is not None:
                    actor_scheduler.load_state_dict(scheduler_states["actor"])
                if scheduler_states.get("critic") is not None:
                    critic_scheduler.load_state_dict(scheduler_states["critic"])
                if train_value and value_scheduler is not None and scheduler_states.get("value") is not None:
                    value_scheduler.load_state_dict(scheduler_states["value"])
                history = payload.get("history", {})
                actor_losses = list(history.get("actor_loss", []))
                critic_losses = list(history.get("critic_loss", []))
                critic_reward_losses = list(history.get("critic_reward_loss", []))
                value_losses = list(history.get("value_loss", []))
                actor_output_stats = list(history.get("actor_output_stats", []))
                critic_output_stats = list(history.get("critic_output_stats", []))
                value_output_stats = list(history.get("value_output_stats", []))
                start_epoch = min(total_epochs, int(payload.get("index", len(actor_losses))))
                loaded_resume = True
        if not loaded_resume:
            self.fit_rtg_scale_from_trajectories(trajectories)
        if start_epoch >= total_epochs:
            self.critic_trained = True
            print(f"[sgf] train_offline already complete at epoch={start_epoch}/{total_epochs}", flush=True)
            result = {
                "actor_loss": actor_losses,
                "critic_loss": critic_losses,
                "critic_reward_loss": critic_reward_losses,
                "actor_output_stats": actor_output_stats,
                "critic_output_stats": critic_output_stats,
                "resumed_from_epoch": start_epoch,
            }
            if train_value:
                result["value_loss"] = value_losses
                result["value_output_stats"] = value_output_stats
            return result

        start_time = time.time()
        progress_every = _progress_every(total_epochs, env_var="SGF_TRAIN_PROGRESS_EVERY", default=1)
        print(
            "[sgf] train_offline start "
            f"epochs={total_epochs} batch_size={batch_size} trajectories={traj_size} "
            f"grid={self.env.gridSize} layers={self.env.fp_layers} "
            f"start_epoch={start_epoch} checkpoint_latest_only={bool(checkpoint_keep_latest_only)}",
            flush=True,
        )
        for epoch in range(start_epoch, total_epochs):
            epoch_actor, epoch_critic, epoch_critic_reward, epoch_value = [], [], [], []
            epoch_actor_pred: List[np.ndarray] = []
            epoch_actor_target: List[np.ndarray] = []
            epoch_critic_pred: List[np.ndarray] = []
            epoch_critic_target: List[np.ndarray] = []
            epoch_value_pred: List[np.ndarray] = []
            epoch_value_target: List[np.ndarray] = []
            for i in range(0, traj_size, batch_size):
                state_batch = trajectories.get_item_idx(i, i + batch_size, "state")
                action_batch = trajectories.get_item_idx(i, i + batch_size, "action")
                rtg_batch = trajectories.get_item_idx(i, i + batch_size, "reward_to_go")
                reward_batch = trajectories.get_item_idx(i, i + batch_size, "reward")
                if not state_batch:
                    continue
                state_batch, actions, rtgs = _pad_trajectory_batches(state_batch, action_batch, rtg_batch)
                rewards = _pad_reward_batch(reward_batch, actions.shape[1])
                grids, graphs, mod_feats, _legal_masks, _action_reps, _selected = trajectories.unpack_state(state_batch)
                pred_xyz, actor_loss = self.actor(
                    grid=grids,
                    graphs=graphs,
                    mod_feats=mod_feats,
                    actions=actions,
                    rtgs=rtgs,
                    targets=actions,
                )
                if actor_loss is not None:
                    with torch.no_grad():
                        target_xyz = torch.as_tensor(actions[..., 2:5], dtype=torch.float32, device=pred_xyz.device)
                        valid_actor = torch.all(target_xyz[:, 1:, :] >= 0.0, dim=-1)
                        if torch.any(valid_actor):
                            epoch_actor_pred.append(pred_xyz[:, :-1, :][valid_actor].detach().cpu().numpy())
                            epoch_actor_target.append(target_xyz[:, 1:, :][valid_actor].detach().cpu().numpy())
                    self.actor_optimizer.zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                    self.actor_optimizer.step()
                    actor_scheduler.step()
                    epoch_actor.append(float(actor_loss.detach().cpu().item()))

                if actions.shape[1] > 1:
                    critic_actions = np.roll(actions, shift=-1, axis=1)
                    # At position t, the critic sees state_t, candidate action_t,
                    # and prompt/current RTG_t. The target must be RTG_{t+1};
                    # using RTG_t here lets the critic solve the loss by copying
                    # the RTG input and ignore the action.
                    critic_targets = rtgs
                    predicted_rtg, critic_loss = self.critic(
                        grid=grids,
                        graphs=graphs,
                        mod_feats=mod_feats,
                        actions=critic_actions,
                        rtgs=rtgs,
                        targets=critic_targets,
                    )
                    if critic_loss is not None:
                        total_critic_loss = critic_loss
                        with torch.no_grad():
                            target_np = self.normalizer.normalize_rtg(
                                critic_targets,
                                critic_targets.shape[0],
                                critic_targets.shape[1],
                            )
                            target_t = torch.as_tensor(
                                target_np[:, 1:, :],
                                dtype=torch.float32,
                                device=predicted_rtg.device,
                            )
                            valid_critic = torch.all(
                                torch.as_tensor(
                                    critic_actions[:, :-1, 2:5],
                                    dtype=torch.float32,
                                    device=predicted_rtg.device,
                                )
                                >= 0.0,
                                dim=-1,
                            )
                            if torch.any(valid_critic):
                                epoch_critic_pred.append(predicted_rtg[:, :-1, :][valid_critic].detach().cpu().numpy())
                                epoch_critic_target.append(target_t[valid_critic].detach().cpu().numpy())
                        if self.critic_reward_aux_weight > 0.0 and self.critic_immediate_reward_head:
                            predicted_reward, _reward_loss_unused = self.critic(
                                grid=grids,
                                graphs=graphs,
                                mod_feats=mod_feats,
                                actions=critic_actions,
                                rtgs=rtgs,
                                targets=None,
                                return_reward=True,
                            )
                            reward_target = torch.as_tensor(
                                rewards[:, 1:, :],
                                dtype=torch.float32,
                                device=predicted_reward.device,
                            )
                            reward_pred = predicted_reward[:, :-1, :]
                            reward_weights = torch.as_tensor(
                                self.critic_reward_aux_dims.reshape(1, 1, 3),
                                dtype=torch.float32,
                                device=predicted_reward.device,
                            )
                            valid_reward = valid_critic & torch.all(
                                reward_target > (BIG_NEGATIVE_FLOAT / 10.0),
                                dim=-1,
                            )
                            if torch.any(valid_reward):
                                reward_error = (reward_pred - reward_target) * reward_weights
                                reward_loss = F.smooth_l1_loss(
                                    reward_error[valid_reward],
                                    torch.zeros_like(reward_error[valid_reward]),
                                    beta=0.1,
                                )
                            else:
                                reward_loss = predicted_reward.sum() * 0.0
                            total_critic_loss = total_critic_loss + self.critic_reward_aux_weight * reward_loss
                            epoch_critic_reward.append(float(reward_loss.detach().cpu().item()))
                        self.critic_optimizer.zero_grad()
                        total_critic_loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                        self.critic_optimizer.step()
                        critic_scheduler.step()
                        epoch_critic.append(float(critic_loss.detach().cpu().item()))

                if train_value:
                    value_prompt_rtgs = np.roll(rtgs, shift=1, axis=1)
                    value_prompt_rtgs[:, 0, :] = 0.0
                    value_pred, value_loss = self.value_net(
                        grid=grids,
                        graphs=graphs,
                        mod_feats=mod_feats,
                        actions=actions,
                        rtgs=value_prompt_rtgs,
                        targets=rtgs,
                    )
                    if value_loss is not None:
                        with torch.no_grad():
                            target_np = self.normalizer.normalize_rtg(rtgs, rtgs.shape[0], rtgs.shape[1])
                            target_t = torch.as_tensor(
                                target_np[:, 1:, :],
                                dtype=torch.float32,
                                device=value_pred.device,
                            )
                            valid_value = torch.all(
                                torch.as_tensor(actions[:, 1:, 2:5], dtype=torch.float32, device=value_pred.device) >= 0.0,
                                dim=-1,
                            )
                            if torch.any(valid_value):
                                epoch_value_pred.append(value_pred[:, 1:, :][valid_value].detach().cpu().numpy())
                                epoch_value_target.append(target_t[valid_value].detach().cpu().numpy())
                        self.value_optimizer.zero_grad()
                        value_loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 1.0)
                        self.value_optimizer.step()
                        if value_scheduler is not None:
                            value_scheduler.step()
                        epoch_value.append(float(value_loss.detach().cpu().item()))
            actor_losses.append(float(np.mean(epoch_actor)) if epoch_actor else 0.0)
            critic_losses.append(float(np.mean(epoch_critic)) if epoch_critic else 0.0)
            critic_reward_losses.append(float(np.mean(epoch_critic_reward)) if epoch_critic_reward else 0.0)
            if train_value:
                value_losses.append(float(np.mean(epoch_value)) if epoch_value else 0.0)
            if epoch_actor_pred:
                actor_pred_np = np.concatenate(epoch_actor_pred, axis=0)
                actor_target_np = np.concatenate(epoch_actor_target, axis=0)
                actor_error_np = actor_pred_np - actor_target_np
                actor_output_stats.append(
                    {
                        "pred": _tensor_stats(actor_pred_np),
                        "target": _tensor_stats(actor_target_np),
                        "abs_error_mean": float(np.mean(np.abs(actor_error_np))),
                        "lr": _optimizer_lr(self.actor_optimizer),
                    }
                )
            else:
                actor_output_stats.append({"pred": _tensor_stats([]), "target": _tensor_stats([]), "abs_error_mean": 0.0, "lr": _optimizer_lr(self.actor_optimizer)})
            if epoch_critic_pred:
                critic_pred_np = np.concatenate(epoch_critic_pred, axis=0)
                critic_target_np = np.concatenate(epoch_critic_target, axis=0)
                critic_output_stats.append(
                    {
                        "pred": _tensor_stats(critic_pred_np),
                        "target": _tensor_stats(critic_target_np),
                        "abs_error_mean": float(np.mean(np.abs(critic_pred_np - critic_target_np))),
                        "lr": _optimizer_lr(self.critic_optimizer),
                    }
                )
            else:
                critic_output_stats.append({"pred": _tensor_stats([]), "target": _tensor_stats([]), "abs_error_mean": 0.0, "lr": _optimizer_lr(self.critic_optimizer)})
            if train_value and epoch_value_pred:
                value_pred_np = np.concatenate(epoch_value_pred, axis=0)
                value_target_np = np.concatenate(epoch_value_target, axis=0)
                value_output_stats.append(
                    {
                        "pred": _tensor_stats(value_pred_np),
                        "target": _tensor_stats(value_target_np),
                        "abs_error_mean": float(np.mean(np.abs(value_pred_np - value_target_np))),
                        "lr": _optimizer_lr(self.value_optimizer),
                    }
                )
            elif train_value:
                value_output_stats.append({"pred": _tensor_stats([]), "target": _tensor_stats([]), "abs_error_mean": 0.0, "lr": _optimizer_lr(self.value_optimizer)})
            if epoch == start_epoch or epoch + 1 == total_epochs or (epoch + 1) % progress_every == 0:
                elapsed = time.time() - start_time
                completed_this_run = max(1, epoch + 1 - start_epoch)
                seconds_per_epoch = elapsed / completed_this_run
                eta = seconds_per_epoch * max(0, total_epochs - (epoch + 1))
                print(
                    "[sgf] offline progress "
                    f"{epoch + 1}/{total_epochs} elapsed={_format_seconds(elapsed)} eta={_format_seconds(eta)} "
                    f"actor_loss={actor_losses[-1]:.6f} critic_loss={critic_losses[-1]:.6f} "
                    f"{f'value_loss={value_losses[-1]:.6f} ' if train_value and value_losses else ''}"
                    f"{f'critic_reward_loss={critic_reward_losses[-1]:.6f} ' if self.critic_reward_aux_weight > 0.0 else ''}"
                    f"actor_lr={_optimizer_lr(self.actor_optimizer):.3e} "
                    f"critic_lr={_optimizer_lr(self.critic_optimizer):.3e}",
                    flush=True,
                )
            if checkpoint_dir is not None and ((epoch + 1) == total_epochs or (epoch + 1) % max(1, int(checkpoint_every)) == 0):
                optimizer_states = {
                    "actor": self.actor_optimizer.state_dict(),
                    "critic": self.critic_optimizer.state_dict(),
                }
                scheduler_states = {
                    "actor": actor_scheduler.state_dict(),
                    "critic": critic_scheduler.state_dict(),
                }
                history = {
                    "actor_loss": actor_losses,
                    "critic_loss": critic_losses,
                    "critic_reward_loss": critic_reward_losses,
                    "actor_output_stats": actor_output_stats,
                    "critic_output_stats": critic_output_stats,
                }
                if train_value:
                    optimizer_states["value"] = self.value_optimizer.state_dict()
                    if value_scheduler is not None:
                        scheduler_states["value"] = value_scheduler.state_dict()
                    history["value_loss"] = value_losses
                    history["value_output_stats"] = value_output_stats
                _save_resume_checkpoint(
                    self,
                    checkpoint_dir=checkpoint_dir,
                    planner_name=self.name,
                    phase="offline",
                    index=epoch + 1,
                    optimizer_states=optimizer_states,
                    scheduler_states=scheduler_states,
                    history=history,
                    config={
                        "num_epochs": total_epochs,
                        "batch_size": batch_size,
                        "k_nearest": self.k_nearest,
                        **(checkpoint_metadata or {}),
                    },
                    latest_only=checkpoint_keep_latest_only,
                )
        self.critic_trained = True
        if train_value:
            self.value_trained = True
        result = {
            "actor_loss": actor_losses,
            "critic_loss": critic_losses,
            "critic_reward_loss": critic_reward_losses,
            "actor_output_stats": actor_output_stats,
            "critic_output_stats": critic_output_stats,
        }
        if train_value:
            result["value_loss"] = value_losses
            result["value_output_stats"] = value_output_stats
        return result

    def _actor_inputs_for_state(
        self,
        state: Sequence[Any],
        target_reward: Optional[Sequence[float]] = None,
    ):
        state_history = getattr(self, "_online_state_history", None)
        action_history = getattr(self, "_online_action_history", None)
        rtg_history = getattr(self, "_online_rtg_history", None)
        if state_history and action_history and rtg_history:
            history_len = min(len(state_history), len(action_history), len(rtg_history))
            if history_len > 0:
                buffer = TrajectoryBuffer(save_path=None)
                grids, graphs, mod_feats, _legal_masks, _action_reps, _selected = buffer.unpack_state(
                    [state_history[:history_len]]
                )
                actions = np.asarray([action_history[:history_len]], dtype=np.float32)
                rtg = np.asarray([rtg_history[:history_len]], dtype=np.float32)
                return grids, graphs, mod_feats, actions, rtg

        grids, graphs, mod_feats, _legal_masks, _action_reps, _selected = prepare_online_state(state)
        actions = np.asarray([[self.previous_action]], dtype=np.float32)
        rtg = np.asarray(
            [[target_reward if target_reward is not None else self.target_reward]],
            dtype=np.float32,
        )
        return grids, graphs, mod_feats, actions, rtg

    def _snapshot_env_for_candidate(self, env: FloorPlanningEnv) -> Dict[str, Any]:
        return {
            "grid": env.grid.copy(),
            "heatGrid": env.heatGrid.copy(),
            "nameGrid": copy.deepcopy(env.nameGrid),
            "placements": copy.deepcopy(env.placements),
            "placed": set(env.placed),
            "illegal_action_mask": env.illegal_action_mask.copy(),
            "graphSoFar": copy.deepcopy(env.graphSoFar),
            "countIllegal": env.countIllegal,
            "score": env.score,
            "metrics": env.metrics.copy(),
            "total_wire_len": env.total_wire_len,
            "congestion_map": None if env.congestion_map is None else env.congestion_map.copy(),
            "heat_map": None if env.heat_map is None else env.heat_map.copy(),
            "hotspot_temperatures": copy.deepcopy(getattr(env, "hotspot_temperatures", {})),
            "last_metrics": copy.deepcopy(env.last_metrics),
            "Nplaced": env.Nplaced,
            "numSteps": env.numSteps,
        }

    def _restore_env_for_candidate(self, env: FloorPlanningEnv, snapshot: Mapping[str, Any]) -> None:
        env.grid = snapshot["grid"]
        env.heatGrid = snapshot["heatGrid"]
        env.nameGrid = snapshot["nameGrid"]
        env.placements = snapshot["placements"]
        env.placed = snapshot["placed"]
        env.illegal_action_mask = snapshot["illegal_action_mask"]
        env.graphSoFar = snapshot["graphSoFar"]
        env.countIllegal = snapshot["countIllegal"]
        env.score = snapshot["score"]
        env.metrics = snapshot["metrics"]
        env.total_wire_len = snapshot["total_wire_len"]
        env.congestion_map = snapshot["congestion_map"]
        env.heat_map = snapshot["heat_map"]
        env.hotspot_temperatures = snapshot["hotspot_temperatures"]
        env.last_metrics = snapshot["last_metrics"]
        env.Nplaced = snapshot["Nplaced"]
        env.numSteps = snapshot["numSteps"]

    def _candidate_next_state_and_reward(
        self,
        env: FloorPlanningEnv,
        action: int,
    ) -> Tuple[Sequence[Any], np.ndarray]:
        snapshot = self._snapshot_env_for_candidate(env)
        try:
            next_state, reward, _done, _info = env.step(int(action))
            reward_vec = np.asarray(reward, dtype=np.float32).reshape(-1)[:3]
            if reward_vec.size < 3:
                reward_vec = np.pad(reward_vec, (0, 3 - reward_vec.size), constant_values=0.0).astype(np.float32)
            return copy.deepcopy(next_state), reward_vec.astype(np.float32)
        finally:
            self._restore_env_for_candidate(env, snapshot)

    def _value_lookahead_predictions(
        self,
        env: FloorPlanningEnv,
        state: Sequence[Any],
        candidates: Sequence[Tuple[int, np.ndarray, float]],
        current_rtg_raw: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        timing_start = time.time()
        state_history = getattr(self, "_online_state_history", None)
        action_history = getattr(self, "_online_action_history", None)
        rtg_history = getattr(self, "_online_rtg_history", None)
        if state_history and action_history and rtg_history:
            history_len = min(len(state_history), len(action_history), len(rtg_history))
            base_states = [copy.deepcopy(item) for item in state_history[:history_len]]
            base_actions = [np.asarray(item, dtype=np.float32) for item in action_history[:history_len]]
            base_rtgs = [np.asarray(item, dtype=np.float32).reshape(-1)[:3] for item in rtg_history[:history_len]]
        else:
            base_states = [copy.deepcopy(state)]
            base_actions = [self.previous_action.copy()]
            base_rtgs = [current_rtg_raw.copy()]

        candidate_next_states: List[Sequence[Any]] = []
        candidate_actions: List[np.ndarray] = []
        candidate_rewards: List[np.ndarray] = []
        simulate_start = time.time()
        for candidate in candidates:
            action = int(candidate[0])
            next_state, reward_vec = self._candidate_next_state_and_reward(env, action)
            candidate_action = np.asarray(env.oneDtoND(action, scaled=True), dtype=np.float32)
            candidate_next_states.append(copy.deepcopy(next_state))
            candidate_actions.append(candidate_action)
            candidate_rewards.append(reward_vec)
        simulate_sec = time.time() - simulate_start

        pack_start = time.time()
        buffer = TrajectoryBuffer(save_path=None)
        prefix_grids, prefix_graphs, prefix_mod_feats, _prefix_masks, _prefix_action_reps, _prefix_selected = buffer.unpack_state(
            [base_states]
        )
        candidate_state_sequences = [[state] for state in candidate_next_states]
        candidate_grids, candidate_graphs, candidate_mod_feats, _candidate_masks, _candidate_action_reps, _candidate_selected = (
            buffer.unpack_state(candidate_state_sequences)
        )
        prefix_actions = np.asarray([base_actions], dtype=np.float32)
        prefix_rtgs = np.asarray([base_rtgs], dtype=np.float32)
        value_actions = np.asarray(candidate_actions, dtype=np.float32).reshape(len(candidates), 1, 5)
        candidate_rtgs = np.repeat(current_rtg_raw.reshape(1, 1, 3), len(candidates), axis=0).astype(np.float32)
        rewards_raw = np.asarray(candidate_rewards, dtype=np.float32).reshape(len(candidates), 3)
        pack_sec = time.time() - pack_start

        model_start = time.time()
        with torch.enable_grad():
            value_pred_seq = self.value_net.forward_candidate_suffix(
                prefix_grid=prefix_grids,
                prefix_graphs=prefix_graphs,
                prefix_mod_feats=prefix_mod_feats,
                prefix_actions=prefix_actions,
                prefix_rtgs=prefix_rtgs,
                candidate_grid=candidate_grids,
                candidate_graphs=candidate_graphs,
                candidate_mod_feats=candidate_mod_feats,
                candidate_actions=value_actions,
                candidate_rtgs=candidate_rtgs,
            )
            future_norm = value_pred_seq[:, -1, :].detach().cpu().numpy()
        model_sec = time.time() - model_start
        rtg_scale = np.asarray(self.normalizer.rtg_scale, dtype=np.float32).reshape(1, 3)
        future_raw = future_norm * rtg_scale
        q_raw = rewards_raw + future_raw
        q_norm = self.normalizer.normalize_rtg(q_raw.reshape(len(candidates), 1, 3), len(candidates), 1).reshape(len(candidates), 3)
        self._last_value_lookahead_timing = {
            "candidate_count": int(len(candidates)),
            "prefix_len": int(prefix_actions.shape[1]),
            "simulate_sec": float(simulate_sec),
            "pack_sec": float(pack_sec),
            "model_sec": float(model_sec),
            "total_sec": float(time.time() - timing_start),
        }
        return q_norm, rewards_raw, future_norm, future_raw

    def select_action(
        self,
        env: FloorPlanningEnv,
        state: Sequence[Any],
        *,
        target_reward: Optional[Sequence[float]] = None,
        random_critic: bool = False,
        **kwargs,
    ) -> int:
        selected_module, orientation = state[-1]
        if selected_module is None or int(selected_module) < 0:
            return -1
        self.actor.eval()
        self.critic.eval()
        grids, graphs, mod_feats, actions, rtg = self._actor_inputs_for_state(state, target_reward=target_reward)
        current_rtg = rtg[:, -1, :]
        with _sgf_transformer_inference():
            proposed, _loss = self.actor(
                grid=grids,
                graphs=graphs,
                mod_feats=mod_feats,
                actions=actions,
                rtgs=rtg,
                targets=None,
            )
            proposed_xyz = proposed[0, -1].detach().cpu().numpy()
        candidates = self._nearest_legal_candidates(env, state, proposed_xyz, k=self.k_nearest)
        if not candidates:
            return -1

        if random_critic:
            chosen = candidates[int(np.random.default_rng().integers(len(candidates)))]
            scores = None
            critic_distances = None
            predicted_rtg_np = None
            predicted_reward_np = None
            target_rtg_norm = None
            chosen_idx = candidates.index(chosen)
        elif self.use_critic_after_training and self.critic_trained:
            history_len = int(actions.shape[1])
            current_rtg_raw = current_rtg.reshape(-1)[:3].astype(np.float32)
            if current_rtg_raw.size < 3:
                current_rtg_raw = np.pad(current_rtg_raw, (0, 3 - current_rtg_raw.size), constant_values=0.0)
            predicted_reward_np = None

            if self.critic_selection_mode == "value_lookahead":
                if self.value_trained:
                    predicted_rtg_np, candidate_rewards, value_future_norm, value_future_raw = self._value_lookahead_predictions(
                        env,
                        state,
                        candidates,
                        current_rtg_raw,
                    )
                    target_rtg_norm_all = self.normalizer.normalize_rtg(
                        np.repeat(current_rtg_raw.reshape(1, 1, 3), len(candidates), axis=0),
                        len(candidates),
                        1,
                    ).reshape(len(candidates), 3)
                    weighted_delta = (predicted_rtg_np - target_rtg_norm_all) * self.critic_distance_weights.reshape(1, -1)
                    critic_distances = np.linalg.norm(weighted_delta, ord=1, axis=-1)
                    scores = -critic_distances
                    best_idx = int(np.argmin(critic_distances))
                    improvement = float(critic_distances[0] - critic_distances[best_idx])
                else:
                    chosen = candidates[0]
                    scores = None
                    critic_distances = None
                    predicted_rtg_np = None
                    predicted_reward_np = None
                    target_rtg_norm = None
                    candidate_rewards = np.zeros((len(candidates), 3), dtype=np.float32)
                    chosen_idx = 0
                    action = int(chosen[0])
                    chosen_vec = np.asarray(chosen[1], dtype=np.float32)
                    nearest_vec = np.asarray(candidates[0][1], dtype=np.float32)
                    critic_scores = None
                    critic_distance_values = None
                    self.decision_trace.append(
                        {
                            "step": int(env.numSteps),
                            "module": env.modNamesIDX[int(selected_module)],
                            "orientation": int(orientation),
                            "actor_xyz": proposed_xyz.astype(float).tolist(),
                            "nearest_legal_xyz": nearest_vec.astype(float).tolist(),
                            "chosen_xyz": chosen_vec.astype(float).tolist(),
                            "actor_to_nearest_dist": float(candidates[0][2]),
                            "actor_to_chosen_dist": float(chosen[2]),
                            "critic_used": False,
                            "critic_changed_nearest": False,
                            "candidate_count": int(len(candidates)),
                            "chosen_candidate_rank_by_actor_distance": int(chosen_idx),
                            "critic_score_chosen": None,
                            "critic_score_nearest": None,
                            "critic_score_min": None,
                            "critic_score_max": None,
                            "critic_distance_chosen": None,
                            "critic_distance_nearest": None,
                            "critic_distance_min": None,
                            "critic_distance_max": None,
                            "critic_distance_improvement": None,
                            "critic_min_improvement": None,
                            "critic_target_mode": None,
                            "critic_selection_mode": self.critic_selection_mode,
                            "critic_objective_weights": None,
                            "critic_candidate_reward_chosen": None,
                            "critic_predicted_rtg_chosen": None,
                            "critic_predicted_reward_chosen": None,
                            "critic_target_rtg_norm": None,
                            "raw_target_rtg": np.asarray(current_rtg.reshape(-1)[:3], dtype=float).tolist(),
                        }
                    )
                    self.previous_action = np.asarray(env.oneDtoND(action, scaled=True), dtype=np.float32)
                    return action
            else:
                prior_action_history = [np.asarray(item, dtype=np.float32) for item in actions[0, 1:, :]]
                candidate_action_sequences = []
                for candidate in candidates:
                    candidate_action = np.asarray(env.oneDtoND(int(candidate[0]), scaled=True), dtype=np.float32)
                    sequence = prior_action_history + [candidate_action]
                    if len(sequence) < history_len:
                        sequence = [self.previous_action.copy()] * (history_len - len(sequence)) + sequence
                    candidate_action_sequences.append(sequence[-history_len:])
                critic_actions = np.asarray(candidate_action_sequences, dtype=np.float32)
                grids_dup = np.repeat(grids, len(candidates), axis=0)
                mod_feats_dup = np.repeat(mod_feats, len(candidates), axis=0)
                rtg_dup = np.repeat(rtg, len(candidates), axis=0)
                if isinstance(graphs, list) and len(graphs) == 1:
                    graphs_dup = [graphs[0] for _ in candidates]
                else:
                    graphs_dup = graphs
                with _sgf_transformer_inference():
                    if self.critic_selection_mode == "immediate_reward":
                        predicted_reward_seq, _loss = self.critic(
                            grid=grids_dup,
                            graphs=graphs_dup,
                            mod_feats=mod_feats_dup,
                            actions=critic_actions,
                            rtgs=rtg_dup,
                            targets=None,
                            shared_state=False,
                            return_reward=True,
                        )
                        predicted_reward_np = predicted_reward_seq[:, -1, :].detach().cpu().numpy()
                        predicted_rtg_np = None
                    else:
                        predicted_rtg_seq, _loss = self.critic(
                            grid=grids_dup,
                            graphs=graphs_dup,
                            mod_feats=mod_feats_dup,
                            actions=critic_actions,
                            rtgs=rtg_dup,
                            targets=None,
                            shared_state=False,
                        )
                        predicted_rtg_np = predicted_rtg_seq[:, -1, :].detach().cpu().numpy()
                candidate_target_raw = np.repeat(current_rtg_raw.reshape(1, 3), len(candidates), axis=0)
                candidate_rewards = np.zeros((len(candidates), 3), dtype=np.float32)
                if self.critic_target_mode == "next_rtg" or self.critic_selection_mode == "immediate_reward":
                    for idx, candidate in enumerate(candidates):
                        reward_vec = np.asarray(env.candidate_reward_vector(int(candidate[0])), dtype=np.float32).reshape(-1)[:3]
                        if reward_vec.size < 3:
                            reward_vec = np.pad(reward_vec, (0, 3 - reward_vec.size), constant_values=0.0)
                        candidate_rewards[idx] = reward_vec.astype(np.float32)
                if self.critic_target_mode == "next_rtg":
                    candidate_target_raw = candidate_target_raw - candidate_rewards
                target_rtg_norm_all = self.normalizer.normalize_rtg(
                    candidate_target_raw.reshape(len(candidates), 1, 3),
                    len(candidates),
                    1,
                ).reshape(len(candidates), 3)
                if self.critic_selection_mode == "immediate_reward":
                    if predicted_reward_np is None:
                        raise RuntimeError("Immediate-reward critic selection did not produce reward predictions.")
                    scores = predicted_reward_np @ self.critic_objective_weights.reshape(-1, 1)
                    scores = scores.reshape(-1)
                    critic_distances = -scores
                    best_idx = int(np.argmax(scores))
                    improvement = float(scores[best_idx] - scores[0])
                elif self.critic_selection_mode == "objective":
                    scores = predicted_rtg_np @ self.critic_objective_weights.reshape(-1, 1)
                    scores = scores.reshape(-1)
                    critic_distances = -scores
                    best_idx = int(np.argmax(scores))
                    improvement = float(scores[best_idx] - scores[0])
                else:
                    weighted_delta = (predicted_rtg_np - target_rtg_norm_all) * self.critic_distance_weights.reshape(1, -1)
                    critic_distances = np.linalg.norm(weighted_delta, ord=1, axis=-1)
                    scores = -critic_distances
                    best_idx = int(np.argmin(critic_distances))
                    improvement = float(critic_distances[0] - critic_distances[best_idx])
            chosen_idx = best_idx if improvement >= self.critic_min_improvement else 0
            chosen = candidates[chosen_idx]
            target_rtg_norm = target_rtg_norm_all[chosen_idx]
        else:
            chosen = candidates[0]
            scores = None
            critic_distances = None
            predicted_rtg_np = None
            predicted_reward_np = None
            target_rtg_norm = None
            chosen_idx = 0

        action = int(chosen[0])
        chosen_vec = np.asarray(chosen[1], dtype=np.float32)
        nearest_vec = np.asarray(candidates[0][1], dtype=np.float32)
        critic_scores = None if scores is None else np.asarray(scores, dtype=np.float32)
        critic_distance_values = None if critic_distances is None else np.asarray(critic_distances, dtype=np.float32)
        self.decision_trace.append(
            {
                "step": int(env.numSteps),
                "module": env.modNamesIDX[int(selected_module)],
                "orientation": int(orientation),
                "actor_xyz": proposed_xyz.astype(float).tolist(),
                "nearest_legal_xyz": nearest_vec.astype(float).tolist(),
                "chosen_xyz": chosen_vec.astype(float).tolist(),
                "actor_to_nearest_dist": float(candidates[0][2]),
                "actor_to_chosen_dist": float(chosen[2]),
                "critic_used": bool(self.use_critic_after_training and self.critic_trained and not random_critic),
                "critic_changed_nearest": bool(chosen_idx != 0),
                "candidate_count": int(len(candidates)),
                "chosen_candidate_rank_by_actor_distance": int(chosen_idx),
                "critic_score_chosen": None if critic_scores is None else float(critic_scores[chosen_idx]),
                "critic_score_nearest": None if critic_scores is None else float(critic_scores[0]),
                "critic_score_min": None if critic_scores is None else float(np.min(critic_scores)),
                "critic_score_max": None if critic_scores is None else float(np.max(critic_scores)),
                "critic_distance_chosen": None if critic_distance_values is None else float(critic_distance_values[chosen_idx]),
                "critic_distance_nearest": None if critic_distance_values is None else float(critic_distance_values[0]),
                "critic_distance_min": None if critic_distance_values is None else float(np.min(critic_distance_values)),
                "critic_distance_max": None if critic_distance_values is None else float(np.max(critic_distance_values)),
                "critic_distance_improvement": None
                if critic_distance_values is None
                else float(critic_distance_values[0] - np.min(critic_distance_values)),
                "critic_min_improvement": None if critic_distance_values is None else float(self.critic_min_improvement),
                "critic_target_mode": None if critic_distance_values is None else self.critic_target_mode,
                "critic_selection_mode": None if critic_distance_values is None else self.critic_selection_mode,
                "critic_objective_weights": None
                if critic_distance_values is None
                else np.asarray(self.critic_objective_weights, dtype=float).tolist(),
                "value_lookahead_timing": copy.deepcopy(getattr(self, "_last_value_lookahead_timing", None))
                if self.critic_selection_mode == "value_lookahead"
                else None,
                "critic_candidate_reward_chosen": None
                if critic_distance_values is None
                else np.asarray(candidate_rewards[chosen_idx], dtype=float).tolist(),
                "critic_predicted_rtg_chosen": None
                if predicted_rtg_np is None
                else np.asarray(predicted_rtg_np[chosen_idx], dtype=float).tolist(),
                "critic_predicted_reward_chosen": None
                if predicted_reward_np is None
                else np.asarray(predicted_reward_np[chosen_idx], dtype=float).tolist(),
                "critic_target_rtg_norm": None
                if target_rtg_norm is None
                else np.asarray(target_rtg_norm, dtype=float).tolist(),
                "raw_target_rtg": np.asarray(current_rtg.reshape(-1)[:3], dtype=float).tolist(),
            }
        )
        self.previous_action = np.asarray(env.oneDtoND(action, scaled=True), dtype=np.float32)
        return action

    def place(
        self,
        env: FloorPlanningEnv,
        *,
        seed: Optional[int] = None,
        collect_trajectory: bool = False,
        verbose: bool = False,
        target_reward: Optional[Sequence[float]] = None,
        **kwargs,
    ) -> PlannerResult:
        self.previous_action = np.asarray([-1, -1, -1, -1, -1], dtype=np.float32)
        self.decision_trace = []
        if target_reward is not None:
            self.target_reward = np.asarray(target_reward, dtype=np.float32)

        state = env.hard_reset(seed=seed)
        current_rtg = np.asarray(self.target_reward, dtype=np.float32).reshape(-1)[:3]
        if current_rtg.size < 3:
            current_rtg = np.pad(current_rtg, (0, 3 - current_rtg.size), constant_values=0.0)

        self._online_state_history = [copy.deepcopy(state)]
        self._online_action_history = [self.previous_action.copy()]
        self._online_rtg_history = [current_rtg.copy()]

        done = False
        score = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
        actions: List[int] = []
        rewards: List[np.ndarray] = []
        trajectory: Optional[List[dict]] = [] if collect_trajectory else None
        start = time.time()
        stop_reason = "done"

        if trajectory is not None:
            trajectory.append(
                {
                    "time_step": 0.0,
                    "state": copy.deepcopy(state),
                    "grid_diff": np.asarray(state[0]).copy(),
                    "action": self.previous_action.copy(),
                    "reward": score.copy(),
                    "done": 0.0,
                    "metrics": _active_metrics(env.last_metrics),
                }
            )

        while not done:
            previous_grid = np.asarray(state[0]).copy()
            action = self.select_action(env, state, **kwargs)
            if action < 0:
                done = True
                stop_reason = "planner_returned_no_action"
                break

            next_state, reward, done, info = env.step(action)
            reward_arr = np.asarray(reward, dtype=np.float32)
            if reward_arr.shape == ():
                reward_arr = np.asarray([float(reward_arr), 0.0, 0.0], dtype=np.float32)
            reward_arr = reward_arr.reshape(-1)[:3]
            if reward_arr.size < 3:
                reward_arr = np.pad(reward_arr, (0, 3 - reward_arr.size), constant_values=0.0).astype(np.float32)
            score += reward_arr
            actions.append(int(action))
            rewards.append(reward_arr)

            current_rtg = (current_rtg - reward_arr).astype(np.float32)
            action_vec = np.asarray(env.oneDtoND(action, scaled=True), dtype=np.float32)
            self._online_state_history.append(copy.deepcopy(next_state))
            self._online_action_history.append(action_vec.copy())
            self._online_rtg_history.append(current_rtg.copy())

            if trajectory is not None:
                diff_grid = np.asarray(next_state[0]) - previous_grid
                trajectory.append(
                    {
                        "time_step": float(env.numSteps),
                        "state": copy.deepcopy(next_state),
                        "grid_diff": diff_grid.copy(),
                        "action": action_vec.copy(),
                        "reward": reward_arr.copy(),
                        "done": 1.0 if done else 0.0,
                        "metrics": _active_metrics(info.get("metrics", env.last_metrics)),
                    }
                )
            state = next_state
            if done:
                stop_reason = infer_stop_reason(env)
            if verbose:
                print(
                    f"[{self.name}] step={env.numSteps} reward={reward_arr.tolist()} "
                    f"hpwl={env.last_metrics.hpwl:.3f}",
                    flush=True,
                )

        placements = {
            name: (placement.orientation, placement.x, placement.y, placement.z)
            for name, placement in env.placements.items()
        }
        if trajectory is not None:
            trajectory[0]["reward"] = score.copy()
            trajectory[0]["episode_return"] = score.copy()
        return PlannerResult(
            planner=self.name,
            done=bool(done),
            stop_reason=stop_reason,
            score=score,
            actions=actions,
            rewards=rewards,
            trajectory=trajectory,
            placements=placements,
            metrics=_active_metrics(env.last_metrics),
            elapsed_sec=time.time() - start,
        )

"""Train SGF offline on saved trajectories."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

try:
    from .floorplanners import (
        SGFPlanner,
    )
    from .fp_env import TrajectoryBuffer
    from .generate_fp_traj import DEFAULT_TRAJECTORY_DIR, REPO_ROOT, build_env, select_graph_data
    from .training_checkpoints import latest_training_checkpoint
except ImportError:  # pragma: no cover - direct script execution
    from floorplanners import (
        SGFPlanner,
    )
    from fp_env import TrajectoryBuffer
    from generate_fp_traj import DEFAULT_TRAJECTORY_DIR, REPO_ROOT, build_env, select_graph_data
    from training_checkpoints import latest_training_checkpoint


PY_VERSION_DIR = Path(__file__).resolve().parent
SMOKE_TEST_DIR = PY_VERSION_DIR / "runs"
DEFAULT_WEIGHTS_DIR = SMOKE_TEST_DIR / "weights"
DEFAULT_RUN_DIR = SMOKE_TEST_DIR / "runs"
SGF_ALIASES = {"sgf"}
INVALID_TRAJECTORY_ABS = 1.0e6

PLANNER_CLASSES = {
    "sgf": SGFPlanner,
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


def split_names(value: str) -> List[str]:
    if value == "all":
        return ["sgf"]
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_float_vector(value: Optional[str], expected_len: int = 3) -> Optional[List[float]]:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != expected_len:
        raise ValueError(f"Expected {expected_len} comma-separated values, got {value!r}")
    return [float(part) for part in parts]


def canonical_planner_name(planner_name: str) -> str:
    return "sgf" if planner_name in SGF_ALIASES else planner_name


def find_latest_trajectory(directory: Path, dataset_name: Optional[str] = None) -> Path:
    candidates = sorted(directory.glob("*.pkl"), key=lambda path: path.stat().st_mtime, reverse=True)
    if dataset_name:
        filtered = [path for path in candidates if dataset_name.lower() in path.name.lower()]
        if filtered:
            candidates = filtered
    if not candidates:
        raise FileNotFoundError(f"No trajectory .pkl files found in {directory}")
    return candidates[0]


def _trajectory_has_invalid_reward_values(trajectory: List[Dict[str, Any]]) -> bool:
    for step in trajectory:
        for key in ("reward", "reward_to_go"):
            if key not in step:
                continue
            values = np.asarray(step[key], dtype=np.float32).reshape(-1)
            if values.size == 0:
                continue
            if (not np.all(np.isfinite(values))) or np.max(np.abs(values)) >= INVALID_TRAJECTORY_ABS:
                return True
    return False


def load_trajectory_buffer(paths: Iterable[Path]) -> TrajectoryBuffer:
    buffer = TrajectoryBuffer(save_path=None)
    total_count = 0
    dropped_count = 0
    for path in paths:
        with open(path, "rb") as handle:
            trajectories = pickle.load(handle)
        if not isinstance(trajectories, list):
            raise ValueError(f"{path} did not contain a list of trajectories")
        for trajectory in trajectories:
            total_count += 1
            if _trajectory_has_invalid_reward_values(trajectory):
                dropped_count += 1
                continue
            buffer.add_trajectory(trajectory)
    if dropped_count:
        print(
            f"[trajectory] dropped {dropped_count}/{total_count} trajectories with invalid reward/RTG values "
            f"(abs_threshold={INVALID_TRAJECTORY_ABS:g})",
            flush=True,
        )
    return buffer


def graph_mode_for(planner_name: str, explicit_mode: Optional[str]) -> Optional[str]:
    planner_name = canonical_planner_name(planner_name)
    if explicit_mode:
        return explicit_mode
    if planner_name == "sgf":
        return "gat_delta"
    return None


def default_d_model(planner_name: str, explicit: Optional[int]) -> Optional[int]:
    planner_name = canonical_planner_name(planner_name)
    if explicit is not None:
        return explicit
    if planner_name == "sgf":
        return 200
    return None


def auto_graph_encoder_path(dataset_name: str, planner_name: str, graph_mode: Optional[str]) -> Optional[Path]:
    if graph_mode is None:
        return None
    canonical = canonical_planner_name(planner_name)
    candidates = [DEFAULT_WEIGHTS_DIR / f"{dataset_name}_{canonical}_{graph_mode}_graph_encoder.pt"]
    for path in candidates:
        if path.exists():
            return path
    return None


def default_checkpoint_path(dataset_name: str, planner_name: str, run_tag: str) -> Path:
    return DEFAULT_WEIGHTS_DIR / f"{dataset_name}_{canonical_planner_name(planner_name)}_{run_tag}.pt"


def summary_path_for(args: argparse.Namespace, dataset_name: str) -> Path:
    if args.summary_json:
        return Path(args.summary_json)
    return DEFAULT_RUN_DIR / f"{dataset_name}_train_{args.run_tag}.json"


def final_checkpoint_path_for(args: argparse.Namespace, dataset_name: str, planner_name: str) -> Optional[Path]:
    if args.no_save_checkpoint:
        return None
    if args.checkpoint and len(split_names(args.planner)) == 1:
        return Path(args.checkpoint)
    return default_checkpoint_path(dataset_name, planner_name, args.run_tag)


def training_checkpoint_dir_for(args: argparse.Namespace, dataset_name: str, planner_name: str, summary_path: Path) -> Path:
    canonical = canonical_planner_name(planner_name)
    if args.training_checkpoint_dir:
        base = Path(args.training_checkpoint_dir)
        if len(split_names(args.planner)) > 1:
            return base / canonical
        return base
    return summary_path.parent / "training_checkpoints" / canonical


def build_planner(args: argparse.Namespace, env, planner_name: str, dataset_name: str):
    planner_cls = PLANNER_CLASSES[planner_name]
    canonical = canonical_planner_name(planner_name)

    kwargs: Dict[str, Any] = {"seed": args.seed}
    graph_mode = graph_mode_for(planner_name, args.graph_encoder_mode)
    if graph_mode:
        kwargs["graph_encoder_mode"] = graph_mode
        graph_path = Path(args.graph_encoder_path) if args.graph_encoder_path else None
        if graph_path is None and not args.no_auto_graph_encoder:
            graph_path = auto_graph_encoder_path(dataset_name, planner_name, graph_mode)
        if graph_path is not None:
            kwargs["graph_encoder_path"] = graph_path
            kwargs["freeze_loaded_graph_encoder"] = not args.unfreeze_graph_encoder

    d_model = default_d_model(planner_name, args.d_model)
    if d_model is not None and canonical in {"sgf"}:
        kwargs["d_model"] = d_model
    if canonical in {"sgf"}:
        kwargs["n_layers"] = args.model_layers
        kwargs["n_heads"] = args.heads
        kwargs["learning_rate"] = args.learning_rate
        kwargs["weight_decay"] = args.weight_decay
        kwargs["warmup_fraction"] = args.warmup_fraction
        kwargs["device"] = args.device
    if canonical == "sgf":
        kwargs["critic_learning_rate"] = args.critic_learning_rate
        kwargs["critic_weight_decay"] = args.critic_weight_decay
        kwargs["k_nearest"] = args.k_nearest
        kwargs["critic_distance_weights"] = parse_float_vector(args.sgf_critic_distance_weights)
        kwargs["critic_min_improvement"] = args.sgf_critic_min_improvement
        kwargs["critic_target_mode"] = args.sgf_critic_target_mode
        kwargs["critic_selection_mode"] = args.sgf_critic_selection_mode
        kwargs["critic_objective_weights"] = parse_float_vector(args.sgf_critic_objective_weights)
        kwargs["critic_reward_aux_weight"] = args.sgf_critic_reward_aux_weight
        kwargs["critic_reward_aux_dims"] = parse_float_vector(args.sgf_critic_reward_aux_dims)
        kwargs["critic_immediate_reward_head"] = args.sgf_critic_immediate_reward_head
        kwargs["critic_action_residual"] = args.sgf_critic_action_residual

    return planner_cls(env, **kwargs)


def effective_training_checkpoint_every(args: argparse.Namespace, canonical_planner: str) -> int:
    if args.checkpoint_every is not None:
        return max(1, int(args.checkpoint_every))
    if canonical_planner == "sgf":
        return 10
    return 1


def train_one(args: argparse.Namespace, planner_name: str, data, env, buffer: Optional[TrajectoryBuffer]) -> Dict[str, Any]:
    start = time.time()
    canonical = canonical_planner_name(planner_name)
    checkpoint_every = effective_training_checkpoint_every(args, canonical)
    summary_path = summary_path_for(args, data.name)
    final_checkpoint = final_checkpoint_path_for(args, data.name, planner_name)
    training_checkpoint_dir = training_checkpoint_dir_for(args, data.name, planner_name, summary_path)
    result: Dict[str, Any] = {
        "planner": planner_name,
        "dataset": data.name,
        "status": "started",
        "num_trajectories": len(buffer.trajectories) if buffer is not None else 0,
        "training_checkpoint_dir": str(training_checkpoint_dir),
        "checkpoint_every": checkpoint_every,
        "resume_requested": bool(args.resume),
    }
    if final_checkpoint is not None:
        result["checkpoint"] = str(final_checkpoint)
    if (
        not args.force_retrain
        and final_checkpoint is not None
        and final_checkpoint.exists()
        and summary_path.exists()
    ):
        print(
            f"[{planner_name}] skipping completed training final_checkpoint={final_checkpoint} "
            f"summary={summary_path}",
            flush=True,
        )
        result["status"] = "skipped_completed"
        result["summary_json"] = str(summary_path)
        result["elapsed_sec"] = time.time() - start
        return result

    latest = latest_training_checkpoint(training_checkpoint_dir, planner_name=canonical, phase=None)
    if args.resume and latest is not None:
        print(f"[{planner_name}] resuming from training_checkpoint={latest}", flush=True)
    else:
        print(f"[{planner_name}] starting fresh training checkpoint_dir={training_checkpoint_dir}", flush=True)

    checkpoint_metadata = {
        "run_tag": args.run_tag,
        "training_mode": args.training_mode,
        "summary_json": str(summary_path),
        "final_checkpoint": None if final_checkpoint is None else str(final_checkpoint),
        "planner_arg": planner_name,
        "checkpoint_every": checkpoint_every,
    }
    try:
        planner = build_planner(args, env, planner_name, data.name)
        if buffer is None:
            raise ValueError("Offline training requires a trajectory buffer.")
        train_fn = getattr(planner, "train_offline", None)
        if train_fn is None:
            raise NotImplementedError(f"{planner_name} does not implement train_offline yet.")
        losses = train_fn(
            buffer,
            num_epochs=args.epochs,
            schedule_epochs=args.schedule_epochs,
            batch_size=args.batch_size,
            checkpoint_dir=training_checkpoint_dir,
            resume=args.resume,
            checkpoint_every=checkpoint_every,
            checkpoint_metadata=checkpoint_metadata,
            checkpoint_keep_latest_only=args.checkpoint_keep_latest_only,
        )
        result["losses"] = _jsonable(losses)
        result["status"] = losses.get("status", "trained") if isinstance(losses, dict) else "trained"

        save_fn = getattr(planner, "save_model", None)
        if save_fn is not None and final_checkpoint is not None:
            result["checkpoint"] = save_fn(final_checkpoint)
            result["status"] = "trained_saved"
    except NotImplementedError as exc:
        result["status"] = "not_implemented"
        result["error"] = str(exc)
        if not args.skip_unimplemented:
            raise
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        if not args.keep_going:
            raise
    result["elapsed_sec"] = time.time() - start
    return result


def train_floorplanners(args: argparse.Namespace) -> Dict[str, Any]:
    data = select_graph_data(args)
    env = build_env(data, args)
    env.dataset_name = data.name

    trajectory_paths: List[Path] = []
    buffer: Optional[TrajectoryBuffer] = None
    if args.trajectory:
        trajectory_paths = [Path(path) for path in args.trajectory]
    elif args.training_mode == "offline":
        trajectory_paths = [find_latest_trajectory(Path(args.trajectory_dir), dataset_name=data.name)]
    if trajectory_paths:
        buffer = load_trajectory_buffer(trajectory_paths)

    planner_names = split_names(args.planner)
    unknown = [name for name in planner_names if name not in PLANNER_CLASSES]
    if unknown:
        raise ValueError(f"Unknown planner(s): {unknown}")

    results = [train_one(args, planner_name, data, env, buffer) for planner_name in planner_names]
    summary_path = summary_path_for(args, data.name)
    if (
        results
        and all(result.get("status") == "skipped_completed" for result in results)
        and summary_path.exists()
        and not args.force_retrain
    ):
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        existing["summary_json"] = str(summary_path)
        return existing

    summary = {
        "dataset": data.name,
        "raw_unit": data.raw_unit,
        "trajectory_paths": [str(path) for path in trajectory_paths],
        "num_trajectories": len(buffer.trajectories) if buffer is not None else 0,
        "env": {
            "grid_size": args.grid_size,
            "layers": args.layers,
            "via_penalty": args.via_penalty,
            "raw_via_penalty": args.raw_via_penalty,
            "placement_order": args.placement_order,
        },
        "training": {
            "epochs": args.epochs,
            "schedule_epochs": args.schedule_epochs or args.epochs,
            "batch_size": args.batch_size,
            "run_tag": args.run_tag,
            "training_mode": args.training_mode,
            "resume": bool(args.resume),
            "checkpoint_every": args.checkpoint_every,
            "checkpoint_every_default": {"sgf": 10},
            "training_checkpoint_dir": None if args.training_checkpoint_dir is None else str(args.training_checkpoint_dir),
            "force_retrain": bool(args.force_retrain),
            "checkpoint_keep_latest_only": bool(args.checkpoint_keep_latest_only),
        },
        "results": results,
        "stats": data.stats,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    summary["summary_json"] = str(summary_path)
    return summary


def add_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", choices=("ami33", "ami49", "yal", "gsrc", "n10", "n50", "n100", "n200", "ibm"), default="ami33")
    parser.add_argument("--benchmark", default=None, help="Benchmark name/id, e.g. n100 or ibm06.")
    parser.add_argument("--input", default=None, help="Explicit YAL input path for --dataset yal/ami.")
    parser.add_argument("--gsrc-dir", default=str(REPO_ROOT / "GSRC"))
    parser.add_argument("--ibm-dir", default=str(REPO_ROOT / "ibmISPD02Bench_LEFDEF"))
    parser.add_argument("--edge-mode", choices=("star", "clique"), default="star")
    partition_group = parser.add_mutually_exclusive_group()
    partition_group.add_argument("--partition", dest="partition", action="store_true")
    partition_group.add_argument("--no-partition", dest="partition", action="store_false")
    parser.set_defaults(partition=None)
    parser.add_argument("--fixed-as-fixed", action="store_true")
    parser.add_argument(
        "--k-comm",
        type=int,
        default=None,
        help="Number of communities for partitioned graphs. Defaults to 24 for IBM, 512 otherwise.",
    )
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--grid-rounding", choices=("ceil", "round", "floor"), default="ceil")
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument(
        "--placement-order",
        choices=("area_desc", "degree_desc"),
        default="area_desc",
        help="Module selection order for the environment. Default preserves the SGF area-descending convention.",
    )
    parser.add_argument("--via-penalty", type=float, default=10.0)
    parser.add_argument("--raw-via-penalty", type=float, default=None)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Manual placement-step cap. Defaults to the number of placeable modules.",
    )
    parser.add_argument("--normalize-module-features", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_args(parser)
    parser.add_argument(
        "--planner",
        default="sgf",
        help="Planner name, comma-separated list, or all.",
    )
    parser.add_argument("--trajectory", action="append", default=None, help="Trajectory .pkl path. May be repeated.")
    parser.add_argument("--trajectory-dir", type=Path, default=DEFAULT_TRAJECTORY_DIR)
    parser.add_argument("--training-mode", choices=("offline",), default="offline")
    parser.add_argument("--schedule-epochs", type=int, help="Full learning-rate schedule length in epochs.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--critic-learning-rate", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--critic-weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--model-layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--k-nearest", type=int, default=16)
    parser.add_argument(
        "--sgf-critic-distance-weights",
        default=None,
        help="Optional SGF critic reranking weights as 'wire,congestion,thermal'.",
    )
    parser.add_argument(
        "--sgf-critic-min-improvement",
        type=float,
        default=0.0,
        help="Minimum normalized critic-distance improvement needed before SGF overrides the actor-nearest legal action.",
    )
    parser.add_argument(
        "--sgf-critic-target-mode",
        choices=("next_rtg", "current_rtg"),
        default="next_rtg",
        help="RTG target used for SGF critic reranking. next_rtg subtracts each candidate's immediate reward before comparison.",
    )
    parser.add_argument(
        "--sgf-critic-selection-mode",
        choices=("distance", "objective", "value_lookahead", "immediate_reward"),
        default="distance",
        help="SGF critic candidate scoring mode. distance uses prompt-distance; objective maximizes weighted predicted RTG; immediate_reward maximizes predicted immediate reward; value_lookahead scores r(s,a)+V(s').",
    )
    parser.add_argument(
        "--sgf-critic-objective-weights",
        default=None,
        help="Optional SGF objective-mode critic weights as 'wire,congestion,thermal'. Default is '1,-1,0'.",
    )
    parser.add_argument(
        "--sgf-critic-reward-aux-weight",
        type=float,
        default=0.0,
        help="Weight for the optional SGF critic immediate-reward auxiliary loss.",
    )
    parser.add_argument(
        "--sgf-critic-reward-aux-dims",
        default=None,
        help="Optional immediate-reward aux dimensions/weights as 'wire,congestion,thermal'. Default is '1,1,0'.",
    )
    parser.add_argument(
        "--sgf-critic-immediate-reward-head",
        action="store_true",
        help="Create an SGF critic head that predicts immediate reward vectors.",
    )
    parser.add_argument(
        "--sgf-critic-action-residual",
        action="store_true",
        help="Add a direct action residual path to the SGF immediate-reward critic head.",
    )
    parser.add_argument("--graph-encoder-mode", choices=("vgae_static", "vgae_delta", "gat_delta"), default=None)
    parser.add_argument("--graph-encoder-path", default=None)
    parser.add_argument("--no-auto-graph-encoder", action="store_true")
    parser.add_argument("--unfreeze-graph-encoder", action="store_true")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path when training a single planner.")
    parser.add_argument("--no-save-checkpoint", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume planner training from the latest training checkpoint.")
    parser.add_argument(
        "--training-checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for resumable per-epoch/per-iteration training checkpoints.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Save resumable training checkpoint every N epochs/iterations. Defaults to 10.",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Train even if the final model checkpoint and final summary already exist.",
    )
    parser.add_argument(
        "--checkpoint-keep-latest-only",
        action="store_true",
        help="Overwrite one latest resumable training checkpoint instead of keeping every epoch/iteration checkpoint.",
    )
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-unimplemented", action="store_true", default=True)
    parser.add_argument("--keep-going", action="store_true", default=True)
    args = parser.parse_args()
    if args.run_tag is None:
        args.run_tag = time.strftime("%Y%m%d_%H%M%S")
    return args


def main() -> None:
    args = parse_args()
    summary = train_floorplanners(args)
    print(f"Training summary: {summary['summary_json']}")
    for result in summary["results"]:
        msg = f"{result['planner']}: {result['status']}"
        if "checkpoint" in result:
            msg += f" checkpoint={result['checkpoint']}"
        if "error" in result:
            msg += f" error={result['error']}"
        print(msg)


if __name__ == "__main__":
    main()

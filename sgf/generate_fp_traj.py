"""Generate SGF-style random floorplanning trajectories.

This script mirrors the rollout cell used in the SGF notebooks:

1. reset the floorplanning environment;
2. read the selected module/orientation from the observation;
3. sample a random legal location from that mask slice;
4. step the environment;
5. store ``state``, ``action``, ``reward``, ``grid_diff``, and ``time_step``.

Use --out-dir to set the trajectory output directory.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

try:
    from .fp_env import BIG_NEGATIVE_FLOAT, FloorPlanningEnv, TrajectoryBuffer
    from .netlist_to_graph import (
        FloorplanGraphData,
        process_gsrc_benchmark,
        process_ibm_benchmark,
        process_yal_benchmark,
    )
except ImportError:  # pragma: no cover - supports direct script execution
    from fp_env import BIG_NEGATIVE_FLOAT, FloorPlanningEnv, TrajectoryBuffer
    from netlist_to_graph import (
        FloorplanGraphData,
        process_gsrc_benchmark,
        process_ibm_benchmark,
        process_yal_benchmark,
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
PY_VERSION_DIR = Path(__file__).resolve().parent
SMOKE_TEST_DIR = PY_VERSION_DIR / "runs"
DEFAULT_TRAJECTORY_DIR = SMOKE_TEST_DIR / "trajectories"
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
MAX_CONSECUTIVE_INVALID_ROLLOUTS = 2


class TrajectoryGenerationError(RuntimeError):
    """Raised after bounded retry failure during trajectory generation."""


def _trajectory_path(out_dir: Path, save_name: str, episodes: int) -> Path:
    return Path(out_dir) / f"{save_name}_len_{int(episodes)}_.pkl"


def _partial_trajectory_path(out_dir: Path, save_name: str) -> Path:
    return Path(out_dir) / f"{save_name}_partial.pkl"


def _atomic_pickle_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with tmp_path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    last_error: Optional[OSError] = None
    for attempt in range(300):
        try:
            os.replace(tmp_path, path)
            return
        except OSError as exc:
            last_error = exc
            time.sleep(min(1.0, 0.05 * (attempt + 1)))
    try:
        tmp_path.unlink(missing_ok=True)
    except OSError:
        pass
    finally:
        if last_error:
            raise last_error


def _load_trajectory_pickle(path: Path) -> list:
    with Path(path).open("rb") as handle:
        trajectories = pickle.load(handle)
    if not isinstance(trajectories, list):
        raise ValueError(f"Trajectory file did not contain a list: {path}")
    return trajectories


def _parse_len_from_trajectory_name(path: Path, save_name: str) -> int:
    prefix = f"{save_name}_len_"
    name = path.name
    if not name.startswith(prefix):
        return -1
    tail = name[len(prefix) :]
    number = tail.split("_", 1)[0]
    try:
        return int(number)
    except ValueError:
        return -1


def _latest_resume_source(out_dir: Path, save_name: str, target_episodes: int) -> Optional[Path]:
    partial = _partial_trajectory_path(out_dir, save_name)
    candidates: list[tuple[int, float, Path]] = []
    if partial.exists():
        try:
            partial_len = len(_load_trajectory_pickle(partial))
            if partial_len <= int(target_episodes):
                candidates.append((partial_len, partial.stat().st_mtime, partial))
        except Exception:
            pass
    for path in Path(out_dir).glob(f"{save_name}_len_*_.pkl"):
        length = _parse_len_from_trajectory_name(path, save_name)
        if 0 <= length <= int(target_episodes):
            candidates.append((length, path.stat().st_mtime, path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def _atomic_save_buffer(buffer: TrajectoryBuffer, path: Path, *, compute_rtg: bool) -> None:
    if compute_rtg:
        buffer.compute_reward_to_go()
    _atomic_pickle_dump(buffer.trajectories, path)


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, sec = divmod(int(round(seconds)), 60)
    hours, minute = divmod(minutes, 60)
    if hours:
        return f"{hours:d}h{minute:02d}m{sec:02d}s"
    if minutes:
        return f"{minute:d}m{sec:02d}s"
    return f"{sec:d}s"


def _format_metric(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "nan"


def get_legal_action(
    action_mask: np.ndarray,
    m0: Optional[int] = None,
    o0: Optional[int] = None,
    *,
    rng: np.random.Generator,
) -> Tuple[int, bool]:
    """Return a random legal flattened action, matching the SGF notebooks."""

    if m0 is not None and int(m0) < 0:
        m0 = None
    if o0 is not None and int(o0) < 0:
        o0 = None

    if m0 is not None and o0 is not None:
        mask_subset = action_mask[int(m0), int(o0)]
        indices = np.argwhere(mask_subset > BIG_NEGATIVE_FLOAT / 10.0)
    elif m0 is not None:
        mask_subset = action_mask[int(m0)]
        indices = np.argwhere(mask_subset > BIG_NEGATIVE_FLOAT / 10.0)
    else:
        indices = np.argwhere(action_mask > BIG_NEGATIVE_FLOAT / 10.0)

    if indices.size == 0:
        return -1, True

    chosen_idx = indices[int(rng.integers(len(indices)))]
    if m0 is not None and o0 is not None:
        flat_idx = np.ravel_multi_index((int(m0), int(o0), *chosen_idx), action_mask.shape)
    elif m0 is not None:
        flat_idx = np.ravel_multi_index((int(m0), *chosen_idx), action_mask.shape)
    else:
        flat_idx = np.ravel_multi_index(chosen_idx, action_mask.shape)
    return int(flat_idx), False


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


def metrics_dict(env: FloorPlanningEnv) -> Dict[str, Any]:
    """Return serializable raw/reporting metrics for the current env state."""

    metrics = _jsonable(env.last_metrics)
    if isinstance(metrics, dict):
        for key in DEPRECATED_THERMAL_METRIC_KEYS:
            metrics.pop(key, None)
    return metrics


def select_graph_data(args: argparse.Namespace) -> FloorplanGraphData:
    dataset = args.dataset.lower()
    partition = args.partition
    if partition is None:
        partition = dataset == "ibm"
    k_comm = args.k_comm if args.k_comm is not None else (24 if dataset == "ibm" else 512)

    if dataset in {"ami33", "ami49"}:
        yal_name = args.benchmark or dataset
        yal_path = Path(args.input) if args.input else REPO_ROOT / f"{yal_name}_yal_edit.txt"
        default_scale = 1.0 / 100.0 if yal_name.lower() == "ami49" else 1.0 / 16.0
        scale = args.scale if args.scale is not None else default_scale
        return process_yal_benchmark(
            yal_path,
            name=yal_name,
            do_partition=partition,
            k_comm=k_comm,
            scale=scale,
            grid_rounding=args.grid_rounding,
        )

    if dataset == "yal":
        if not args.input:
            raise ValueError("--input is required when --dataset yal")
        scale = args.scale if args.scale is not None else 1.0 / 16.0
        return process_yal_benchmark(
            args.input,
            name=args.benchmark,
            do_partition=partition,
            k_comm=k_comm,
            scale=scale,
            grid_rounding=args.grid_rounding,
        )

    if dataset == "gsrc" or dataset in {"n10", "n50", "n100", "n200"}:
        benchmark = args.benchmark or ("n10" if dataset == "gsrc" else dataset)
        scale = args.scale if args.scale is not None else 0.1
        return process_gsrc_benchmark(
            args.gsrc_dir,
            benchmark,
            k_comm=k_comm,
            edge_mode=args.edge_mode,
            do_partition=partition,
            scale=scale,
            grid_rounding=args.grid_rounding,
        )

    if dataset == "ibm":
        benchmark = args.benchmark or "6"
        ibm_id = int(str(benchmark).lower().replace("ibm", ""))
        scale = args.scale if args.scale is not None else 2.0
        return process_ibm_benchmark(
            args.ibm_dir,
            ibm_id,
            k_comm=k_comm,
            edge_mode=args.edge_mode,
            do_partition=partition,
            scale=scale,
            fixed_as_fixed=args.fixed_as_fixed,
            grid_rounding=args.grid_rounding,
        )

    raise ValueError(f"Unsupported dataset: {args.dataset}")


def build_env(data: FloorplanGraphData, args: argparse.Namespace) -> FloorPlanningEnv:
    return FloorPlanningEnv(
        data.modules,
        data.nets,
        mod_mat=data.mod_mat,
        module_order=data.mod_names,
        grid_size=args.grid_size,
        n_layers=args.layers,
        cell_size=data.cell_size,
        via_penalty=args.via_penalty,
        raw_via_penalty=args.raw_via_penalty,
        fp_graph=data.pyg_graph,
        normalize_module_features=args.normalize_module_features,
        max_steps=args.max_steps,
        placement_order=getattr(args, "placement_order", "area_desc"),
    )


def make_initial_step(state: Sequence[Any], score: np.ndarray, done: bool, env: FloorPlanningEnv) -> Dict[str, Any]:
    grid = np.asarray(state[0])
    return {
        "time_step": 0.0,
        "state": copy.deepcopy(state),
        "grid_diff": grid.copy(),
        "action": np.array([-1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32),
        "reward": score.copy(),
        "done": 1.0 if done else 0.0,
        "metrics": metrics_dict(env),
    }


def infer_stop_reason(env: FloorPlanningEnv) -> str:
    if env.Nplaced == 0:
        return "all_modules_placed"
    if env.numSteps >= env.maxSteps:
        return "max_steps"
    if env.get_num_legal_actions() == 0:
        return "no_legal_action"
    return "done"


def rollout_episode(
    env: FloorPlanningEnv,
    *,
    rng: np.random.Generator,
    seed: Optional[int] = None,
    verbose_steps: bool = False,
) -> Tuple[list, Dict[str, Any]]:
    """Collect one SGF-shaped random trajectory."""

    state = env.hard_reset(seed=seed)
    done = False
    score = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    selected = state[-1]
    time_step = 0.0
    trajectory = [make_initial_step(state, score, done, env)]
    start = time.time()
    stop_reason = "done"

    while not done:
        iter_start = time.time()
        prev_grid = np.asarray(state[0]).copy()
        action, done_flag = get_legal_action(env.illegal_action_mask, selected[0], selected[1], rng=rng)
        if done_flag:
            done = True
            stop_reason = "no_legal_action"
            break

        next_state, reward, done, info = env.step(action)
        reward_array = np.asarray(reward, dtype=np.float32)
        selected = next_state[-1]
        diff_grid = np.asarray(next_state[0]) - prev_grid
        time_step += 1.0

        trajectory.append(
            {
                "time_step": time_step,
                "state": copy.deepcopy(next_state),
                "grid_diff": diff_grid.copy(),
                "action": np.asarray(env.oneDtoND(action, scaled=True), dtype=np.float32),
                "reward": reward_array,
                "done": 1.0 if done else 0.0,
                "metrics": metrics_dict(env),
            }
        )
        state = next_state
        score += reward_array
        if done:
            stop_reason = infer_stop_reason(env)

        if verbose_steps:
            print(
                f"[step {int(time_step)}] reward={reward_array.tolist()} "
                f"hpwl={env.last_metrics.hpwl:.3f} "
                f"overlap={env.last_metrics.overlap_area:.3f} "
                f"time={time.time() - iter_start:.4f}s",
                flush=True,
            )

    if trajectory:
        trajectory[0]["reward"] = score.copy()

    summary = {
        "steps": int(time_step),
        "done": bool(done),
        "stop_reason": stop_reason,
        "score": score.tolist(),
        "elapsed_sec": time.time() - start,
        "illegal_actions": int(env.countIllegal),
        "placements": int(env.last_metrics.num_placed),
        "placeable": int(env.last_metrics.num_placeable),
        "metrics": metrics_dict(env),
    }
    return trajectory, summary


def _metric_value(metrics: Any, key: str) -> Any:
    if isinstance(metrics, dict):
        return metrics.get(key)
    return getattr(metrics, key, None)


def trajectory_completion_record(
    trajectory: Sequence[Dict[str, Any]],
    summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a strict completeness record for a generated or loaded trajectory."""

    final_step = trajectory[-1] if trajectory else {}
    final_metrics = final_step.get("metrics", {}) if isinstance(final_step, dict) else {}
    summary_metrics = summary.get("metrics", {}) if summary else {}
    placed = summary.get("placements") if summary else None
    placeable = summary.get("placeable") if summary else None
    if placed is None:
        placed = _metric_value(final_metrics, "num_placed")
    if placeable is None:
        placeable = _metric_value(final_metrics, "num_placeable")
    if placed is None:
        placed = _metric_value(summary_metrics, "num_placed")
    if placeable is None:
        placeable = _metric_value(summary_metrics, "num_placeable")

    done_raw = final_step.get("done") if isinstance(final_step, dict) else None
    done = None if done_raw is None else bool(done_raw)
    stop_reason = summary.get("stop_reason") if summary else None
    overlap = _metric_value(final_metrics, "overlap_area")
    if overlap is None:
        overlap = _metric_value(summary_metrics, "overlap_area")

    reasons: List[str] = []
    if placed is None or placeable is None:
        reasons.append("missing_placement_counts")
    elif int(placed) != int(placeable):
        reasons.append(f"incomplete_placement:{int(placed)}/{int(placeable)}")
    if done is not True:
        reasons.append(f"not_done:{done_raw}")
    if stop_reason is not None and stop_reason != "all_modules_placed":
        reasons.append(f"stop_reason:{stop_reason}")
    if placed is not None and len(trajectory) != int(placed) + 1:
        reasons.append(f"unexpected_trajectory_len:{len(trajectory)}!=placed+1:{int(placed) + 1}")
    try:
        if overlap is not None and abs(float(overlap)) > 1.0e-6:
            reasons.append(f"overlap_area:{overlap}")
    except (TypeError, ValueError):
        reasons.append(f"invalid_overlap_area:{overlap}")

    return {
        "valid": not reasons,
        "reasons": reasons,
        "trajectory_len": len(trajectory),
        "placed": placed,
        "placeable": placeable,
        "done": done_raw,
        "stop_reason": stop_reason,
        "overlap_area": overlap,
    }


def split_valid_trajectories(trajectories: Sequence[list], target_episodes: int) -> Tuple[list, list]:
    valid: list = []
    invalid: list = []
    for idx, trajectory in enumerate(trajectories[: int(target_episodes)]):
        record = trajectory_completion_record(trajectory)
        if record["valid"]:
            valid.append(trajectory)
        else:
            invalid.append({"source_index": idx, **record})
    return valid, invalid


def failure_marker_path(args: argparse.Namespace, save_name: str) -> Path:
    if args.summary_json:
        return Path(args.summary_json).with_name(f"{save_name}_FAIL.txt")
    return Path(args.out_dir) / f"{save_name}_FAIL.txt"


def write_failure_marker(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Trajectory generation failed strict completeness checks.",
        f"timestamp={time.strftime('%Y-%m-%dT%H:%M:%S')}",
        "",
        json.dumps(_jsonable(payload), indent=2),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_trajectories(args: argparse.Namespace) -> Dict[str, Any]:
    data = select_graph_data(args)
    env = build_env(data, args)
    save_name = args.save_name or f"{data.name}_random_seed_{args.seed}"
    final_path = _trajectory_path(args.out_dir, save_name, args.episodes)
    partial_path = _partial_trajectory_path(args.out_dir, save_name)
    buffer = TrajectoryBuffer(save_path=str(args.out_dir) if args.save else None)
    episode_summaries = []
    loaded_from = None
    initial_trajectories = 0
    run_start = time.time()
    progress_every = max(1, int(args.progress_every))
    save_every = max(0, int(args.save_every))
    max_consecutive_invalid = MAX_CONSECUTIVE_INVALID_ROLLOUTS
    progress_handle = None
    failure_path = failure_marker_path(args, save_name)
    invalid_rollouts: List[Dict[str, Any]] = []
    discarded_resume_records: List[Dict[str, Any]] = []
    attempt_index = 0

    print(
        f"Loaded {data.name}: modules={len(data.modules)} nets={len(data.nets)} "
        f"unit={data.raw_unit} cell_size={data.cell_size} "
        f"pin_model={data.stats.get('pin_model')}",
        flush=True,
    )
    print(
        f"Env: grid={args.grid_size} layers={args.layers} "
        f"placeable={len(env.placeable_names)} max_steps={env.maxSteps}",
        flush=True,
    )
    print(
        f"[traj] start save_name={save_name} episodes={args.episodes} "
        f"seed={args.seed} progress_every={progress_every} "
        f"save_every={save_every} resume={bool(args.resume)}",
        flush=True,
    )
    if failure_path.exists():
        failure_path.unlink()
        print(f"[traj] removed stale FAIL marker path={failure_path}", flush=True)

    if args.save and args.resume:
        resume_source = final_path if final_path.exists() else _latest_resume_source(args.out_dir, save_name, args.episodes)
        if resume_source is not None:
            loaded = _load_trajectory_pickle(resume_source)
            attempt_index = min(len(loaded), int(args.episodes))
            valid, invalid = split_valid_trajectories(loaded, args.episodes)
            if invalid:
                discarded_resume_records = [
                    {"resume_source": str(resume_source), **record}
                    for record in invalid
                ]
                invalid_rollouts.extend(discarded_resume_records)
                print(
                    f"[traj] resume source had invalid trajectories; "
                    f"valid={len(valid)} invalid={len(invalid)} source={resume_source}",
                    flush=True,
                )
                for record in invalid[:10]:
                    print(
                        f"[traj] discarded_resume index={record['source_index']} "
                        f"reasons={record['reasons']}",
                        flush=True,
                    )
            buffer.trajectories = valid[: int(args.episodes)]
            initial_trajectories = min(len(buffer.trajectories), int(args.episodes))
            loaded_from = str(resume_source)
            if len(buffer.trajectories) >= int(args.episodes) and not invalid:
                print(f"[traj] skipped complete final={resume_source} trajectories={len(buffer.trajectories)}", flush=True)
                result = {
                    "dataset": data.name,
                    "raw_unit": data.raw_unit,
                    "cell_size": data.cell_size,
                    "scale": data.scale,
                    "placement_order": getattr(args, "placement_order", "area_desc"),
                    "stats": data.stats,
                    "episodes": [],
                    "saved_path": str(resume_source),
                    "partial_path": str(partial_path),
                    "resume": True,
                    "skipped_complete": True,
                    "initial_trajectories": len(buffer.trajectories),
                    "invalid_rollouts": invalid_rollouts,
                    "max_consecutive_invalid": max_consecutive_invalid,
                }
                if args.summary_json:
                    summary_path = Path(args.summary_json)
                    summary_path.parent.mkdir(parents=True, exist_ok=True)
                    summary_path.write_text(json.dumps(_jsonable(result), indent=2), encoding="utf-8")
                    print(f"Wrote summary JSON to {summary_path}", flush=True)
                return result
            print(
                f"[traj] resuming from={resume_source} "
                f"valid_existing={initial_trajectories}/{args.episodes} "
                f"attempt_index={attempt_index}",
                flush=True,
            )
        else:
            print(f"[traj] resume requested but no partial/full source found for {save_name}; starting fresh", flush=True)

    if args.progress_jsonl:
        progress_path = Path(args.progress_jsonl)
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_handle = progress_path.open("a" if args.resume else "w", encoding="utf-8")
        print(f"[traj] progress_jsonl={progress_path}", flush=True)

    def fail_generation(reason: str, last_record: Mapping[str, Any]) -> None:
        if args.save:
            _atomic_save_buffer(buffer, partial_path, compute_rtg=args.compute_rtg)
            print(
                f"[traj] partial_saved {len(buffer.trajectories)}/{args.episodes} path={partial_path}",
                flush=True,
            )
        payload = {
            "status": "failed_invalid_trajectories",
            "reason": reason,
            "save_name": save_name,
            "dataset": data.name,
            "target_episodes": int(args.episodes),
            "accepted_trajectories": len(buffer.trajectories),
            "attempted_rollouts": attempt_index,
            "max_consecutive_invalid": max_consecutive_invalid,
            "last_invalid": last_record,
            "invalid_rollouts": invalid_rollouts,
            "partial_path": str(partial_path) if args.save else None,
            "final_path": str(final_path) if args.save else None,
        }
        write_failure_marker(failure_path, payload)
        print(f"[traj] FAIL marker written path={failure_path}", flush=True)
        if args.summary_json:
            summary_path = Path(args.summary_json)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            result = {
                "dataset": data.name,
                "raw_unit": data.raw_unit,
                "cell_size": data.cell_size,
                "scale": data.scale,
                "placement_order": getattr(args, "placement_order", "area_desc"),
                "stats": data.stats,
                "status": "failed_invalid_trajectories",
                "episodes": episode_summaries,
                "saved_path": None,
                "partial_path": str(partial_path) if args.save else None,
                "resume": bool(args.resume),
                "loaded_from": loaded_from,
                "initial_trajectories": int(initial_trajectories),
                "final_trajectories": len(buffer.trajectories),
                "attempted_rollouts": attempt_index,
                "invalid_rollouts": invalid_rollouts,
                "failure_marker": str(failure_path),
                "max_consecutive_invalid": max_consecutive_invalid,
            }
            summary_path.write_text(json.dumps(_jsonable(result), indent=2), encoding="utf-8")
            print(f"Wrote failure summary JSON to {summary_path}", flush=True)
        raise TrajectoryGenerationError(
            f"{reason}; accepted={len(buffer.trajectories)}/{args.episodes}; "
            f"failure_marker={failure_path}"
        )

    consecutive_invalid = 0

    try:
        while len(buffer.trajectories) < int(args.episodes):
            episode = len(buffer.trajectories) + 1
            episode_seed = None if args.seed is None else args.seed + attempt_index
            attempt_index += 1
            rng = np.random.default_rng(episode_seed)
            trajectory, summary = rollout_episode(
                env,
                rng=rng,
                seed=episode_seed,
                verbose_steps=args.verbose_steps,
            )
            completion = trajectory_completion_record(trajectory, summary)
            metrics = summary["metrics"]
            elapsed = time.time() - run_start
            if not completion["valid"]:
                consecutive_invalid += 1
                rejection_record = {
                    "event": "trajectory_rejected",
                    "save_name": save_name,
                    "dataset": data.name,
                    "candidate_episode": episode,
                    "accepted_trajectories": len(buffer.trajectories),
                    "target_episodes": int(args.episodes),
                    "attempt_index": attempt_index,
                    "episode_seed": episode_seed,
                    "consecutive_invalid": consecutive_invalid,
                    "max_consecutive_invalid": max_consecutive_invalid,
                    "steps": summary["steps"],
                    "placed": summary["placements"],
                    "placeable": summary["placeable"],
                    "stop_reason": summary["stop_reason"],
                    "score": summary["score"],
                    "hpwl_2d_projected": metrics.get("hpwl_2d_projected"),
                    "hpwl_3d": metrics.get("hpwl_3d"),
                    "hpwl_3d_bbox": metrics.get("hpwl_3d_bbox"),
                    "tsv_count_proxy": metrics.get("tsv_count_proxy"),
                    "overlap_area": metrics.get("overlap_area"),
                    "reasons": completion["reasons"],
                }
                invalid_rollouts.append(rejection_record)
                if progress_handle is not None:
                    progress_handle.write(json.dumps(_jsonable(rejection_record)) + "\n")
                    progress_handle.flush()
                print(
                    f"[traj] rejected candidate_episode={episode} "
                    f"attempt={attempt_index} seed={episode_seed} "
                    f"placed={summary['placements']}/{summary['placeable']} "
                    f"stop={summary['stop_reason']} "
                    f"consecutive_invalid={consecutive_invalid}/{max_consecutive_invalid} "
                    f"reasons={completion['reasons']}",
                    flush=True,
                )
                if consecutive_invalid >= max_consecutive_invalid:
                    fail_generation("max_consecutive_invalid_rollouts", rejection_record)
                continue

            consecutive_invalid = 0
            buffer.add_trajectory(trajectory)
            episode_summaries.append(summary)
            completed_now = episode - initial_trajectories
            avg_sec = elapsed / max(1, completed_now)
            eta_sec = avg_sec * max(0, args.episodes - episode)
            progress_record = {
                "event": "trajectory_episode",
                "save_name": save_name,
                "dataset": data.name,
                "episode": episode,
                "episodes": args.episodes,
                "completed_fraction": episode / max(1, args.episodes),
                "elapsed_sec": elapsed,
                "avg_sec_per_episode": avg_sec,
                "eta_sec": eta_sec,
                "episode_seed": episode_seed,
                "steps": summary["steps"],
                "placed": summary["placements"],
                "placeable": summary["placeable"],
                "stop_reason": summary["stop_reason"],
                "score": summary["score"],
                "hpwl_2d_projected": metrics.get("hpwl_2d_projected"),
                "hpwl_3d": metrics.get("hpwl_3d"),
                "hpwl_3d_bbox": metrics.get("hpwl_3d_bbox"),
                "tsv_count_proxy": metrics.get("tsv_count_proxy"),
                "overlap_area": metrics.get("overlap_area"),
            }
            if progress_handle is not None:
                progress_handle.write(json.dumps(_jsonable(progress_record)) + "\n")
                progress_handle.flush()
            print(
                f"Episode {episode}: steps={summary['steps']} "
                f"placed={summary['placements']}/{summary['placeable']} "
                f"stop={summary['stop_reason']} "
                f"score={np.round(summary['score'], 4).tolist()} "
                f"hpwl2d={_format_metric(metrics.get('hpwl_2d_projected'))} "
                f"hpwl3d={_format_metric(metrics.get('hpwl_3d'))} "
                f"tsv={_format_metric(metrics.get('tsv_count_proxy'))} "
                f"overlap={_format_metric(metrics.get('overlap_area'))} "
                f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta_sec)}",
                flush=True,
            )
            if episode == 1 or episode == args.episodes or episode % progress_every == 0:
                print(
                    f"[traj] progress {episode}/{args.episodes} "
                    f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta_sec)} "
                    f"avg={avg_sec:.2f}s/episode "
                    f"placed={summary['placements']}/{summary['placeable']} "
                    f"hpwl2d={_format_metric(metrics.get('hpwl_2d_projected'))} "
                    f"overlap={_format_metric(metrics.get('overlap_area'))}",
                    flush=True,
                )
            if args.save and save_every > 0 and (episode == args.episodes or episode % save_every == 0):
                _atomic_save_buffer(buffer, partial_path, compute_rtg=args.compute_rtg)
                print(
                    f"[traj] partial_saved {len(buffer.trajectories)}/{args.episodes} path={partial_path}",
                    flush=True,
                )
    finally:
        if progress_handle is not None:
            progress_handle.close()

    if args.compute_rtg:
        buffer.compute_reward_to_go()

    saved_path = None
    if args.save:
        if args.resume:
            saved_path = str(final_path)
            _atomic_save_buffer(buffer, final_path, compute_rtg=False)
        else:
            saved_path = buffer.save(save_name, overwrite=args.overwrite)
        print(f"Saved {len(buffer.trajectories)} trajectories to {saved_path}", flush=True)
    else:
        print("No trajectory file saved (--no-save).", flush=True)

    result = {
        "dataset": data.name,
        "raw_unit": data.raw_unit,
        "cell_size": data.cell_size,
        "scale": data.scale,
        "placement_order": getattr(args, "placement_order", "area_desc"),
        "stats": data.stats,
        "episodes": episode_summaries,
        "saved_path": saved_path,
        "partial_path": str(partial_path) if args.save else None,
        "resume": bool(args.resume),
        "loaded_from": loaded_from,
        "initial_trajectories": int(initial_trajectories),
        "final_trajectories": len(buffer.trajectories),
        "attempted_rollouts": attempt_index,
        "invalid_rollouts": invalid_rollouts,
        "discarded_resume_trajectories": discarded_resume_records,
        "max_consecutive_invalid": max_consecutive_invalid,
        "failure_marker": str(failure_path),
    }
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(_jsonable(result), indent=2), encoding="utf-8")
        print(f"Wrote summary JSON to {summary_path}", flush=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--fixed-as-fixed", action="store_true", help="Pre-place fixed IBM components if present.")
    parser.add_argument(
        "--k-comm",
        type=int,
        default=None,
        help="Number of communities for partitioned graphs. Defaults to 24 for IBM, 512 otherwise.",
    )
    parser.add_argument("--scale", type=float, default=None, help="Override dataset-to-grid scale.")
    parser.add_argument(
        "--grid-rounding",
        choices=("ceil", "round", "floor"),
        default="ceil",
        help="How raw block sizes become integer grid footprints. Use ceil for raw-legal reporting.",
    )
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
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--normalize-module-features", action="store_true")
    rtg_group = parser.add_mutually_exclusive_group()
    rtg_group.add_argument("--compute-rtg", dest="compute_rtg", action="store_true")
    rtg_group.add_argument("--no-compute-rtg", dest="compute_rtg", action="store_false")
    parser.set_defaults(compute_rtg=True)
    save_group = parser.add_mutually_exclusive_group()
    save_group.add_argument("--save", dest="save", action="store_true")
    save_group.add_argument("--no-save", dest="save", action="store_false")
    parser.set_defaults(save=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_TRAJECTORY_DIR)
    parser.add_argument("--save-name", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Atomically save a resumable partial trajectory file every N episodes; 0 disables partial saves.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing partial or shorter full trajectory file with the same save name.",
    )
    parser.add_argument("--summary-json", default=None)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="Print aggregate trajectory progress every N episodes.",
    )
    parser.add_argument(
        "--progress-jsonl",
        type=Path,
        default=None,
        help="Optional path for per-episode JSONL progress records.",
    )
    parser.add_argument("--verbose-steps", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        generate_trajectories(args)
    except TrajectoryGenerationError as exc:
        print(f"[traj] failed: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Evaluate SGF checkpoints and render placements."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from .generate_fp_traj import REPO_ROOT, build_env, select_graph_data
    from .train_floorplanners import (
        DEFAULT_RUN_DIR,
        DEFAULT_WEIGHTS_DIR,
        PLANNER_CLASSES,
        _jsonable,
        add_dataset_args,
        auto_graph_encoder_path,
        canonical_planner_name,
        default_d_model,
        graph_mode_for,
        split_names,
    )
except ImportError:  # pragma: no cover - direct script execution
    from generate_fp_traj import REPO_ROOT, build_env, select_graph_data
    from train_floorplanners import (
        DEFAULT_RUN_DIR,
        DEFAULT_WEIGHTS_DIR,
        PLANNER_CLASSES,
        _jsonable,
        add_dataset_args,
        auto_graph_encoder_path,
        canonical_planner_name,
        default_d_model,
        graph_mode_for,
        split_names,
    )


METRIC_COLUMNS = [
    "hpwl",
    "hpwl_2d_projected",
    "flexP_hpwl",
    "hpwl_3d",
    "hpwl_3d_bbox",
    "hpwl_3d_single_tsv_subnet",
    "tsv_count_proxy",
    "vertical_wirelength_proxy",
    "manhattan_proxy",
    "normalized_wire_score",
    "congestion_penalty",
    "placed_area",
    "outline_width",
    "outline_height",
    "outline_area",
    "utilization",
    "overlap_area",
    "num_placed",
    "num_placeable",
]

DEFAULT_FLOORPLAN_DIR = DEFAULT_RUN_DIR.parent / "floorplans"
PREFERRED_GOTHIC_FONTS = (
    "Century Gothic",
    "Franklin Gothic Book",
    "Franklin Gothic Medium",
    "Yu Gothic",
    "Malgun Gothic",
)
PLANNER_DISPLAY_NAMES = {
    "sgf": "SGF",
}


def parse_seed_list(value: str) -> List[int]:
    seeds: List[int] = []
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" in chunk:
            parts = [int(part) for part in chunk.split(":")]
            if len(parts) == 2:
                seeds.extend(range(parts[0], parts[1]))
            elif len(parts) == 3:
                seeds.extend(range(parts[0], parts[1], parts[2]))
            else:
                raise ValueError(f"Bad seed range: {chunk}")
        else:
            seeds.append(int(chunk))
    return seeds or [0]


def parse_checkpoint_map(values: Optional[List[str]]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    if not values:
        return out
    for value in values:
        if "=" in value:
            name, path = value.split("=", 1)
            out[name.strip()] = Path(path.strip())
        else:
            out["__single__"] = Path(value)
    return out


def parse_float_vector(value: Optional[str], *, expected_len: int = 3) -> Optional[np.ndarray]:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != expected_len:
        raise ValueError(f"Expected {expected_len} comma-separated values, got {value!r}")
    return np.asarray([float(part) for part in parts], dtype=np.float32)


def float_vector_or_none(value: Optional[str]) -> Optional[List[float]]:
    parsed = parse_float_vector(value)
    return None if parsed is None else [float(item) for item in parsed.tolist()]


INVALID_PROMPT_RETURN_ABS = 1.0e6


def trajectory_returns(path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    with path.open("rb") as handle:
        trajectories = pickle.load(handle)
    returns: List[np.ndarray] = []
    skipped_invalid = 0
    for trajectory in trajectories:
        if not trajectory:
            continue
        first_reward = np.asarray(trajectory[0].get("reward", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(-1)
        if first_reward.size >= 3 and np.any(np.abs(first_reward[:3]) > 1.0e-12):
            candidate_return = first_reward[:3].copy()
            if np.all(np.isfinite(candidate_return)) and np.max(np.abs(candidate_return)) < INVALID_PROMPT_RETURN_ABS:
                returns.append(candidate_return)
            else:
                skipped_invalid += 1
            continue
        total = np.zeros(3, dtype=np.float32)
        for step in trajectory[1:]:
            reward = np.asarray(step.get("reward", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(-1)
            total[: min(3, reward.size)] += reward[: min(3, reward.size)]
        if np.all(np.isfinite(total)) and np.max(np.abs(total)) < INVALID_PROMPT_RETURN_ABS:
            returns.append(total)
        else:
            skipped_invalid += 1
    if not returns:
        raise ValueError(f"No valid trajectories with finite rewards found in {path}")
    return np.asarray(returns, dtype=np.float32), {
        "num_trajectories_raw": int(len(trajectories)),
        "num_trajectories_used": int(len(returns)),
        "num_trajectories_skipped_invalid": int(skipped_invalid),
        "invalid_abs_threshold": float(INVALID_PROMPT_RETURN_ABS),
    }


def resolve_sgf_target_reward(args: argparse.Namespace) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    explicit = parse_float_vector(args.sgf_target_reward)
    if explicit is not None:
        return explicit, {"source": "explicit", "target_reward": explicit.tolist()}
    if args.sgf_prompt_trajectory is None:
        return None, {"source": "default_zero"}

    returns, return_filter = trajectory_returns(Path(args.sgf_prompt_trajectory))
    mu = returns.mean(axis=0)
    sigma = returns.std(axis=0, ddof=0)
    target = mu.copy()
    target[0] = mu[0] + float(args.sgf_prompt_wire_sigma_mult) * sigma[0]
    if args.sgf_prompt_zero_thermal:
        target[2] = 0.0
    target = target.astype(np.float32)
    return target, {
        "source": "trajectory_distribution",
        "trajectory": str(args.sgf_prompt_trajectory),
        "num_trajectories": int(returns.shape[0]),
        **return_filter,
        "return_mean": mu.tolist(),
        "return_std": sigma.tolist(),
        "wire_sigma_mult": float(args.sgf_prompt_wire_sigma_mult),
        "zero_thermal": bool(args.sgf_prompt_zero_thermal),
        "target_reward": target.tolist(),
    }


def latest_checkpoint(dataset_name: str, planner_name: str) -> Optional[Path]:
    candidates = []
    names = [canonical_planner_name(planner_name)]
    for name in names:
        for path in DEFAULT_WEIGHTS_DIR.glob(f"{dataset_name}_{name}_*.pt"):
            if path.name.endswith("_graph_encoder.pt"):
                continue
            candidates.append(path)
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: item.stat().st_mtime, reverse=True)[0]


def checkpoint_for(args: argparse.Namespace, planner_name: str, dataset_name: str) -> Optional[Path]:
    checkpoint_map = parse_checkpoint_map(args.checkpoint)
    if planner_name in checkpoint_map:
        return checkpoint_map[planner_name]
    if "__single__" in checkpoint_map and len(split_names(args.planner)) == 1:
        return checkpoint_map["__single__"]
    if not args.no_auto_checkpoint:
        return latest_checkpoint(dataset_name, planner_name)
    return None


def effective_seed_for_init(args: argparse.Namespace, seed: int) -> int:
    return int(seed if args.seed_for_init is None else args.seed_for_init)


def build_eval_planner(
    args: argparse.Namespace,
    env,
    planner_name: str,
    dataset_name: str,
    seed_for_init: int,
):
    planner_cls = PLANNER_CLASSES[planner_name]
    canonical = canonical_planner_name(planner_name)

    kwargs: Dict[str, Any] = {"seed": seed_for_init}
    graph_mode = graph_mode_for(planner_name, args.graph_encoder_mode)
    if graph_mode:
        kwargs["graph_encoder_mode"] = graph_mode
        graph_path = Path(args.graph_encoder_path) if args.graph_encoder_path else None
        if graph_path is None and not args.no_auto_graph_encoder:
            graph_path = auto_graph_encoder_path(dataset_name, planner_name, graph_mode)
        if graph_path is not None:
            kwargs["graph_encoder_path"] = graph_path
            kwargs["freeze_loaded_graph_encoder"] = True

    d_model = default_d_model(planner_name, args.d_model)
    if d_model is not None and canonical in {"sgf"}:
        kwargs["d_model"] = d_model
    if canonical in {"sgf"}:
        kwargs["n_layers"] = args.model_layers
        kwargs["n_heads"] = args.heads
        kwargs["device"] = args.device
    if canonical == "sgf":
        kwargs["k_nearest"] = args.k_nearest
        kwargs["critic_distance_weights"] = float_vector_or_none(args.sgf_critic_distance_weights)
        kwargs["critic_min_improvement"] = args.sgf_critic_min_improvement
        kwargs["critic_target_mode"] = args.sgf_critic_target_mode
        kwargs["critic_selection_mode"] = args.sgf_critic_selection_mode
        kwargs["critic_objective_weights"] = float_vector_or_none(args.sgf_critic_objective_weights)
        kwargs["critic_reward_aux_weight"] = args.sgf_critic_reward_aux_weight
        kwargs["critic_reward_aux_dims"] = float_vector_or_none(args.sgf_critic_reward_aux_dims)
        kwargs["critic_immediate_reward_head"] = args.sgf_critic_immediate_reward_head
        kwargs["critic_action_residual"] = args.sgf_critic_action_residual
    return planner_cls(env, **kwargs)


def stable_color_map(module_names) -> Dict[str, tuple]:
    """Return deterministic module colors shared across planners for a dataset."""

    import colorsys

    colors: Dict[str, tuple] = {}
    for idx, name in enumerate([str(item) for item in module_names]):
        digest = hashlib.sha1(name.encode("utf-8")).digest()
        hue = int.from_bytes(digest[:2], "big") / 65535.0
        sat = 0.48 + 0.28 * (digest[2] / 255.0)
        val = 0.72 + 0.20 * (digest[3] / 255.0)
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        colors[name] = (r, g, b, 0.82)
    return colors


def gothic_font_stack() -> List[str]:
    import matplotlib.font_manager as fm

    available = {font.name for font in fm.fontManager.ttflist}
    for font_name in PREFERRED_GOTHIC_FONTS:
        if font_name in available:
            return [font_name, "DejaVu Sans"]
    gothic_fonts = sorted(name for name in available if "gothic" in name.lower())
    if gothic_fonts:
        return [gothic_fonts[0], "DejaVu Sans"]
    return ["DejaVu Sans"]


def display_planner_name(planner_name: str) -> str:
    return PLANNER_DISPLAY_NAMES.get(planner_name, planner_name.replace("_", " ").title())


def display_dataset_name(dataset_name: str) -> str:
    lower_name = dataset_name.lower()
    if lower_name.startswith("ami"):
        return lower_name.upper()
    if lower_name.startswith("ibm"):
        return lower_name.upper()
    return dataset_name


def floorplan_snapshot_from_env(
    env,
    *,
    title: str,
    metrics: Optional[Dict[str, Any]] = None,
    color_map: Optional[Mapping[str, tuple]] = None,
    dataset_name: Optional[str] = None,
    planner_name: Optional[str] = None,
    seed: Optional[int] = None,
    raw_unit: Optional[str] = None,
) -> Dict[str, Any]:
    color_map = color_map or stable_color_map(env.modNamesIDX)
    placements: List[Dict[str, Any]] = []
    for placement in sorted(env.placements.values(), key=lambda item: (int(item.z), str(item.module))):
        module = env.module_by_name[placement.module]
        x0, x1, y0, y1 = env.footprint_bounds(module, placement.orientation, placement.x, placement.y)
        grid_h, grid_w = module.h_w(placement.orientation)
        raw_h, raw_w = module.raw_h_w(placement.orientation)
        placements.append(
            {
                "module": str(placement.module),
                "orientation": int(placement.orientation),
                "x": int(placement.x),
                "y": int(placement.y),
                "z": int(placement.z),
                "grid_width": int(grid_w),
                "grid_height": int(grid_h),
                "raw_width": float(raw_w),
                "raw_height": float(raw_h),
                "footprint": {
                    "x0": int(x0),
                    "x1": int(x1),
                    "y0": int(y0),
                    "y1": int(y1),
                    "width": int(max(1, x1 - x0)),
                    "height": int(max(1, y1 - y0)),
                },
                "fixed": bool(module.fixed),
                "degree": int(module.degree),
                "color_rgba": [float(value) for value in color_map.get(str(placement.module), (0.5, 0.5, 0.5, 0.82))],
                "metadata": _jsonable(module.metadata),
            }
        )

    modules = [
        {
            "name": str(module.name),
            "grid_width": int(module.width),
            "grid_height": int(module.height),
            "raw_width": float(module.raw_width),
            "raw_height": float(module.raw_height),
            "degree": int(module.degree),
            "fixed": bool(module.fixed),
            "placed": str(module.name) in env.placements,
            "metadata": _jsonable(module.metadata),
        }
        for module in env.modules
    ]

    return {
        "schema": "rl_floorplanning.floorplan_snapshot.v1",
        "title": title,
        "dataset": dataset_name or getattr(env, "dataset_name", None),
        "planner": planner_name,
        "seed": seed,
        "grid_size": int(env.gridSize),
        "layers": int(env.fp_layers),
        "raw_unit": raw_unit,
        "metrics": _jsonable(metrics or {}),
        "modules": modules,
        "placements": placements,
        "color_map": {
            str(name): [float(value) for value in rgba]
            for name, rgba in color_map.items()
        },
    }


def save_floorplan_data(snapshot: Mapping[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(dict(snapshot)), indent=2), encoding="utf-8")
    return str(path)


def save_floorplan_snapshot_image(
    snapshot: Mapping[str, Any],
    path: Path,
    *,
    style: str = "gothic",
    show_metrics: bool = False,
    title: Optional[str] = None,
) -> Tuple[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    path.parent.mkdir(parents=True, exist_ok=True)
    paper_style = style == "gothic"
    metrics = snapshot.get("metrics") or {}
    show_metric_box = bool(metrics) and show_metrics
    font_stack = gothic_font_stack() if paper_style else ["DejaVu Sans"]
    rc_params = {
        "figure.dpi": 300 if paper_style else 180,
        "savefig.dpi": 300 if paper_style else 180,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": font_stack,
        "font.size": 9 if paper_style else 10,
        "axes.labelsize": 9 if paper_style else 10,
        "axes.titlesize": 10 if paper_style else 11,
        "xtick.labelsize": 8 if paper_style else 9,
        "ytick.labelsize": 8 if paper_style else 9,
    }
    layers = int(snapshot.get("layers", 1))
    grid_size = int(snapshot.get("grid_size", 1))
    fig_width = max(6.0, 3.45 * layers + (3.0 if show_metric_box else 0.0))
    fig_height = 4.2 if paper_style else 4.9
    placements = list(snapshot.get("placements") or [])
    subtitle = str(snapshot.get("subtitle") or "").strip()
    show_module_labels = bool(snapshot.get("show_module_labels", True))

    with plt.rc_context(rc_params):
        fig, axes = plt.subplots(1, layers, figsize=(fig_width, fig_height), squeeze=False)
        fig.patch.set_facecolor("#f7f5ef" if paper_style else "white")

        for layer in range(layers):
            ax = axes[0, layer]
            ax.set_title(f"Layer {layer}", loc="left", fontweight="bold" if paper_style else "normal")
            ax.set_xlim(0, grid_size)
            ax.set_ylim(0, grid_size)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("x")
            if layer == 0:
                ax.set_ylabel("y")
            ax.set_facecolor("#fbfaf7" if paper_style else "white")
            ax.grid(
                color="#d9d1c3" if paper_style else "#dddddd",
                linewidth=0.42 if paper_style else 0.35,
                alpha=0.85 if paper_style else 1.0,
            )
            for spine in ax.spines.values():
                spine.set_color("#25211d" if paper_style else "black")
                spine.set_linewidth(0.85 if paper_style else 0.8)
            ax.tick_params(colors="#25211d" if paper_style else "black", length=3)

            for placement in placements:
                if int(placement.get("z", 0)) != layer:
                    continue
                footprint = placement.get("footprint") or {}
                x0 = float(footprint.get("x0", 0.0))
                x1 = float(footprint.get("x1", x0 + max(1.0, float(placement.get("grid_width", 1.0)))))
                y0 = float(footprint.get("y0", 0.0))
                y1 = float(footprint.get("y1", y0 + max(1.0, float(placement.get("grid_height", 1.0)))))
                color = tuple(placement.get("color_rgba") or (0.5, 0.5, 0.5, 0.82))
                width = max(1.0, x1 - x0)
                height = max(1.0, y1 - y0)
                rect = Rectangle(
                    (x0, y0),
                    width,
                    height,
                    facecolor=color,
                    edgecolor="#1c1712" if paper_style else "black",
                    linewidth=0.65 if paper_style else 0.8,
                    alpha=0.9 if paper_style else 0.82,
                )
                ax.add_patch(rect)
                if show_module_labels and (not paper_style or (width >= 2.0 and height >= 2.0)):
                    ax.text(
                        (x0 + x1) / 2.0,
                        (y0 + y1) / 2.0,
                        str(placement.get("module", "")),
                        ha="center",
                        va="center",
                        fontsize=5.2 if paper_style else 6,
                        color="#111111",
                        clip_on=True,
                    )

        if show_metric_box:
            metric_lines = [
                f"placed: {metrics.get('num_placed')}/{metrics.get('num_placeable')}",
                f"HPWL 2D: {float(metrics.get('hpwl_2d_projected', 0.0)):.1f}",
                f"flexP HPWL: {float(metrics.get('flexP_hpwl', 0.0)):.1f}",
                f"HPWL 3D: {float(metrics.get('hpwl_3d', 0.0)):.1f}",
                f"3D subnet: {float(metrics.get('hpwl_3d_single_tsv_subnet', 0.0)):.1f}",
                f"TSV proxy: {float(metrics.get('tsv_count_proxy', 0.0)):.1f}",
                f"vertical WL: {float(metrics.get('vertical_wirelength_proxy', 0.0)):.1f}",
                f"Manhattan: {float(metrics.get('manhattan_proxy', 0.0)):.1f}",
                f"wire score: {float(metrics.get('normalized_wire_score', 0.0)):.4f}",
                f"congestion: {float(metrics.get('congestion_penalty', 0.0)):.4f}",
                f"placed area: {float(metrics.get('placed_area', 0.0)):.1f}",
                f"outline: {float(metrics.get('outline_width', 0.0)):.1f} x {float(metrics.get('outline_height', 0.0)):.1f}",
                f"outline area: {float(metrics.get('outline_area', 0.0)):.1f}",
                f"utilization: {float(metrics.get('utilization', 0.0)):.4f}",
                f"overlap: {float(metrics.get('overlap_area', 0.0)):.1f}",
            ]
            fig.text(
                0.78,
                0.5,
                "\n".join(metric_lines),
                va="center",
                ha="left",
                fontsize=7.0,
                family="monospace",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#999999", "linewidth": 0.6},
            )

        fig.suptitle(title or str(snapshot.get("title") or ""), fontsize=11 if paper_style else 11, fontweight="bold" if paper_style else "normal")
        if subtitle:
            fig.text(
                0.5,
                0.905 if paper_style else 0.91,
                subtitle,
                ha="center",
                va="center",
                fontsize=7.5 if paper_style else 8.0,
                color="#25211d" if paper_style else "black",
            )
        top = 0.86 if subtitle and paper_style else (0.88 if subtitle else (0.92 if paper_style else 0.94))
        fig.tight_layout(rect=(0.0, 0.0, 0.76 if show_metric_box else 1.0, top))
    pdf_path = path.with_suffix(".pdf")
    fig.savefig(path, dpi=300 if paper_style else 180, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(pdf_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(path), str(pdf_path)


def save_floorplan_image(
    env,
    path: Path,
    *,
    title: str,
    metrics: Optional[Dict[str, Any]] = None,
    color_map: Optional[Mapping[str, tuple]] = None,
    style: str = "gothic",
    show_metrics: bool = False,
) -> Tuple[str, str]:
    snapshot = floorplan_snapshot_from_env(env, title=title, metrics=metrics, color_map=color_map)
    return save_floorplan_snapshot_image(snapshot, path, style=style, show_metrics=show_metrics)


def flatten_result(
    result,
    *,
    dataset_name: str,
    planner_name: str,
    seed: int,
    checkpoint: Optional[Path],
    status: str,
    floorplan_image: Optional[str] = None,
    floorplan_pdf: Optional[str] = None,
    floorplan_data: Optional[str] = None,
) -> Dict[str, Any]:
    metrics = result.metrics if result is not None else {}
    row: Dict[str, Any] = {
        "dataset": dataset_name,
        "planner": planner_name,
        "seed": seed,
        "status": status,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "done": None if result is None else result.done,
        "stop_reason": None if result is None else result.stop_reason,
        "elapsed_sec": None if result is None else result.elapsed_sec,
        "score_0": None,
        "score_1": None,
        "score_2": None,
        "floorplan_image": floorplan_image,
        "floorplan_pdf": floorplan_pdf,
        "floorplan_data": floorplan_data,
    }
    if result is not None:
        score = np.asarray(result.score, dtype=np.float32).reshape(-1)
        for idx in range(min(3, len(score))):
            row[f"score_{idx}"] = float(score[idx])
    for key in METRIC_COLUMNS:
        row[key] = metrics.get(key)
    return row


def evaluate_one(
    args: argparse.Namespace,
    data,
    env,
    planner_name: str,
    seed: int,
    color_map: Optional[Mapping[str, tuple]] = None,
) -> Dict[str, Any]:
    checkpoint = checkpoint_for(args, planner_name, data.name)
    canonical = canonical_planner_name(planner_name)
    seed_for_init = effective_seed_for_init(args, seed)
    target_reward: Optional[np.ndarray] = None
    sgf_prompt: Dict[str, Any] = {}
    if canonical == "sgf":
        target_reward, sgf_prompt = resolve_sgf_target_reward(args)
    try:
        planner = build_eval_planner(args, env, planner_name, data.name, seed_for_init)
        load_fn = getattr(planner, "load_model", None)
        needs_checkpoint = canonical in {"sgf"}
        if checkpoint is not None and load_fn is not None:
            load_fn(checkpoint)
        elif needs_checkpoint and not args.allow_untrained:
            return {
                "dataset": data.name,
                "planner": planner_name,
                "seed": seed,
                "status": "missing_checkpoint",
                "checkpoint": str(checkpoint) if checkpoint else None,
                "error": "No checkpoint found. Use --checkpoint or --allow-untrained.",
            }
        place_kwargs: Dict[str, Any] = {"seed": seed, "collect_trajectory": args.collect_trajectory}
        if args.verbose_steps:
            place_kwargs["verbose"] = True
        if canonical == "sgf" and target_reward is not None:
            place_kwargs["target_reward"] = target_reward
            print(
                f"[eval] sgf prompt seed={seed} target_reward={target_reward.tolist()} source={sgf_prompt.get('source')}",
                flush=True,
            )
        result = planner.place(env, **place_kwargs)
        complete = result.metrics.get("num_placed") == result.metrics.get("num_placeable")
        status = "evaluated" if complete else "incomplete"
        if not complete and not args.allow_incomplete:
            status = "incomplete"
        floorplan_image = None
        floorplan_pdf = None
        floorplan_data = None
        if args.render_floorplans:
            floorplan_dir = Path(args.floorplan_dir)
            image_name = f"{data.name}_{planner_name}_seed{seed}_floorplan.png"
            title = f"{display_planner_name(planner_name)} on {display_dataset_name(data.name)}"
            snapshot = floorplan_snapshot_from_env(
                env,
                title=title,
                metrics=result.metrics,
                color_map=color_map,
                dataset_name=data.name,
                planner_name=planner_name,
                seed=seed,
                raw_unit=data.raw_unit,
            )
            if not args.no_save_floorplan_data:
                floorplan_data = save_floorplan_data(
                    snapshot,
                    floorplan_dir / f"{data.name}_{planner_name}_seed{seed}_floorplan.json",
                )
            floorplan_image, floorplan_pdf = save_floorplan_snapshot_image(
                snapshot,
                floorplan_dir / image_name,
                style=args.floorplan_style,
                show_metrics=args.floorplan_metrics == "on"
                or (args.floorplan_metrics == "auto" and args.floorplan_style == "debug"),
            )
        row = flatten_result(
            result,
            dataset_name=data.name,
            planner_name=planner_name,
            seed=seed,
            checkpoint=checkpoint,
            status=status,
            floorplan_image=floorplan_image,
            floorplan_pdf=floorplan_pdf,
            floorplan_data=floorplan_data,
        )
        row["seed_for_init"] = seed_for_init
        if canonical == "sgf":
            row["sgf_prompt_source"] = sgf_prompt.get("source")
            row["sgf_target_reward"] = None if target_reward is None else target_reward.tolist()
            row["sgf_prompt"] = sgf_prompt
        return row
    except NotImplementedError as exc:
        return {
            "dataset": data.name,
            "planner": planner_name,
            "seed": seed,
            "seed_for_init": seed_for_init,
            "status": "not_implemented",
            "checkpoint": str(checkpoint) if checkpoint else None,
            "error": str(exc),
        }
    except Exception as exc:
        row = {
            "dataset": data.name,
            "planner": planner_name,
            "seed": seed,
            "seed_for_init": seed_for_init,
            "status": "failed",
            "checkpoint": str(checkpoint) if checkpoint else None,
            "error": f"{type(exc).__name__}: {exc}",
        }
        if canonical == "sgf":
            row["sgf_prompt_source"] = sgf_prompt.get("source")
            row["sgf_target_reward"] = None if target_reward is None else target_reward.tolist()
            row["sgf_prompt"] = sgf_prompt
        if not args.keep_going:
            raise
        return row


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "dataset",
        "planner",
        "seed",
        "seed_for_init",
        "status",
        "checkpoint",
        "done",
        "stop_reason",
        "elapsed_sec",
        "score_0",
        "score_1",
        "score_2",
        "floorplan_image",
        "floorplan_pdf",
        "floorplan_data",
        "sgf_prompt_source",
        "sgf_target_reward",
        *METRIC_COLUMNS,
        "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def evaluate_floorplanners(args: argparse.Namespace) -> Dict[str, Any]:
    data = select_graph_data(args)
    color_map = stable_color_map(data.mod_names)
    planner_names = split_names(args.planner)
    unknown = [name for name in planner_names if name not in PLANNER_CLASSES]
    if unknown:
        raise ValueError(f"Unknown planner(s): {unknown}")

    rows: List[Dict[str, Any]] = []
    for planner_name in planner_names:
        for seed in parse_seed_list(args.seeds):
            env = build_env(data, args)
            env.dataset_name = data.name
            rows.append(evaluate_one(args, data, env, planner_name, seed, color_map=color_map))

    run_tag = args.run_tag or time.strftime("%Y%m%d_%H%M%S")
    json_path = Path(args.out_json) if args.out_json else DEFAULT_RUN_DIR / f"{data.name}_eval_{run_tag}.json"
    csv_path = Path(args.out_csv) if args.out_csv else DEFAULT_RUN_DIR / f"{data.name}_eval_{run_tag}.csv"
    summary = {
        "dataset": data.name,
        "raw_unit": data.raw_unit,
        "planners": planner_names,
        "seeds": parse_seed_list(args.seeds),
        "env": {
            "grid_size": args.grid_size,
            "layers": args.layers,
            "via_penalty": args.via_penalty,
            "raw_via_penalty": args.raw_via_penalty,
            "placement_order": args.placement_order,
            "seed_for_init": args.seed_for_init,
            "seed_for_init_mode": "explicit" if args.seed_for_init is not None else "per_eval_seed",
        },
        "sgf_prompt_config": {
            "target_reward": args.sgf_target_reward,
            "prompt_trajectory": None if args.sgf_prompt_trajectory is None else str(args.sgf_prompt_trajectory),
            "wire_sigma_mult": args.sgf_prompt_wire_sigma_mult,
            "zero_thermal": bool(args.sgf_prompt_zero_thermal),
        },
        "rows": rows,
        "stats": data.stats,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    write_csv(csv_path, rows)
    summary["out_json"] = str(json_path)
    summary["out_csv"] = str(csv_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_args(parser)
    parser.add_argument("--planner", default="sgf", help="Planner name, comma-separated list, or all.")
    parser.add_argument("--checkpoint", action="append", default=None, help="Path or planner=path. May be repeated.")
    parser.add_argument("--no-auto-checkpoint", action="store_true")
    parser.add_argument("--allow-untrained", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--model-layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--k-nearest", type=int, default=16)
    parser.add_argument(
        "--sgf-critic-distance-weights",
        default=None,
        help="Optional SGF critic reranking weights as 'wire,congestion,thermal'. Default preserves equal weights.",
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
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--seed-for-init",
        type=int,
        default=None,
        help="Planner initialization/search RNG seed. Defaults to each evaluation seed.",
    )
    parser.add_argument("--collect-trajectory", action="store_true")
    parser.add_argument(
        "--verbose-steps",
        action="store_true",
        help="Print per-step placement progress from planners that support it.",
    )
    parser.add_argument("--render-floorplans", action="store_true")
    parser.add_argument("--floorplan-dir", type=Path, default=DEFAULT_FLOORPLAN_DIR)
    parser.add_argument(
        "--no-save-floorplan-data",
        action="store_true",
        help="Do not save reusable floorplan JSON snapshots next to rendered plots.",
    )
    parser.add_argument("--floorplan-style", choices=("gothic", "debug"), default="gothic")
    parser.add_argument(
        "--floorplan-metrics",
        choices=("auto", "on", "off"),
        default="auto",
        help="Metric textbox policy for rendered floorplans. Auto shows metrics only for debug style.",
    )
    parser.add_argument("--keep-going", action="store_true", default=True)
    parser.add_argument(
        "--sgf-target-reward",
        default=None,
        help="Explicit SGF target RTG prompt as 'wire,congestion,thermal'.",
    )
    parser.add_argument(
        "--sgf-prompt-trajectory",
        type=Path,
        default=None,
        help="Trajectory pickle used to compute the SGF prompt from the offline return distribution.",
    )
    parser.add_argument(
        "--sgf-prompt-wire-sigma-mult",
        type=float,
        default=3.0,
        help="Multiplier for SGF wire-return prompt: mu_w + mult * sigma_w.",
    )
    parser.add_argument(
        "--sgf-prompt-zero-thermal",
        action="store_true",
        default=True,
        help="Set the thermal target to zero when computing SGF prompt from trajectories.",
    )
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-csv", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_floorplanners(args)
    print(f"Evaluation JSON: {summary['out_json']}")
    print(f"Evaluation CSV: {summary['out_csv']}")
    for row in summary["rows"]:
        msg = f"{row['planner']} seed={row['seed']}: {row['status']}"
        if row.get("hpwl_2d_projected") is not None:
            msg += f" hpwl2d={row['hpwl_2d_projected']:.3f} overlap={row['overlap_area']:.3f}"
        if row.get("error"):
            msg += f" error={row['error']}"
        print(msg)


if __name__ == "__main__":
    main()

"""
Floorplanning environment utilities extracted from the SGF notebooks.

The environment keeps two metric layers separate:

* learning metrics: normalized Manhattan-style proxy rewards, matching the SGF
  notebooks closely enough for reward learning and RTG construction.
* reporting metrics: raw HPWL, outline area, placed area, utilization, overlap,
  and congestion summaries in benchmark units where possible.

The raw metrics are the values to compare against the floorplanning literature.
Normalized values are only for model inputs, masks, and rewards.
"""

from __future__ import annotations

import copy
import os
import pickle
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - optional ML dependency
    import torch
    from torch_geometric.data import Data
except Exception:  # pragma: no cover
    torch = None
    Data = None

try:  # pragma: no cover - optional runtime dependency
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # pragma: no cover
    gym = None
    spaces = None

try:  # pragma: no cover - optional runtime dependency
    from scipy.ndimage import convolve
except Exception:  # pragma: no cover
    convolve = None


BIG_NEGATIVE_FLOAT = -1.0e9
DEFAULT_TRAJECTORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trajectories")


@dataclass(eq=False)
class Module:
    """Rectangular block used by the placement environment.

    `width` and `height` are integer grid-cell dimensions used for legal action
    masks. `raw_width` and `raw_height` are benchmark/literature units used for
    HPWL and area reporting. If raw dimensions are omitted, grid units are used
    as raw units too.

    `fixed_position` is a center coordinate in raw units. Fixed modules are
    pre-placed at reset and skipped by action selection.
    """

    name: str
    width: int
    height: int
    degree: int = 0
    raw_width: Optional[float] = None
    raw_height: Optional[float] = None
    fixed_position: Optional[Tuple[float, float, int]] = None
    power: Optional[float] = None
    metadata: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.width = max(1, int(round(self.width)))
        self.height = max(1, int(round(self.height)))
        if self.raw_width is None:
            self.raw_width = float(self.width)
        if self.raw_height is None:
            self.raw_height = float(self.height)
        self.raw_width = float(self.raw_width)
        self.raw_height = float(self.raw_height)
        self.degree = int(self.degree)

    @property
    def fixed(self) -> bool:
        return self.fixed_position is not None

    def h_w(self, orientation: int = 0) -> Tuple[int, int]:
        if orientation == 1:
            return self.width, self.height
        return self.height, self.width

    def raw_h_w(self, orientation: int = 0) -> Tuple[float, float]:
        if orientation == 1:
            return self.raw_width, self.raw_height
        return self.raw_height, self.raw_width

    def area(self, raw: bool = False) -> float:
        if raw:
            return float(self.raw_width * self.raw_height)
        return float(self.width * self.height)


@dataclass(frozen=True)
class Pin:
    """A module pin or fixed terminal used for HPWL calculation.

    For module pins, `node` is the module name and offsets are relative to the
    module center in raw units. For fixed terminals, set `fixed_x` and `fixed_y`.
    `pin_name` is optional metadata used by parsers that preserve pin-level
    connectivity.
    """

    node: str
    offset_x: float = 0.0
    offset_y: float = 0.0
    layer: int = 0
    fixed_x: Optional[float] = None
    fixed_y: Optional[float] = None
    pin_name: Optional[str] = None

    @property
    def is_fixed_terminal(self) -> bool:
        return self.fixed_x is not None and self.fixed_y is not None


@dataclass(frozen=True)
class Net:
    """A hyperedge connecting module pins and/or fixed terminals."""

    name: str
    pins: Tuple[Pin, ...]
    weight: float = 1.0

    @property
    def module_nodes(self) -> Tuple[str, ...]:
        return tuple(pin.node for pin in self.pins if not pin.is_fixed_terminal)


@dataclass
class Placement:
    module: str
    orientation: int
    x: int
    y: int
    z: int


@dataclass
class ThermalModelConfig:
    """Deprecated first-pass HotSpot-style compact thermal assumptions.

    The local AMI/GSRC/IBM benchmarks do not contain real per-block power data,
    so this model is not used by default and should not be reported as a project
    metric. It is kept only to inspect old experiments that depended on the
    synthetic area/degree power fallback.

    Default length units assume benchmark raw coordinates are microns.
    """

    enabled: bool = False
    length_unit_m: float = 1.0e-6
    ambient_temperature: float = 45.0
    temperature_limit: float = 85.0
    silicon_conductivity: float = 100.0
    interlayer_conductivity: float = 4.0
    silicon_thickness_m: float = 5.0e-4
    active_layer_spacing_m: float = 5.0e-5
    tim_thickness_m: float = 2.0e-5
    tim_conductivity: float = 4.0
    heat_spreader_thickness_m: float = 1.0e-3
    heat_spreader_conductivity: float = 400.0
    convection_coefficient: float = 1.0e4
    min_area_m2: float = 1.0e-10
    min_distance_m: float = 1.0e-6
    max_lateral_distance_m: float = 2.0e-3
    default_power_density_w_per_m2: float = 5.0e4
    degree_power_weight: float = 0.15
    minimum_module_power_w: float = 1.0e-4
    include_lateral_coupling: bool = True
    include_vertical_coupling: bool = True
    max_exact_nodes: int = 128


@dataclass
class MetricSnapshot:
    """Metrics tracked after placements.

    HPWL and area fields are raw benchmark units. The proxy fields are the SGF
    learning quantities.
    """

    hpwl: float = 0.0
    hpwl_2d_projected: float = 0.0
    flexP_hpwl: float = 0.0
    hpwl_3d: float = 0.0
    hpwl_3d_bbox: float = 0.0
    hpwl_3d_single_tsv_subnet: float = 0.0
    tsv_count_proxy: float = 0.0
    vertical_wirelength_proxy: float = 0.0
    manhattan_proxy: float = 0.0
    normalized_wire_score: float = 1.0
    congestion_penalty: float = 0.0
    thermal_penalty: float = 0.0
    thermal_hotspot: float = 0.0
    thermal_average_temperature: float = 0.0
    thermal_min_temperature: float = 0.0
    thermal_temperature_rise: float = 0.0
    thermal_total_power: float = 0.0
    thermal_proxy_penalty: float = 0.0
    thermal_proxy_hotspot: float = 0.0
    thermal_model: str = "deprecated_disabled"
    placed_area: float = 0.0
    outline_width: float = 0.0
    outline_height: float = 0.0
    outline_area: float = 0.0
    utilization: float = 0.0
    overlap_area: float = 0.0
    num_placed: int = 0
    num_placeable: int = 0


ACTIVE_METRIC_FIELDS = (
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
)


def build_mod_mat(mod_names: Sequence[str], nets: Sequence[Net]) -> np.ndarray:
    """Build an SGF-style pairwise module connectivity matrix from nets."""

    idx = {name: i for i, name in enumerate(mod_names)}
    mat = np.zeros((len(mod_names), len(mod_names)), dtype=np.float32)
    for net in nets:
        nodes = [node for node in dict.fromkeys(net.module_nodes) if node in idx]
        for u, v in combinations(nodes, 2):
            i, j = idx[u], idx[v]
            mat[i, j] += net.weight
            mat[j, i] += net.weight
    return mat


class FloorPlanningEnv(gym.Env if gym is not None else object):
    """SGF-style 3D grid floorplanning environment.

    Actions are flattened indices over
    `(module, orientation, x, y, layer)`. The reward can stay as the SGF
    normalized Manhattan proxy, while raw HPWL is tracked in `last_metrics`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        modules: Sequence[Module],
        nets: Optional[Sequence[Net]] = None,
        *,
        mod_mat: Optional[np.ndarray] = None,
        module_order: Optional[Sequence[str]] = None,
        grid_size: int = 60,
        n_layers: int = 2,
        cell_size: float = 1.0,
        via_penalty: float = 10.0,
        raw_via_penalty: Optional[float] = None,
        fp_graph: object = None,
        congestion_kernel: Optional[np.ndarray] = None,
        congestion_penalty_weight: float = 0.05,
        congestion_tolerance: float = 0.5,
        thermal_config: Optional[ThermalModelConfig | Mapping[str, object]] = None,
        normalize_module_features: bool = False,
        max_steps: Optional[int] = None,
        placement_order: str = "area_desc",
    ) -> None:
        self.modules = list(modules)
        self.module_by_name = {module.name: module for module in self.modules}
        if len(self.module_by_name) != len(self.modules):
            raise ValueError("Module names must be unique.")

        self.modNamesIDX = np.asarray(
            list(module_order) if module_order is not None else [m.name for m in self.modules],
            dtype=object,
        )
        missing = [name for name in self.modNamesIDX if name not in self.module_by_name]
        if missing:
            raise ValueError(f"module_order contains unknown modules: {missing[:5]}")

        self.nets = list(nets or [])
        self.gridSize = int(grid_size)
        self.fp_layers = int(n_layers)
        self.cell_size = float(cell_size)
        self.via_penalty = float(via_penalty)
        self.raw_via_penalty = float(raw_via_penalty if raw_via_penalty is not None else via_penalty)
        self.fp_graph = fp_graph
        self.N_modules = len(self.modules)
        self.placeable_names = [m.name for m in self.modules if not m.fixed]
        self.maxSteps = int(max_steps if max_steps is not None else max(1, len(self.placeable_names)))
        self.action_embedding_dim = 3
        if placement_order not in {"area_desc", "degree_desc"}:
            raise ValueError(f"Unsupported placement_order: {placement_order}")
        self.placement_order = placement_order

        if mod_mat is None:
            self.modMat = build_mod_mat(self.modNamesIDX, self.nets)
        else:
            self.modMat = np.asarray(mod_mat, dtype=np.float32)
        if self.modMat.shape != (self.N_modules, self.N_modules):
            raise ValueError("mod_mat must have shape (n_modules, n_modules).")

        self.modNeighbors = self._build_neighbors()
        self.max_dist = 2 * self.gridSize + self.via_penalty * self.fp_layers
        if congestion_kernel is None:
            self.congestionKernel = np.ones((3, 3, 3), dtype=np.float32) / 27.0
        else:
            self.congestionKernel = np.asarray(congestion_kernel, dtype=np.float32)
        self.congestion_penalty_weight = float(congestion_penalty_weight)
        self.congestion_tolerance = float(congestion_tolerance)
        if thermal_config is None:
            self.thermal_config = ThermalModelConfig()
        elif isinstance(thermal_config, ThermalModelConfig):
            self.thermal_config = thermal_config
        else:
            self.thermal_config = ThermalModelConfig(**dict(thermal_config))
        self.normalize_module_features = bool(normalize_module_features)
        self.feature_scales = self._feature_scales()

        if spaces is not None:
            self.action_space = spaces.Discrete(
                int(np.prod([self.N_modules, 2, self.gridSize, self.gridSize, self.fp_layers]))
            )
        else:
            self.action_space = None

        self.resetCount = 0
        self.layouts: List[object] = []
        self.last_metrics = MetricSnapshot(num_placeable=len(self.placeable_names))
        self.reset()

    def _build_neighbors(self) -> List[List[Module]]:
        neighbors: List[List[Module]] = [[] for _ in range(self.N_modules)]
        for i, name in enumerate(self.modNamesIDX):
            connected = np.nonzero(self.modMat[i])[0]
            neighbors[i] = [self.module_by_name[self.modNamesIDX[j]] for j in connected]
        return neighbors

    def _feature_scales(self) -> np.ndarray:
        areas = [max(1.0, m.area()) for m in self.modules]
        widths = [max(1.0, float(m.width)) for m in self.modules]
        heights = [max(1.0, float(m.height)) for m in self.modules]
        degrees = [max(1.0, float(m.degree)) for m in self.modules]
        return np.asarray([max(areas), max(widths), max(heights), max(degrees)], dtype=np.float32)

    def init_action_representation(self):
        xs = np.arange(self.gridSize, dtype=np.float32) / max(1, self.gridSize)
        ys = np.arange(self.gridSize, dtype=np.float32) / max(1, self.gridSize)
        zs = np.arange(self.fp_layers, dtype=np.float32) / max(1, self.fp_layers)
        grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")
        action_reps = np.stack([grid_x, grid_y, grid_z], axis=-1).astype(np.float32)
        if torch is not None:
            return torch.tensor(action_reps, dtype=torch.float32)
        return action_reps

    def name_to_index(self, name: str) -> int:
        matches = np.where(self.modNamesIDX == name)[0]
        if len(matches) == 0:
            raise KeyError(name)
        return int(matches[0])

    def name_to_obj(self, name: str) -> Tuple[int, Module]:
        return self.name_to_index(name), self.module_by_name[name]

    def nameToIndex(self, name: str) -> int:
        return self.name_to_index(name)

    def nameToObj(self, name: str) -> Tuple[int, Module]:
        return self.name_to_obj(name)

    def action_to_tuple(self, action: int, scaled: bool = False) -> Tuple[int, int, float, float, float]:
        shape = (self.N_modules, 2, self.gridSize, self.gridSize, self.fp_layers)
        module_idx, orientation, x, y, z = np.unravel_index(int(action), shape)
        if scaled:
            return (
                int(module_idx),
                int(orientation),
                float(x / max(1, self.gridSize - 1)),
                float(y / max(1, self.gridSize - 1)),
                float(z / max(1, self.fp_layers - 1)),
            )
        return int(module_idx), int(orientation), int(x), int(y), int(z)

    def oneDtoND(self, act: int, scaled: bool = False) -> Tuple[int, int, float, float, float]:
        return self.action_to_tuple(act, scaled=scaled)

    def tuple_to_action(self, module_idx: int, orientation: int, x: int, y: int, z: int) -> int:
        shape = (self.N_modules, 2, self.gridSize, self.gridSize, self.fp_layers)
        return int(np.ravel_multi_index((module_idx, orientation, x, y, z), shape))

    @staticmethod
    def _span_bounds(center: int, size: int) -> Tuple[int, int]:
        size = max(1, int(size))
        before = size // 2
        after = size - before
        return int(center) - before, int(center) + after

    def footprint_bounds(
        self, module: Module, orientation: int, x: int, y: int
    ) -> Tuple[int, int, int, int]:
        h, w = module.h_w(orientation)
        x0, x1 = self._span_bounds(x, w)
        y0, y1 = self._span_bounds(y, h)
        return x0, x1, y0, y1

    def boundary_check(self, module: Module, orientation: int, x: int, y: int) -> bool:
        x0, x1, y0, y1 = self.footprint_bounds(module, orientation, x, y)
        return x0 >= 0 and y0 >= 0 and x1 <= self.gridSize and y1 <= self.gridSize

    def boundaryCheck(self, x: int, y: int, h0: int, w0: int) -> bool:
        x0, x1 = self._span_bounds(x, w0)
        y0, y1 = self._span_bounds(y, h0)
        return x0 >= 0 and y0 >= 0 and x1 <= self.gridSize and y1 <= self.gridSize

    def cannonicalize(self, lst: Optional[Sequence[Sequence[object]]] = None) -> np.ndarray:
        if lst is None:
            lst = self.nameGrid
        order_index = {key: index for index, key in enumerate(self.modNamesIDX)}
        return np.array(sorted(lst, key=lambda x: order_index.get(x[0], float("inf"))), dtype=object)

    def reset(self, seed: Optional[int] = None, options: Optional[Mapping[str, object]] = None):
        if gym is not None:
            try:
                super().reset(seed=seed)
            except TypeError:
                pass
        self.resetCount += 1
        self.numSteps = 0
        self.grid = np.zeros((self.fp_layers, self.gridSize, self.gridSize), dtype=np.int32)
        self.heatGrid = np.zeros((self.fp_layers, self.gridSize, self.gridSize), dtype=np.float32)
        self.nameGrid: List[List[object]] = []
        self.placements: Dict[str, Placement] = {}
        self.placed: set[Module] = set()
        self.countIllegal = 0
        self.score = 0.0
        self.metrics = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        self.total_wire_len = 0.0
        self.congestion_map = None
        self.heat_map = None
        self.hotspot_temperatures: Dict[str, float] = {}
        self.graphSoFar = None
        self.all_action_representations = self.init_action_representation()
        self.illegal_action_mask = np.zeros(
            (self.N_modules, 2, self.gridSize, self.gridSize, self.fp_layers), dtype=np.float32
        )

        for module in self.modules:
            if module.fixed:
                self._place_fixed_module(module)

        self.Nplaced = len([module for module in self.modules if not module.fixed])
        self.update_illegal_action_mask_full()
        self.update_graph_so_far()
        self.last_metrics = self.compute_metrics()
        return self.get_observation()

    def hard_reset(self, seed: Optional[int] = None, options: Optional[Mapping[str, object]] = None):
        obs = self.reset(seed=seed, options=options)
        self.layouts = []
        self.resetCount = 0
        return obs

    def hardReset(self, this_seed: Optional[int] = None, options: Optional[Mapping[str, object]] = None):
        return self.hard_reset(seed=this_seed, options=options)

    def _place_fixed_module(self, module: Module) -> None:
        if module.fixed_position is None:
            return
        raw_x, raw_y, z = module.fixed_position
        x = int(round(raw_x / self.cell_size))
        y = int(round(raw_y / self.cell_size))
        z = max(0, min(self.fp_layers - 1, int(z)))
        if not self.boundary_check(module, 0, x, y):
            return
        x0, x1, y0, y1 = self.footprint_bounds(module, 0, x, y)
        self.grid[z, x0:x1, y0:y1] = 1
        self.heatGrid[z, x0:x1, y0:y1] = self._module_heat_value(module)
        self.placements[module.name] = Placement(module.name, 0, x, y, z)
        self.nameGrid.append([module.name, 0, x, y, z])
        self.placed.add(module)

    def _module_heat_value(self, module: Module) -> float:
        if module.power is not None:
            return float(module.power) / max(module.area(raw=True), 1.0)
        return float(np.log(max(module.degree, 1)))

    def step(self, action: int):
        self.numSteps += 1

        if self.get_num_legal_actions() == 0:
            self.last_metrics = self.compute_metrics()
            return self.get_observation(), 0, True, self.get_info()

        placement_pass = self.action_to_placement(action)
        if placement_pass:
            self.Nplaced -= 1

        done = self.Nplaced == 0 or self.numSteps >= self.maxSteps or self.get_num_legal_actions() == 0
        module_idx, orientation, _x, _y, _z = self.action_to_tuple(action)
        self.update_illegal_action_mask(module_idx, orientation)
        observation = self.get_observation()
        reward = self.reward_vector(legal=placement_pass)
        self.last_metrics = self.compute_metrics()
        info = self.get_info()
        return observation, reward, done, info

    def action_to_placement(self, action: int) -> bool:
        module_idx, orientation, x, y, z = self.action_to_tuple(action)
        name = str(self.modNamesIDX[module_idx])
        module = self.module_by_name[name]

        if module.name == "bound" or module.fixed or module in self.placed:
            self.countIllegal += 1
            return False
        if not self.boundary_check(module, orientation, x, y):
            self.countIllegal += 1
            return False

        x0, x1, y0, y1 = self.footprint_bounds(module, orientation, x, y)
        if np.any(self.grid[z, x0:x1, y0:y1] != 0):
            self.countIllegal += 1
            return False
        if self._candidate_raw_overlap(module, orientation, x, y, z):
            self.countIllegal += 1
            return False

        self.grid[z, x0:x1, y0:y1] = 1
        self.heatGrid[z, x0:x1, y0:y1] = self._module_heat_value(module)
        self.placements[name] = Placement(name, orientation, x, y, z)
        self.nameGrid.append([name, orientation, x, y, z])
        self.placed.add(module)
        self.illegal_action_mask[module_idx] = BIG_NEGATIVE_FLOAT
        self.update_graph_so_far()
        return True

    def reward_vector(self, legal: bool = True, nd_reward: bool = True):
        """Return the SGF-style learning reward.

        This is intentionally not HPWL. HPWL is tracked in `last_metrics` and
        `compute_hpwl`.
        """

        if not legal:
            if nd_reward:
                return np.array([BIG_NEGATIVE_FLOAT, BIG_NEGATIVE_FLOAT, 0.0], dtype=np.float32)
            return BIG_NEGATIVE_FLOAT

        proxy, max_proxy = self.compute_manhattan_proxy()
        self.total_wire_len = proxy
        wl_score = 1.0 if max_proxy <= 0 else 1.0 - (proxy / max_proxy)

        density_map, heat_map = self.compute_congestion_heat()
        self.congestion_map = density_map
        self.heat_map = heat_map
        cp = float(np.mean(density_map > self.congestion_tolerance))
        deprecated_thermal_reward = 0.0
        scalar = wl_score - cp * self.congestion_penalty_weight
        self.score += scalar
        self.metrics = np.concatenate(
            (
                self.metrics,
                np.array([[wl_score, cp, deprecated_thermal_reward]], dtype=np.float32),
            ),
            axis=1,
        )
        if nd_reward:
            return np.array([wl_score, cp, deprecated_thermal_reward], dtype=np.float32)
        return float(scalar)

    def candidate_reward_vector(self, action: int) -> np.ndarray:
        """Return the immediate SGF reward for a legal candidate without mutating env state."""

        snapshot = {
            "grid": self.grid.copy(),
            "heatGrid": self.heatGrid.copy(),
            "nameGrid": copy.deepcopy(self.nameGrid),
            "placements": copy.deepcopy(self.placements),
            "placed": set(self.placed),
            "illegal_action_mask": self.illegal_action_mask.copy(),
            "graphSoFar": self.graphSoFar,
            "countIllegal": self.countIllegal,
            "score": self.score,
            "metrics": self.metrics.copy(),
            "total_wire_len": self.total_wire_len,
            "congestion_map": None if self.congestion_map is None else self.congestion_map.copy(),
            "heat_map": None if self.heat_map is None else self.heat_map.copy(),
            "last_metrics": self.last_metrics,
        }
        try:
            legal = self.action_to_placement(int(action))
            reward = np.asarray(self.reward_vector(legal=legal, nd_reward=True), dtype=np.float32).reshape(-1)[:3]
            if reward.size < 3:
                reward = np.pad(reward, (0, 3 - reward.size), constant_values=0.0).astype(np.float32)
            return reward.astype(np.float32)
        finally:
            self.grid = snapshot["grid"]
            self.heatGrid = snapshot["heatGrid"]
            self.nameGrid = snapshot["nameGrid"]
            self.placements = snapshot["placements"]
            self.placed = snapshot["placed"]
            self.illegal_action_mask = snapshot["illegal_action_mask"]
            self.graphSoFar = snapshot["graphSoFar"]
            self.countIllegal = snapshot["countIllegal"]
            self.score = snapshot["score"]
            self.metrics = snapshot["metrics"]
            self.total_wire_len = snapshot["total_wire_len"]
            self.congestion_map = snapshot["congestion_map"]
            self.heat_map = snapshot["heat_map"]
            self.last_metrics = snapshot["last_metrics"]

    def ppa(self, legal: bool = True, ND_reward: bool = True):
        return self.reward_vector(legal=legal, nd_reward=ND_reward)

    def compute_manhattan_proxy(self) -> Tuple[float, float]:
        proxy = 0.0
        max_proxy = 0.0
        placed_items = list(self.placements.values())
        for left, right in combinations(placed_items, 2):
            i = self.name_to_index(left.module)
            j = self.name_to_index(right.module)
            wires = float(self.modMat[i, j])
            if wires == 0:
                continue
            dist = abs(left.x - right.x) + abs(left.y - right.y) + self.via_penalty * abs(left.z - right.z)
            proxy += wires * dist
            max_proxy += wires * self.max_dist
        return float(proxy), float(max_proxy)

    def _pin_position(self, pin: Pin, include_unplaced: bool = False) -> Optional[Tuple[float, float, int]]:
        if pin.is_fixed_terminal:
            return float(pin.fixed_x), float(pin.fixed_y), int(pin.layer)
        placement = self.placements.get(pin.node)
        if placement is None:
            module = self.module_by_name.get(pin.node)
            if module is not None and module.fixed_position is not None:
                x, y, z = module.fixed_position
                offset_x, offset_y = self._oriented_pin_offset(pin, 0)
                return float(x + offset_x), float(y + offset_y), int(z)
            return None if not include_unplaced else None
        offset_x, offset_y = self._oriented_pin_offset(pin, placement.orientation)
        return (
            float(placement.x * self.cell_size + offset_x),
            float(placement.y * self.cell_size + offset_y),
            int(placement.z + pin.layer),
        )

    def _oriented_pin_offset(self, pin: Pin, orientation: int) -> Tuple[float, float]:
        """Transform a raw pin offset according to the SGF binary orientation.

        The notebooks model orientation as a width/height swap. We mirror that
        abstraction for HPWL by swapping x/y pin offsets when orientation is 1.
        This is not a full LEF N/S/E/W transform, but it keeps pin-aware metrics
        consistent with the environment's two-orientation geometry.
        """

        if int(orientation) == 1:
            return float(pin.offset_y), float(pin.offset_x)
        return float(pin.offset_x), float(pin.offset_y)

    def _net_pin_positions(
        self, net: Net, include_unplaced: bool = False
    ) -> List[Tuple[float, float, int]]:
        coords = [self._pin_position(pin, include_unplaced=include_unplaced) for pin in net.pins]
        return [coord for coord in coords if coord is not None]

    def compute_hpwl(self, include_unplaced: bool = False, include_z: bool = False) -> float:
        """Backward-compatible HPWL accessor.

        Without z, this is projected 2D HPWL. With z, this is the simple 3D
        bounding-box proxy: projected 2D HPWL plus a weighted layer-span term.
        """

        if include_z:
            return self.compute_hpwl_3d_bbox_proxy(include_unplaced=include_unplaced)
        return self.compute_hpwl_2d_projected(include_unplaced=include_unplaced)

    def compute_hpwl_2d_projected(self, include_unplaced: bool = False) -> float:
        """Compute raw projected 2D HPWL over all placed pins in each net."""

        total = 0.0
        for net in self.nets:
            coords = self._net_pin_positions(net, include_unplaced=include_unplaced)
            if len(coords) < 2:
                continue
            xs = [coord[0] for coord in coords]
            ys = [coord[1] for coord in coords]
            hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
            total += net.weight * hpwl
        return float(total)

    def _flexp_connector_grid_position(
        self, pin: Pin, include_unplaced: bool = False
    ) -> Optional[Tuple[float, float]]:
        """Return FlexPlanner-style connector coordinates in grid units.

        FlexPlanner reports HPWL from discretized block centers and fixed terminal
        points. It ignores pin offsets, z/layer span, and net weights for the
        original-unit HPWL reported in its tables.
        """

        if pin.is_fixed_terminal:
            max_grid = max(0, self.gridSize - 1)
            gx = round(min(max_grid, max(0.0, float(pin.fixed_x) / self.cell_size)))
            gy = round(min(max_grid, max(0.0, float(pin.fixed_y) / self.cell_size)))
            return float(gx), float(gy)

        module = self.module_by_name.get(pin.node)
        if module is None:
            return None

        placement = self.placements.get(pin.node)
        if placement is None:
            if module.fixed_position is None:
                return None if not include_unplaced else None
            x, y, _z = module.fixed_position
            orientation = 0
        else:
            x, y, orientation = placement.x, placement.y, placement.orientation

        x0, x1, y0, y1 = self.footprint_bounds(module, int(orientation), int(x), int(y))
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def compute_flexp_hpwl(self, include_unplaced: bool = False) -> float:
        """Compute FlexPlanner-style projected HPWL for the current floorplan.

        This follows FlexPlanner's reporting convention: block-center and fixed
        terminal HPWL in grid units, rounded to integer grid spans, then converted
        back to original units with the environment cell size.
        """

        total = 0.0
        for net in self.nets:
            coords: List[Tuple[float, float]] = []
            seen = set()
            for pin in net.pins:
                if pin.is_fixed_terminal:
                    key = ("fixed", pin.node, pin.fixed_x, pin.fixed_y)
                else:
                    key = ("module", pin.node)
                if key in seen:
                    continue
                seen.add(key)
                coord = self._flexp_connector_grid_position(pin, include_unplaced=include_unplaced)
                if coord is not None:
                    coords.append(coord)

            if len(coords) < 2:
                continue

            xs = [coord[0] for coord in coords]
            ys = [coord[1] for coord in coords]
            x_stride = max(round(max(xs)) - round(min(xs)), 0)
            y_stride = max(round(max(ys)) - round(min(ys)), 0)
            total += x_stride * self.cell_size + y_stride * self.cell_size
        return float(total)

    def compute_tsv_count_proxy(self, include_unplaced: bool = False) -> float:
        """Count a lower-bound adjacent-layer TSV span for each multi-layer net."""

        total = 0.0
        for net in self.nets:
            coords = self._net_pin_positions(net, include_unplaced=include_unplaced)
            if len(coords) < 2:
                continue
            zs = [coord[2] for coord in coords]
            total += net.weight * max(0, max(zs) - min(zs))
        return float(total)

    def compute_vertical_wirelength_proxy(self, include_unplaced: bool = False) -> float:
        return float(self.raw_via_penalty * self.compute_tsv_count_proxy(include_unplaced=include_unplaced))

    def compute_hpwl_3d_bbox_proxy(self, include_unplaced: bool = False) -> float:
        """Projected 2D HPWL plus a vertical TSV-span proxy.

        This is easy to compare and stable during learning, but it can
        underestimate routed 3D wirelength because it does not split nets by
        layer or choose explicit TSV locations.
        """

        return float(
            self.compute_hpwl_2d_projected(include_unplaced=include_unplaced)
            + self.compute_vertical_wirelength_proxy(include_unplaced=include_unplaced)
        )

    def compute_hpwl_3d_single_tsv_subnet_proxy(self, include_unplaced: bool = False) -> float:
        """Approximate TSV-aware subnet HPWL with one TSV column per 3D net.

        Precedent-based 3D HPWL sums per-layer 2D subnet HPWL and vertical TSV
        length. Full accuracy requires explicit TSV planning; this deterministic
        proxy places a single TSV column at the projected net bounding-box center
        and includes that point in each spanned layer's 2D bounding box.
        """

        total = 0.0
        for net in self.nets:
            coords = self._net_pin_positions(net, include_unplaced=include_unplaced)
            if len(coords) < 2:
                continue

            xs = [coord[0] for coord in coords]
            ys = [coord[1] for coord in coords]
            zs = [coord[2] for coord in coords]
            min_z, max_z = min(zs), max(zs)
            tsv_x = 0.5 * (min(xs) + max(xs))
            tsv_y = 0.5 * (min(ys) + max(ys))
            subnet_hpwl = 0.0

            for z in range(min_z, max_z + 1):
                layer_points = [(x, y) for x, y, layer in coords if layer == z]
                if min_z != max_z:
                    layer_points.append((tsv_x, tsv_y))
                if len(layer_points) < 2:
                    continue
                layer_xs = [point[0] for point in layer_points]
                layer_ys = [point[1] for point in layer_points]
                subnet_hpwl += (max(layer_xs) - min(layer_xs)) + (max(layer_ys) - min(layer_ys))

            vertical = self.raw_via_penalty * max(0, max_z - min_z)
            total += net.weight * (subnet_hpwl + vertical)
        return float(total)

    def compute_area_metrics(self) -> Tuple[float, float, float, float, float]:
        rects = self._raw_rectangles()
        placed_area = sum(rect[5] for rect in rects)
        if not rects:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        min_x = min(rect[1] for rect in rects)
        max_x = max(rect[2] for rect in rects)
        min_y = min(rect[3] for rect in rects)
        max_y = max(rect[4] for rect in rects)
        width = max_x - min_x
        height = max_y - min_y
        outline_area = width * height
        utilization = placed_area / outline_area if outline_area > 0 else 0.0
        return float(placed_area), float(width), float(height), float(outline_area), float(utilization)

    def compute_overlap_area(self) -> float:
        rects = self._raw_rectangles()
        overlap = 0.0
        for a, b in combinations(rects, 2):
            if a[0] != b[0]:
                continue
            dx = max(0.0, min(a[2], b[2]) - max(a[1], b[1]))
            dy = max(0.0, min(a[4], b[4]) - max(a[3], b[3]))
            overlap += dx * dy
        return float(overlap)

    def _candidate_raw_overlap(self, module: Module, orientation: int, x: int, y: int, z: int) -> bool:
        candidate = self._raw_rectangle_for(module, orientation, x, y, z)
        for rect in self._raw_rectangles():
            if rect[0] != candidate[0]:
                continue
            dx = max(0.0, min(candidate[2], rect[2]) - max(candidate[1], rect[1]))
            dy = max(0.0, min(candidate[4], rect[4]) - max(candidate[3], rect[3]))
            if dx > 0.0 and dy > 0.0:
                return True
        return False

    def _raw_rectangle_for(
        self, module: Module, orientation: int, x: int, y: int, z: int
    ) -> Tuple[int, float, float, float, float, float]:
        raw_h, raw_w = module.raw_h_w(orientation)
        cx = int(x) * self.cell_size
        cy = int(y) * self.cell_size
        x0 = cx - raw_w / 2.0
        x1 = cx + raw_w / 2.0
        y0 = cy - raw_h / 2.0
        y1 = cy + raw_h / 2.0
        return int(z), x0, x1, y0, y1, raw_w * raw_h

    def _raw_rectangles(self) -> List[Tuple[int, float, float, float, float, float]]:
        rects = []
        for placement in self.placements.values():
            module = self.module_by_name[placement.module]
            rects.append(
                self._raw_rectangle_for(module, placement.orientation, placement.x, placement.y, placement.z)
            )
        return rects

    def compute_congestion_heat(self, temporal: bool = False):
        if convolve is None:
            density_map = np.transpose(self.grid.astype(np.float32), (1, 2, 0))
            heat_map = np.array([np.transpose(self.heatGrid, (1, 2, 0))], dtype=np.float32)
            return density_map, heat_map

        flip_grid = np.transpose(self.grid.astype(np.float32), (1, 2, 0))
        flip_heat = np.transpose(self.heatGrid.astype(np.float32), (1, 2, 0))
        density_map = convolve(flip_grid, self.congestionKernel, mode="constant", cval=0.0)
        if not temporal:
            heat_map = convolve(flip_heat, self.congestionKernel, mode="constant", cval=0.0)
            return density_map, np.array([heat_map], dtype=np.float32)

        heat_map = np.zeros((self.fp_layers, self.gridSize, self.gridSize), dtype=np.float32)
        for name, orientation, x, y, z in self.nameGrid:
            module = self.module_by_name[str(name)]
            x0, x1, y0, y1 = self.footprint_bounds(module, int(orientation), int(x), int(y))
            heat_map[int(z), x0:x1, y0:y1] += np.sqrt(module.area())

        kernel = np.array(
            [
                [[0.01, 0.05, 0.01], [0.05, 0.1, 0.05], [0.01, 0.05, 0.01]],
                [[0.05, 0.1, 0.05], [0.1, 0.8, 0.1], [0.05, 0.1, 0.05]],
                [[0.01, 0.05, 0.01], [0.05, 0.1, 0.05], [0.01, 0.05, 0.01]],
            ],
            dtype=np.float32,
        )
        kernel *= 0.35 / kernel.sum()
        temporal_heat = np.zeros((10, *heat_map.shape), dtype=np.float32)
        for i in range(10):
            heat_map = convolve(heat_map, kernel, mode="constant", cval=0.0)
            heat_map[:, :, 0] *= 0.95
            heat_map[:, :, -1] *= 0.95
            heat_map[:, 0, :] *= 0.95
            heat_map[:, -1, :] *= 0.95
            heat_map[0, :, :] *= 0.95
            heat_map[-1, :, :] *= 0.95
            temporal_heat[i] = heat_map
        return density_map, temporal_heat

    def _raw_area_to_m2(self, raw_area: float) -> float:
        cfg = self.thermal_config
        area = float(raw_area) * cfg.length_unit_m * cfg.length_unit_m
        return max(area, cfg.min_area_m2)

    def _module_power_w(self, module: Module) -> float:
        """Return module power in watts.

        Explicit `Module.power` is treated as watts.  If unavailable, we use a
        HotSpot-style power-source fallback based on physical area and degree.
        The fallback is an assumption for benchmarks without power traces.
        """

        if module.power is not None:
            return max(0.0, float(module.power))
        for key in ("power", "power_w", "dynamic_power", "total_power"):
            value = module.metadata.get(key)
            if isinstance(value, (int, float, np.number)):
                return max(0.0, float(value))
        cfg = self.thermal_config
        area = self._raw_area_to_m2(module.area(raw=True))
        degree_factor = 1.0 + cfg.degree_power_weight * np.log1p(max(0, module.degree))
        return float(max(cfg.minimum_module_power_w, area * cfg.default_power_density_w_per_m2 * degree_factor))

    @staticmethod
    def _raw_overlap_area(rect_a: Tuple[int, float, float, float, float, float], rect_b: Tuple[int, float, float, float, float, float]) -> float:
        dx = max(0.0, min(rect_a[2], rect_b[2]) - max(rect_a[1], rect_b[1]))
        dy = max(0.0, min(rect_a[4], rect_b[4]) - max(rect_a[3], rect_b[3]))
        return float(dx * dy)

    def _raw_rect_gap_m(
        self,
        rect_a: Tuple[int, float, float, float, float, float],
        rect_b: Tuple[int, float, float, float, float, float],
    ) -> float:
        dx = max(0.0, max(rect_a[1], rect_b[1]) - min(rect_a[2], rect_b[2]))
        dy = max(0.0, max(rect_a[3], rect_b[3]) - min(rect_a[4], rect_b[4]))
        return float(np.hypot(dx, dy) * self.thermal_config.length_unit_m)

    def _package_conductance_to_ambient(
        self,
        rect: Tuple[int, float, float, float, float, float],
    ) -> float:
        cfg = self.thermal_config
        area = self._raw_area_to_m2(rect[5])
        layer_distance = max(0, int(rect[0])) * cfg.active_layer_spacing_m
        resistance = (
            cfg.silicon_thickness_m / max(cfg.silicon_conductivity * area, 1.0e-30)
            + layer_distance / max(cfg.interlayer_conductivity * area, 1.0e-30)
            + cfg.tim_thickness_m / max(cfg.tim_conductivity * area, 1.0e-30)
            + cfg.heat_spreader_thickness_m / max(cfg.heat_spreader_conductivity * area, 1.0e-30)
            + 1.0 / max(cfg.convection_coefficient * area, 1.0e-30)
        )
        return float(1.0 / max(resistance, 1.0e-30))

    def _lateral_conductance(
        self,
        rect_a: Tuple[int, float, float, float, float, float],
        rect_b: Tuple[int, float, float, float, float, float],
    ) -> float:
        cfg = self.thermal_config
        if not cfg.include_lateral_coupling or rect_a[0] != rect_b[0]:
            return 0.0
        distance = max(self._raw_rect_gap_m(rect_a, rect_b), cfg.min_distance_m)
        if distance > cfg.max_lateral_distance_m:
            return 0.0
        side = min(np.sqrt(max(rect_a[5], 0.0)), np.sqrt(max(rect_b[5], 0.0))) * cfg.length_unit_m
        cross_section = max(side, cfg.min_distance_m) * cfg.silicon_thickness_m
        return float(cfg.silicon_conductivity * cross_section / distance)

    def _vertical_conductance(
        self,
        rect_a: Tuple[int, float, float, float, float, float],
        rect_b: Tuple[int, float, float, float, float, float],
    ) -> float:
        cfg = self.thermal_config
        dz = abs(int(rect_a[0]) - int(rect_b[0]))
        if not cfg.include_vertical_coupling or dz == 0:
            return 0.0
        overlap_area = self._raw_area_to_m2(self._raw_overlap_area(rect_a, rect_b))
        if overlap_area <= cfg.min_area_m2:
            return 0.0
        distance = max(dz * cfg.active_layer_spacing_m, cfg.min_distance_m)
        return float(cfg.interlayer_conductivity * overlap_area / distance)

    def compute_hotspot_temperatures(self) -> Dict[str, object]:
        """Solve a block-level HotSpot-style steady-state thermal RC network."""

        cfg = self.thermal_config
        ambient = float(cfg.ambient_temperature)
        entries = []
        for placement in self.placements.values():
            module = self.module_by_name[placement.module]
            rect = self._raw_rectangle_for(module, placement.orientation, placement.x, placement.y, placement.z)
            entries.append((placement.module, module, rect))

        if not cfg.enabled or not entries:
            self.hotspot_temperatures = {name: ambient for name, _module, _rect in entries}
            return {
                "temperatures": dict(self.hotspot_temperatures),
                "max_temperature": ambient,
                "min_temperature": ambient,
                "average_temperature": ambient,
                "temperature_rise": 0.0,
                "penalty": 0.0,
                "total_power": 0.0,
                "model": "disabled" if not cfg.enabled else "hotspot_block_rc",
            }

        n = len(entries)
        matrix = np.zeros((n, n), dtype=np.float64)
        rhs = np.zeros(n, dtype=np.float64)
        powers = np.zeros(n, dtype=np.float64)

        for i, (_name, module, rect) in enumerate(entries):
            power = self._module_power_w(module)
            conductance = self._package_conductance_to_ambient(rect)
            powers[i] = power
            matrix[i, i] += conductance
            rhs[i] += power + conductance * ambient

        if n > cfg.max_exact_nodes:
            diag = np.maximum(np.diag(matrix), 1.0e-30)
            temps = ambient + powers / diag
            self.hotspot_temperatures = {
                name: float(temp) for (name, _module, _rect), temp in zip(entries, temps)
            }
            max_temp = float(np.max(temps))
            min_temp = float(np.min(temps))
            avg_temp = float(np.mean(temps))
            penalty = float(np.mean(temps > cfg.temperature_limit))
            return {
                "temperatures": dict(self.hotspot_temperatures),
                "max_temperature": max_temp,
                "min_temperature": min_temp,
                "average_temperature": avg_temp,
                "temperature_rise": max_temp - ambient,
                "penalty": penalty,
                "total_power": float(np.sum(powers)),
                "model": "hotspot_block_rc_diagonal",
            }

        for i in range(n):
            for j in range(i + 1, n):
                rect_i = entries[i][2]
                rect_j = entries[j][2]
                conductance = self._lateral_conductance(rect_i, rect_j) + self._vertical_conductance(rect_i, rect_j)
                if conductance <= 0.0:
                    continue
                matrix[i, i] += conductance
                matrix[j, j] += conductance
                matrix[i, j] -= conductance
                matrix[j, i] -= conductance

        try:
            temps = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            diag = np.maximum(np.diag(matrix), 1.0e-30)
            temps = ambient + powers / diag

        temps = np.nan_to_num(temps, nan=ambient, posinf=ambient, neginf=ambient)
        self.hotspot_temperatures = {name: float(temp) for (name, _module, _rect), temp in zip(entries, temps)}
        max_temp = float(np.max(temps))
        min_temp = float(np.min(temps))
        avg_temp = float(np.mean(temps))
        penalty = float(np.mean(temps > cfg.temperature_limit))
        return {
            "temperatures": dict(self.hotspot_temperatures),
            "max_temperature": max_temp,
            "min_temperature": min_temp,
            "average_temperature": avg_temp,
            "temperature_rise": max_temp - ambient,
            "penalty": penalty,
            "total_power": float(np.sum(powers)),
            "model": "hotspot_block_rc",
        }

    def update_graph_so_far(self) -> None:
        """Update the SGF-style graph view containing edges among placed modules."""

        if self.fp_graph is None:
            self.graphSoFar = None
            return

        if torch is None or Data is None or not hasattr(self.fp_graph, "edge_index"):
            self.graphSoFar = self.fp_graph
            return

        placed_idx = [self.name_to_index(str(item[0])) for item in self.nameGrid if str(item[0]) in self.module_by_name]
        placed_set = set(placed_idx)
        x = getattr(self.fp_graph, "x", None)
        edge_index = getattr(self.fp_graph, "edge_index", None)

        if edge_index is None or edge_index.numel() == 0 or not placed_set:
            new_edges = torch.empty((2, 0), dtype=torch.long)
        else:
            keep = []
            edge_index_cpu = edge_index.detach().cpu()
            for col in range(edge_index_cpu.shape[1]):
                src = int(edge_index_cpu[0, col])
                dst = int(edge_index_cpu[1, col])
                if src in placed_set and dst in placed_set:
                    keep.append(col)
            if keep:
                new_edges = edge_index[:, keep].clone().long()
            else:
                new_edges = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)

        self.graphSoFar = Data(x=x, edge_index=new_edges)

    def updateGraphSoFar(self) -> None:
        self.update_graph_so_far()

    def compute_metrics(self) -> MetricSnapshot:
        proxy, max_proxy = self.compute_manhattan_proxy()
        density_map, heat_map = self.compute_congestion_heat()
        cp = float(np.mean(density_map > self.congestion_tolerance))
        thermal_penalty = 0.0
        thermal_hotspot = 0.0
        thermal_average = 0.0
        thermal_min = 0.0
        thermal_rise = 0.0
        thermal_total_power = 0.0
        thermal_proxy_penalty = 0.0
        thermal_proxy_hotspot = 0.0
        thermal_model = "deprecated_disabled"
        self.hotspot_temperatures = {}
        if self.thermal_config.enabled:
            thermal_proxy_penalty = float(np.mean(heat_map[-1] > self.congestion_tolerance))
            thermal_proxy_hotspot = float(np.max(heat_map[-1])) if heat_map.size else 0.0
            hotspot = self.compute_hotspot_temperatures()
            thermal_penalty = float(hotspot["penalty"])
            thermal_hotspot = float(hotspot["max_temperature"])
            thermal_average = float(hotspot["average_temperature"])
            thermal_min = float(hotspot["min_temperature"])
            thermal_rise = float(hotspot["temperature_rise"])
            thermal_total_power = float(hotspot["total_power"])
            thermal_model = str(hotspot["model"])
        placed_area, outline_w, outline_h, outline_area, utilization = self.compute_area_metrics()
        hpwl_2d = self.compute_hpwl_2d_projected()
        flexp_hpwl = self.compute_flexp_hpwl()
        hpwl_3d_bbox = self.compute_hpwl_3d_bbox_proxy()
        hpwl_3d_subnet = self.compute_hpwl_3d_single_tsv_subnet_proxy()
        tsv_count = self.compute_tsv_count_proxy()
        vertical_wl = self.raw_via_penalty * tsv_count
        return MetricSnapshot(
            hpwl=hpwl_2d,
            hpwl_2d_projected=hpwl_2d,
            flexP_hpwl=flexp_hpwl,
            hpwl_3d=hpwl_3d_bbox,
            hpwl_3d_bbox=hpwl_3d_bbox,
            hpwl_3d_single_tsv_subnet=hpwl_3d_subnet,
            tsv_count_proxy=tsv_count,
            vertical_wirelength_proxy=vertical_wl,
            manhattan_proxy=proxy,
            normalized_wire_score=1.0 if max_proxy <= 0 else 1.0 - proxy / max_proxy,
            congestion_penalty=cp,
            thermal_penalty=thermal_penalty,
            thermal_hotspot=thermal_hotspot,
            thermal_average_temperature=thermal_average,
            thermal_min_temperature=thermal_min,
            thermal_temperature_rise=thermal_rise,
            thermal_total_power=thermal_total_power,
            thermal_proxy_penalty=thermal_proxy_penalty,
            thermal_proxy_hotspot=thermal_proxy_hotspot,
            thermal_model=thermal_model,
            placed_area=placed_area,
            outline_width=outline_w,
            outline_height=outline_h,
            outline_area=outline_area,
            utilization=utilization,
            overlap_area=self.compute_overlap_area(),
            num_placed=len([name for name in self.placements if not self.module_by_name[name].fixed]),
            num_placeable=len(self.placeable_names),
        )

    def get_num_legal_actions(self, mask: Optional[np.ndarray] = None) -> int:
        target = self.illegal_action_mask if mask is None else mask
        return int(np.sum(target > BIG_NEGATIVE_FLOAT / 10.0))

    def get_illegal_action_mask(self) -> np.ndarray:
        return self.illegal_action_mask.copy()

    def get_module_mask(self):
        if torch is not None:
            module_mask = torch.zeros((self.N_modules, 2), dtype=torch.float32)
        else:
            module_mask = np.zeros((self.N_modules, 2), dtype=np.float32)
        for mod_idx, name in enumerate(self.modNamesIDX):
            module = self.module_by_name[str(name)]
            if module.fixed or module in self.placed:
                module_mask[mod_idx, :] = BIG_NEGATIVE_FLOAT
            for orientation in (0, 1):
                if self.get_num_legal_actions(self.illegal_action_mask[mod_idx, orientation]) == 0:
                    module_mask[mod_idx, orientation] = BIG_NEGATIVE_FLOAT
        return module_mask

    def getModuleMask(self):
        return self.get_module_mask()

    def get_placement_mask(self, selected_module: int, orientation: int):
        position_mask = self.illegal_action_mask[selected_module, orientation].copy()
        illegal = position_mask < BIG_NEGATIVE_FLOAT / 10.0
        action_reps = self.init_action_representation()
        if torch is not None and torch.is_tensor(action_reps):
            action_reps[torch.as_tensor(illegal, dtype=torch.bool)] = BIG_NEGATIVE_FLOAT
        else:
            action_reps[illegal] = BIG_NEGATIVE_FLOAT

        module = self.module_by_name[str(self.modNamesIDX[selected_module])]
        h, w = module.h_w(orientation)
        raw_features = np.array(
            [module.area(), w, h, max(1.0, float(module.degree))],
            dtype=np.float32,
        )
        features = raw_features / self.feature_scales if self.normalize_module_features else raw_features

        wl_mask = self._wire_proxy_mask(selected_module)
        return position_mask, copy.deepcopy(action_reps), wl_mask, features

    def getPlacementMask(self, selected_module: int, orientation: int):
        return self.get_placement_mask(selected_module, orientation)

    def _wire_proxy_mask(self, selected_module: int) -> np.ndarray:
        xt = np.arange(self.gridSize)
        yt = np.arange(self.gridSize)
        zt = np.arange(self.fp_layers)
        grid_x, grid_y, grid_z = np.meshgrid(xt, yt, zt, indexing="ij")
        wl_mask = np.zeros((self.gridSize, self.gridSize, self.fp_layers), dtype=np.float32)
        for placement in self.placements.values():
            source_idx = self.name_to_index(placement.module)
            wires = self.modMat[source_idx, selected_module]
            if wires == 0:
                continue
            wl_mask += wires * (
                np.abs(grid_x - placement.x)
                + np.abs(grid_y - placement.y)
                + self.via_penalty * np.abs(grid_z - placement.z)
            )
        return wl_mask

    def select_module_orientation(self) -> Tuple[Optional[int], Optional[int]]:
        largest = None
        best_key: Optional[Tuple[float, float, float, float]] = None
        for mod_idx, name in enumerate(self.modNamesIDX):
            module = self.module_by_name[str(name)]
            if module.fixed or module in self.placed:
                continue
            area = float(module.area())
            degree = float(module.degree)
            weighted_degree = float(np.sum(self.modMat[mod_idx])) if self.modMat is not None else degree
            if self.placement_order == "degree_desc":
                key = (degree, weighted_degree, area, -float(mod_idx))
            else:
                key = (area, degree, weighted_degree, -float(mod_idx))
            if best_key is None or key > best_key:
                largest = mod_idx
                best_key = key
        if largest is None:
            return None, None

        for orientation in (0, 1):
            self.update_illegal_action_mask(largest, orientation)
        legal_counts = [
            self.get_num_legal_actions(self.illegal_action_mask[largest, orientation])
            for orientation in (0, 1)
        ]
        if max(legal_counts) == 0:
            return None, None
        return int(largest), int(np.argmax(legal_counts))

    def update_illegal_action_mask_full(self) -> None:
        self.illegal_action_mask = np.zeros(
            (self.N_modules, 2, self.gridSize, self.gridSize, self.fp_layers), dtype=np.float32
        )
        if np.any(self.grid > 1):
            raise RuntimeError("Env grid has pre-existing overlaps (>1).")
        for mod_idx in range(self.N_modules):
            for orientation in (0, 1):
                self.update_illegal_action_mask(mod_idx, orientation)

    def updateIllegalActionMaskFull(self) -> None:
        self.update_illegal_action_mask_full()

    def update_illegal_action_mask(self, mod_idx: int, orientation: int) -> None:
        self.illegal_action_mask[mod_idx, orientation] = 0.0
        module = self.module_by_name[str(self.modNamesIDX[mod_idx])]
        if module.fixed or module in self.placed:
            self.illegal_action_mask[mod_idx] = BIG_NEGATIVE_FLOAT
            return

        grid = self.grid
        g = self.gridSize
        layers = self.fp_layers

        if grid.max() == 0:
            for z in range(layers):
                for y in range(g):
                    for x in range(g):
                        if not self.boundary_check(module, orientation, x, y):
                            self.illegal_action_mask[mod_idx, orientation, x, y, z] = BIG_NEGATIVE_FLOAT
                        elif self._candidate_raw_overlap(module, orientation, x, y, z):
                            self.illegal_action_mask[mod_idx, orientation, x, y, z] = BIG_NEGATIVE_FLOAT
            return

        def rect_sum(s: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> float:
            if x1 <= x0 or y1 <= y0:
                return 0.0
            xi1, yi1 = x1 - 1, y1 - 1
            total = s[xi1, yi1]
            if x0 > 0:
                total -= s[x0 - 1, yi1]
            if y0 > 0:
                total -= s[xi1, y0 - 1]
            if x0 > 0 and y0 > 0:
                total += s[x0 - 1, y0 - 1]
            return float(total)

        sat = np.cumsum(np.cumsum(grid, axis=1), axis=2)
        for z in range(layers):
            sz = sat[z]
            for y in range(g):
                for x in range(g):
                    if not self.boundary_check(module, orientation, x, y):
                        self.illegal_action_mask[mod_idx, orientation, x, y, z] = BIG_NEGATIVE_FLOAT
                        continue
                    x0, x1, y0, y1 = self.footprint_bounds(module, orientation, x, y)
                    if rect_sum(sz, x0, x1, y0, y1) > 0:
                        self.illegal_action_mask[mod_idx, orientation, x, y, z] = BIG_NEGATIVE_FLOAT
                        continue
                    if self._candidate_raw_overlap(module, orientation, x, y, z):
                        self.illegal_action_mask[mod_idx, orientation, x, y, z] = BIG_NEGATIVE_FLOAT

    def updateIllegalActionMask(self, mod: int, orientation: int) -> None:
        self.update_illegal_action_mask(mod, orientation)

    def get_observation(self):
        g3d = np.reshape(self.grid, (1, self.fp_layers, self.gridSize, self.gridSize))
        module_idx, orientation = self.select_module_orientation()
        if module_idx is not None and orientation is not None:
            position_mask, action_reps, wl_mask, module_features = self.get_placement_mask(module_idx, orientation)
            wire_channel = np.moveaxis(wl_mask, 2, 0).reshape(1, self.fp_layers, self.gridSize, self.gridSize)
            grid_with_wire = np.concatenate((g3d, wire_channel), axis=0)
            return [grid_with_wire, self.graphSoFar, module_features, position_mask, action_reps, (module_idx, orientation)]

        dummy_mask = np.zeros((self.gridSize, self.gridSize, self.fp_layers), dtype=np.float32)
        dummy_features = np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        dummy_wire = np.zeros_like(g3d)
        grid_with_wire = np.concatenate((g3d, dummy_wire), axis=0)
        return [grid_with_wire, self.graphSoFar, dummy_features, dummy_mask, self.all_action_representations, (-1, -1)]

    def _get_obs(self):
        return self.get_observation()

    def active_metrics_dict(self) -> Dict[str, object]:
        return {key: getattr(self.last_metrics, key) for key in ACTIVE_METRIC_FIELDS}

    def get_info(self) -> Dict[str, object]:
        metrics = self.active_metrics_dict()
        return {
            "steps": self.numSteps,
            "max_steps": self.maxSteps,
            "illegal_actions": self.countIllegal,
            "metrics": metrics,
            "hpwl": self.last_metrics.hpwl,
            "hpwl_2d_projected": self.last_metrics.hpwl_2d_projected,
            "flexP_hpwl": self.last_metrics.flexP_hpwl,
            "hpwl_3d": self.last_metrics.hpwl_3d,
            "hpwl_3d_bbox": self.last_metrics.hpwl_3d_bbox,
            "hpwl_3d_single_tsv_subnet": self.last_metrics.hpwl_3d_single_tsv_subnet,
            "tsv_count_proxy": self.last_metrics.tsv_count_proxy,
            "vertical_wirelength_proxy": self.last_metrics.vertical_wirelength_proxy,
        }

    def _get_info(self) -> Dict[str, object]:
        return self.get_info()

    def render_grid_3d(self, border_width: int = 2, scale: int = 1):
        rendered = np.zeros(
            (self.fp_layers, self.gridSize * scale, self.gridSize * scale), dtype=np.int32
        )
        for placement in self.placements.values():
            module = self.module_by_name[placement.module]
            h, w = module.h_w(placement.orientation)
            cx, cy = placement.x * scale, placement.y * scale
            sh, sw = h * scale, w * scale
            x0 = cx - sw // 2
            y0 = cy - sh // 2
            x1 = cx + sw // 2
            y1 = cy + sh // 2
            rendered[placement.z, x0:x1, y0:y1] = 2
            x0b, x1b = x0 + border_width, x1 - border_width
            y0b, y1b = y0 + border_width, y1 - border_width
            if x1b > x0b and y1b > y0b:
                rendered[placement.z, x0b:x1b, y0b:y1b] = 1
        return (
            rendered,
            len(self.placements),
            self.total_wire_len,
            self.metrics,
            self.nameGrid,
            self.congestion_map,
            self.heat_map,
        )

    def renderGrid3D(self, bw: int = 2, scale: int = 1):
        return self.render_grid_3d(border_width=bw, scale=scale)


class TrajectoryBuffer:
    """Small trajectory container from the SGF notebooks."""

    def __init__(self, save_path: Optional[str] = DEFAULT_TRAJECTORY_DIR, online: bool = False):
        self.trajectories: List[list] = []
        self.online = online
        self.save_path = save_path
        if save_path is not None:
            os.makedirs(save_path, exist_ok=True)

    def add_trajectory(self, trajectory: list) -> None:
        self.trajectories.append(trajectory)

    def get_trajectories(self) -> List[list]:
        return self.trajectories

    def save(self, name: str, overwrite: bool = False) -> str:
        if self.save_path is None:
            raise ValueError("save_path is None")
        base_name = f"{name}_len_{len(self.trajectories)}_"
        full_path = os.path.join(self.save_path, base_name + ".pkl")
        if not overwrite:
            i = 1
            while os.path.exists(full_path):
                full_path = os.path.join(self.save_path, f"{base_name}_{i}.pkl")
                i += 1
        with open(full_path, "wb") as handle:
            pickle.dump(self.trajectories, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return full_path

    def load(self, name: str) -> List[list]:
        if self.save_path is None:
            raise ValueError("save_path is None")
        full_path = os.path.join(self.save_path, name + ".pkl")
        with open(full_path, "rb") as handle:
            self.trajectories = pickle.load(handle)
        return self.trajectories

    def compute_online_rtg(self, step_returns, target_returns=None) -> None:
        assert self.online is True
        if target_returns is not None:
            trajectory = self.trajectories[-1]
            trajectory[0]["reward_to_go"] = target_returns

    def compute_reward_to_go(self) -> None:
        for trajectory in self.trajectories:
            reward_shape = (3,)
            for step in trajectory:
                reward = np.asarray(step.get("reward", 0.0), dtype=np.float32)
                if reward.shape:
                    reward_shape = reward.shape
                    break
            rtg = np.zeros(reward_shape, dtype=np.float32)
            for i, step in enumerate(reversed(trajectory)):
                reward = np.asarray(step.get("reward", 0.0), dtype=np.float32)
                if reward.shape == ():
                    scalar_reward = float(reward)
                    reward = np.zeros(reward_shape, dtype=np.float32)
                    reward[: min(2, reward.size)] = scalar_reward
                rtg += reward
                if i == len(trajectory) - 1:
                    step["reward_to_go"] = np.zeros(reward_shape, dtype=np.float32)
                else:
                    step["reward_to_go"] = rtg.copy()
            rtg_values = np.array([step["reward_to_go"] for step in trajectory])
            rtg_values_rolled = np.roll(rtg_values, shift=-1, axis=0)
            for step, rolled_rtg in zip(trajectory, rtg_values_rolled):
                step["reward_to_go"] = rolled_rtg

    def get_item_idx(self, start_idx: int, end_idx: int, item: str) -> List[list]:
        end_idx = min(end_idx, len(self.trajectories))
        return [[step[item] for step in traj if item in step] for traj in self.trajectories[start_idx:end_idx]]

    def unpack_state(self, state_batch):
        def to_numpy(array):
            if torch is not None and isinstance(array, torch.Tensor):
                return array.cpu().detach().numpy()
            return array

        grids, graphs, mod_feats, legal_action_masks, action_reps, selected_modules = [], [], [], [], [], []
        for batch in state_batch:
            grid_batch, graph_batch, mod_feat_batch, mask_batch, action_rep_batch, module_batch = [], [], [], [], [], []
            for state in batch:
                grid_batch.append(to_numpy(state[0]))
                graph_batch.append(state[1])
                mod_feat_batch.append(to_numpy(state[2]))
                mask_batch.append(to_numpy(state[3]))
                action_rep_batch.append(to_numpy(state[4]))
                module_batch.append(state[5])
            grids.append(grid_batch)
            graphs.append(graph_batch)
            mod_feats.append(mod_feat_batch)
            legal_action_masks.append(mask_batch)
            action_reps.append(action_rep_batch)
            selected_modules.append(module_batch)

        return (
            np.array(grids),
            graphs,
            np.array(mod_feats),
            np.array(legal_action_masks),
            np.array([[to_numpy(ar) for ar in batch] for batch in action_reps]),
            selected_modules,
        )

    def compute_prioritization_weights(self, metric: int = 0, temperature: float = 1.0) -> np.ndarray:
        self.compute_reward_to_go()
        returns_list = []
        for trajectory in self.trajectories:
            if not trajectory:
                returns_list.append(0.0)
                continue
            first_step = trajectory[0]
            first_reward = np.asarray(first_step.get("reward", 0.0), dtype=np.float32).reshape(-1)
            if first_reward.size > metric and np.any(np.abs(first_reward) > 1.0e-12):
                # SGF notebooks intended the first reward entry to hold the
                # total trajectory score. They achieved that through NumPy
                # reference mutation; the Python rewrite computes it directly.
                returns_list.append(float(first_reward[metric]))
            elif "episode_return" in first_step:
                episode_return = np.asarray(first_step["episode_return"], dtype=np.float32)
                returns_list.append(float(episode_return[metric]))
            elif "reward_to_go" in first_step:
                reward_to_go = np.asarray(first_step["reward_to_go"], dtype=np.float32)
                returns_list.append(float(reward_to_go[metric]))
            else:
                total = np.zeros_like(np.asarray(first_step.get("reward", [0.0, 0.0, 0.0]), dtype=np.float32))
                for step in trajectory[1:]:
                    reward = np.asarray(step.get("reward", 0.0), dtype=np.float32)
                    if reward.shape == ():
                        scalar_reward = float(reward)
                        reward = np.zeros_like(total, dtype=np.float32)
                        reward[: min(2, reward.size)] = scalar_reward
                    total += reward
                returns_list.append(float(total[metric]))
        returns = np.asarray(returns_list, dtype=np.float32)
        if returns.size == 0:
            return returns
        if metric > 0:
            returns = -returns
        scaled = returns / max(temperature, 1.0e-8)
        scaled = scaled - np.max(scaled)
        exp_returns = np.exp(scaled)
        denom = np.sum(exp_returns)
        return exp_returns / denom if denom > 0 else np.ones_like(exp_returns) / len(exp_returns)

    def sort_trajectories_by_importance(self, metric: int = 0, temperature: float = 1.0) -> None:
        weights = self.compute_prioritization_weights(metric=metric, temperature=temperature)
        order = np.argsort(weights)[::-1]
        self.trajectories = [self.trajectories[i] for i in order]

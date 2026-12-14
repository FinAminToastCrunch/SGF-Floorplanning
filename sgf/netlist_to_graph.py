"""
Netlist-to-graph conversion for the Python SGF rewrite.

This file keeps the SGF notebook behavior for graph construction and clustering,
but preserves explicit hyperedges (`Net`) so the environment can track raw HPWL.
Pairwise graph weights remain useful for GNN inputs and Manhattan proxy rewards.
"""

from __future__ import annotations

import copy
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

try:
    from .fp_env import Module, Net, Pin, build_mod_mat
except ImportError:  # pragma: no cover - supports direct script-style imports
    from fp_env import Module, Net, Pin, build_mod_mat

try:  # pragma: no cover - optional ML dependency
    import torch
    from torch_geometric.utils import from_networkx
except Exception:  # pragma: no cover
    torch = None
    from_networkx = None


@dataclass
class FloorplanGraphData:
    name: str
    graph: nx.Graph
    meta_graph: nx.Graph
    cluster_id: Dict[object, object]
    modules: List[Module]
    nets: List[Net]
    mod_names: np.ndarray
    mod_mat: np.ndarray
    pyg_graph: object = None
    cell_size: float = 1.0
    scale: float = 1.0
    raw_unit: str = "benchmark"
    stats: Dict[str, object] = field(default_factory=dict)


def _strip_semicolon(token: str) -> str:
    return token.strip().rstrip(";")


def _weighted_degree(graph: nx.Graph, node: object) -> float:
    return float(sum(graph[node][nbr].get("weight", 1.0) for nbr in graph.neighbors(node)))


def _add_weighted_edge(graph: nx.Graph, u: object, v: object, net: str, weight: float = 1.0) -> None:
    if u == v:
        return
    if graph.has_edge(u, v):
        graph[u][v]["weight"] = graph[u][v].get("weight", 0.0) + weight
        graph[u][v].setdefault("nets", []).append(net)
    else:
        graph.add_edge(u, v, weight=weight, nets=[net])


def _add_net_edges(graph: nx.Graph, net_name: str, pins: Sequence[str], edge_mode: str = "star") -> None:
    uniq = list(dict.fromkeys(pins))
    if len(uniq) < 2:
        return
    if edge_mode == "star":
        hub = uniq[0]
        pairs = [(hub, pin) for pin in uniq[1:]]
    elif edge_mode == "clique":
        pairs = combinations(uniq, 2)
    else:
        raise ValueError("edge_mode must be 'star' or 'clique'")
    for u, v in pairs:
        _add_weighted_edge(graph, u, v, net_name)


def make_pyg_graph(
    graph: nx.Graph,
    attrs: Sequence[str] = ("area", "width", "height", "degree"),
    normalize: bool = True,
):
    if from_networkx is None or torch is None:
        return None

    graph_copy = copy.deepcopy(graph)
    for node, node_data in graph_copy.nodes(data=True):
        for key in list(node_data):
            if key not in attrs:
                del node_data[key]
        for attr in attrs:
            value = node_data.get(attr, 0.0)
            node_data[attr] = 0.0 if value is None else float(value)

    for _u, _v, edge_data in graph_copy.edges(data=True):
        weight = edge_data.get("weight", 1.0)
        edge_data.clear()
        edge_data["weight"] = 1.0 if weight is None else float(weight)

    data = from_networkx(graph_copy)
    cols = []
    for attr in attrs:
        values = getattr(data, attr)
        if torch.is_tensor(values):
            cols.append(values.to(dtype=torch.float32))
        else:
            cols.append(torch.as_tensor(values, dtype=torch.float32))
    x = torch.stack(cols, dim=1)
    if normalize and x.numel() > 0:
        scale = torch.clamp(x.abs().max(dim=0).values, min=1.0)
        x = x / scale
    data.x = x
    for attr in attrs:
        if hasattr(data, attr):
            delattr(data, attr)
    return data


def build_mod_mat_from_graph(graph: nx.Graph, mod_names: Sequence[object]) -> np.ndarray:
    """Build the SGF reward connectivity matrix from graph/meta-graph edges."""

    idx = {str(name): i for i, name in enumerate(mod_names)}
    mat = np.zeros((len(mod_names), len(mod_names)), dtype=np.float32)
    for u, v, data in graph.edges(data=True):
        su, sv = str(u), str(v)
        if su not in idx or sv not in idx:
            continue
        i, j = idx[su], idx[sv]
        weight = float(data.get("weight", 1.0))
        mat[i, j] += weight
        mat[j, i] += weight
    return mat


def parse_lef_sizes(lef_path: os.PathLike[str] | str) -> Dict[str, Tuple[float, float]]:
    sizes: Dict[str, Tuple[float, float]] = {}
    cur = None
    with open(lef_path, "r", errors="ignore") as handle:
        for line in handle:
            if line.lstrip().startswith("MACRO"):
                parts = line.split()
                cur = parts[1] if len(parts) > 1 else None
            elif line.lstrip().startswith("SIZE") and cur:
                parts = line.replace(";", "").split()
                try:
                    sizes[cur] = (float(parts[1]), float(parts[3]))
                except Exception:
                    sizes[cur] = (1.0, 1.0)
                cur = None
    return sizes


def parse_lef_pin_offsets(lef_path: os.PathLike[str] | str) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Parse LEF macro pin centers as offsets from the macro center.

    LEF pin rectangles are expressed in microns relative to the macro origin.
    The environment stores module pins as center-relative offsets, so each pin
    rectangle is converted to `(pin_center - macro_center)`.
    """

    sizes = parse_lef_sizes(lef_path)
    offsets: Dict[str, Dict[str, Tuple[float, float]]] = defaultdict(dict)
    cur_macro: Optional[str] = None
    cur_pin: Optional[str] = None
    rects: List[Tuple[float, float, float, float]] = []

    def finish_pin() -> None:
        nonlocal cur_pin, rects
        if cur_macro is None or cur_pin is None or not rects:
            cur_pin = None
            rects = []
            return
        width, height = sizes.get(cur_macro, (1.0, 1.0))
        min_x = min(rect[0] for rect in rects)
        min_y = min(rect[1] for rect in rects)
        max_x = max(rect[2] for rect in rects)
        max_y = max(rect[3] for rect in rects)
        pin_x = 0.5 * (min_x + max_x)
        pin_y = 0.5 * (min_y + max_y)
        offsets[cur_macro][cur_pin] = (pin_x - 0.5 * width, pin_y - 0.5 * height)
        cur_pin = None
        rects = []

    rect_pattern = re.compile(
        r"\bRECT\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+"
        r"([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)"
    )
    with open(lef_path, "r", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("MACRO"):
                parts = stripped.split()
                cur_macro = parts[1] if len(parts) > 1 else None
                cur_pin = None
                rects = []
                continue
            if cur_macro is None:
                continue
            if stripped.startswith("PIN "):
                finish_pin()
                parts = stripped.split()
                cur_pin = parts[1] if len(parts) > 1 else None
                rects = []
                continue
            if cur_pin is not None:
                for match in rect_pattern.finditer(stripped.replace(";", "")):
                    x0, y0, x1, y1 = (float(v) for v in match.groups())
                    rects.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
                if stripped == f"END {cur_pin}":
                    finish_pin()
                    continue
            if stripped == f"END {cur_macro}":
                finish_pin()
                cur_macro = None

    finish_pin()
    return {macro: dict(pin_map) for macro, pin_map in offsets.items()}


def parse_def_units(def_path: os.PathLike[str] | str) -> float:
    with open(def_path, "r", errors="ignore") as handle:
        for line in handle:
            match = re.search(r"UNITS\s+DISTANCE\s+MICRONS\s+(\d+)", line)
            if match:
                return float(match.group(1))
    return 1.0


def parse_def_diearea(def_path: os.PathLike[str] | str) -> Optional[Tuple[float, float, float, float]]:
    units = parse_def_units(def_path)
    with open(def_path, "r", errors="ignore") as handle:
        for line in handle:
            match = re.search(
                r"DIEAREA\s*\(\s*([-+]?\d+)\s+([-+]?\d+)\s*\)\s*\(\s*([-+]?\d+)\s+([-+]?\d+)\s*\)",
                line,
            )
            if match:
                x0, y0, x1, y1 = (float(v) / units for v in match.groups())
                return x0, y0, x1, y1
    return None


def parse_def_components(def_path: os.PathLike[str] | str) -> Dict[str, Dict[str, object]]:
    units = parse_def_units(def_path)
    comps: Dict[str, Dict[str, object]] = {}
    inside = False
    with open(def_path, "r", errors="ignore") as handle:
        for line in handle:
            if line.startswith("COMPONENTS"):
                inside = True
                continue
            if inside and line.startswith("END COMPONENTS"):
                break
            if not inside:
                continue
            match = re.match(r"\s*-\s+(\S+)\s+(\S+)(.*)", line)
            if not match:
                continue
            inst, cell, rest = match.groups()
            status = "UNPLACED"
            x = y = None
            orient = None
            place_match = re.search(
                r"\+\s+(FIXED|PLACED|UNPLACED)(?:\s*\(\s*([-+]?\d+)\s+([-+]?\d+)\s*\)\s*(\S+)?)?",
                rest,
            )
            if place_match:
                status = place_match.group(1)
                if place_match.group(2) is not None:
                    x = float(place_match.group(2)) / units
                    y = float(place_match.group(3)) / units
                orient = place_match.group(4)
            comps[inst] = {"cell": cell, "status": status, "x": x, "y": y, "orient": orient}
    return comps


def parse_def_net_pins(def_path: os.PathLike[str] | str) -> Dict[str, List[Tuple[str, str]]]:
    nets: Dict[str, List[Tuple[str, str]]] = {}
    inside = False
    current = None
    with open(def_path, "r", errors="ignore") as handle:
        for line in handle:
            if line.startswith("NETS"):
                inside = True
                continue
            if inside and line.startswith("END NETS"):
                break
            if not inside:
                continue
            if line.lstrip().startswith("-"):
                parts = line.split()
                current = parts[1] if len(parts) > 1 else None
                if current is not None:
                    nets[current] = []
            if current is not None:
                nets[current].extend(re.findall(r"\(\s*(\S+)\s+(\S+)\s*\)", line))
    return {name: pins for name, pins in nets.items() if len({pin[0] for pin in pins}) >= 2}


def parse_def_nets(def_path: os.PathLike[str] | str) -> Dict[str, List[str]]:
    net_pins = parse_def_net_pins(def_path)
    return {
        name: list(dict.fromkeys(component for component, _pin_name in pins))
        for name, pins in net_pins.items()
        if len({component for component, _pin_name in pins}) >= 2
    }


def ibm_pin_nets_from_lefdef(
    net_pins: Mapping[str, Sequence[Tuple[str, str]]],
    components: Mapping[str, Mapping[str, object]],
    pin_offsets: Mapping[str, Mapping[str, Tuple[float, float]]],
) -> List[Net]:
    nets: List[Net] = []
    for net_name, refs in net_pins.items():
        pins: List[Pin] = []
        seen = set()
        for inst, pin_name in refs:
            if inst not in components:
                continue
            cell = str(components[inst].get("cell", ""))
            offset_x, offset_y = pin_offsets.get(cell, {}).get(pin_name, (0.0, 0.0))
            key = ("module", inst, pin_name, round(offset_x, 12), round(offset_y, 12))
            if key in seen:
                continue
            pins.append(
                Pin(
                    str(inst),
                    offset_x=float(offset_x),
                    offset_y=float(offset_y),
                    pin_name=str(pin_name),
                )
            )
            seen.add(key)
        if len(pins) >= 2:
            nets.append(Net(str(net_name), tuple(pins)))
    return nets


def ibm_to_nx(
    def_path: os.PathLike[str] | str,
    lef_path: os.PathLike[str] | str,
    edge_mode: str = "star",
) -> Tuple[nx.Graph, Dict[str, Dict[str, object]], Dict[str, List[str]], List[Net]]:
    comps = parse_def_components(def_path)
    sizes = parse_lef_sizes(lef_path)
    net_pins = parse_def_net_pins(def_path)
    nets = {
        name: list(dict.fromkeys(component for component, _pin_name in pins))
        for name, pins in net_pins.items()
        if len({component for component, _pin_name in pins}) >= 2
    }
    pin_offsets = parse_lef_pin_offsets(lef_path)
    explicit_nets = ibm_pin_nets_from_lefdef(net_pins, comps, pin_offsets)

    graph = nx.Graph()
    for inst, data in comps.items():
        cell = str(data["cell"])
        width, height = sizes.get(cell, (1.0, 1.0))
        x = data.get("x")
        y = data.get("y")
        fixed_position = None
        if x is not None and y is not None and data.get("status") == "FIXED":
            fixed_position = (float(x) + width / 2.0, float(y) + height / 2.0, 0)
        graph.add_node(
            inst,
            cell=cell,
            width=width,
            height=height,
            area=width * height,
            status=data.get("status", "UNPLACED"),
            fixed=data.get("status") == "FIXED",
            fixed_position=fixed_position,
        )

    for net_name, pins in nets.items():
        _add_net_edges(graph, net_name, [pin for pin in pins if pin in graph], edge_mode=edge_mode)

    for node in graph.nodes:
        graph.nodes[node]["degree"] = _weighted_degree(graph, node)
    return graph, comps, nets, explicit_nets


def parse_gsrc_blocks(blocks_path: os.PathLike[str] | str) -> Tuple[Dict[str, Tuple[float, float]], set[str]]:
    sizes: Dict[str, Tuple[float, float]] = {}
    terminals: set[str] = set()
    with open(blocks_path, "r", errors="ignore") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith(("#", "Num", "Outline")):
                continue
            tokens = text.split()
            name = tokens[0]
            if len(tokens) >= 2 and tokens[1].lower().startswith("terminal"):
                terminals.add(name)
                continue
            if "hardrectilinear" in text.lower():
                pts = re.findall(r"\((-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\)", text)
                if not pts:
                    continue
                xs = [float(x) for x, _ in pts]
                ys = [float(y) for _, y in pts]
                sizes[name] = (max(xs) - min(xs), max(ys) - min(ys))
            elif len(tokens) >= 3 and _is_number(tokens[1]) and _is_number(tokens[2]):
                sizes[name] = (float(tokens[1]), float(tokens[2]))
    return sizes, terminals


def parse_bookshelf_pl(pl_path: os.PathLike[str] | str) -> Dict[str, Tuple[float, float]]:
    positions: Dict[str, Tuple[float, float]] = {}
    if pl_path is None or not os.path.exists(pl_path):
        return positions
    with open(pl_path, "r", errors="ignore") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith(("#", "UCLA", "UCSC")):
                continue
            tokens = text.split()
            if len(tokens) >= 3 and _is_number(tokens[1]) and _is_number(tokens[2]):
                positions[tokens[0]] = (float(tokens[1]), float(tokens[2]))
    return positions


def parse_gsrc_nets(nets_path: os.PathLike[str] | str) -> Dict[str, List[str]]:
    nets: Dict[str, List[str]] = {}
    current = None
    need = 0
    idx = 0
    with open(nets_path, "r", errors="ignore") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith(("#", "Num")):
                continue
            match = re.match(r"NetDegree\s*:\s*(\d+)", text)
            if match:
                need = int(match.group(1))
                current = f"net_{idx}"
                idx += 1
                nets[current] = []
                continue
            if current is not None and need > 0:
                nets[current].append(text.split()[0])
                need -= 1
                if need == 0:
                    current = None
    return {name: pins for name, pins in nets.items() if len(set(pins)) >= 2}


def gsrc_to_nx(
    blocks_path: os.PathLike[str] | str,
    nets_path: os.PathLike[str] | str,
    pl_path: Optional[os.PathLike[str] | str] = None,
    edge_mode: str = "star",
) -> Tuple[nx.Graph, Dict[str, List[str]], Dict[str, Tuple[float, float]]]:
    sizes, _terminals = parse_gsrc_blocks(blocks_path)
    terminal_positions = parse_bookshelf_pl(pl_path) if pl_path is not None else {}
    nets = parse_gsrc_nets(nets_path)

    graph = nx.Graph()
    for name, (width, height) in sizes.items():
        graph.add_node(name, width=width, height=height, area=width * height, fixed=False)

    valid_blocks = set(sizes)
    for net_name, pins in nets.items():
        block_pins = [pin for pin in pins if pin in valid_blocks]
        _add_net_edges(graph, net_name, block_pins, edge_mode=edge_mode)

    for node in graph.nodes:
        graph.nodes[node]["degree"] = _weighted_degree(graph, node)
    return graph, nets, terminal_positions


def _parse_yal_iolist(body: str) -> List[Tuple[str, float, float]]:
    iolist_match = re.search(r"IOLIST;(.*?)ENDIOLIST;", body, flags=re.S)
    if not iolist_match:
        return []

    pins: List[Tuple[str, float, float]] = []
    for raw_line in iolist_match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = [_strip_semicolon(token) for token in line.split()]
        if len(tokens) < 4 or not _is_number(tokens[2]) or not _is_number(tokens[3]):
            continue
        pins.append((tokens[0], float(tokens[2]), float(tokens[3])))
    return pins


def parse_yal(
    yal_path: os.PathLike[str] | str,
    *,
    sgf_axis_swap: bool = True,
) -> Tuple[nx.Graph, Dict[str, List[str]], List[Net]]:
    """Parse MCNC-style YAL while preserving pin-aware HPWL nets.

    The SGF AMI notebooks swap the YAL x/y spans when constructing modules. By
    default, this parser keeps that convention and applies the same transform to
    pin offsets and top-level terminal coordinates.
    """

    text = Path(yal_path).read_text(errors="ignore")
    cell_sizes: Dict[str, Tuple[float, float]] = {}
    cell_pin_offsets: Dict[str, List[Tuple[str, float, float]]] = {}
    bound_terminals: Dict[str, List[Pin]] = defaultdict(list)

    for match in re.finditer(r"MODULE\s+(\S+);(.*?)ENDMODULE;", text, flags=re.S):
        name = match.group(1)
        body = match.group(2)
        dim_match = re.search(r"DIMENSIONS\s+([^;]+);", body)
        if not dim_match:
            continue

        values = [float(v) for v in dim_match.group(1).split()]
        xs = values[0::2]
        ys = values[1::2]
        min_x, min_y = min(xs), min(ys)
        x_span = max(xs) - min_x
        y_span = max(ys) - min_y
        width, height = (y_span, x_span) if sgf_axis_swap else (x_span, y_span)
        cell_sizes[name] = (width, height)

        pin_offsets: List[Tuple[str, float, float]] = []
        for idx, (pin_name, pin_x, pin_y) in enumerate(_parse_yal_iolist(body)):
            local_x = pin_x - min_x
            local_y = pin_y - min_y
            env_x, env_y = (local_y, local_x) if sgf_axis_swap else (local_x, local_y)
            offset_x = env_x - 0.5 * width
            offset_y = env_y - 0.5 * height
            pin_offsets.append((pin_name, offset_x, offset_y))

            if name == "bound":
                terminal_id = f"bound:{pin_name}:{idx}"
                bound_terminals[pin_name].append(
                    Pin(
                        terminal_id,
                        fixed_x=float(env_x),
                        fixed_y=float(env_y),
                        pin_name=pin_name,
                    )
                )
        cell_pin_offsets[name] = pin_offsets

    network_match = re.search(r"NETWORK;(.*?)ENDNETWORK;", text, flags=re.S)
    if not network_match:
        raise ValueError(f"No NETWORK section found in {yal_path}")

    graph = nx.Graph()
    signal_to_instances: Dict[str, List[str]] = defaultdict(list)
    signal_to_pins: Dict[str, List[Pin]] = defaultdict(list)
    for raw_line in network_match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = [_strip_semicolon(token) for token in line.split()]
        if len(tokens) < 2:
            continue
        instance, cell = tokens[0], tokens[1]
        width, height = cell_sizes.get(cell, (1.0, 1.0))
        graph.add_node(instance, cell=cell, width=width, height=height, area=width * height, fixed=False)

        offsets = cell_pin_offsets.get(cell, [])
        for pin_idx, signal in enumerate(tokens[2:]):
            signal_to_instances[signal].append(instance)
            if pin_idx < len(offsets):
                pin_name, offset_x, offset_y = offsets[pin_idx]
            else:
                pin_name, offset_x, offset_y = f"P_{pin_idx}", 0.0, 0.0
            signal_to_pins[signal].append(
                Pin(
                    instance,
                    offset_x=float(offset_x),
                    offset_y=float(offset_y),
                    pin_name=pin_name,
                )
            )

    for signal, terminals in bound_terminals.items():
        signal_to_pins[signal].extend(terminals)

    pin_lists = {
        name: list(dict.fromkeys(pins))
        for name, pins in signal_to_instances.items()
        if len(set(pins)) >= 2
    }
    for net_name, pins in pin_lists.items():
        _add_net_edges(graph, net_name, pins, edge_mode="clique")
    for node in graph.nodes:
        graph.nodes[node]["degree"] = _weighted_degree(graph, node)

    explicit_nets: List[Net] = []
    for signal, pins in signal_to_pins.items():
        unique_pins: List[Pin] = []
        seen = set()
        for pin in pins:
            if pin.is_fixed_terminal:
                key = ("fixed", pin.node, pin.fixed_x, pin.fixed_y, pin.pin_name)
            else:
                key = (
                    "module",
                    pin.node,
                    pin.pin_name,
                    round(pin.offset_x, 12),
                    round(pin.offset_y, 12),
                )
            if key in seen:
                continue
            unique_pins.append(pin)
            seen.add(key)
        if len(unique_pins) >= 2:
            explicit_nets.append(Net(signal, tuple(unique_pins)))

    return graph, pin_lists, explicit_nets


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except Exception:
        return False


def cluster_graph(
    graph: nx.Graph,
    std_nodes: Sequence[object],
    macro_nodes: Sequence[object],
    k: int = 512,
) -> Tuple[nx.Graph, Dict[object, object], int]:
    std_nodes = sorted(std_nodes, key=str)
    macro_nodes = sorted(macro_nodes, key=str)
    graph_std = graph.subgraph(std_nodes).copy()
    if len(graph_std) < 2:
        return cluster_or_identity(graph, std_nodes, macro_nodes, do_partition=False)

    k_eff = min(int(k), max(1, len(graph_std) // 2))
    communities: List[Iterable[object]]
    if k_eff <= 1:
        communities = [set(graph_std.nodes())]
    else:
        try:
            if nx.is_connected(graph_std):
                communities = list(nx.community.asyn_fluidc(graph_std, k=k_eff, max_iter=40, seed=0))
            else:
                communities = list(nx.connected_components(graph_std))
        except Exception:
            communities = list(nx.connected_components(graph_std))
    communities = sorted((set(nodes) for nodes in communities), key=lambda nodes: str(min(nodes, key=str)))

    cluster_id: Dict[object, object] = {}
    for idx, community_nodes in enumerate(communities):
        for node in community_nodes:
            cluster_id[node] = idx

    start = len(communities)
    for idx, node in enumerate(macro_nodes):
        cluster_id[node] = start + idx

    meta = nx.Graph()
    for cid in set(cluster_id.values()):
        meta.add_node(cid)
    for u, v, data in graph.edges(data=True):
        if u not in cluster_id or v not in cluster_id:
            continue
        cu, cv = cluster_id[u], cluster_id[v]
        if cu != cv:
            _add_weighted_edge(meta, cu, cv, ",".join(data.get("nets", [])), data.get("weight", 1.0))
    return meta, cluster_id, int(k_eff)


def cluster_or_identity(
    graph: nx.Graph,
    std_nodes: Sequence[object],
    macro_nodes: Sequence[object],
    k: int = 512,
    do_partition: bool = True,
) -> Tuple[nx.Graph, Dict[object, object], int]:
    if do_partition:
        return cluster_graph(graph, std_nodes, macro_nodes, k=k)
    meta = graph.copy()
    for u, v in meta.edges:
        meta[u][v].setdefault("weight", 1.0)
    return meta, {node: node for node in graph.nodes}, 0


def add_cluster_feats(meta_graph: nx.Graph, full_graph: nx.Graph, cluster_id: Mapping[object, object]) -> None:
    h_samples = [
        float(data.get("height", 1.0))
        for _, data in full_graph.nodes(data=True)
        if data.get("height") is not None and data.get("height", 0) > 0
    ]
    row_h = max(set(h_samples), key=h_samples.count) if h_samples else 1.0

    members: Dict[object, List[object]] = defaultdict(list)
    for inst, cid in cluster_id.items():
        members[cid].append(inst)

    for cid in meta_graph.nodes:
        cells = members[cid]
        total_area = 0.0
        ext_degree = 0.0
        width_any = height_any = None
        fixed_position = None
        fixed = False
        for node in cells:
            data = full_graph.nodes[node]
            width = float(data.get("width") or 0.0)
            height = float(data.get("height") or 0.0)
            if width and height:
                width_any, height_any = width, height
                total_area += width * height
            ext_degree += sum(
                full_graph[node][nbr].get("weight", 1.0)
                for nbr in full_graph.neighbors(node)
                if cluster_id.get(nbr) != cid
            )
            if data.get("fixed"):
                fixed = True
                fixed_position = data.get("fixed_position")

        if len(cells) == 1 and width_any and height_any:
            width_out, height_out = width_any, height_any
            shape_model = "hard_macro_exact_rectangle"
            soft_macro = False
        else:
            rough_side = math.sqrt(max(total_area, 1.0))
            n_rows = max(1, round(rough_side / row_h))
            height_out = max(1.0, n_rows * row_h)
            width_out = max(1.0, math.ceil(max(total_area, 1.0) / height_out))
            shape_model = "soft_macro_rectilinear_area_rectangle"
            soft_macro = True

        meta_graph.nodes[cid].update(
            area=total_area,
            width=width_out,
            height=height_out,
            degree=ext_degree,
            fixed=fixed and len(cells) == 1,
            fixed_position=fixed_position if len(cells) == 1 else None,
            members=tuple(cells),
            soft_macro=soft_macro,
            shape_model=shape_model,
            row_height=row_h,
        )


def remap_nets_to_clusters(nets: Sequence[Net], cluster_id: Mapping[object, object]) -> List[Net]:
    remapped: List[Net] = []
    for net in nets:
        pins: List[Pin] = []
        seen = set()
        for pin in net.pins:
            if pin.is_fixed_terminal:
                key = ("fixed", pin.node, pin.fixed_x, pin.fixed_y, pin.layer)
                if key not in seen:
                    pins.append(pin)
                    seen.add(key)
                continue
            if pin.node not in cluster_id:
                continue
            new_node = str(cluster_id[pin.node])
            key = ("module", new_node)
            if key not in seen:
                pins.append(Pin(new_node, layer=pin.layer))
                seen.add(key)
        if len(pins) >= 2:
            remapped.append(Net(net.name, tuple(pins), weight=net.weight))
    return remapped


def nets_from_pin_lists(
    pin_lists: Mapping[str, Sequence[str]],
    module_names: Iterable[object],
    terminal_positions: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> List[Net]:
    module_set = {str(name) for name in module_names}
    terminal_positions = terminal_positions or {}
    nets: List[Net] = []
    for net_name, pins in pin_lists.items():
        pin_objs: List[Pin] = []
        seen = set()
        for pin in pins:
            pin = str(pin)
            if pin in module_set:
                key = ("module", pin)
                if key not in seen:
                    pin_objs.append(Pin(pin))
                    seen.add(key)
            elif pin in terminal_positions:
                x, y = terminal_positions[pin]
                key = ("fixed", pin)
                if key not in seen:
                    pin_objs.append(Pin(pin, fixed_x=float(x), fixed_y=float(y)))
                    seen.add(key)
        if len(pin_objs) >= 2:
            nets.append(Net(str(net_name), tuple(pin_objs)))
    return nets


def graph_to_modules(
    graph: nx.Graph,
    *,
    scale: float = 1.0,
    min_grid_size: int = 1,
    fixed_as_fixed: bool = True,
    grid_rounding: str = "ceil",
) -> Tuple[List[Module], np.ndarray, float]:
    modules: List[Module] = []
    names = [str(node) for node in graph.nodes]

    def scaled_size(value: float) -> int:
        scaled = value * scale
        if grid_rounding == "floor":
            grid_value = int(scaled)
        elif grid_rounding == "round":
            grid_value = int(round(scaled))
        elif grid_rounding == "ceil":
            grid_value = int(math.ceil(scaled))
        else:
            raise ValueError("grid_rounding must be 'floor', 'round', or 'ceil'")
        return max(min_grid_size, grid_value)

    for node in graph.nodes:
        data = graph.nodes[node]
        raw_width = float(data.get("width") or 1.0)
        raw_height = float(data.get("height") or 1.0)
        grid_width = scaled_size(raw_width)
        grid_height = scaled_size(raw_height)
        fixed_position = data.get("fixed_position") if fixed_as_fixed and data.get("fixed") else None
        modules.append(
            Module(
                name=str(node),
                width=grid_width,
                height=grid_height,
                degree=int(round(float(data.get("degree", graph.degree(node))))),
                raw_width=raw_width,
                raw_height=raw_height,
                fixed_position=fixed_position,
                metadata={"source_node": node, **dict(data)},
            )
        )
    cell_size = 1.0 / scale if scale > 0 else 1.0
    return modules, np.asarray(names, dtype=object), cell_size


def build_floorplan_graph_data(
    name: str,
    graph: nx.Graph,
    pin_lists: Mapping[str, Sequence[str]],
    *,
    terminal_positions: Optional[Mapping[str, Tuple[float, float]]] = None,
    explicit_nets: Optional[Sequence[Net]] = None,
    k_comm: int = 512,
    do_partition: bool = False,
    scale: float = 1.0,
    fixed_as_fixed: bool = True,
    raw_unit: str = "benchmark",
    grid_rounding: str = "ceil",
) -> FloorplanGraphData:
    std_nodes = [node for node, data in graph.nodes(data=True) if not data.get("fixed")]
    macro_nodes = [node for node, data in graph.nodes(data=True) if data.get("fixed")]
    meta_graph, cluster_id, k_eff = cluster_or_identity(
        graph, std_nodes, macro_nodes, k=k_comm, do_partition=do_partition
    )
    if do_partition:
        add_cluster_feats(meta_graph, graph, cluster_id)
    else:
        for node in meta_graph.nodes:
            meta_graph.nodes[node].setdefault("degree", _weighted_degree(meta_graph, node))

    if explicit_nets is None:
        original_nets = nets_from_pin_lists(pin_lists, [str(node) for node in graph.nodes], terminal_positions)
        pin_model = "module_center"
    else:
        original_nets = list(explicit_nets)
        pin_model = "pin_offsets"
    if do_partition:
        nets = remap_nets_to_clusters(original_nets, cluster_id)
        pin_model = f"cluster_center_from_{pin_model}"
    else:
        nets = original_nets

    modules, mod_names, cell_size = graph_to_modules(
        meta_graph, scale=scale, fixed_as_fixed=fixed_as_fixed, grid_rounding=grid_rounding
    )
    mod_mat = build_mod_mat_from_graph(meta_graph, mod_names)
    pyg_graph = make_pyg_graph(meta_graph)
    return FloorplanGraphData(
        name=name,
        graph=graph,
        meta_graph=meta_graph,
        cluster_id=dict(cluster_id),
        modules=modules,
        nets=nets,
        mod_names=mod_names,
        mod_mat=mod_mat,
        pyg_graph=pyg_graph,
        cell_size=cell_size,
        scale=scale,
        raw_unit=raw_unit,
        stats={
            "k_eff": k_eff,
            "n_original_nodes": graph.number_of_nodes(),
            "n_meta_nodes": meta_graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "n_nets": len(nets),
            "n_original_nets": len(original_nets),
            "pin_model": pin_model,
        },
    )


def _pick_existing(base: Path) -> Optional[Path]:
    if base.exists():
        return base
    if Path(str(base) + ".txt").exists():
        return Path(str(base) + ".txt")
    if base.suffix == ".blocks":
        singular = base.with_suffix(".block")
        if singular.exists():
            return singular
    return None


def process_ibm_benchmark(
    ibm_path: os.PathLike[str] | str,
    ibm_id: int,
    *,
    k_comm: int = 512,
    edge_mode: str = "star",
    do_partition: bool = True,
    scale: float = 2.0,
    fixed_as_fixed: bool = False,
    grid_rounding: str = "ceil",
) -> FloorplanGraphData:
    name = f"ibm{ibm_id:02d}"
    root = Path(ibm_path) / name
    def_path = root / f"{name}.def"
    lef_path = root / f"{name}.lef"
    graph, _components, nets, explicit_nets = ibm_to_nx(def_path, lef_path, edge_mode=edge_mode)
    data = build_floorplan_graph_data(
        name,
        graph,
        nets,
        explicit_nets=explicit_nets,
        k_comm=k_comm,
        do_partition=do_partition,
        scale=scale,
        fixed_as_fixed=fixed_as_fixed,
        raw_unit="micron",
        grid_rounding=grid_rounding,
    )
    data.stats["diearea"] = parse_def_diearea(def_path)
    return data


def process_gsrc_benchmark(
    gsrc_dir: os.PathLike[str] | str,
    gsrc_name: str,
    *,
    k_comm: int = 512,
    edge_mode: str = "star",
    do_partition: bool = False,
    scale: float = 0.1,
    grid_rounding: str = "ceil",
) -> FloorplanGraphData:
    root = Path(gsrc_dir)
    blocks_path = _pick_existing(root / f"{gsrc_name}.blocks")
    nets_path = _pick_existing(root / f"{gsrc_name}.nets")
    pl_path = _pick_existing(root / f"{gsrc_name}.pl")
    if blocks_path is None or nets_path is None:
        raise FileNotFoundError(f"Missing {gsrc_name}.blocks(.txt) or {gsrc_name}.nets(.txt) in {gsrc_dir}")
    graph, nets, terminal_positions = gsrc_to_nx(blocks_path, nets_path, pl_path, edge_mode=edge_mode)
    return build_floorplan_graph_data(
        gsrc_name,
        graph,
        nets,
        terminal_positions=terminal_positions,
        k_comm=k_comm,
        do_partition=do_partition,
        scale=scale,
        fixed_as_fixed=False,
        raw_unit="bookshelf",
        grid_rounding=grid_rounding,
    )


def process_yal_benchmark(
    yal_path: os.PathLike[str] | str,
    *,
    name: Optional[str] = None,
    do_partition: bool = False,
    k_comm: int = 512,
    scale: float = 1.0 / 16.0,
    grid_rounding: str = "ceil",
) -> FloorplanGraphData:
    graph, nets, explicit_nets = parse_yal(yal_path)
    return build_floorplan_graph_data(
        name or Path(yal_path).stem,
        graph,
        nets,
        explicit_nets=explicit_nets,
        k_comm=k_comm,
        do_partition=do_partition,
        scale=scale,
        fixed_as_fixed=False,
        raw_unit="micron",
        grid_rounding=grid_rounding,
    )
1

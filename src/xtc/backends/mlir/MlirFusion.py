#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
"""Legality analysis of loop fusion directives on the memref path.

``fuse_consumer_at`` / ``fuse_producer_at`` are recorded per host node. This module
resolves them against the XTC graph and checks that the fusion is supported,
returning a :class:`FusionInfo` per fusion for the lowering.

Dimension names: the dims of the MLIR nodes (``schedule.dims``) are the dims of
the corresponding XTC graph operation (e.g. ``i, j, k`` for matmul); both are
matched by name. The main MLIR node of a graph node has the graph node name, its
optional initializer (``linalg.fill``) is named ``<name>_0``.

A fill node is only fused explicitly, with ``fuse_producer_at(axis, input_idx)`` on
its node where ``input_idx`` is the number of graph inputs of the node (the ``outs``
operand). The fused nodes (and fills) may carry their own schedule, which describes
the loops below the fused level: it applies to the sub-tile left by the prefix loops.
"""

from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, cast

from xdsl.dialects.builtin import TensorType

from xtc.graphs.xtc.graph import XTCGraph, XTCNode
from xtc.itf.schd.scheduler import DEFAULT_ROOT
from xtc.schedules.exceptions import ScheduleValidationError
from xtc.schedules.loop_names import basename, parent_name

from .MlirNodeScheduler import MlirNodeSchedule

if TYPE_CHECKING:
    from .MlirGraphBackend import MlirGraphBackend

__all__ = ["FusionInfo", "compute_fusions", "is_fill_node"]


def is_fill_node(node_name: str, node_names: Collection[str] | None = None) -> bool:
    """Whether the MLIR node is the initializer ``<name>_0`` of node ``<name>``.

    Without ``node_names``, falls back to the naming convention only.
    """
    if not node_name.endswith("_0"):
        return False
    if node_names is None:
        return True
    return node_name[: -len("_0")] in node_names


@dataclass(frozen=True)
class FusionInfo:
    """A resolved fusion: ``moved`` is fused into the prefix loops of ``host``."""

    host: str
    host_ident: str
    moved: str
    moved_ident: str
    # Loops (root permutation of the host) from the outermost down to the fuse axis.
    prefix_loops: list[str]
    # Host dim -> moved dim, for the dims of the prefix loops.
    dim_map: dict[str, str]
    # Moved node placed after (consumer fusion) or before (producer fusion) the host.
    position: Literal["after", "before"]
    # The moved node is the initializer (``linalg.fill``) of the host.
    is_fill: bool = False
    # Extent of each dim of the moved node inside the fused prefix loops.
    subtile: dict[str, int] | None = None
    # Whether every prefix loop step divides the extent it iterates over.
    divisible: bool = True
    # The intermediate tensor can be contracted to a buffer of the size of the sub-tile
    # allocated in the last prefix loop (see ``_contractible``).
    contract: bool = False
    # Ident of the consumer of the intermediate, and index of the intermediate among
    # its inputs; unset for fills. The consumer is used to designate the buffer as
    # its inputs come first, whereas an op can have trailing scalar inputs.
    consumer_ident: str | None = None
    consumer_operand: int = 0
    # The intermediate is a graph output (kept in the full-size buffer).
    inter_is_output: bool = False


def _fail(msg: str, sch: MlirNodeSchedule, **kw: str | None) -> ScheduleValidationError:
    return ScheduleValidationError(msg, node=sch.node_name, **kw)


def _loop_steps(sched: MlirNodeSchedule) -> dict[str, int]:
    """Step of each loop of the root permutation (no splits)."""
    steps: dict[str, int] = {}
    candidate = {dim: 1 for dim in sched.dims}
    for loop in reversed(sched.permutation.get(DEFAULT_ROOT, [])):
        if not (sched.is_tile(loop) or sched.is_base(loop)):
            continue
        dim = sched.dim_of_tile(loop)
        steps[loop] = candidate[dim]
        if sched.is_tile(loop):
            size = sched.size_of_tile(loop)
            assert size
            candidate[dim] = size
    return steps


@dataclass
class _Prefix:
    loops: list[str]
    dims: list[str]
    # Extent of each dim of the node after the prefix loops.
    subtile: dict[str, int]
    divisible: bool


def _prefix_of(host: MlirNodeSchedule, axis: str, base: dict[str, int]) -> _Prefix:
    """Prefix loops down to ``axis``, checked to be fusable."""
    if parent_name(axis) != DEFAULT_ROOT:
        raise _fail(
            f"Fusion axis {axis} must belong to the root loop nest.",
            host,
            root=parent_name(axis),
        )
    perm = host.permutation.get(DEFAULT_ROOT, [])
    if axis not in perm:
        raise _fail(f"Fusion axis {axis} is not in the loop permutation.", host)
    if host.splits:
        raise _fail("Fusion is not supported on a node with splits.", host)
    prefix = perm[: perm.index(axis) + 1]
    steps = _loop_steps(host)
    dims: list[str] = []
    subtile = dict(base)
    divisible = True
    for loop in prefix:
        if loop in host.vectorization:
            raise _fail(f"Fusion prefix loop {loop} is vectorized.", host)
        if loop in host.unrolling:
            raise _fail(f"Fusion prefix loop {loop} is unrolled.", host)
        if loop in host.padded_tiles:
            raise _fail(f"Fusion prefix loop {loop} is a padded tile.", host)
        for what, loops in {
            "pack_at": host.packed_buffers,
            "buffer_at": host.write_buffers,
            "distributed_buffer_at": host.distributed_buffers,
            "read_rotate_at": host.read_rotates,
        }.items():
            if loop in loops:
                raise _fail(
                    f"{what} on fusion prefix loop {loop} would insert copies "
                    "between the fused loops; place it below the fusion axis.",
                    host,
                )
        dim = host.dim_of_tile(loop)
        if dim in host.reduction_dims:
            raise _fail(
                f"Fusion prefix loop {loop} iterates the reduction dimension {dim}.",
                host,
                dimension=dim,
            )
        if dim not in dims:
            dims.append(dim)
        if subtile[dim] % steps[loop] != 0:
            divisible = False
        subtile[dim] = steps[loop]
    return _Prefix(list(prefix), dims, subtile, divisible)


def _base_extents(
    sched: MlirNodeSchedule, subtiles: dict[str, dict[str, int] | None]
) -> dict[str, int]:
    """Extents of the node, reduced to its sub-tile when it is itself fused."""
    sub = subtiles.get(sched.node_name)
    if sub is not None:
        return dict(sub)
    if sched.dim_sizes is None:
        raise _fail("Problem dimension extent is unavailable.", sched)
    return dict(sched.dim_sizes)


def compute_fusions(
    schedules: list[MlirNodeSchedule], graph_backend: "MlirGraphBackend"
) -> list[FusionInfo]:
    """Check fusion directives and resolve them into :class:`FusionInfo`.

    Returns an empty list for the tensor backend (fusion is handled by the
    transform dialect) or when no fusion is requested. Graph fusions come first,
    then the fusions of fill nodes.

    Raises:
        ScheduleValidationError: If a fusion is not supported.
    """
    if issubclass(graph_backend.xdsl_type, TensorType):
        return []
    hosts = [s for s in schedules if s.fused_producers or s.fused_consumers]
    if not hosts:
        return []
    graph = graph_backend._graph  # pyright: ignore[reportPrivateUsage]
    if not isinstance(graph, XTCGraph):
        raise _fail("Fusion requires a backend built from an XTC graph.", hosts[0])
    by_name = {s.node_name: s for s in schedules}
    gnodes = list(graph.nodes.values())
    gby_name = {n.name: n for n in gnodes}

    def is_fill_directive(host: MlirNodeSchedule, input_idx: int) -> bool:
        gnode = gby_name.get(host.node_name)
        return gnode is not None and input_idx == len(gnode.inputs)

    infos: list[FusionInfo] = []
    graph_hosts: dict[str, list[FusionInfo]] = {}
    moved_nodes: dict[str, str] = {}
    for host in hosts:
        if len(host.fused_consumers) > 1:
            raise _fail("At most one consumer fusion is supported per node.", host)
        directives: list[tuple[str, int | None]] = [
            (axis, idx)
            for axis, idx in host.fused_producers
            if not is_fill_directive(host, idx)
        ]
        directives += [(axis, None) for axis in host.fused_consumers]
        seen_inputs: set[int] = set()
        for axis, input_idx in directives:
            if input_idx is not None:
                if input_idx in seen_inputs:
                    raise _fail(f"Input {input_idx} is fused more than once.", host)
                seen_inputs.add(input_idx)
            info = _graph_fusion(
                host, axis, input_idx, by_name, gnodes, gby_name, graph.outputs
            )
            if info.moved in moved_nodes:
                raise _fail(f"Node {info.moved} is fused more than once.", host)
            moved_nodes[info.moved] = info.host
            graph_hosts.setdefault(host.node_name, []).append(info)
            infos.append(info)
    for host_name, host_infos in graph_hosts.items():
        if host_name in moved_nodes:
            raise _fail(
                f"Node {host_name} cannot be both a fusion host and a fused node.",
                by_name[host_name],
            )
        indices = sorted(
            [gnodes.index(gby_name[host_name])]
            + [gnodes.index(gby_name[i.moved]) for i in host_infos]
        )
        if indices[-1] - indices[0] != len(indices) - 1:
            raise _fail(
                f"Nodes fused into {host_name} are not consecutive in the graph.",
                by_name[host_name],
            )

    subtiles: dict[str, dict[str, int] | None] = {
        i.moved: i.subtile for i in infos if i.subtile is not None
    }
    for host in hosts:
        for axis, idx in host.fused_producers:
            if not is_fill_directive(host, idx):
                continue
            info = _fill_fusion(host, axis, by_name, gby_name, subtiles)
            if info.moved in moved_nodes:
                raise _fail(f"Node {info.moved} is fused more than once.", host)
            moved_nodes[info.moved] = info.host
            infos.append(info)

    _check_adjacency(infos, schedules, gby_name, by_name)
    infos = [
        replace(i, contract=_contractible(i, infos, by_name)) if not i.is_fill else i
        for i in infos
    ]
    for info in infos:
        moved = by_name[info.moved]
        assert info.subtile is not None
        _check_moved_schedule(moved, info.subtile, info.divisible)
    return infos


def _contractible(
    info: FusionInfo,
    infos: list[FusionInfo],
    by_name: dict[str, MlirNodeSchedule],
) -> bool:
    """Whether the intermediate of a graph fusion can live in a sub-tile buffer.

    The buffer is allocated in the last prefix loop, so every access to the
    intermediate must be inside it: the initializer of the producer, if any, must
    be fused in the same loop.
    """
    if info.inter_is_output or info.consumer_ident is None:
        return False
    producer = by_name[info.host if info.position == "after" else info.moved]
    fill = _fill_of(producer.node_name, by_name)
    if fill is None:
        return True
    fill_infos = [i for i in infos if i.is_fill and i.moved == fill.node_name]
    if not fill_infos:
        return False
    if producer.node_name == info.host:
        return fill_infos[0].prefix_loops[-1] == info.prefix_loops[-1]
    # The fill of a moved producer follows it into the fused loops
    return True


def _check_adjacency(
    infos: list[FusionInfo],
    schedules: list[MlirNodeSchedule],
    gby_name: dict[str, XTCNode],
    by_name: dict[str, MlirNodeSchedule],
) -> None:
    """Check that, at each prefix level, the loops to merge are adjacent.

    The fused nodes of a host must be consecutive in the program (no unfused node,
    e.g. a fill, in between), and the nodes fused deeper must be nearer the host.
    """
    position = {s.node_name: i for i, s in enumerate(schedules)}
    graph_moved = {i.moved: i for i in infos if not i.is_fill}
    for host_name in {i.host for i in infos if i.host not in graph_moved}:
        depth: dict[str, int] = {}
        for info in infos:
            owner = graph_moved.get(info.host)
            if info.host == host_name:
                depth[info.moved] = len(info.prefix_loops)
            elif owner is not None and owner.host == host_name:
                # The fill moves along with its node into the host loops
                depth[info.moved] = len(owner.prefix_loops)
        host_pos = position[host_name]
        lo = min(position[n] for n in depth)
        hi = max(position[n] for n in depth)
        by_position = {i: s.node_name for i, s in enumerate(schedules)}
        for pos in range(min(lo, host_pos), max(hi, host_pos) + 1):
            name = by_position[pos]
            if name == host_name or name in depth:
                continue
            owner_name = name[: -len("_0")]
            if is_fill_node(name, by_name) and owner_name in gby_name:
                idx = len(gby_name[owner_name].inputs)
                msg = (
                    f"Initializer {name} lies between the fused loops of "
                    f"{host_name}: fuse it explicitly with "
                    f"fuse_producer_at(<axis>, {idx}) on {owner_name}, with a "
                    "prefix deep enough."
                )
            else:
                msg = f"Node {name} lies between the fused nodes of {host_name}."
            raise _fail(msg, by_name[host_name])
        sides = (range(host_pos - 1, lo - 1, -1), range(host_pos + 1, hi + 1))
        for side in sides:
            previous = None
            for pos in side:
                name = by_position[pos]
                if previous is not None and depth[name] > depth[previous]:
                    raise _fail(
                        f"Node {name} is fused deeper than {previous}, which lies "
                        f"between it and {host_name}: fuse nodes nearer the host "
                        "at a level at least as deep.",
                        by_name[host_name],
                    )
                previous = name


def _graph_fusion(
    host: MlirNodeSchedule,
    axis: str,
    input_idx: int | None,
    by_name: dict[str, MlirNodeSchedule],
    gnodes: list[XTCNode],
    gby_name: dict[str, XTCNode],
    graph_outputs: Collection[str],
) -> FusionInfo:
    gnode = gby_name.get(host.node_name)
    if gnode is None:
        raise _fail("Fusion host is not a graph node.", host)
    prefix = _prefix_of(host, axis, _base_extents(host, {}))

    consumer_fusion = input_idx is None
    if consumer_fusion:
        inter = gnode.outputs[0]
        moved_gnode = _single_consumer(host, gnode, gnodes, inter)
    else:
        assert input_idx is not None
        if not 0 <= input_idx < len(gnode.inputs):
            raise _fail(f"Invalid input index {input_idx} for fusion.", host)
        inter = gnode.inputs[input_idx]
        producers = [n for n in gnodes if inter in n.outputs]
        if not producers:
            raise _fail(f"Input {input_idx} is a graph input, not fusable.", host)
        moved_gnode = producers[0]
        if gnode.inputs.count(inter) != 1:
            raise _fail("Fused host reads the intermediate more than once.", host)
        if sum(inter in n.inputs for n in gnodes) != 1:
            raise _fail(f"Producer of input {input_idx} has multiple consumers.", host)

    hop, mop = gnode.operation, moved_gnode.operation
    _, hin, hout = hop.accesses_maps
    _, min_, mout = mop.accesses_maps
    if consumer_fusion:
        hmap = hout[0]
        if moved_gnode.inputs.count(inter) != 1:
            raise _fail("Fused consumer reads the intermediate more than once.", host)
        mmap = min_[moved_gnode.inputs.index(inter)]
    else:
        assert input_idx is not None
        hmap = hin[input_idx]
        mmap = mout[moved_gnode.outputs.index(inter)]
    if len(hmap) != len(mmap):
        raise _fail("Intermediate accesses have different ranks.", host)
    dim_map: dict[str, str] = {}
    for hd, md in zip(hmap, mmap):
        if hd not in hop.dims or md not in mop.dims:
            raise _fail(
                f"Intermediate access ({hd}, {md}) is not a plain dimension.", host
            )
        dim_map[hd] = md
    moved_par = set(mop.dims_kind("P"))
    for dim in prefix.dims:
        if dim not in dim_map:
            raise _fail(
                f"Fusion dimension {dim} is not an axis of the intermediate.",
                host,
                dimension=dim,
            )
        md = dim_map[dim]
        if md not in moved_par:
            raise _fail(
                f"Dimension {md} of {moved_gnode.name} is not parallel.",
                host,
                dimension=dim,
            )
        if hop.dims[dim] != mop.dims[md]:
            raise _fail(
                f"Extent mismatch between {dim} ({hop.dims[dim]}) and "
                f"{moved_gnode.name}.{md} ({mop.dims[md]}).",
                host,
                dimension=dim,
            )

    moved = by_name.get(moved_gnode.name)
    if moved is None:
        raise _fail(f"Node {moved_gnode.name} has no schedule.", host)
    if moved.fused_consumers:
        raise _fail(f"Node {moved.node_name} cannot be both fused and host.", host)
    moved_base = _base_extents(moved, {})
    consumer_gnode = moved_gnode if consumer_fusion else gnode
    subtile = {
        md: prefix.subtile[hd] for hd, md in dim_map.items() if hd in prefix.dims
    }
    return FusionInfo(
        host=host.node_name,
        host_ident=host.node_ident,
        moved=moved.node_name,
        moved_ident=moved.node_ident,
        prefix_loops=prefix.loops,
        dim_map={d: dim_map[d] for d in prefix.dims},
        position="after" if consumer_fusion else "before",
        subtile={**moved_base, **subtile},
        divisible=prefix.divisible,
        consumer_ident=moved.node_ident if consumer_fusion else host.node_ident,
        consumer_operand=consumer_gnode.inputs.index(inter),
        inter_is_output=inter in graph_outputs,
    )


def _fill_fusion(
    host: MlirNodeSchedule,
    axis: str,
    by_name: dict[str, MlirNodeSchedule],
    gby_name: dict[str, XTCNode],
    subtiles: dict[str, dict[str, int] | None],
) -> FusionInfo:
    gnode = gby_name[host.node_name]
    fill = _fill_of(host.node_name, by_name)
    if fill is None:
        raise _fail(f"Node {host.node_name} has no initializer to fuse.", host)
    prefix = _prefix_of(host, axis, _base_extents(host, subtiles))
    _, _, hout = gnode.operation.accesses_maps
    out_dims = set(hout[0])
    for dim in prefix.dims:
        if dim not in out_dims:
            raise _fail(
                f"Fusion dimension {dim} is not an axis of the initializer.",
                host,
                dimension=dim,
            )
        if dim not in fill.dims or (
            fill.dim_sizes is not None
            and host.dim_sizes is not None
            and fill.dim_sizes[dim] != host.dim_sizes[dim]
        ):
            raise _fail(
                f"Fill node {fill.node_name} lacks fused dimension {dim}.",
                host,
                dimension=dim,
            )
    base = _base_extents(host, subtiles)
    fill_base = _base_extents(fill, {})
    subtile = {d: prefix.subtile[d] if d in prefix.dims else base[d] for d in fill.dims}
    return FusionInfo(
        host=host.node_name,
        host_ident=host.node_ident,
        moved=fill.node_name,
        moved_ident=fill.node_ident,
        prefix_loops=prefix.loops,
        dim_map={d: d for d in prefix.dims},
        position="before",
        is_fill=True,
        subtile={**fill_base, **subtile},
        divisible=prefix.divisible,
    )


def _check_moved_schedule(
    moved: MlirNodeSchedule, subtile: dict[str, int], divisible: bool
) -> None:
    """Check the schedule of a fused node, which applies to the fused sub-tile."""
    unsupported = {
        "split": moved.splits,
        "parallelization": moved.parallelization,
        "distribution": moved.distribution,
        "mesh definition": moved.mesh_defined,
        "buffer": moved.write_buffers or moved.padded_buffers,
        "pack": moved.packed_buffers,
        "distributed buffer": moved.distributed_buffers,
        "read rotate": moved.read_rotates,
        "external": moved.externals,
        "padding": moved.padded_tiles or moved.pad_partial_tiles,
        "consumer fusion": moved.fused_consumers,
    }
    for what, value in unsupported.items():
        if value:
            raise _fail(
                f"{what} is not supported on fused node {moved.node_name}.", moved
            )
    for dim, tiles in moved.tiles.items():
        extent = subtile.get(basename(dim))
        for name, size in tiles.items():
            if extent is not None and size > extent:
                raise _fail(
                    f"Tile {name} ({size}) exceeds the fused sub-tile extent "
                    f"{basename(dim)} ({extent}).",
                    moved,
                    dimension=dim,
                )
    if moved.user_scheduled and not divisible:
        raise _fail(
            f"Fused node {moved.node_name} has its own schedule but the fusion "
            "tiles do not divide the extents.",
            moved,
        )


def _single_consumer(
    host: MlirNodeSchedule, gnode: XTCNode, gnodes: list[XTCNode], inter: str
) -> XTCNode:
    consumers = [n for n in gnodes if inter in n.inputs]
    if len(consumers) != 1:
        raise _fail(
            f"Output of {gnode.name} must have exactly one consumer, "
            f"got {len(consumers)}.",
            host,
        )
    return cast(XTCNode, consumers[0])


def _fill_of(
    name: str, by_name: dict[str, MlirNodeSchedule]
) -> MlirNodeSchedule | None:
    fill = by_name.get(f"{name}_0")
    return fill if fill is not None and is_fill_node(fill.node_name, by_name) else None

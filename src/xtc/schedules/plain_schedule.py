#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from __future__ import annotations

from typing_extensions import override
from dataclasses import dataclass, asdict, field
from pprint import pformat
from copy import deepcopy

from xtc.itf.schd.scheduler import DEFAULT_ROOT
from xtc.schedules.loop_names import make_loop_name, basename
from xtc.utils.pad import (
    PadStrategies,
    PadStrategiesArg,
    has_pad_partial_tiles,
    normalize_pad_strategies,
)


@dataclass(frozen=True)
class PlainNodeSchedule:
    node_name: str
    node_ident: str
    dims: list[str]
    loop_stamps: list[str]
    splits: dict[str, dict[str, int]]
    tiles: dict[str, dict[str, int]]
    permutation: dict[str, list[str]]
    vectorization: list[str]
    parallelization: list[str]
    unrolling: dict[str, int]
    packed_buffers: dict[str, list[tuple[int, str | None, bool]]]
    write_buffers: dict[str, list[str | None]]
    memory_mesh: dict[str, int]
    processor_mesh: dict[str, int]
    distribution: dict[str, str]
    distributed_buffers: dict[str, list[dict]]
    fused_producers: list[tuple[str, int]]
    fused_consumers: list[str]
    externals: dict[str, str]
    # Optional caller-provided vector sizes, keyed by vectorized axis name.
    # When an axis has a size, its dimension is vectorized with masking for
    # non-divisible extents; axes absent from this mapping are vectorized to
    # their (static) tile shape.
    vectorization_sizes: dict[str, int] = field(default_factory=dict)
    # Tiles inside padded local buffers (derived from ``pad`` buffers).
    padded_tiles: list[str] = field(default_factory=list)
    # Partial tiles are padded to the full tile (``pad_partial_tiles`` strategy).
    pad_partial_tiles: bool = False
    # Loops carrying a buffer that must be padded (``pad=True``).
    padded_buffers: list[str] = field(default_factory=list)
    # Explicit padding strategies of packed buffers: loop -> input idx -> strategies.
    pack_pad_strategies: dict[str, dict[int, PadStrategies]] = field(
        default_factory=dict
    )
    # Explicit padding strategies of write buffers: loop -> strategies.
    buffer_pad_strategies: dict[str, PadStrategies] = field(default_factory=dict)
    # Dequantized packed buffers: loop -> input indices.
    dequantized_buffers: dict[str, list[int]] = field(default_factory=dict)
    # True when the user called any scheduling primitive on this node.
    user_scheduled: bool = False
    # True when the meshes were explicitly defined on this node.
    mesh_defined: bool = False

    def index_of_dim(self, dim: str) -> int:
        return self.dims.index(basename(dim))

    def is_tile(self, loop_name: str) -> bool:
        for tiles in self.tiles.values():
            for tile in tiles:
                if loop_name == tile:
                    return True
        return False

    def is_base(self, loop_name: str) -> bool:
        return basename(loop_name) in self.dims

    def dim_of_tile(self, loop_name: str) -> str:
        # Base dimension
        bn = basename(loop_name)
        if bn in self.dims:
            return bn
        # Tiled dimension
        for dim, tiles in self.tiles.items():
            for tile in tiles:
                if bn == dim or loop_name == tile:
                    return basename(dim)
        assert False

    def size_of_tile(self, tile_name: str) -> int | None:
        for tiles in self.tiles.values():
            if tile_name in tiles:
                return tiles[tile_name]
        return None

    @override
    def __str__(self):
        return pformat(asdict(self), sort_dicts=False)

    def __post_init__(self):
        # TODO: for now keep legacy behavior which forces interchange
        # and empty tiling dict for the root_node
        if not self.tiles:
            for dim in self.dims:
                self.tiles[make_loop_name(DEFAULT_ROOT, dim)] = {}
        if not self.permutation:
            self.permutation[DEFAULT_ROOT] = []
            for dim in self.dims:
                self.permutation[DEFAULT_ROOT].extend(
                    [make_loop_name(DEFAULT_ROOT, dim)]
                    + list(self.tiles.get(make_loop_name(DEFAULT_ROOT, dim), {}))
                )


class PlainNodeScheduler:
    def __init__(
        self,
        node_name: str,
        node_ident: str,
        dims: list[str],
        loop_stamps: list[str] = [],
    ) -> None:
        self.node_name = node_name
        self.node_ident = node_ident
        self.dims = dims[:]
        self.loop_stamps = loop_stamps[:]
        self.splits: dict[str, dict[str, int]] = {}
        self.tiles: dict[str, dict[str, int]] = {}
        self.permutation: dict[str, list[str]] = {}
        self.vectorization: list[str] = []
        self.vectorization_sizes: dict[str, int] = {}
        self.parallelization: list[str] = []
        self.unrolling: dict[str, int] = {}
        self.packed_buffers: dict[str, list[tuple[int, str | None, bool]]] = {}
        self.write_buffers: dict[str, list[str | None]] = {}
        self.memory_mesh: dict[str, int] = {}
        self.processor_mesh: dict[str, int] = {}
        self.distribution: dict[str, str] = {}
        self.distributed_buffers: dict[str, list[dict]] = {}
        self.fused_producers: list[tuple[str, int]] = []
        self.fused_consumers: list[str] = []
        self.externals: dict[str, str] = {}
        self.padded_buffers: list[str] = []
        self.padded_input0: list[str] = []
        self.pack_pad_strategies: dict[str, dict[int, PadStrategies]] = {}
        self.buffer_pad_strategies: dict[str, PadStrategies] = {}
        self.dequantized_buffers: dict[str, list[int]] = {}
        self.user_scheduled: bool = False
        self.mesh_defined: bool = False

    def get_plain_schedule(self) -> PlainNodeSchedule:
        return PlainNodeSchedule(
            node_name=self.node_name,
            node_ident=self.node_ident,
            dims=deepcopy(self.dims),
            loop_stamps=deepcopy(self.loop_stamps),
            tiles=deepcopy(self.tiles),
            splits=deepcopy(self.splits),
            permutation=deepcopy(self.permutation),
            vectorization=deepcopy(self.vectorization),
            parallelization=deepcopy(self.parallelization),
            unrolling=deepcopy(self.unrolling),
            memory_mesh=deepcopy(self.memory_mesh),
            packed_buffers=deepcopy(self.packed_buffers),
            write_buffers=deepcopy(self.write_buffers),
            processor_mesh=deepcopy(self.processor_mesh),
            distribution=deepcopy(self.distribution),
            distributed_buffers=deepcopy(self.distributed_buffers),
            fused_producers=deepcopy(self.fused_producers),
            fused_consumers=deepcopy(self.fused_consumers),
            externals=deepcopy(self.externals),
            vectorization_sizes=deepcopy(self.vectorization_sizes),
            padded_tiles=self._padded_tiles(),
            pad_partial_tiles=self._pad_partial_tiles(),
            padded_buffers=deepcopy(self.padded_buffers),
            pack_pad_strategies=deepcopy(self.pack_pad_strategies),
            buffer_pad_strategies=deepcopy(self.buffer_pad_strategies),
            dequantized_buffers=deepcopy(self.dequantized_buffers),
            user_scheduled=self.user_scheduled,
            mesh_defined=self.mesh_defined,
        )

    @override
    def __str__(self) -> str:
        return str(self.get_plain_schedule())

    def _get_default_interchange(self, root: str) -> list[str]:
        ret = [make_loop_name(root, d) for d in self.dims]
        for tile_level in range(len(max(self.tiles.values(), key=len))):
            for _, v in self.tiles.items():
                if tile_level >= len(v):
                    continue
                dim_name = list(v.keys())[tile_level]
                ret.append(dim_name)
        return ret

    def set_dims(self, dims: list[str]) -> None:
        assert len(dims) == len(self.dims)
        self.dims = dims[:]

    def split(
        self, dim: str, segments: dict[str, int], root: str = DEFAULT_ROOT
    ) -> None:
        self.user_scheduled = True
        segments_renamed = {
            make_loop_name(root, key): val for key, val in segments.items()
        }
        self.splits[make_loop_name(root, dim)] = segments_renamed

    def tile(self, dim: str, tiles: dict[str, int], root: str = DEFAULT_ROOT):
        self.user_scheduled = True
        tile_root = make_loop_name(root, dim)
        for d, s in tiles.items():
            if tile_root not in self.tiles:
                self.tiles[tile_root] = {}
            tile_name = make_loop_name(root, d)
            self.tiles[tile_root][tile_name] = s

    def _pad_partial_tiles(self) -> bool:
        all_strategies = [
            s
            for by_input in self.pack_pad_strategies.values()
            for s in by_input.values()
        ] + list(self.buffer_pad_strategies.values())
        return any(has_pad_partial_tiles(s) for s in all_strategies)

    def _padded_tiles(self) -> list[str]:
        # A tile may exceed its outer tile or the problem extent when padded
        # buffers (input 0 and output) are at or outside its loop: the
        # zero-filled padding (``sdist.pad_shape``) extends the computation.
        order = [a for perm in self.permutation.values() for a in perm]
        padded: list[str] = []
        for tiles in self.tiles.values():
            for name in (n for n in order if n in tiles):
                pos = order.index(name)
                if all(
                    any(b in order and order.index(b) <= pos for b in loops)
                    for loops in (self.padded_input0, self.padded_buffers)
                ):
                    padded.append(name)
        return padded

    def interchange(self, permutation: list[str], root: str = DEFAULT_ROOT):
        self.user_scheduled = True
        self.permutation[root] = [make_loop_name(root, a) for a in permutation]

    def vectorize(
        self,
        axes: list[str] | dict[str, int | None],
        root: str = DEFAULT_ROOT,
    ):
        self.user_scheduled = True
        # A list is equivalent to a mapping with None (full) widths.
        widths = axes if isinstance(axes, dict) else {a: None for a in axes}
        for axis, width in widths.items():
            loop = make_loop_name(root, axis)
            self.vectorization.append(loop)
            # Only explicit widths are recorded; a None means full vectorization.
            if width is not None:
                self.vectorization_sizes[loop] = width

    def external_at(self, axis: str, symbol: str, root: str = DEFAULT_ROOT) -> None:
        assert symbol, "external symbol must not be empty"
        self.user_scheduled = True
        external_axis = make_loop_name(root, axis)
        self.externals[external_axis] = symbol

    def parallelize(self, axes: list[str], root: str = DEFAULT_ROOT):
        self.user_scheduled = True
        self.parallelization += [make_loop_name(root, a) for a in axes]

    def unroll(self, unrolls: dict[str, int], root: str = DEFAULT_ROOT):
        self.user_scheduled = True
        for dim, ufactor in unrolls.items():
            self.unrolling[make_loop_name(root, dim)] = ufactor

    def buffer_at(
        self,
        axis: str,
        mtype: str | None = None,
        root: str = DEFAULT_ROOT,
        pad: bool = False,
        pad_strategies: PadStrategiesArg = None,
    ) -> None:
        self.user_scheduled = True
        buffer_axis = make_loop_name(root, axis)
        if pad:
            self.padded_buffers.append(buffer_axis)
        strategies = normalize_pad_strategies(pad_strategies)
        if strategies is not None:
            self.buffer_pad_strategies[buffer_axis] = strategies
        if buffer_axis not in self.write_buffers:
            self.write_buffers[buffer_axis] = []
        self.write_buffers[buffer_axis].append(mtype)

    def pack_at(
        self,
        axis: str,
        input_idx: int,
        mtype: str | None = None,
        pad: bool = False,
        root: str = DEFAULT_ROOT,
        pad_strategies: PadStrategiesArg = None,
        dequantize: bool = False,
    ):
        self.user_scheduled = True
        pack_axis = make_loop_name(root, axis)
        if dequantize:
            self.dequantized_buffers.setdefault(pack_axis, []).append(input_idx)
        strategies = normalize_pad_strategies(pad_strategies)
        if strategies is not None:
            self.pack_pad_strategies.setdefault(pack_axis, {})[input_idx] = strategies
        if pack_axis not in self.packed_buffers:
            self.packed_buffers[pack_axis] = []
        self.packed_buffers[pack_axis].append((input_idx, mtype, pad))
        if pad and input_idx == 0:
            self.padded_input0.append(pack_axis)

    def define_memory_mesh(self, axes: dict[str, int]):
        assert len(self.memory_mesh) == 0, "Memory mesh has already been defined"
        self.memory_mesh = axes
        self.mesh_defined = True

    def define_processor_mesh(self, axes: dict[str, int]):
        assert len(self.processor_mesh) == 0, "Processor mesh has already been defined"
        assert self.memory_mesh, "Memory mesh has not been defined"
        assert len(self.memory_mesh) <= len(axes), (
            "Memory mesh must be a subset of the processor mesh"
        )
        for i, memory_size in enumerate(self.memory_mesh.values()):
            assert list(axes.values())[i] == memory_size, (
                "Memory mesh must be a subset of the processor mesh"
            )
        self.processor_mesh = axes
        self.mesh_defined = True

    def distribute(self, axis: str, processor_axis: str, root: str = DEFAULT_ROOT):
        self.user_scheduled = True
        assert self.processor_mesh, "Processor mesh has not been defined"
        assert processor_axis in self.processor_mesh or processor_axis == "*", (
            "Processor axis not found in processor mesh"
        )
        dist_axis = make_loop_name(root, axis)
        self.parallelization.append(dist_axis)
        self.distribution[dist_axis] = processor_axis

    def distributed_buffer_at(
        self,
        axis: str,
        input_idx: int,
        memory_axes: list[str],
        root: str = DEFAULT_ROOT,
    ):
        self.user_scheduled = True
        assert self.memory_mesh, "Memory mesh has not been defined"
        for ma in memory_axes:
            assert ma in self.memory_mesh or ma == "*", (
                "Memory axis not found in memory mesh"
            )
        dist_axis = make_loop_name(root, axis)
        self.distributed_buffers.setdefault(dist_axis, []).append(
            {
                "input_idx": input_idx,
                "memory_axes": memory_axes,
            }
        )

    def fuse_producer_at(
        self, axis: str, input_idx: int, root: str = DEFAULT_ROOT
    ) -> None:
        self.user_scheduled = True
        fuse_axis = make_loop_name(root, axis)
        self.fused_producers.append((fuse_axis, input_idx))

    def fuse_consumer_at(self, axis: str, root: str = DEFAULT_ROOT) -> None:
        self.user_scheduled = True
        fuse_axis = make_loop_name(root, axis)
        self.fused_consumers.append(fuse_axis)

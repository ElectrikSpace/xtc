#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from typing import Any, cast
from dataclasses import dataclass, field

from mlir.dialects import transform
from mlir.dialects.transform import (
    NamedSequenceOp,
    structured,
    vector,
    memref,
    get_parent_op,
)
from mlir.dialects.transform.structured import (
    TileUsingForallOp,
    TileUsingForOp,
    VectorizeOp,
)
from mlir.dialects.transform.structured import (
    structured_match,
    ApplyFoldUnitExtentDimsViaSlicesPatternsOp,
    MatchInterfaceEnum,
    FuseIntoContainingOp,
)
from mlir.dialects.transform.loop import loop_unroll
from mlir.dialects.transform import SplitHandleOp
from mlir.ir import (
    Location,
    InsertionPoint,
    UnitAttr,
    OpResult,
)
from mlir.passmanager import PassManager
from mlir.ir import Module

import xtc.backends.mlir.MlirBindingsExtensions as binding_extensions

# Import SDist if available
try:
    from mlir_sdist.dialects.transform import sdist as sdist_transform
except ImportError:
    sdist_transform = None
    pass

from xtc.schedules.loop_names import make_loop_name, parent_name, basename
from xtc.utils.ext_tools import transform_opts
from xtc.utils.pad import (
    PadStrategies,
    compute_padding,
    zero_multiple,
    has_pad_partial_tiles,
    needs_zero_fill,
    pad_divisible_by,
)

from .MlirFusion import FusionInfo, compute_fusions, is_fill_node
from .MlirProgram import RawMlirProgram
from .MlirScheduler import MlirSchedule, MlirNodeSchedule
from .MlirTarget import MlirTarget
from .MlirPackOperandShape import (
    abstract_extents_after_ancestor_tiles,
    operand_axis_names_for_input,
)

_VECTO_SEQ_NAME = "_vecto"
_SUPER_VECTORIZE_SEQ_NAME = "_super_vectorize"
_POST_BUFFERIZE_SEQ_NAME = "_post_bufferize"


@dataclass
class SchedulingState:
    all_loops: dict[str, OpResult]
    handle: OpResult
    prev_container: None | OpResult


@dataclass
class _FusedOp:
    """An op fused into the loops of a host node (memref path)."""

    schedule: MlirNodeSchedule
    # Loops of the host this op is fused into, from the outermost one
    prefix: list[str]
    # Host dim -> dim of this op
    dim_map: dict[str, str]
    insert_before: bool
    # Fusions of the own fill of this op into the loops of this op
    own_fusions: list["_FusedOp"] = field(default_factory=list)
    # Whether the schedule of this op applies right below its last prefix loop
    schedule_inner: bool = True


@dataclass
class SplitState:
    # Explicit, flattened split maps
    all_splits_by_loop: dict[str, int]
    # loop -> dim
    loop_dim_by_split: dict[str, str]
    # For each loop to split, store the next (todo) cutting point
    prev_split_size: dict[str, int]
    # For each loop to split, store the previous (done) cutting point
    next_split_size: dict[str, int]
    #
    root: str

    def __init__(self, splits: dict[str, dict[str, int]], root: str):
        self.all_splits_by_loop: dict[str, int] = {
            loop: cut
            for sub_splits in splits.values()
            for loop, cut in sub_splits.items()
            if parent_name(loop) == root
        }
        self.loop_dim_by_split: dict[str, str] = {
            loop: dim
            for dim, splits in splits.items()
            for loop in splits
            if parent_name(loop) == root
        }
        self.prev_split_size = {loop: 0 for loop in self.all_splits_by_loop}
        loops_to_split: list[str] = list(self.all_splits_by_loop)
        self.next_split_size: dict[str, int] = {
            loops_to_split[i]: self.all_splits_by_loop[loops_to_split[i + 1]]
            for i in range(len(loops_to_split) - 1)
        }
        self.root = root

    def chunk_size(self, loop_name: str) -> int:
        return self.next_split_size[loop_name] - self.prev_split_size[loop_name]

    def must_be_splitted(self, loop_name: str) -> bool:
        return loop_name in self.next_split_size

    def if_last_chunk(self, loop_name: str) -> bool:
        return loop_name in self.loop_dim_by_split and loop_name != self.root

    def move_forward(self, loop_name: str):
        offset = self.chunk_size(loop_name)
        self.prev_split_size[loop_name] += offset
        self.next_split_size[loop_name] += offset


class MlirProgramInsertTransformPass:
    def __init__(
        self,
        mlir_program: RawMlirProgram,
        target: MlirTarget,
        mlir_schedule: MlirSchedule | None = None,
        concluding_passes: list[str] = [],
        always_vectorize: bool = True,
        vectors_size: int | None = None,
        using_tensors: bool = False,
    ) -> None:
        self._mlir_program = mlir_program
        self._target = target
        self._mlir_schedule = mlir_schedule
        self._loc = Location.unknown(self._mlir_program.mlir_context)
        self._concluding_passes = concluding_passes
        self._always_vectorize = always_vectorize
        self._vectors_size = vectors_size
        self._using_tensors = using_tensors
        self._super_vectorize = self._vectors_size is not None
        self._vecto_sequence: NamedSequenceOp | None = None
        self._super_vectorize_sequence: NamedSequenceOp | None = None
        self._post_bufferize_sequence: NamedSequenceOp | None = None
        self._named_sequence: NamedSequenceOp | None = None
        self._nodes_schedules = (
            self._mlir_schedule.schedule_impl if self._mlir_schedule is not None else []
        )
        self._schedule_by_ident: dict[str, MlirNodeSchedule] = {}
        self._annotation_prefix = ""
        self._fusions: list[FusionInfo] = []

    def run(self) -> None:
        if self._mlir_schedule is None:
            return
        with (
            InsertionPoint(self._mlir_program.mlir_module.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            self._mlir_program.mlir_module.operation.attributes[
                "transform.with_named_sequence"
            ] = UnitAttr.get()

            self._vecto_sequence = NamedSequenceOp(
                _VECTO_SEQ_NAME,
                [transform.AnyOpType.get()],
                [],
                arg_attrs=[{"transform.consumed": UnitAttr.get()}],
            )
            if self._using_tensors:
                self._post_bufferize_sequence = NamedSequenceOp(
                    _POST_BUFFERIZE_SEQ_NAME,
                    [transform.AnyOpType.get()],
                    [],
                    arg_attrs=[{"transform.readonly": UnitAttr.get()}],
                )
                assert self._post_bufferize_sequence is not None
                with InsertionPoint(self._post_bufferize_sequence.body):
                    transform.YieldOp([])
            if self._super_vectorize:
                self._super_vectorize_sequence = NamedSequenceOp(
                    _SUPER_VECTORIZE_SEQ_NAME,
                    [transform.AnyOpType.get()],
                    [transform.AnyOpType.get()],
                    arg_attrs=[{"transform.consumed": UnitAttr.get()}],
                )
            self._named_sequence = NamedSequenceOp(
                "__transform_main",
                [transform.AnyOpType.get()],
                [],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )
        assert self._vecto_sequence is not None
        assert self._named_sequence is not None
        with (
            InsertionPoint.at_block_begin(self._vecto_sequence.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            VectorizeOp(self._vecto_sequence.bodyTarget)
            transform.YieldOp([])
        if self._super_vectorize:
            assert self._super_vectorize_sequence is not None
            assert self._vectors_size is not None
            with (
                InsertionPoint.at_block_begin(self._super_vectorize_sequence.body),
                self._mlir_program.mlir_context,
                self._loc,
            ):
                op_result = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    self._super_vectorize_sequence.bodyTarget,
                    pass_name="affine-super-vectorize",
                    options={"virtual-vector-size": self._vectors_size},
                )
                transform.YieldOp([op_result.result])
        with (
            InsertionPoint.at_block_begin(self._named_sequence.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            if len(self._nodes_schedules) > 0:
                self._implement()
            else:
                transform.YieldOp([])

    def _generate_scheduling(self) -> OpResult:
        assert self._named_sequence is not None
        handle = None

        unscheduled_handles: set[str | None] = set()
        fusions = self._compute_fusions()
        self._fusions = fusions
        fused_idents = {f.moved_ident for f in fusions}
        self._schedule_by_ident = {s.node_ident: s for s in self._nodes_schedules}
        if self._using_tensors:
            fused_producers = self._collect_fused_producers(unscheduled_handles)
        else:
            fused_producers = {}
        node_names = {s.node_name for s in self._nodes_schedules}

        # Meshes are graph-wide: create them once from the first schedule defining one
        for schedule in self._nodes_schedules:
            if schedule.memory_mesh or schedule.processor_mesh:
                self._create_sdist_meshes(schedule)
                break

        for schedule in self._nodes_schedules:
            if schedule.node_ident in unscheduled_handles:
                continue
            # Skip ops fused into the loops of their host
            if schedule.node_ident in fused_idents:
                continue
            # Skip linalg.fill
            if is_fill_node(schedule.node_name, node_names):
                continue
            handle = structured_match(
                results_=transform.AnyOpType.get(),
                target=self._named_sequence.bodyTarget,
                op_attrs={schedule.node_ident: UnitAttr.get()},
            )

            if schedule.permutation:
                scheduling_state = self._generate_node_scheduling(
                    schedule=schedule,
                    root=list(schedule.permutation)[0],
                    handle=handle,
                    producer_fuse_axes=fused_producers.get(schedule.node_ident),
                    fused_ops=self._fused_ops(schedule.node_ident, fusions),
                    fuse_container=self._named_sequence.bodyTarget,
                )
                if schedule.vectorization or self._always_vectorize:
                    self._post_vectorize(scheduling_state, schedule)
                handle = scheduling_state.handle

                if schedule.fused_consumers and self._using_tensors:
                    self._fuse_consumers_into_loops(
                        schedule, scheduling_state, unscheduled_handles
                    )

        assert handle, "At least 1 operation should have been processed"
        return handle

    def _compute_fusions(self) -> list[FusionInfo]:
        from .MlirGraphBackend import MlirGraphBackend

        if self._using_tensors or self._mlir_schedule is None:
            return []
        backend = getattr(self._mlir_schedule.scheduler, "backend", None)
        if not isinstance(backend, MlirGraphBackend):
            return []
        return compute_fusions(self._nodes_schedules, backend)

    def _create_sdist_meshes(self, schedule: MlirNodeSchedule) -> None:
        assert self._named_sequence is not None
        with (
            InsertionPoint.at_block_begin(self._named_sequence.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            if len(schedule.memory_mesh) > 0:
                mesh = [
                    {axis_name: axis_size}
                    for axis_name, axis_size in schedule.memory_mesh.items()
                ]
                assert sdist_transform is not None
                sdist_transform.SDistCreateMemoryMeshOp(
                    self._named_sequence.bodyTarget,
                    name="memory_mesh",
                    mesh=mesh,
                )
            if len(schedule.processor_mesh) > 0:
                mesh = [
                    {axis_name: axis_size}
                    for axis_name, axis_size in schedule.processor_mesh.items()
                ]
                assert sdist_transform is not None
                sdist_transform.SDistCreateProcessorMeshOp(
                    self._named_sequence.bodyTarget,
                    name="processor_mesh",
                    memory_mesh="memory_mesh",
                    mesh=mesh,
                )

    def _implement(self) -> None:
        assert self._named_sequence is not None
        with (
            InsertionPoint.at_block_begin(self._named_sequence.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            handle = self._generate_scheduling()
            if self._super_vectorize:
                handle = get_parent_op(
                    transform.AnyOpType.get(),
                    handle,
                    isolated_from_above=True,
                )
                handle = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    handle,
                    pass_name="convert-linalg-to-affine-loops",
                )
                handle = transform.IncludeOp(
                    results_=[transform.AnyOpType.get()],
                    target=_SUPER_VECTORIZE_SEQ_NAME,
                    failure_propagation_mode=2,
                    operands_=[handle],
                )

            for p in self._concluding_passes:
                handle = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(), handle, pass_name=p
                )
            transform.YieldOp([])

    def _generate_node_scheduling(
        self,
        schedule: MlirNodeSchedule,
        root: str,
        handle: OpResult,
        producer_fuse_axes: dict[str, list[str]] | None,
        fused_ops: list[_FusedOp] | None = None,
        fuse_container: OpResult | None = None,
    ) -> SchedulingState:
        sched_state = SchedulingState({}, handle, None)
        split_state = SplitState(schedule.splits, root)
        tiles_sizes_by_loops = self._generate_tiling_insns(schedule)
        permutation = schedule.permutation[root]
        if not permutation:
            return sched_state

        guarded = False
        # Materialize the loops
        for loop_name in permutation:
            # Manage the splits
            if split_state.must_be_splitted(loop_name):
                self._split_section(loop_name, split_state, sched_state, schedule)
                continue
            elif split_state.if_last_chunk(loop_name):
                self._recursive_scheduling(
                    schedule=schedule, root=loop_name, sched_state=sched_state
                )
                continue
            axis_split = split_state.loop_dim_by_split.get(root)
            if axis_split is not None and not (
                schedule.is_base(loop_name) or schedule.is_tile(loop_name)
            ):
                loop_name = make_loop_name(root, axis_split)
            # Bufferization
            if loop_name in schedule.packed_buffers.keys():
                self._pack_buffer(
                    loop_name=loop_name,
                    schedule=schedule,
                    sched_state=sched_state,
                    root=root,
                    tiles_sizes_by_loops=tiles_sizes_by_loops,
                )
            if loop_name in schedule.read_rotates:
                self._read_rotate(
                    loop_name=loop_name,
                    schedule=schedule,
                    sched_state=sched_state,
                )
            if loop_name in schedule.write_buffers:
                self._write_buffer(
                    loop_name=loop_name,
                    schedule=schedule,
                    sched_state=sched_state,
                    root=root,
                    tiles_sizes_by_loops=tiles_sizes_by_loops,
                )

            # Manage the strip-mining
            if loop_name in schedule.vectorization:
                self._distribute_buffers_if_any(loop_name, schedule, sched_state)
                self._guard_partial_tiles(sched_state, schedule)
                guarded = True
                self._vectorize(sched_state, self._vector_sizes_for(schedule))
                break
            elif loop_name in tiles_sizes_by_loops:
                self._strip_mine(
                    loop_name=loop_name,
                    tiling_vector=tiles_sizes_by_loops[loop_name],
                    schedule=schedule,
                    sched_state=sched_state,
                )
                fused_here = [op for op in fused_ops or [] if loop_name in op.prefix]
                if fused_here:
                    assert fuse_container is not None
                    self._fuse_siblings_into_loop(
                        loop_name,
                        tiles_sizes_by_loops[loop_name],
                        fused_ops or [],
                        schedule,
                        sched_state,
                        fuse_container,
                    )
                if loop_name in schedule.distribution:
                    self._distribute_loop(loop_name, schedule, sched_state)
                    if fused_here:
                        # The distribute op returns the first op of the body
                        self._rematch_host(schedule, sched_state, loop_name)
                if fused_here:
                    self._contract_intermediates(loop_name, schedule, sched_state)
                for op in fused_here:
                    if op.prefix[-1] == loop_name:
                        self._schedule_fused_inner(op, loop_name, sched_state)
                # Distributed buffers go inside the loop, after it is materialized
                self._distribute_buffers_if_any(loop_name, schedule, sched_state)
            else:
                self._distribute_buffers_if_any(loop_name, schedule, sched_state)
            # Fuse the producers
            if producer_fuse_axes and loop_name in producer_fuse_axes:
                self._fuse_producers_into_loop(
                    loop_name, producer_fuse_axes, schedule, sched_state
                )

        if not guarded:
            self._guard_partial_tiles(sched_state, schedule)

        # For now on, the focus is on the outermost loop
        if sched_state.all_loops:
            sched_state.handle = next(iter(sched_state.all_loops.values()))

        # Unrolling
        if schedule.unrolling:
            self._unroll(permutation, schedule, sched_state)

        return sched_state

    def _fuse_consumers_into_loops(
        self,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
        unscheduled_handles: set[str | None],
    ):
        xtc_transform = binding_extensions.module("mlir.xtc_transform")
        if xtc_transform is None:
            raise ImportError(
                "mlir.xtc_transform module not installed, required for FuseConsumerOp"
            )
        assert self._named_sequence is not None
        assert len(schedule.fused_consumers) == 1

        fuse_root = parent_name(schedule.fused_consumers[0])
        fuse_axis = schedule.fused_consumers[0]
        # derive handle of consumer
        consumer_handles = find_consumer_handles(
            self._mlir_program.mlir_module, schedule.node_ident
        )
        if not consumer_handles:
            return
        consumer_id = consumer_handles[0]
        unscheduled_handles.add(consumer_id)
        # fuse consumer into all loops until the fuse axis
        fuse_loops = []
        for loop_dim in schedule.permutation[fuse_root]:
            transform_result = sched_state.all_loops[loop_dim]
            fuse_loops.append(transform_result)
            if loop_dim == fuse_axis:
                break
        consumer_handle = structured_match(
            results_=transform.AnyOpType.get(),
            target=self._named_sequence.bodyTarget,
            op_attrs={consumer_id: UnitAttr.get()},
        )
        op = xtc_transform.FuseConsumerOp(consumer_handle, fuse_loops)
        # re-annotate the loops that were touched by the fusion
        for i, loop_dim in enumerate(schedule.permutation[fuse_root]):
            sched_state.all_loops[loop_dim] = op.new_loops[i]
            transform.AnnotateOp(op.new_loops[i], loop_dim)
            if loop_dim == fuse_axis:
                break

    def _rematch_host(
        self, schedule: MlirNodeSchedule, sched_state: SchedulingState, loop_name: str
    ) -> None:
        sched_state.handle = structured_match(
            results_=transform.AnyOpType.get(),
            target=sched_state.all_loops[loop_name],
            op_attrs={schedule.node_ident: UnitAttr.get()},
        )

    def _fused_ops(self, host_ident: str, fusions: list[FusionInfo]) -> list[_FusedOp]:
        """Ops fused into the loops of a host, in the order of the fusion calls.

        Each call either prepends (producers, fills) or appends (consumers) to the
        body of the loop. A node moved with its own fill gets the fill moved right
        before it, then fused into the loops of the node.
        """
        by_ident = self._schedule_by_ident
        own_fill = {f.host_ident: f for f in fusions if f.is_fill}

        def moved_ops(info: FusionInfo) -> list[_FusedOp]:
            before = info.position == "before"
            op = _FusedOp(
                by_ident[info.moved_ident], info.prefix_loops, info.dim_map, before
            )
            fill_info = own_fill.get(info.moved_ident)
            if fill_info is None:
                return [op]
            fill = _FusedOp(
                by_ident[fill_info.moved_ident],
                info.prefix_loops,
                dict(info.dim_map),
                before,
                schedule_inner=False,
            )
            op.own_fusions.append(
                _FusedOp(
                    by_ident[fill_info.moved_ident],
                    fill_info.prefix_loops,
                    fill_info.dim_map,
                    True,
                )
            )
            return [op, fill] if before else [fill, op]

        host_infos = [f for f in fusions if f.host_ident == host_ident]
        ops: list[_FusedOp] = []
        for info in host_infos:
            if info.is_fill:
                ops.append(
                    _FusedOp(
                        by_ident[info.moved_ident],
                        info.prefix_loops,
                        info.dim_map,
                        True,
                    )
                )
            else:
                ops += moved_ops(info)
        # Fuse the nearest ops first, in the order of the program: the loops to merge
        # must be adjacent. The body ends up in program order.
        order = {s.node_ident: i for i, s in enumerate(self._nodes_schedules)}
        before = sorted(
            (op for op in ops if op.insert_before),
            key=lambda op: -order[op.schedule.node_ident],
        )
        after = sorted(
            (op for op in ops if not op.insert_before),
            key=lambda op: order[op.schedule.node_ident],
        )
        return before + after

    def _contract_intermediates(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ) -> None:
        """Shrink the intermediate buffers of the fusions ending at this loop.

        Done once the loop holds all the fused ops, before any of them is tiled
        further or vectorized: the buffer then only holds the sub-tile of the
        iteration, in the local memory of the target when it has one.
        """
        assert sdist_transform is not None
        local = self._target.name() == "mppa"
        for info in self._fusions:
            if (
                info.host_ident != schedule.node_ident
                or not info.contract
                or info.prefix_loops[-1] != loop_name
            ):
                continue
            assert info.consumer_ident is not None
            consumer = structured_match(
                results_=transform.AnyOpType.get(),
                target=sched_state.all_loops[loop_name],
                op_attrs={info.consumer_ident: UnitAttr.get()},
            )
            sdist_transform.SDistContractBufferOp(
                consumer,
                info.consumer_operand,
                sched_state.all_loops[loop_name],
                local=local,
            )

    def _annotate(self, loop: OpResult, loop_name: str) -> None:
        transform.AnnotateOp(loop, f"{self._annotation_prefix}{loop_name}")

    def _schedule_fused_inner(
        self, op: _FusedOp, loop_name: str, sched_state: SchedulingState
    ) -> None:
        """Schedule the loops of a fused op below its last prefix loop."""
        schedule = op.schedule
        if not op.schedule_inner or not schedule.user_scheduled:
            return
        container = sched_state.all_loops[loop_name]
        handle = structured_match(
            results_=transform.AnyOpType.get(),
            target=container,
            op_attrs={schedule.node_ident: UnitAttr.get()},
        )
        saved_prefix = self._annotation_prefix
        # Loop names of the fused op must not collide with the ones of the host
        self._annotation_prefix = f"{schedule.node_name}/"
        try:
            state = self._generate_node_scheduling(
                schedule,
                list(schedule.permutation)[0],
                handle,
                None,
                fused_ops=op.own_fusions,
                fuse_container=container,
            )
            if schedule.vectorization or self._always_vectorize:
                self._post_vectorize(state, schedule)
        finally:
            self._annotation_prefix = saved_prefix

    def _fuse_siblings_into_loop(
        self,
        loop_name: str,
        host_vector: list[int],
        fused_ops: list[_FusedOp],
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
        base_container: OpResult,
    ) -> None:
        """Tile the fused ops like the host loop and fuse the resulting loops."""
        assert sdist_transform is not None
        (host_idx,) = [i for i, size in enumerate(host_vector) if size]
        host_dim = schedule.dims[host_idx]
        step = host_vector[host_idx]
        for fused in fused_ops:
            if loop_name not in fused.prefix:
                continue
            fused_sched = fused.schedule
            level = fused.prefix.index(loop_name)
            container = (
                base_container
                if level == 0
                else sched_state.all_loops[fused.prefix[level - 1]]
            )
            vector = [0] * len(fused_sched.dims)
            vector[fused_sched.dims.index(fused.dim_map[host_dim])] = step
            op_handle = structured_match(
                results_=transform.AnyOpType.get(),
                target=container,
                op_attrs={fused_sched.node_ident: UnitAttr.get()},
            )
            if loop_name in schedule.parallelization:
                tiling = TileUsingForallOp(op_handle, tile_sizes=vector)
            else:
                tiling = TileUsingForOp(op_handle, sizes=vector)
            fuse = sdist_transform.SDistFuseSiblingLoopOp(
                tiling.results[-1],
                sched_state.all_loops[loop_name],
                insert_before=fused.insert_before,
            )
            sched_state.all_loops[loop_name] = fuse.results[0]
            self._annotate(fuse.results[0], loop_name)
        self._rematch_host(schedule, sched_state, loop_name)

    def _fuse_producers_into_loop(
        self,
        loop_name: str,
        fuse_axes: dict[str, list[str]],
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        assert self._named_sequence is not None
        target_container = sched_state.prev_container

        fuse_op_names = fuse_axes[loop_name]
        for fuse_op_name in fuse_op_names:
            if not target_container:
                target_container = self._named_sequence.bodyTarget
            # search for the producer in the parent or in the previous loop
            prod_handle = structured_match(
                results_=transform.AnyOpType.get(),
                target=target_container,
                op_attrs={fuse_op_name: UnitAttr.get()},
            )
            handle, new_loop = FuseIntoContainingOp(
                prod_handle,
                sched_state.all_loops[loop_name],
            ).results
            # rematch the scheduled op
            new_handle = structured_match(
                results_=transform.AnyOpType.get(),
                target=target_container,
                op_attrs={schedule.node_ident: UnitAttr.get()},
            )
            sched_state.handle = new_handle
            sched_state.all_loops[loop_name] = new_loop
            sched_state.prev_container = new_loop

    def _generate_tiling_insns(
        self, schedule: MlirNodeSchedule
    ) -> dict[str, list[int]]:
        tiles_sizes_by_loops: dict[str, list[int]] = {}
        split_state = SplitState(schedule.splits, "")
        candidate_state_of_tiling: dict[str, int] = {dim: 1 for dim in schedule.dims}
        previous_root = ""
        for loc_root, permutation in reversed(schedule.permutation.items()):
            # Carry tiling state up to an ancestor root, but reset it when jumping
            # to an unrelated subtree so sibling roots don't leak tile steps.
            if not previous_root.startswith(make_loop_name(loc_root, "")):
                candidate_state_of_tiling = {dim: 1 for dim in schedule.dims}
            for loop in reversed(permutation):
                # The loop needs to be base or tile
                if not (schedule.is_tile(loop) or schedule.is_base(loop)):
                    axis_split = split_state.loop_dim_by_split.get(loc_root)
                    if axis_split is not None:
                        loop = make_loop_name(loc_root, axis_split)
                    else:
                        continue

                # Fetch the dimension knowledge
                dim_of_loop = schedule.dim_of_tile(loop)
                index_of_dim = schedule.index_of_dim(dim_of_loop)

                # Build the strip size
                size_of_tile = schedule.size_of_tile(loop)
                strip_size = candidate_state_of_tiling[dim_of_loop]
                if schedule.is_tile(loop):
                    assert size_of_tile
                    candidate_state_of_tiling[dim_of_loop] = size_of_tile

                # Build the tiling instruction vector
                tiling_vector = [0] * len(schedule.dims)
                tiling_vector[index_of_dim] = strip_size
                tiles_sizes_by_loops[loop] = tiling_vector

            previous_root = loc_root

        return tiles_sizes_by_loops

    def _split_section(
        self,
        loop_name: str,
        split_state: SplitState,
        sched_state: SchedulingState,
        schedule: MlirNodeSchedule,
    ):
        dim_to_split = split_state.loop_dim_by_split[loop_name]
        split_handle = structured.SplitOp(
            target=sched_state.handle,
            dimension=schedule.dims.index(basename(dim_to_split)),
            chunk_sizes=split_state.chunk_size(loop_name),
        )
        split_command = SplitHandleOp(
            results_=[transform.AnyOpType.get(), transform.AnyOpType.get()],
            handle=split_handle,
            fail_on_payload_too_small=False,
        )
        sched_state.handle = split_command.results[0]
        self._recursive_scheduling(
            schedule=schedule, root=loop_name, sched_state=sched_state
        )
        sched_state.handle = split_command.results[1]
        split_state.move_forward(loop_name)

    def _recursive_scheduling(
        self, schedule: MlirNodeSchedule, root: str, sched_state: SchedulingState
    ):
        inner_sched_state = self._generate_node_scheduling(
            schedule=schedule,
            root=root,
            handle=sched_state.handle,
            producer_fuse_axes=None,
        )
        sched_state.all_loops.update(inner_sched_state.all_loops)
        sched_state.handle = inner_sched_state.handle

    def _strip_mine(
        self,
        loop_name: str,
        tiling_vector: list[int],
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ) -> OpResult:
        if loop_name in schedule.parallelization:
            tiling_command = TileUsingForallOp(
                sched_state.handle, tile_sizes=tiling_vector
            )
        else:
            tiling_command = TileUsingForOp(sched_state.handle, sizes=tiling_vector)
        # Extract the results
        sched_state.handle = tiling_command.results[0]
        assert len(tiling_command.results) == 2
        new_loop = tiling_command.results[-1]
        sched_state.all_loops[loop_name] = new_loop
        # Annotate the resulting loop if successfully generated
        self._annotate(new_loop, loop_name)

        return new_loop

    def _guard_partial_tiles(
        self, sched_state: SchedulingState, schedule: MlirNodeSchedule
    ) -> None:
        # Guard the tiled op against padded iterations (no-op without padded tiles)
        if "sdist" not in self._mlir_program.mlir_extensions:
            return
        if not schedule.pad_partial_tiles:
            return
        assert sdist_transform is not None
        guard = sdist_transform.SDistGuardPartialTileOp(sched_state.handle)
        sched_state.handle = guard.results[0]

    def _vector_sizes_for(self, schedule: MlirNodeSchedule) -> list[int] | None:
        # Translate the per-axis vector widths into the per-iteration-dim list
        # expected by `transform.structured.vectorize`. When no axis carries an
        # explicit width every vectorized axis is "full", which maps to a
        # size-less vectorize (None) that lets MLIR pick the tile shape.
        if not schedule.vectorization_sizes:
            return None
        # Otherwise the list must be full rank with strictly positive sizes:
        # non-vectorized dims stay scalar (width 1), an axis with an explicit
        # width gets it (masked when its extent is not a multiple), and a "full"
        # axis in the same call falls back to its tile size.
        sizes = [1] * len(schedule.dims)
        for axis in schedule.vectorization:
            width = schedule.vectorization_sizes.get(axis)
            if width is None:
                width = schedule.size_of_tile(axis)
                assert width is not None, (
                    f"cannot infer a full vector width for '{axis}'"
                )
            sizes[schedule.index_of_dim(schedule.dim_of_tile(axis))] = width
        return sizes

    def _vectorize(
        self, sched_state: SchedulingState, vector_sizes: list[int] | None = None
    ):
        if self._vectors_size is not None:
            return
        assert self._named_sequence is not None

        if self._using_tensors:
            parent_op = get_parent_op(
                transform.AnyOpType.get(),
                sched_state.handle,
            )
            with InsertionPoint(transform.ApplyPatternsOp(parent_op).patterns):
                ApplyFoldUnitExtentDimsViaSlicesPatternsOp()
            sched_state.handle = structured_match(
                results_=transform.AnyOpType.get(),
                target=parent_op,
                interface=MatchInterfaceEnum.LinalgOp,
            )

        if self._target.has_custom_vectorize():
            self._target.apply_custom_vectorize(sched_state.handle)
        elif vector_sizes is not None:
            # Caller-provided sizes -> vectorize with masking for non-divisible
            # dims.
            VectorizeOp(sched_state.handle, vector_sizes=vector_sizes)
        else:
            transform.IncludeOp(
                results_=[],
                target=_VECTO_SEQ_NAME,
                failure_propagation_mode=2,
                operands_=[sched_state.handle],
            )

    def _post_vectorize(self, sched_state: SchedulingState, schedule: MlirNodeSchedule):
        if self._vectors_size is not None:
            return
        parent_op = get_parent_op(
            transform.AnyOpType.get(),
            sched_state.handle,
            isolated_from_above=True,
        )
        with InsertionPoint(transform.ApplyPatternsOp(parent_op).patterns):
            vector.ApplyVectorReductionToContractPatternsOp()
            vector.ApplyTransferPermutationPatternsOp()

        # the remaining patterns must be applied post-bufferization to work properly
        if not self._post_bufferize_sequence:
            with InsertionPoint(transform.ApplyPatternsOp(parent_op).patterns):
                vector.ApplyLowerOuterProductPatternsOp()
                vector.ApplyLowerContractionPatternsOp()
        else:
            func_name = self._mlir_program.mlir_module.body.operations[0].attributes[
                "sym_name"
            ]
            with (
                InsertionPoint.at_block_begin(self._post_bufferize_sequence.body),
                self._mlir_program.mlir_context,
                self._loc,
            ):
                handle = structured_match(
                    results_=transform.AnyOpType.get(),
                    target=self._post_bufferize_sequence.bodyTarget,
                    op_attrs={"sym_name": func_name},
                )
                with InsertionPoint(transform.ApplyPatternsOp(handle).patterns):
                    vector.ApplyLowerOuterProductPatternsOp()
                    vector.ApplyLowerContractionPatternsOp()

    def _unroll(
        self,
        permutation: list[str],
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        # TODO: LLVM metadata instead of transform unroll may
        # ultimately put less pressure on opt/llc front-end
        # https://llvm.org/docs/LangRef.html#llvm-loop
        for dim_name in reversed(permutation):
            if (
                dim_name in schedule.unrolling
                and dim_name not in schedule.vectorization
            ):
                assert self._named_sequence is not None
                loop_unroll(
                    sched_state.all_loops[dim_name], schedule.unrolling[dim_name]
                )

    def _distribute_loop(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        assert sdist_transform is not None
        distribute_command = sdist_transform.SDistDistributeLoopOp(
            target=sched_state.all_loops[loop_name],
            mesh="processor_mesh",
            axis=schedule.distribution[loop_name],
        )
        assert len(distribute_command.results) == 2
        new_loop = distribute_command.results[0]
        sched_state.all_loops[loop_name] = new_loop
        sched_state.handle = distribute_command.results[1]
        # Annotate the resulting loop if successfully generated
        self._annotate(new_loop, loop_name)

    def _distribute_buffers_if_any(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        if loop_name in schedule.distributed_buffers:
            self._distribute_buffers(loop_name, schedule, sched_state)

    def _distribute_buffers(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        # TODO multiple buffers
        assert sdist_transform is not None
        for dist_buffer in schedule.distributed_buffers[loop_name]:
            sdist_transform.SDistDistributeBufferAtOp(
                target=sched_state.handle,
                mesh="memory_mesh",
                input_idx=dist_buffer["input_idx"],
                axes=dist_buffer["memory_axes"],
            )

    def _innermost_tiles(self, schedule: MlirNodeSchedule) -> dict[str, int]:
        # Innermost tile size (in loop order) of each dimension.
        order = [a for perm in schedule.permutation.values() for a in perm]
        inner_by_dim: dict[str, int] = {}
        for dim in schedule.dims:
            inner = 1
            best = -1
            for root, dim_tiles in schedule.tiles.items():
                if basename(root) != dim:
                    continue
                for name, size in dim_tiles.items():
                    pos = order.index(name) if name in order else -1
                    if pos > best:
                        best, inner = pos, size
            inner_by_dim[dim] = inner
        return inner_by_dim

    def _buffer_padding(
        self,
        schedule: MlirNodeSchedule,
        operand_idx: int,
        strategies: PadStrategies | None,
        *,
        root: str,
        buffer_loop: str,
        tiles_sizes_by_loops: dict[str, list[int]],
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        """
        Returns ``(window, fill, alloc, multiples)`` per operand dimension of a padded
        local buffer. ``fill`` is the zero-filled (computed) extent and
        ``alloc`` the allocated extent, ``multiples`` the multiple the (possibly
        dynamic) window is zero filled to. Strategies follow the schedule dim
        order; without strategies the buffer is zero filled up to a multiple
        of the innermost tile of each dimension.
        """
        from .MlirGraphBackend import MlirGraphBackend
        from .MlirNodeBackend import MlirNodeBackend

        assert self._mlir_schedule is not None
        graph_backend = cast(MlirGraphBackend, self._mlir_schedule.scheduler.backend)
        node_backend = cast(MlirNodeBackend, graph_backend.nodes[schedule.node_name])
        axes = operand_axis_names_for_input(node_backend, schedule.dims, operand_idx)
        assert axes is not None, "padding needs the operand axes"
        buffer_dims = [d for d in schedule.dims if d in axes]
        if strategies is None:
            inner = self._innermost_tiles(schedule)
            strategies = [
                [pad_divisible_by(inner[dim], zero=True)] for dim in buffer_dims
            ]
        assert len(strategies) == len(buffer_dims), (
            f"expected {len(buffer_dims)} padding strategies for dimensions "
            f"{buffer_dims}, got {len(strategies)}"
        )
        extents = abstract_extents_after_ancestor_tiles(
            schedule,
            root=root,
            pack_loop=buffer_loop,
            tiles_sizes_by_loops=tiles_sizes_by_loops,
            node_backend=node_backend,
        )
        padding = {
            dim: compute_padding(extents[dim], constraints)
            for dim, constraints in zip(buffer_dims, strategies)
        }
        window = [extents[ax] for ax in axes]
        fill = [padding[ax][0] for ax in axes]
        alloc = [padding[ax][1] for ax in axes]
        multiples = [
            zero_multiple(dict(zip(buffer_dims, strategies))[ax]) for ax in axes
        ]
        return window, fill, alloc, multiples

    def _dequantize_method(self, schedule: MlirNodeSchedule, operand_idx: int) -> str:
        from .MlirGraphBackend import MlirGraphBackend
        from .MlirNodeBackend import MlirNodeBackend
        from .MlirQuantizedType import QuantizedType

        assert self._mlir_schedule is not None
        graph_backend = cast(MlirGraphBackend, self._mlir_schedule.scheduler.backend)
        node_backend = cast(MlirNodeBackend, graph_backend.nodes[schedule.node_name])
        elt_type = cast(Any, node_backend.source_op.operands[operand_idx].type)
        elt_type = elt_type.get_element_type()
        assert isinstance(elt_type, QuantizedType), (
            f"dequantize requires a quantized operand, got operand {operand_idx}"
        )
        return elt_type.method.data

    def _is_view_on_local_partition(
        self,
        schedule: MlirNodeSchedule,
        operand_idx: int,
        *,
        root: str,
        buffer_loop: str,
        tiles_sizes_by_loops: dict[str, list[int]],
    ) -> bool:
        from .MlirGraphBackend import MlirGraphBackend
        from .MlirNodeBackend import MlirNodeBackend
        from .MlirLocalPartitionView import (
            is_view_on_local_partition,
            operand_distribution,
        )

        assert self._mlir_schedule is not None
        graph_backend = cast(MlirGraphBackend, self._mlir_schedule.scheduler.backend)
        node_backend = cast(MlirNodeBackend, graph_backend.nodes[schedule.node_name])
        return is_view_on_local_partition(
            schedule,
            root=root,
            buffer_loop=buffer_loop,
            operand_idx=operand_idx,
            tiles_sizes_by_loops=tiles_sizes_by_loops,
            node_backend=node_backend,
            distribution=operand_distribution(graph_backend, node_backend, operand_idx),
            memory_mesh=schedule.memory_mesh,
        )

    def _local_buffer(
        self,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
        operand_idx: int,
        pad: bool,
        strategies: PadStrategies | None,
        *,
        root: str,
        buffer_loop: str,
        tiles_sizes_by_loops: dict[str, list[int]],
        dequantize: bool = False,
    ) -> None:
        # The local buffer is allocated with the layout padding (strides only),
        # then the zero padding is filled and computed on.
        assert sdist_transform is not None
        window: list[int] = []
        fill: list[int] = []
        alloc: list[int] = []
        multiples: list[int] = []
        if pad:
            window, fill, alloc, multiples = self._buffer_padding(
                schedule,
                operand_idx,
                strategies,
                root=root,
                buffer_loop=buffer_loop,
                tiles_sizes_by_loops=tiles_sizes_by_loops,
            )
        sdist_transform.SDistLocalBufferAtOp(
            target=sched_state.handle,
            input_idx=operand_idx,
            pad=alloc if pad else None,
            dequantize=self._dequantize_method(schedule, operand_idx)
            if dequantize
            else None,
            view_on_local_partition=self._is_view_on_local_partition(
                schedule,
                operand_idx,
                root=root,
                buffer_loop=buffer_loop,
                tiles_sizes_by_loops=tiles_sizes_by_loops,
            ),
        )
        # With ``pad_partial_tiles``, the dynamic window is only zero filled up
        # to the multiple of the zero divisibility constraints: the rest of the
        # padding is not computed (the operands are guarded instead)
        partial = has_pad_partial_tiles(strategies)
        round_up = partial and any(m > 1 for m in multiples)
        partial_only = partial and fill == window and not round_up
        if pad and not partial_only and needs_zero_fill(strategies):
            # The window can be dynamic (partial last tile): always fill
            sdist_transform.SDistPadShapeOp(
                sched_state.handle,
                operand_idx,
                sizes=fill,
                value=0.0,
                multiples=multiples if round_up else None,
            )
        elif pad and has_pad_partial_tiles(strategies):
            sdist_transform.SDistPadShapeOp(sched_state.handle, operand_idx, sizes=fill)

    def _pack_buffer(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
        *,
        root: str,
        tiles_sizes_by_loops: dict[str, list[int]],
    ):
        with InsertionPoint(transform.ApplyPatternsOp(sched_state.handle).patterns):
            memref.ApplyFoldMemrefAliasOpsPatternsOp()
        if "sdist" not in self._mlir_program.mlir_extensions:
            return
        for input_idx, _, pad in schedule.packed_buffers[loop_name]:
            strategies = schedule.pack_pad_strategies.get(loop_name, {}).get(input_idx)
            self._local_buffer(
                schedule,
                sched_state,
                input_idx,
                pad,
                strategies,
                root=root,
                buffer_loop=loop_name,
                tiles_sizes_by_loops=tiles_sizes_by_loops,
                dequantize=input_idx in schedule.dequantized_buffers.get(loop_name, []),
            )

    def _read_rotate(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        assert sdist_transform is not None
        with InsertionPoint(transform.ApplyPatternsOp(sched_state.handle).patterns):
            memref.ApplyFoldMemrefAliasOpsPatternsOp()
        entries = schedule.read_rotates[loop_name]
        # The read_rotate must be directly nested in a systolic loop on its axis:
        # turn the surrounding (innermost materialized) loop into one.
        assert sched_state.all_loops, "read_rotate_at requires a surrounding loop"
        surrounding_name, surrounding_loop = list(sched_state.all_loops.items())[-1]
        systolic = sdist_transform.SDistSystolicLoopOp(
            target=surrounding_loop,
            mesh="memory_mesh",
            axis=entries[0]["axis"],
        )
        sched_state.all_loops[surrounding_name] = systolic.results[0]
        sched_state.handle = systolic.results[1]
        transform.AnnotateOp(systolic.results[0], surrounding_name)
        for entry in entries:
            sdist_transform.SDistReadRotateAtOp(
                target=sched_state.handle,
                input_idx=entry["input_idx"],
                axis=entry["axis"],
            )

    def _write_buffer(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
        *,
        root: str,
        tiles_sizes_by_loops: dict[str, list[int]],
    ):
        from .MlirGraphBackend import MlirGraphBackend
        from .MlirNodeBackend import MlirNodeBackend

        assert self._mlir_schedule is not None
        graph_backend = cast(MlirGraphBackend, self._mlir_schedule.scheduler.backend)
        node_backend = cast(MlirNodeBackend, graph_backend.nodes[schedule.node_name])
        output_idx = len(node_backend.np_inputs_spec())
        with InsertionPoint(transform.ApplyPatternsOp(sched_state.handle).patterns):
            memref.ApplyFoldMemrefAliasOpsPatternsOp()
        if "sdist" in self._mlir_program.mlir_extensions:
            self._local_buffer(
                schedule,
                sched_state,
                output_idx,
                loop_name in schedule.padded_buffers,
                schedule.buffer_pad_strategies.get(loop_name),
                root=root,
                buffer_loop=loop_name,
                tiles_sizes_by_loops=tiles_sizes_by_loops,
            )

    def _collect_fused_producers(self, unscheduled_handles: set[str | None]):
        # maps each fused containing op to the producer handles that must be
        # fused through each loop dimension to reach their target fusion depth.
        fused_producer_handles = {}

        for schedule in self._nodes_schedules:
            if schedule.fused_producers:
                prods = find_producer_handles(
                    self._mlir_program.mlir_module, schedule.node_ident
                )
                fuse_root = parent_name(schedule.fused_producers[0][0])
                unscheduled_handles.update(set(prods))
                op_axes = {idx: ax for ax, idx in schedule.fused_producers}

                fuse_destinations = {}
                for idx, prod_handle in enumerate(prods):
                    if not prod_handle:
                        continue
                    if idx in op_axes:
                        fuse_destinations[prod_handle] = op_axes[idx]
                # get outer dims to fuse, assumes fuse no splitting above loop dim
                dim_fuse_handles: dict[str, list[str]] = {}
                for fuse_handle, fuse_dest in fuse_destinations.items():
                    for dim in schedule.permutation[fuse_root]:
                        dim_fuse_handles.setdefault(dim, []).append(fuse_handle)
                        if dim == fuse_dest:
                            break
                fused_producer_handles[schedule.node_ident] = dim_fuse_handles

        return fused_producer_handles


def find_consumer_handles(module: Module, root_handle: str) -> list[str | None]:
    # returns the handles for each consumer op of the operation specified by root_handle
    consumer_handles: list[str | None] = []
    root_op = None
    for func_op in module.body.operations:
        for op in func_op.regions[0].blocks[0].operations:
            if root_handle in op.attributes:
                root_op = op
                break
        if root_op:
            break

    if not root_op:
        return consumer_handles

    for use in root_op.results[0].uses:
        consumer_op = use.owner
        for attr in consumer_op.attributes:
            if attr.startswith("__xtc_id_"):
                consumer_handles.append(attr)
    return consumer_handles


def find_producer_handles(module: Module, root_handle: str) -> list[str | None]:
    # returns the handles for each operand of the operation specified by root_handle
    producer_handles: list[str | None] = []
    root_op = None
    for func_op in module.body.operations:
        for op in func_op.regions[0].blocks[0].operations:
            if root_handle in op.attributes:
                root_op = op
                break
        if root_op:
            break

    if not root_op:
        return producer_handles
    for operand in root_op.operands:
        producer_op = operand.owner
        producer_handles.append(None)
        if producer_op and hasattr(producer_op, "attributes"):
            for attr in producer_op.attributes:
                if attr.startswith("__xtc_id_"):
                    producer_handles[-1] = attr
    return producer_handles


class MlirProgramApplyTransformPass:
    def __init__(
        self,
        mlir_program: RawMlirProgram,
        clean_all: bool = False,
        custom_sequence: None | str = None,
    ) -> None:
        self._mlir_program = mlir_program
        self._clean_all = clean_all
        self._custom_sequence = custom_sequence

    def run(self) -> None:
        transform_op = [op for op in self._mlir_program.mlir_module.body.operations][-1]
        transform = isinstance(transform_op, NamedSequenceOp)
        assert transform
        pm = PassManager(context=self._mlir_program.mlir_context)
        if self._custom_sequence:
            for opt in transform_opts:
                pm.add(f"{opt}{{entry-point={self._custom_sequence}}}")  # type: ignore
        else:
            for opt in transform_opts:
                pm.add(opt)  # type: ignore
        pm.run(self._mlir_program.mlir_module.operation)

        while True:
            transform_op = [
                op for op in self._mlir_program.mlir_module.body.operations
            ][-1]
            if isinstance(transform_op, NamedSequenceOp):
                transform_op.erase()
                if self._clean_all:
                    continue
            break


class MlirProgramApplyPasses:
    def __init__(
        self,
        mlir_program: RawMlirProgram,
    ) -> None:
        self._mlir_program = mlir_program

    def run(self, pass_names: list[str]) -> None:
        ctx = self._mlir_program.mlir_context
        pm = PassManager(context=ctx)
        for name in pass_names:
            pm.add(name)  # type: ignore # no attribute add
        pm.run(self._mlir_program.mlir_module.operation)


def apply_bufferization_passes(mlir_program: RawMlirProgram, mlir_install_dir: str):
    bufferize_options = [
        "bufferize-function-boundaries",
        "function-boundary-type-conversion=identity-layout-map",
        "buffer-alignment=256",
    ]

    MlirProgramApplyPasses(mlir_program).run(
        binding_extensions.passes(["func.func(reduce-extract-slices)"])
        + [
            "canonicalize",
            "cse",
            "eliminate-empty-tensors",  # causes ops to write directly to out buffer
            f"one-shot-bufferize{{{' '.join(bufferize_options)}}}",
            "drop-equivalent-buffer-results",
            "func.func(promote-buffers-to-stack)",
        ]
    )

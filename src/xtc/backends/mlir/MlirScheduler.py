#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
import warnings
from typing import TYPE_CHECKING, cast

from typing_extensions import override

from xtc.itf.schd.scheduler import DEFAULT_ROOT
from xtc.schedules.loop_nest import LoopNest
from xtc.utils.pad import PadStrategiesArg
from xtc.schedules.loop_nest_builder import LoopNestBuilder

from xdsl.dialects.builtin import MemRefType

import xtc.itf as itf
import xtc.backends.mlir as backend

from .MlirNodeScheduler import MlirNodeScheduler, MlirNodeSchedule
from xtc.schedules.loop_names import basename

if TYPE_CHECKING:
    from .MlirGraphBackend import MlirGraphBackend

from .MlirScheduleValidator import (
    validate_distributed_buffers,
    validate_fusions,
    validate_node_schedule,
)

__all__ = [
    "MlirScheduler",
    "MlirSchedule",
]


class MlirScheduler(itf.schd.Scheduler):
    def __init__(
        self,
        backend: "backend.MlirBackend",
        nodes_schedulers: list["MlirScheduler"] | None = None,
        nodes: list[str] | None = None,
        default_node: str | None = None,
    ) -> None:
        from .MlirGraphBackend import MlirGraphBackend
        from .MlirNodeBackend import MlirNodeBackend

        self._backend = backend
        # MLIR extensions
        self.mlir_extensions: dict[str, bool] = {}
        if isinstance(backend, MlirGraphBackend):
            if nodes_schedulers is None:
                if nodes is None:
                    self._nodes_schedulers = [
                        MlirScheduler(node_impl) for node_impl in backend.nodes.values()
                    ]
                else:
                    self._nodes_schedulers = [
                        MlirScheduler(backend.nodes[name]) for name in nodes
                    ]
            else:
                self._nodes_schedulers = nodes_schedulers

            # Take last node or find default_node
            if default_node is None:
                candidate_nodes = self._nodes_schedulers
            else:
                candidate_nodes = [
                    scheduler
                    for scheduler in self._nodes_schedulers
                    if scheduler._current_scheduler.node_name == default_node
                ]

            self._node_scheduler: MlirNodeScheduler | None = (
                candidate_nodes[-1]._current_scheduler
                if len(candidate_nodes) > 0
                else None
            )
        else:
            assert isinstance(backend, MlirNodeBackend)
            assert nodes_schedulers is None
            assert nodes is None
            assert default_node is None
            self._nodes_schedulers = [self]
            self._node_scheduler = MlirNodeScheduler(
                node_name=backend.payload_name,
                node_ident=backend.op_id_attribute,
                dims=list(backend.dims),
                loop_stamps=backend.loop_stamps,
                dim_sizes=backend.dim_sizes,
                reduction_dims=backend.reduction_dims,
                device=backend.device,
            )

        if any(
            sch._current_scheduler.mesh_from_device for sch in self._nodes_schedulers
        ):
            self._require_extension("sdist")

    @property
    def _default_node_name(self) -> str:
        return self._current_scheduler.node_name

    @property
    def _current_scheduler(self) -> MlirNodeScheduler:
        assert self._node_scheduler is not None
        return self._node_scheduler

    @property
    @override
    def backend(self) -> itf.back.Backend:
        return self._backend

    def _require_extension(self, extension: str, weak: bool = False):
        if (
            extension in self.mlir_extensions
            and self.mlir_extensions[extension] == True
        ):
            return
        self.mlir_extensions[extension] = weak

    def _require_extension_if_memref(self) -> None:
        # Memref fusion is lowered with an SDist transform op
        xdsl_type = getattr(self._backend, "xdsl_type", None)
        if xdsl_type is MemRefType:
            self._require_extension("sdist")

    def set_node(self, name: str) -> None:
        """Select the node targeted by the following scheduling primitives.

        The name is the one of an MLIR node of the graph, including the
        initializer nodes (e.g. ``matmul_0`` for the ``linalg.fill`` of ``matmul``).

        Raises:
            ValueError: If the backend is not a graph or the node is unknown.
        """
        from .MlirGraphBackend import MlirGraphBackend

        if not isinstance(self._backend, MlirGraphBackend):
            raise ValueError("set_node requires a scheduler built from a graph.")
        for node_scheduler in self._nodes_schedulers:
            if node_scheduler._current_scheduler.node_name == name:
                self._node_scheduler = node_scheduler._current_scheduler
                return
        known = [s._current_scheduler.node_name for s in self._nodes_schedulers]
        raise ValueError(f"Unknown node {name!r}, expected one of {known}.")

    @override
    def schedule(self) -> itf.schd.Schedule:
        """Build and validate each MLIR node schedule.

        Raises:
            ScheduleValidationError: If a tile or interchange is invalid.
        """
        from .MlirGraphBackend import MlirGraphBackend
        from .MlirNodeBackend import MlirNodeBackend

        if isinstance(self._backend, MlirGraphBackend):
            nodes_schedules = [
                scheduler._current_scheduler.get_node_schedule()
                for scheduler in self._nodes_schedulers
            ]
        else:
            assert isinstance(self._backend, MlirNodeBackend)
            nodes_schedules = [self._current_scheduler.get_node_schedule()]
        result = MlirSchedule(
            scheduler=self,
            nodes_schedules=nodes_schedules,
            mlir_extensions=self.mlir_extensions,
        )
        result.validate()
        return result

    @override
    def set_dims(self, dims: list[str]) -> None:
        self._current_scheduler.set_dims(dims)

    @override
    def split(
        self, dim: str, segments: dict[str, int], root: str = DEFAULT_ROOT
    ) -> None:
        self._current_scheduler.split(dim, segments, root=root)

    @override
    def tile(self, dim: str, tiles: dict[str, int], root: str = DEFAULT_ROOT) -> None:
        """Record tiles; known problem extents bound their sizes at validation."""
        self._current_scheduler.tile(dim, tiles, root=root)

    @override
    def interchange(self, permutation: list[str], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.interchange(permutation, root=root)

    @override
    def buffer_at(
        self,
        axis: str,
        mtype: str | None = None,
        root: str = DEFAULT_ROOT,
        pad: bool = False,
        pad_strategies: PadStrategiesArg = None,
    ) -> None:
        assert pad or not pad_strategies, "pad_strategies requires pad=True"
        # The current implementation exclusively rely on SDist, but upstream
        # transform dialect may be used for some cases.
        assert mtype is None or mtype == "global" or mtype == "local"
        if mtype is None or mtype == "global":
            self._require_extension("sdist", weak=True)
        else:
            self._require_extension("sdist")
        if pad:
            self._require_extension("sdist")
        self._current_scheduler.buffer_at(
            axis, mtype, root=root, pad=pad, pad_strategies=pad_strategies
        )

    @override
    def pack_at(
        self,
        axis: str,
        input_idx: int,
        mtype: str | None = None,
        pad: bool = False,
        root: str = DEFAULT_ROOT,
        pad_strategies: PadStrategiesArg = None,
        dequantize: bool = False,
    ) -> None:
        assert pad or not pad_strategies, "pad_strategies requires pad=True"
        # The current implementation exclusively rely on SDist, but upstream
        # transform dialect may be used for some cases.
        assert mtype is None or mtype == "global" or mtype == "local"
        if dequantize or mtype == "local":
            self._require_extension("sdist")
        else:
            self._require_extension("sdist", weak=True)
        self._current_scheduler.pack_at(
            axis,
            input_idx,
            mtype,
            pad,
            root=root,
            pad_strategies=pad_strategies,
            dequantize=dequantize,
        )

    @override
    def vectorize(
        self,
        axes: list[str] | dict[str, int | None],
        root: str = DEFAULT_ROOT,
    ) -> None:
        self._current_scheduler.vectorize(axes, root=root)

    @override
    def parallelize(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.parallelize(axes, root=root)

    @override
    def unroll(self, unrolls: dict[str, int], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.unroll(unrolls, root=root)

    @override
    def fuse_producer_at(
        self, axis: str, input_idx: int, root: str = DEFAULT_ROOT
    ) -> None:
        self._require_extension_if_memref()
        self._current_scheduler.fuse_producer_at(axis, input_idx, root=root)

    @override
    def fuse_consumer_at(self, axis: str, root: str = DEFAULT_ROOT) -> None:
        self._require_extension_if_memref()
        self._current_scheduler.fuse_consumer_at(axis, root=root)

    @override
    def define_memory_mesh(self, axes: dict[str, int]) -> None:
        """Deprecated: meshes are defined by the device options (e.g. MppaDevice)."""
        warnings.warn(
            "define_memory_mesh is deprecated: meshes are set from the device "
            "options at device creation",
            DeprecationWarning,
            stacklevel=2,
        )
        self._require_extension("sdist")
        self._current_scheduler.define_memory_mesh(axes)

    @override
    def define_processor_mesh(self, axes: dict[str, int]) -> None:
        """Deprecated: meshes are defined by the device options (e.g. MppaDevice)."""
        warnings.warn(
            "define_processor_mesh is deprecated: meshes are set from the device "
            "options at device creation",
            DeprecationWarning,
            stacklevel=2,
        )
        self._require_extension("sdist")
        self._current_scheduler.define_processor_mesh(axes)

    @override
    def distribute(
        self, axis: str, processor_axis: str, root: str = DEFAULT_ROOT
    ) -> None:
        self._require_extension("sdist")
        self._current_scheduler.distribute(axis, processor_axis, root=root)

    @override
    def distributed_buffer_at(
        self,
        axis: str,
        input_idx: int,
        memory_axes: list[str],
        root: str = DEFAULT_ROOT,
    ) -> None:
        self._require_extension("sdist")
        self._current_scheduler.distributed_buffer_at(
            axis, input_idx, memory_axes, root=root
        )

    @override
    def read_rotate_at(
        self,
        loop: str,
        input_idx: int,
        axis: str,
        root: str = DEFAULT_ROOT,
    ) -> None:
        self._require_extension("sdist")
        self._current_scheduler.read_rotate_at(loop, input_idx, axis, root=root)

    @override
    def get_loop_nest(self) -> LoopNest:
        node_schedule = self._current_scheduler.get_node_schedule()
        return LoopNestBuilder.from_plain_node_schedule(node_schedule)


class MlirSchedule(itf.schd.Schedule):
    def __init__(
        self,
        scheduler: MlirScheduler,
        nodes_schedules: list[MlirNodeSchedule],
        mlir_extensions: dict[str, bool],
    ) -> None:
        self._scheduler = scheduler
        self._nodes_schedules = nodes_schedules
        self._mlir_extensions = mlir_extensions

    @property
    def schedule_impl(self) -> list[MlirNodeSchedule]:
        return self._nodes_schedules

    def validate(self) -> None:
        """Validate all nodes before using this schedule for code generation."""
        from .MlirGraphBackend import MlirGraphBackend

        graph_backend = self._scheduler.backend
        for node_schedule in self._nodes_schedules:
            validate_node_schedule(node_schedule)
            validate_distributed_buffers(
                node_schedule,
                cast("MlirGraphBackend", graph_backend),
            )
        if isinstance(graph_backend, MlirGraphBackend):
            validate_fusions(self._nodes_schedules, graph_backend)

    @property
    @override
    def scheduler(self) -> itf.schd.Scheduler:
        return self._scheduler

    @property
    def mlir_extensions(self) -> dict[str, bool]:
        return self._mlir_extensions

    @override
    def __str__(self) -> str:
        return str(self._nodes_schedules)

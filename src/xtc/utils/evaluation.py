#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from typing import Any, Callable, cast
from xtc.itf.graph import Graph
import ctypes
import numpy as np
from xtc.utils.numpy import np_init
from xtc.runtimes.types.ndarray import NDArray
from xtc.graphs.xtc.graph import XTCGraph
from xtc.graphs.xtc.expr import XTCTensorExpr
from xtc.graphs.xtc.data import XTCTensor, XTCTensorType
from xtc.utils.cfunc import CFunc
from xtc.utils.smem import graph_smem_offsets
from xtc.itf.runtime.common import CommonRuntimeInterface
from xtc.runtimes.host.HostRuntime import HostRuntime

__all__: list[str] = []


def _graph_smem_offsets(graph: Graph) -> list[int | None]:
    # Same order as the arguments of the generated function
    assert isinstance(graph, XTCGraph)
    types = [*(graph.inputs_types or []), *(graph.outputs_types or [])]
    return graph_smem_offsets(cast(list[XTCTensorType], types))


def graph_np_inputs_spec(graph: Graph) -> Callable[[], list[dict[str, Any]]]:
    assert isinstance(graph, XTCGraph)
    assert all(
        [
            isinstance(node._expr, XTCTensorExpr) and node._expr.type.is_constant()
            for node in graph.inputs_nodes
        ]
    ), f"graph inputs are not tensors"

    def _graph_np_inputs_spec() -> list[dict[str, Any]]:
        inputs_types = [
            cast(XTCTensorExpr, node._expr).type for node in graph.inputs_nodes
        ]
        offsets = _graph_smem_offsets(graph)[: len(inputs_types)]
        return [
            {
                "shape": type.constant_shape,
                "dtype": type.constant_dtype,
                "device": type.device,
                "layout": type.layout,
                "memory": type.memory,
                "distribution": type.distribution,
                "smem_offset": offset,
            }
            for type, offset in zip(inputs_types, offsets)
        ]

    return _graph_np_inputs_spec


def graph_np_outputs_spec(graph: Graph) -> Callable[[], list[dict[str, Any]]]:
    assert isinstance(graph, XTCGraph)
    assert all([node._outputs_types is not None for node in graph.outputs_nodes]), (
        f"graph types were not forwarded"
    )

    def _graph_np_outputs_spec() -> list[dict[str, Any]]:
        offsets = _graph_smem_offsets(graph)[len(graph.inputs_types or []) :]
        return [
            {
                "shape": type.constant_shape,
                "dtype": type.constant_dtype,
                "device": type.device,
                "memory": type.memory,
                "distribution": type.distribution,
                "smem_offset": offset,
            }
            for type, offset in zip(
                [cast(list, node._outputs_types)[0] for node in graph.outputs_nodes],
                offsets,
            )
        ]

    return _graph_np_outputs_spec


def graph_reference_impl(graph: Graph) -> Callable[[], None]:
    def _graph_reference_impl(*args: Any) -> None:
        inputs = []
        for inp, inp_type in zip(args[: len(graph.inputs)], graph.inputs_types or []):
            # keep the graph type (e.g. broadcast dims) which raw arrays do not carry
            tensor = XTCTensor(inp)
            tensor._type = cast(XTCTensorType, inp_type)
            inputs.append(tensor)
        outputs = graph.forward(inputs)
        for idx, out in enumerate(args[len(graph.inputs) :]):
            out[:] = outputs[idx].numpy()

    return _graph_reference_impl


def ensure_ndarray_parameters(
    parameters: tuple[Any, Any] | None,
    np_inputs_spec: Callable[[], list[dict[str, Any]]] | None,
    np_outputs_spec: Callable[[], list[dict[str, Any]]] | None,
    init_zero: bool = False,
) -> tuple[list[NDArray], list[NDArray]]:
    if parameters is None:
        assert np_inputs_spec is not None
        assert np_outputs_spec is not None
        inputs_spec = np_inputs_spec()
        outputs_spec = np_outputs_spec()
        out_init = np.zeros if init_zero else np.empty
        inputs = [
            (
                np_init(
                    **{
                        k: v
                        for k, v in spec.items()
                        if k
                        not in (
                            "device",
                            "layout",
                            "memory",
                            "distribution",
                            "smem_offset",
                        )
                    }
                ),
                spec["device"] if "device" in spec else HostRuntime.get(),
                spec["layout"] if "layout" in spec else None,
                spec["memory"] if "memory" in spec else None,
                spec["distribution"] if "distribution" in spec else None,
                spec["smem_offset"] if "smem_offset" in spec else None,
            )
            for spec in inputs_spec
        ]
        outputs = [
            out_init(
                **{
                    k: v
                    for k, v in spec.items()
                    if k
                    not in ("device", "layout", "memory", "distribution", "smem_offset")
                }
            )
            for spec in outputs_spec
        ]
        return (
            [NDArray(*inp) for inp in inputs],
            [
                NDArray(
                    out,
                    runtime=spec["device"] if "device" in spec else HostRuntime.get(),
                    memory=spec["memory"] if "memory" in spec else None,
                    distribution=spec["distribution"]
                    if "distribution" in spec
                    else None,
                    smem_offset=spec["smem_offset"] if "smem_offset" in spec else None,
                )
                for out, spec in zip(outputs, outputs_spec)
            ],
        )

    inputs, outputs = parameters
    nd_inputs: list[NDArray] = [
        NDArray(inp) if isinstance(inp, np.ndarray) else cast(NDArray, inp)
        for inp in inputs
    ]
    nd_outputs: list[NDArray] = [
        NDArray(out) if isinstance(out, np.ndarray) else cast(NDArray, out)
        for out in outputs
    ]
    return (nd_inputs, nd_outputs)


def validate_outputs(
    func: Callable[[Any], Any],
    parameters: tuple[list[NDArray], list[NDArray]],
    reference_impl: Callable[[], None],
) -> tuple[list[float], int, str]:
    # Get the reference outputs
    assert reference_impl is not None
    ref_inputs = [inp.numpy() for inp in parameters[0]]
    ref_outputs = [np.empty(shape=out.shape, dtype=out.dtype) for out in parameters[1]]
    reference_impl(*ref_inputs, *ref_outputs)
    # Get the function outputs
    CFunc(func)(*parameters[0], *parameters[1])
    # Compare
    rtol = 5e-1 if ref_outputs[0].dtype == "float16" else 1e-5
    for out_ref, out in zip(ref_outputs, [out.numpy() for out in parameters[1]]):
        if not np.allclose(out_ref, out, rtol=rtol):
            for idx, (val_ref, val) in enumerate(zip(out_ref.flatten(), out.flatten())):
                if not np.isclose(val_ref, val, rtol=rtol):
                    print(f"Mismatch at element {idx}: expected {val_ref}, got {val}")
                    return ([], 1, "Error in validation: outputs differ")
            return ([], 1, "Error in validation: outputs differ")
    return ([], 0, "")


def evaluate_performance(
    func: Callable[[Any], Any],
    parameters: tuple[list[NDArray], list[NDArray]],
    pmu_counters: list[str],
    repeat: int,
    number: int,
    min_repeat_ms: int,
    runtime: CommonRuntimeInterface | Any,
) -> tuple[list[float], int, str]:
    # TODO migrate host runtime to CommonRuntimeInterface
    cfunc = CFunc(func)
    args_array = cfunc.get_ctypes_args([*parameters[0], *parameters[1]])
    values_num = 1
    if len(pmu_counters) > 0:
        values_num = len(pmu_counters)
        # FIXME check if the PMU counters are supported by the target
    results_array = (ctypes.c_double * (repeat * values_num))()
    if cfunc.abi == "tvm_ffi":
        runtime.evaluate_packed_perf(
            results_array,
            pmu_counters,
            repeat,
            number,
            min_repeat_ms,
            cfunc,
            args_array,
            len(args_array),
        )
        eval_results = [float(x) for x in results_array]
    else:
        assert cfunc.abi == "bare"
        eval_results = runtime.evaluate_perf(
            pmu_counters,
            repeat,
            number,
            min_repeat_ms,
            cfunc,
            args_array,
            len(args_array),
        )
    return (eval_results, 0, "")


def copy_outputs(
    parameters: tuple[list[NDArray], list[NDArray]],
    target_parameters: tuple[list[NDArray], list[NDArray]],
) -> None:
    _, outputs = target_parameters
    _, outputs_copy = parameters
    for out, out_copy in zip(outputs, outputs_copy):
        if isinstance(out, np.ndarray):
            out_copy.numpy(out=out)

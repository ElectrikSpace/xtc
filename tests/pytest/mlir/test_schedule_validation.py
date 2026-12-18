#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace
import traceback

import pytest

import xtc.graphs.xtc.op as O
from xtc.backends.mlir import Backend
from xtc.schedules import exceptions
from xtc.schedules.exceptions import ScheduleValidationError


def matmul_scheduler(i=512, j=512, k=512):
    a = O.tensor((i, k), "float32", name="A")
    b = O.tensor((k, j), "float32", name="B")
    with O.graph(name="matmul") as gb:
        O.matmul(a, b, name="C")
    impl = Backend(gb.graph)
    return impl, impl.get_scheduler()


def test_invalid_py_tile_order_is_rejected():
    _, sch = matmul_scheduler()
    sch.tile("i", {"i0": 512, "i1": 256})
    sch.tile("j", {"j0": 128, "j1": 256})
    sch.interchange(["i", "j", "j0", "i0", "i1", "j1", "k"])

    with pytest.raises(
        ScheduleValidationError,
        match=r"Inner tile \./j1 \(256\) exceeds outer tile \./j0 \(128\)",
    ):
        sch.schedule()


@pytest.mark.parametrize("inner", [64, 128])
def test_valid_tile_order_and_default_interchange(inner):
    _, sch = matmul_scheduler()
    sch.tile("j", {"j0": 128, "j1": inner})
    assert sch.schedule().schedule_impl[-1].permutation["."] == [
        "./i",
        "./j",
        "./k",
        "./j0",
        "./j1",
    ]


@pytest.mark.parametrize("size", [0, -1])
def test_nonpositive_tile_size_is_rejected(size):
    _, sch = matmul_scheduler()
    sch.tile("j", {"j0": size})
    with pytest.raises(ScheduleValidationError, match=r"Tile \./j0.*positive size"):
        sch.schedule()


def test_invalid2_py_tiles_exceed_problem_dimensions():
    _, sch = matmul_scheduler(128, 128, 128)
    sch.tile("i", {"i0": 512, "i1": 512, "i2": 16})
    sch.tile("j", {"j0": 1024, "j1": 128, "j2": 32})
    sch.interchange(["j", "i", "j0", "i0", "i1", "j1", "i2", "j2", "k"])

    with pytest.raises(
        ScheduleValidationError,
        match=r"Tile \./i0 \(512\) exceeds problem dimension i \(128\)",
    ) as error:
        sch.schedule()
    assert "  Dimension: i" in str(error.value)

    sch.tile("i", {"i0": 128, "i1": 128})
    with pytest.raises(
        ScheduleValidationError,
        match=r"Tile \./j0 \(1024\) exceeds problem dimension j \(128\)",
    ):
        sch.schedule()


def test_tile_equal_to_extent_is_valid_after_renaming_dims():
    _, sch = matmul_scheduler(64, 128, 256)
    sch.set_dims(["I", "J", "K"])
    sch.tile("I", {"I0": 64})
    sch.tile("J", {"J0": 128})
    sch.tile("K", {"K0": 256})
    assert sch.schedule().schedule_impl[-1].dim_sizes == {
        "I": 64,
        "J": 128,
        "K": 256,
    }

    sch.tile("K", {"K0": 257})
    with pytest.raises(
        ScheduleValidationError,
        match=r"Tile \./K0 \(257\) exceeds problem dimension K \(256\)",
    ):
        sch.schedule()


def test_split_root_tile_cannot_exceed_full_dimension():
    _, sch = matmul_scheduler(128, 128, 128)
    sch.split("i", {"i_lo": 0, "i_hi": 64})
    sch.tile("j", {"j0": 129}, root="./i_lo")
    sch.interchange(["k", "i_lo", "i_hi"])
    sch.interchange(["j", "j0"], root="./i_lo")
    sch.interchange(["j"], root="./i_hi")
    with pytest.raises(
        ScheduleValidationError,
        match=r"Tile \./i_lo/j0 \(129\) exceeds problem dimension j \(128\)",
    ):
        sch.schedule()


@pytest.mark.parametrize(
    ("permutation", "message"),
    [
        (["i", "j", "k"], r"missing axes \['\./j0'\]"),
        (["i", "j", "k", "j0", "j1"], r"unknown axes \['\./j1'\]"),
        (["i", "j", "k", "j0", "j0"], r"Duplicate interchange axes"),
        (["i", "j", "j0"], r"missing base dimensions \['k'\]"),
    ],
)
def test_interchange_must_contain_exactly_existing_axes(permutation, message):
    _, sch = matmul_scheduler()
    sch.tile("j", {"j0": 128})
    sch.interchange(permutation)
    with pytest.raises(ScheduleValidationError, match=message):
        sch.schedule()


def test_interchange_must_use_tile_from_its_own_root():
    _, sch = matmul_scheduler()
    sch.split("i", {"i_lo": 0, "i_hi": 256})
    sch.tile("j", {"j0": 128}, root="./i_lo")
    sch.tile("j", {"j0": 128}, root="./i_hi")
    sch.interchange(["k", "i_lo", "i_hi"])
    sch.interchange(["j", "j0"], root="./i_lo")
    sch.interchange(["j", "j0"], root="./i_hi")
    assert sch.schedule()

    sch.interchange(["j", "j0", "j1"], root="./i_hi")
    with pytest.raises(ScheduleValidationError, match=r"unknown axes \['\./i_hi/j1'\]"):
        sch.schedule()


def test_split_child_cannot_omit_its_tile():
    _, sch = matmul_scheduler()
    sch.split("i", {"i_lo": 0, "i_hi": 256})
    sch.tile("j", {"j0": 128}, root="./i_lo")
    sch.interchange(["k", "i_lo", "i_hi"])
    sch.interchange(["j"], root="./i_lo")
    sch.interchange(["j"], root="./i_hi")
    with pytest.raises(ScheduleValidationError, match=r"Interchange missing axes"):
        sch.schedule()


def test_split_roots_use_their_own_qualified_axes():
    _, sch = matmul_scheduler()
    sch.split("i", {"i_lo": 0, "i_hi": 256}, root="j")
    sch.tile("k", {"k0": 128, "k1": 64}, root="j/i_lo")
    sch.interchange(["j", "i_lo", "i_hi"], root="j")
    sch.interchange(["k", "k0", "k1"], root="j/i_lo")
    sch.interchange(["k"], root="j/i_hi")
    assert sch.schedule()

    sch.tile("k", {"k1": 256}, root="j/i_lo")
    with pytest.raises(
        ScheduleValidationError,
        match=r"Inner tile j/i_lo/k1 \(256\) exceeds outer tile j/i_lo/k0 \(128\)",
    ):
        sch.schedule()


def test_split_root_must_include_its_split_axes():
    _, sch = matmul_scheduler()
    sch.split("i", {"i_lo": 0, "i_hi": 256})
    sch.interchange(["j", "k", "i_lo"])
    sch.interchange(["j", "k"], root="./i_lo")
    sch.interchange(["j", "k"], root="./i_hi")
    with pytest.raises(
        ScheduleValidationError, match=r"Interchange missing axes \['\./i_hi'\]"
    ):
        sch.schedule()


def test_compile_revalidates_before_generating_ir(monkeypatch):
    impl, sch = matmul_scheduler()
    sch.tile("j", {"j0": 128, "j1": 64})
    sched = sch.schedule()
    sched.schedule_impl[-1].tiles["j"]["./j1"] = 256

    def fail_if_called():
        pytest.fail("Invalid schedule reached IR generation")

    compiler = impl.get_compiler()
    monkeypatch.setattr(compiler, "generate_program", fail_if_called)
    with pytest.raises(ScheduleValidationError, match="Inner tile"):
        compiler.compile(sched)


def test_compile_revalidates_problem_extents_before_generating_ir(monkeypatch):
    impl, sch = matmul_scheduler(128, 128, 128)
    sch.tile("i", {"i0": 128})
    sched = sch.schedule()
    sched.schedule_impl[-1].tiles["i"]["./i0"] = 512

    compiler = impl.get_compiler()
    monkeypatch.setattr(
        compiler,
        "generate_program",
        lambda: pytest.fail("Invalid schedule reached IR generation"),
    )
    with pytest.raises(
        ScheduleValidationError,
        match=r"Tile \./i0 \(512\) exceeds problem dimension i \(128\)",
    ):
        compiler.compile(sched)


def test_every_node_is_checked():
    _, sch = matmul_scheduler()
    sched = sch.schedule()
    node = sched.schedule_impl[-1]
    sched.schedule_impl.append(
        replace(node, node_name="second", tiles={"j": {"./j0": 0}})
    )
    with pytest.raises(ScheduleValidationError, match=r"Tile \./j0") as error:
        sched.validate()
    assert "Node: second" in str(error.value)


@pytest.mark.parametrize(
    ("terminal", "no_color", "orange"),
    [(True, False, True), (False, False, False), (True, True, False)],
)
def test_validation_error_keeps_traceback_with_optional_orange(
    monkeypatch, terminal, no_color, orange
):
    _, sch = matmul_scheduler()
    sch.tile("j", {"j0": 128, "j1": 256})
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(
        exceptions,
        "sys",
        SimpleNamespace(stderr=SimpleNamespace(isatty=lambda: terminal)),
    )

    with pytest.raises(ScheduleValidationError) as error:
        sch.schedule()
    output = StringIO()
    traceback.print_exception(error.value, file=output)
    text = output.getvalue()
    assert "Traceback (most recent call last):" in text
    assert "Invalid XTC schedule" in text
    assert "  Node: C" in text
    assert "  Root: ." in text
    assert "  Dimension: j" in text
    assert "  Error: Inner tile ./j1 (256) exceeds outer tile ./j0 (128)." in text
    assert ("\033[38;5;208m" in text) is orange


@pytest.mark.parametrize("axis", ["k", "k0"])
def test_distribution_on_reduction_axis_is_rejected(axis):
    _, sch = matmul_scheduler()
    sch.define_memory_mesh(axes={"mx": 4})
    sch.define_processor_mesh(axes={"px": 4})
    sch.tile("k", {"k0": 128})
    sch.distribute(axis, "px")
    with pytest.raises(
        ScheduleValidationError, match="reduction axis.*not supported yet"
    ):
        sch.schedule()


def test_distribution_on_parallel_axis_is_accepted():
    _, sch = matmul_scheduler()
    sch.define_memory_mesh(axes={"mx": 4})
    sch.define_processor_mesh(axes={"px": 4})
    sch.tile("i", {"i0": 128})
    sch.distribute("i0", "px")
    sch.schedule()


def test_pad_buffer_lifts_tile_bounds():
    _, sch = matmul_scheduler(1, 512, 512)
    sch.tile("i", {"i1": 1})
    sch.tile("i", {"iv": 8})
    with pytest.raises(ScheduleValidationError, match=r"exceeds problem dimension"):
        sch.schedule()

    _, sch = matmul_scheduler(1, 512, 512)
    try:
        sch.buffer_at("i1", pad=True)
    except Exception:
        pytest.skip("sdist extension not available")
    sch.tile("i", {"i1": 1})
    sch.tile("i", {"iv": 8})
    sch.interchange(["i", "j", "k", "i1", "iv"])
    # The first input is not padded: still invalid
    with pytest.raises(ScheduleValidationError, match=r"exceeds problem dimension"):
        sch.schedule()
    sch.pack_at("i1", 0, pad=True)
    assert sch.schedule().schedule_impl[-1].padded_tiles == ["./i1", "./iv"]


def fusion_graph(consumer="relu", extra=None, i=16, j=32, k=64):
    a = O.tensor((i, k), "float32", name="A")
    b = O.tensor((k, j), "float32", name="B")
    c = O.tensor((i, j), "float32", name="C")
    d = O.tensor((j, 8), "float32", name="D")
    with O.graph(name="fusion") as gb:
        m = O.matmul(a, b, name="matmul")
        if consumer == "relu":
            O.relu(m, name="cons")
        elif consumer == "add":
            O.add(m, c, name="cons")
        elif consumer == "matmul":
            O.matmul(m, d, name="cons")
        if extra == "multi":
            O.relu(m, name="other")
    return Backend(gb.graph)


def test_consumer_fusion_accepted():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.tile("i", {"i1": 8})
    sch.tile("j", {"j1": 8})
    sch.interchange(["i", "j", "k", "i1", "j1"])
    sch.fuse_consumer_at("j")
    assert sch.schedule().mlir_extensions == {"sdist": False}


def test_consumer_fusion_add_accepted():
    impl = fusion_graph("add")
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("i")
    sch.schedule()


def test_fusion_infos():
    from xtc.backends.mlir.MlirFusion import compute_fusions

    impl = fusion_graph("add")
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("j")
    [info] = compute_fusions(sch.schedule().schedule_impl, impl)
    assert (info.host, info.moved, info.position) == ("matmul", "cons", "after")
    assert info.prefix_loops == ["./i", "./j"]
    assert info.dim_map == {"i": "i", "j": "j"}
    assert info.subtile == {"i": 1, "j": 1}


def test_producer_fusion_accepted():
    from xtc.backends.mlir.MlirFusion import compute_fusions

    impl = fusion_graph("add")
    sch = impl.get_scheduler(default_node="cons")
    sch.fuse_producer_at("j", 0)
    [info] = compute_fusions(sch.schedule().schedule_impl, impl)
    assert (info.host, info.moved, info.position) == ("cons", "matmul", "before")


def test_fills_are_not_fused_implicitly():
    from xtc.backends.mlir.MlirFusion import compute_fusions

    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("j")
    infos = compute_fusions(sch.schedule().schedule_impl, impl)
    assert [i.moved for i in infos] == ["cons"]


def test_explicit_fill_fusion_accepted():
    from xtc.backends.mlir.MlirFusion import compute_fusions

    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.tile("i", {"i1": 4})
    sch.tile("j", {"j1": 8})
    sch.interchange(["i", "j", "k", "i1", "j1"])
    sch.fuse_consumer_at("j")
    sch.fuse_producer_at("i", 2)
    infos = compute_fusions(sch.schedule().schedule_impl, impl)
    assert [(i.moved, i.is_fill, i.prefix_loops) for i in infos] == [
        ("cons", False, ["./i", "./j"]),
        ("matmul_0", True, ["./i"]),
    ]
    assert infos[0].subtile == {"i": 4, "j": 8}
    assert infos[1].subtile == {"i": 4, "j": 32}


def test_producer_fusion_with_own_fill_fusion_accepted():
    impl = fusion_graph("add")
    sch = impl.get_scheduler(default_node="cons")
    sch.fuse_producer_at("j", 0)
    sch.set_node("matmul")
    sch.fuse_producer_at("j", 2)
    sch.schedule()


def test_fill_fusion_without_fill_rejected():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="cons")
    # relu has a single input: index 1 is its (nonexistent) initializer
    sch.fuse_producer_at("j", 1)
    with pytest.raises(ScheduleValidationError, match=r"no initializer"):
        sch.schedule()


def test_fill_fusion_reduction_prefix_rejected():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.interchange(["i", "k", "j"])
    sch.fuse_producer_at("j", 2)
    with pytest.raises(ScheduleValidationError, match=r"reduction dimension k"):
        sch.schedule()


def test_set_node():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.set_node("matmul_0")
    sch.tile("j", {"j1": 4})
    assert sch.schedule().schedule_impl[0].tiles["./j"] == {"./j1": 4}
    with pytest.raises(ValueError, match=r"Unknown node"):
        sch.set_node("nope")


def test_fused_node_inner_schedule_accepted():
    from xtc.backends.mlir.MlirFusion import compute_fusions

    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.tile("i", {"i1": 4})
    sch.tile("j", {"j1": 8})
    sch.interchange(["i", "j", "k", "i1", "j1"])
    sch.fuse_consumer_at("j")
    sch.set_node("cons")
    sch.tile("j", {"j1": 4})
    sch.interchange(["i", "j", "j1"])
    sch.vectorize(["j1"])
    sch.unroll({"j": 2})
    [info] = compute_fusions(sch.schedule().schedule_impl, impl)
    assert info.subtile == {"i": 4, "j": 8}


def test_fused_node_tile_exceeding_subtile_rejected():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.tile("j", {"j1": 8})
    sch.interchange(["i", "j", "k", "j1"])
    sch.fuse_consumer_at("j")
    sch.set_node("cons")
    sch.tile("j", {"j1": 16})
    sch.interchange(["i", "j", "j1"])
    with pytest.raises(ScheduleValidationError, match=r"exceeds the fused sub-tile"):
        sch.schedule()


def test_fused_node_partial_tiles_with_schedule_rejected():
    impl = fusion_graph(j=36)
    sch = impl.get_scheduler(default_node="matmul")
    sch.tile("j", {"j1": 8})
    sch.interchange(["i", "j", "k", "j1"])
    sch.fuse_consumer_at("j")
    sch.set_node("cons")
    sch.tile("j", {"j1": 4})
    sch.interchange(["i", "j", "j1"])
    with pytest.raises(ScheduleValidationError, match=r"do not divide"):
        sch.schedule()


def test_no_fusion_on_tensor_backend():
    a = O.tensor((16, 64), "float32", name="A")
    b = O.tensor((64, 32), "float32", name="B")
    with O.graph(name="fusion") as gb:
        m = O.matmul(a, b, name="matmul")
        O.relu(m, name="cons")
    impl = Backend(gb.graph, use_tensor_dialect=True)
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("j")
    assert sch.schedule().mlir_extensions == {}


def test_fusion_reduction_in_prefix_rejected():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.interchange(["i", "k", "j"])
    sch.fuse_consumer_at("j")
    with pytest.raises(ScheduleValidationError, match=r"reduction dimension k"):
        sch.schedule()


def test_fusion_axis_not_in_permutation_rejected():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("z")
    with pytest.raises(ScheduleValidationError, match=r"not in the loop permutation"):
        sch.schedule()


@pytest.mark.parametrize("what", ["vectorize", "unroll"])
def test_fusion_vectorized_or_unrolled_prefix_rejected(what):
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.tile("j", {"j1": 8})
    sch.interchange(["i", "j", "k", "j1"])
    if what == "vectorize":
        sch.vectorize(["j"])
    else:
        sch.unroll({"j": 2})
    sch.fuse_consumer_at("j")
    with pytest.raises(ScheduleValidationError, match=r"vectorized|unrolled"):
        sch.schedule()


def test_fusion_with_splits_rejected():
    from xtc.backends.mlir.MlirFusion import compute_fusions

    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("j")
    schedules = sch.schedule().schedule_impl
    host = next(s for s in schedules if s.node_name == "matmul")
    schedules = [
        replace(s, splits={"./i": {"./i_lo": 0, "./i_hi": 8}}) if s is host else s
        for s in schedules
    ]
    with pytest.raises(ScheduleValidationError, match=r"splits"):
        compute_fusions(schedules, impl)


def test_fusion_two_consumer_directives_rejected():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("i")
    sch.fuse_consumer_at("j")
    with pytest.raises(ScheduleValidationError, match=r"At most one consumer"):
        sch.schedule()


def test_fusion_same_input_twice_rejected():
    impl = fusion_graph("add")
    sch = impl.get_scheduler(default_node="cons")
    sch.fuse_producer_at("i", 0)
    sch.fuse_producer_at("j", 0)
    with pytest.raises(ScheduleValidationError, match=r"more than once"):
        sch.schedule()


def test_fusion_moved_node_with_other_fusion_rejected():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("i")
    sch.set_node("cons")
    sch.fuse_producer_at("i", 0)
    with pytest.raises(ScheduleValidationError, match=r"cannot be both"):
        sch.schedule()


@pytest.mark.parametrize("what", ["buffer_at", "distribute"])
def test_fusion_forbidden_directive_on_moved_node_rejected(what):
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("j")
    sch.set_node("cons")
    if what == "buffer_at":
        sch.buffer_at("j")
    else:
        sch.define_memory_mesh({"mx": 2})
        sch.define_processor_mesh({"px": 2})
        sch.distribute("i", "px")
    with pytest.raises(ScheduleValidationError, match=r"not supported on fused node"):
        sch.schedule()


def test_fusion_multiple_consumers_rejected():
    impl = fusion_graph(extra="multi")
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("j")
    with pytest.raises(ScheduleValidationError, match=r"exactly one consumer"):
        sch.schedule()


def test_fusion_producer_graph_input_rejected():
    impl = fusion_graph("add")
    sch = impl.get_scheduler(default_node="cons")
    sch.fuse_producer_at("j", 1)
    with pytest.raises(ScheduleValidationError, match=r"graph input"):
        sch.schedule()


def test_fusion_non_adjacent_rejected():
    a = O.tensor((16, 64), "float32", name="A")
    b = O.tensor((64, 32), "float32", name="B")
    c = O.tensor((16, 32), "float32", name="C")
    with O.graph(name="fusion") as gb:
        m = O.matmul(a, b, name="matmul")
        r = O.relu(c, name="other")
        O.add(m, r, name="cons")
    impl = Backend(gb.graph)
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("j")
    with pytest.raises(ScheduleValidationError, match=r"not consecutive"):
        sch.schedule()


def test_fusion_unmapped_dim_rejected():
    # Input 0 of the second matmul has axes (i, k): dim j is not mapped
    impl = fusion_graph("matmul")
    sch = impl.get_scheduler(default_node="cons")
    sch.fuse_producer_at("j", 0)
    with pytest.raises(ScheduleValidationError, match=r"not an axis"):
        sch.schedule()


def test_fusion_moved_reduction_dim_rejected():
    # Fusing at j maps the host j onto the reduction dim k of the consumer
    impl = fusion_graph("matmul")
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_consumer_at("j")
    with pytest.raises(ScheduleValidationError, match=r"not parallel"):
        sch.schedule()


def test_fusion_producer_read_twice_rejected():
    a = O.tensor((8, 8), "float32", name="A")
    with O.graph(name="fusion") as gb:
        r = O.relu(a, name="relu")
        O.matmul(r, r, name="matmul")
    impl = Backend(gb.graph)
    sch = impl.get_scheduler(default_node="matmul")
    sch.fuse_producer_at("i", 0)
    with pytest.raises(ScheduleValidationError, match=r"more than once"):
        sch.schedule()


def relu_matmul_scheduler(fuse):
    a = O.tensor((16, 16), "float32", name="A")
    b = O.tensor((16, 32), "float32", name="B")
    with O.graph(name="relmat") as gb:
        r = O.relu(a, name="relu")
        O.matmul(r, b, name="matmul")
    impl = Backend(gb.graph)
    sch = impl.get_scheduler(default_node="matmul")
    sch.tile("i", {"i1": 4})
    sch.interchange(["i", "j", "k", "i1"])
    fuse(sch)
    return impl, sch


def apply_transform(impl, sch):
    """Run the transform pass (no lowering, no linking) on the schedule."""
    from xtc.backends.mlir.MlirCompiler import MlirProgramCompiler

    schedule = sch.schedule()
    schedule.validate()
    comp = impl.get_compiler(target="llvmir")
    pc = MlirProgramCompiler(
        config=comp._config,
        target=comp._target,
        mlir_program=comp.generate_program(),
        mlir_schedule=schedule,
    )
    pc.mlir_insert_transform_pass()
    pc.mlir_apply_transform_pass()
    return str(pc._mlir_program.mlir_module)  # pyright: ignore[reportPrivateUsage]


def fuse_relu_and_fill(axis):
    def fuse(sch):
        sch.fuse_producer_at("i", 0)
        sch.fuse_producer_at(axis, 2)

    return fuse


@pytest.mark.parametrize("axis", ["i", "j"])
def test_fusion_producer_and_host_fill_accepted(axis):
    impl, sch = relu_matmul_scheduler(fuse_relu_and_fill(axis))
    apply_transform(impl, sch)


def test_fusion_producer_with_unfused_host_fill_rejected():
    _, sch = relu_matmul_scheduler(lambda sch: sch.fuse_producer_at("i", 0))
    with pytest.raises(ScheduleValidationError, match=r"fuse_producer_at\(<axis>, 2\)"):
        sch.schedule()


def consumer_scheduler(fuse_own_fill):
    a = O.tensor((16, 16), "float32", name="A")
    b = O.tensor((16, 32), "float32", name="B")
    with O.graph(name="relmat") as gb:
        r = O.relu(a, name="relu")
        O.matmul(r, b, name="matmul")
    impl = Backend(gb.graph)
    sch = impl.get_scheduler(default_node="relu")
    sch.tile("i", {"i1": 4})
    sch.interchange(["i", "j", "i1"])
    sch.fuse_consumer_at("i")
    if fuse_own_fill:
        sch.set_node("matmul")
        sch.fuse_producer_at("i", 2)
    return impl, sch


def test_fusion_consumer_with_unfused_fill_rejected():
    _, sch = consumer_scheduler(False)
    with pytest.raises(ScheduleValidationError, match=r"fuse_producer_at\(<axis>, 2\)"):
        sch.schedule()


def test_fusion_consumer_with_own_fill_accepted():
    impl, sch = consumer_scheduler(True)
    apply_transform(impl, sch)


def test_fusion_buffer_on_prefix_loop_rejected():
    impl = fusion_graph()
    sch = impl.get_scheduler(default_node="matmul")
    sch.tile("i", {"i1": 8})
    sch.tile("j", {"j1": 8})
    sch.interchange(["i", "j", "k", "i1", "j1"])
    sch.buffer_at("j")
    sch.fuse_consumer_at("j")
    with pytest.raises(ScheduleValidationError, match=r"insert copies"):
        sch.schedule()


def contraction_scheduler(fill_axis, j=32):
    impl = fusion_graph(j=j)
    sch = impl.get_scheduler(default_node="matmul")
    sch.tile("i", {"i1": 4})
    sch.tile("j", {"j1": 8})
    sch.interchange(["i", "j", "k", "i1", "j1"])
    sch.fuse_consumer_at("j")
    if fill_axis:
        sch.fuse_producer_at(fill_axis, 2)
    return impl, sch


@pytest.mark.parametrize(
    "fill_axis,contract", [("j", True), ("i", False), (None, False)]
)
def test_fusion_contraction_needs_fill_in_the_loop(fill_axis, contract):
    from xtc.backends.mlir.MlirFusion import compute_fusions

    impl, sch = contraction_scheduler(fill_axis)
    infos = compute_fusions(sch.schedule().schedule_impl, impl)
    [info] = [i for i in infos if not i.is_fill]
    assert info.contract is contract
    assert info.prefix_loops[-1] == "./j"
    assert info.consumer_operand == 0


def test_fusion_contraction_of_producer_with_own_fill():
    from xtc.backends.mlir.MlirFusion import compute_fusions

    impl = fusion_graph("add")
    sch = impl.get_scheduler(default_node="cons")
    sch.fuse_producer_at("j", 0)
    sch.set_node("matmul")
    sch.fuse_producer_at("j", 2)
    [info] = [
        i for i in compute_fusions(sch.schedule().schedule_impl, impl) if not i.is_fill
    ]
    assert (info.moved, info.contract, info.consumer_operand) == ("matmul", True, 0)


def alloca_types(ir):
    return [
        line.split(" : ")[-1].strip()
        for line in ir.splitlines()
        if "memref.alloca" in line
    ]


@pytest.mark.parametrize("j", [32, 30])
def test_fusion_contraction_shrinks_intermediate(j):
    impl, sch = contraction_scheduler("j", j=j)
    ir = apply_transform(impl, sch)
    assert alloca_types(ir) == ["memref<4x8xf32>"]
    # Partial last tile of j: the buffer is accessed through a window
    assert ("sdist.valid_window" in ir) == (j % 8 != 0)


def test_fusion_without_contraction_keeps_full_buffer():
    impl, sch = contraction_scheduler("i")
    ir = apply_transform(impl, sch)
    assert alloca_types(ir) == ["memref<16x32xf32>"]


def relu_chain_scheduler(producer_axis, consumer_axis):
    a = O.tensor((16, 32), "float32", name="A")
    with O.graph(name="chain") as gb:
        r1 = O.relu(a, name="r1")
        r2 = O.relu(r1, name="r2")
        O.relu(r2, name="r3")
    impl = Backend(gb.graph)
    sch = impl.get_scheduler(default_node="r2")
    sch.tile("i", {"i1": 4})
    sch.interchange(["i", "j", "i1"])
    if producer_axis:
        sch.fuse_producer_at(producer_axis, 0)
    if consumer_axis:
        sch.fuse_consumer_at(consumer_axis)
    return impl, sch


@pytest.mark.parametrize(
    "producer_axis,consumer_axis,contracted,buffers",
    [
        ("i", "i", ["r1", "r3"], ["4x32", "4x32"]),
        ("i", "j", ["r1", "r3"], ["4x1", "4x32"]),
        ("j", "i", ["r1", "r3"], ["4x1", "4x32"]),
        ("j", "j", ["r1", "r3"], ["4x1", "4x1"]),
        ("i", None, ["r1"], ["16x32", "4x32"]),
        (None, "j", ["r3"], ["16x32", "4x1"]),
    ],
)
def test_fusion_chain_contraction(producer_axis, consumer_axis, contracted, buffers):
    from xtc.backends.mlir.MlirFusion import compute_fusions

    impl, sch = relu_chain_scheduler(producer_axis, consumer_axis)
    infos = compute_fusions(sch.schedule().schedule_impl, impl)
    assert [(i.moved, i.contract) for i in infos if not i.is_fill] == [
        (n, True) for n in contracted
    ]
    # Fusions at different depths: each intermediate is contracted at the
    # innermost loop shared by its producer and its consumer.
    shapes = alloca_types(apply_transform(impl, sch))
    assert sorted(shapes) == sorted(f"memref<{b}xf32>" for b in buffers)

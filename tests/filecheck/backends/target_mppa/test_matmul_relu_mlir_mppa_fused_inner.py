# RUN: python %s 2>&1 | filecheck %s
# REQUIRES: module_mlir_mppa
# REQUIRES: mlir-target=mppa

import xtc.graphs.xtc.op as O
from xtc.backends.mlir.MlirGraphBackend import MlirGraphBackend as Backend

from xtc.runtimes.accelerator.mppa import MppaDevice

I, J, K, dtype = 16, 32, 16, "float32"
a = O.tensor((I, K), dtype, name="A")
b = O.tensor((K, J), dtype, name="B")

with O.graph(name="matmul_relu") as gb:
    m = O.matmul(a, b, name="matmul")
    O.relu(m, name="relu")

graph = gb.graph
print(graph)

impl = Backend(graph)

# The schedules of the fused nodes apply to the 4x8 sub-tile left by the fused loops
sch = impl.get_scheduler(default_node="matmul")
sch.define_memory_mesh(axes={"mx": 2, "my": 1})
sch.define_processor_mesh(axes={"px": 2, "py": 1, "psx": 1, "psy": 1})
sch.tile("i", {"i1": 4})
sch.tile("j", {"j1": 8, "j2": 4})
sch.tile("k", {"k1": 4})
sch.interchange(["i", "j", "k", "k1", "i1", "j1", "j2"])
sch.unroll({"i1": 2})
sch.vectorize(["j2"])
sch.fuse_consumer_at("j")
sch.fuse_producer_at("j", 2)
sch.distribute("i", "px")

sch.set_node("relu")
sch.tile("j", {"j1": 4})
sch.interchange(["i", "j", "j1"])
sch.vectorize(["j1"])

sch.set_node("matmul_0")
sch.tile("j", {"j1": 4})
sch.interchange(["i", "j", "j1"])
sch.vectorize(["j1"])
sched = sch.schedule()

mppa = MppaDevice()

comp = impl.get_compiler(
    target=mppa,
    shared_lib=True,
    dump_file="matmul_relu_mlir_mppa_fused_inner",
    print_source_ir=True,
    print_transformed_ir=True,
    print_lowered_ir=True,
    save_temps=True,
)
module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")
# The fill and relu are fused into the i and j loops of matmul
# CHECK:       transform.sdist.fuse_sibling_loop {{.*}} {insert_before}
# CHECK:       transform.sdist.fuse_sibling_loop
# CHECK:       transform.sdist.distribute_loop
# CHECK:       transform.sdist.fuse_sibling_loop {{.*}} {insert_before}
# CHECK:       transform.sdist.fuse_sibling_loop
# The intermediate is contracted to a sub-tile buffer in the local memory
# CHECK:       transform.sdist.contract_buffer {{.*}} operand 0 at {{.*}} {local}
# The fused nodes are tiled by 4 on j inside the 4x8 sub-tile
# CHECK:       tile_using_for {{.*}} tile_sizes [0, 4]
# CHECK:       transform.annotate {{.*}} "matmul_0/./j"
# CHECK:       tile_using_for {{.*}} tile_sizes [0, 4]
# CHECK:       transform.annotate {{.*}} "relu/./j"
# The remaining loops of matmul
# CHECK:       tile_using_for {{.*}} tile_sizes [0, 0, 4]
# CHECK:       transform.annotate {{.*}} "./k"
# CHECK:       transform.loop.unroll {{.*}} {factor = 2 : i64}
# CHECK-NOT:   memref.alloca() {{.*}} memref<16x32xf32>
# CHECK:       %[[BUF:.*]] = memref.alloc() {{.*}} : memref<4x8xf32, 2>
# CHECK:       memref.dealloc %[[BUF]]
# CHECK:       CODE: 0

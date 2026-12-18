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

sch = impl.get_scheduler(default_node="relu")
sch.define_memory_mesh(axes={"mx": 2, "my": 1})
sch.define_processor_mesh(axes={"px": 2, "py": 1, "psx": 1, "psy": 1})
sch.tile("i", {"i1": 4})
sch.tile("j", {"j1": 8})
sch.interchange(["i", "j", "i1", "j1"])
sch.fuse_producer_at("j", 0)
sch.distribute("i", "px")
sch.set_node("matmul")
sch.fuse_producer_at("j", 2)
sched = sch.schedule()

mppa = MppaDevice()

comp = impl.get_compiler(
    target=mppa,
    shared_lib=True,
    dump_file="relu_matmul_mlir_mppa_fused",
    print_source_ir=True,
    print_transformed_ir=True,
    save_temps=True,
    print_lowered_ir=True,
)
module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")
# CHECK:       transform.sdist.fuse_sibling_loop {{.*}} {insert_before}
# CHECK:       transform.sdist.fuse_sibling_loop {{.*}} {insert_before}
# CHECK:       transform.sdist.distribute_loop
# CHECK:       transform.sdist.fuse_sibling_loop {{.*}} {insert_before}
# CHECK:       transform.sdist.fuse_sibling_loop {{.*}} {insert_before}
# The intermediate is contracted to a sub-tile buffer in the local memory
# CHECK:       transform.sdist.contract_buffer {{.*}} operand 0 at {{.*}} {local}
# The fill of matmul is fused into the loops of matmul
# CHECK:       transform.annotate {{.*}} "matmul/./i"
# CHECK:       transform.sdist.fuse_sibling_loop {{.*}} {insert_before}
# CHECK:       transform.annotate {{.*}} "matmul/./j"
# CHECK:       transform.sdist.fuse_sibling_loop {{.*}} {insert_before}
# CHECK-NOT:   memref.alloca() {{.*}} memref<16x32xf32>
# CHECK:       %[[BUF:.*]] = memref.alloc() {{.*}} : memref<4x8xf32, 2>
# CHECK:       memref.dealloc %[[BUF]]
# CHECK:       CODE: 0

# RUN: python %s 2>&1 | filecheck %s
# UNSUPPORTED: mlir-target=nvgpu
# UNSUPPORTED: mlir-target=mppa
# REQUIRES: module_mlir_sdist

import xtc.graphs.xtc.op as O
from xtc.backends.mlir import Backend

I, J, K, dtype = 4, 32, 512, "float32"
a = O.tensor((I, K), dtype, name="A")
b = O.tensor((K, J), dtype, name="B")

with O.graph(name="matmul_relu") as gb:
    m = O.matmul(a, b, name="matmul")
    O.relu(m, name="relu")

graph = gb.graph
print(graph)

impl = Backend(graph)

sch = impl.get_scheduler(default_node="matmul")
sch.tile("i", {"i1": 2})
sch.tile("j", {"j1": 8})
sch.interchange(["i", "j", "k", "i1", "j1"])
sch.fuse_consumer_at("j")
sch.fuse_producer_at("j", 2)
sched = sch.schedule()

comp = impl.get_compiler(
    shared_lib=True,
    dump_file="matmul_relu_mlir_fused",
    print_source_ir=True,
    print_transformed_ir=True,
)
module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")
# CHECK:       transform.sdist.fuse_sibling_loop {{.*}} {insert_before}
# CHECK:       transform.sdist.fuse_sibling_loop
# The intermediate is contracted to a sub-tile buffer
# CHECK:       transform.sdist.contract_buffer {{.*}} operand 0 at {{.*}}
# CHECK-NOT:   memref.alloca() {{.*}} memref<4x32xf32>
# CHECK:       memref.alloca() {{.*}} : memref<2x8xf32>
# CHECK:       CODE: 0

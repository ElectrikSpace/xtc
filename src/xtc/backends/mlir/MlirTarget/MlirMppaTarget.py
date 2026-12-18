#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from typing_extensions import override
from typing import Any
from collections.abc import Callable, Sequence
import glob
import subprocess
import os
import sys
import tempfile
from pathlib import Path

from xtc.utils.ext_tools import (
    get_shlib_extension,
    runtime_libs,
    system_libs,
    cc_bin,
)
from xtc.errors import XtcCompileError
from xtc.utils.isolation import mark_isolated_stage

from xtc.runtimes.accelerator.mppa import MppaConfig

from xtc.targets.accelerator.mppa import MppaModule
import xtc.itf as itf
from xtc.itf.graph import Graph

from .MlirTarget import MlirTarget
from ..MlirConfig import MlirConfig
from ..MlirProgram import RawMlirProgram

from mlir.passmanager import PassManager
from mlir.ir import OpResult
from mlir.dialects import transform

__all__ = ["MlirMppaTarget"]

USE_SDIST_COM = True


class MlirMppaTarget(MlirTarget):
    """Kalray MPPA Target

    This target implements the lowering and code generation to C
    for the Kalray MPPA architecture, using the Mlir-Mppa backend.
    Intermediate files stay beside the output library and are removed after
    successful compilation, unless save_temps retains them in save_temps_dir.
    """

    def __init__(self, config: MlirConfig, mppa_config: MppaConfig | None = None):
        super().__init__(config)
        self._mppa_config = (
            mppa_config if mppa_config is not None else MppaConfig(config)
        )
        # config.required_extensions.append("sdist")
        self._mlir_mppa_backend = MlirMppaBackend(config)

    @override
    def name(self) -> str:
        return "mppa"

    @override
    def arch(self) -> str:
        return "kv3-2"

    @override
    def generate_code_for_target(
        self,
        mlir_program: RawMlirProgram,  # Will be modified in place
        *,
        double_buffering: bool = True,
        **kwargs: Any,
    ) -> None:
        save_temp = self._save_temp
        save_temps_dir = self._config.save_temps_dir
        temp_dir = None
        dump_file = kwargs.get("dump_file", None)
        if dump_file is None:
            temp_dir = tempfile.mkdtemp()
            dump_file = f"{temp_dir}/payload"
        if self._config.save_temps:
            assert dump_file is not None, "TODO: save_temp requires dump_file"
            dump_tmp_dir = Path(save_temps_dir)
            os.makedirs(save_temps_dir, exist_ok=True)
        else:
            dump_tmp_dir = Path(dump_file).parent
        dump_base = Path(dump_file).name

        dump_tmp_file = f"{dump_tmp_dir}/{dump_base}"
        mlir_atrn_dump_file = f"{dump_base}.after_trn.mlir"
        mlir_sdist_com_dump_file = f"{dump_base}.sdist_com.mlir"
        mlir_bmppa_dump_file = f"{dump_tmp_file}.before_mppa.mlir"
        mlir_amppa_dump_file = f"{dump_tmp_file}.after_mppa.mlir"
        c_host_dump_file = f"{dump_tmp_file}.host.c"
        c_accelerator_dump_file = f"{dump_tmp_file}.accelerator.c"
        obj_host_dump_file = f"{dump_tmp_file}.host.o"
        obj_accelerator_dump_file = f"{dump_tmp_file}.accelerator.o"
        obj_traces_dump_file = f"{dump_tmp_file}.traces.o"
        so_dump_file = f"{dump_file}.{get_shlib_extension()}"
        kvx_so_dump_file = f"{dump_file}.kvx.so"

        host_c = self._config.mppa_host_c_file
        accel_c = self._config.mppa_accelerator_c_file
        if (host_c is None) != (accel_c is None):
            raise ValueError(
                "mppa_host_c_file and mppa_accelerator_c_file must be given together"
            )
        external_c = host_c is not None and accel_c is not None
        if external_c:
            assert host_c is not None and accel_c is not None
            c_host_dump_file = host_c
            c_accelerator_dump_file = accel_c
        else:
            self._generate_c(
                mlir_program,
                double_buffering=double_buffering,
                save_temp=save_temp,
                mlir_atrn_dump_file=mlir_atrn_dump_file,
                mlir_sdist_com_dump_file=mlir_sdist_com_dump_file,
                mlir_bmppa_dump_file=mlir_bmppa_dump_file,
                mlir_amppa_dump_file=mlir_amppa_dump_file,
                c_host_dump_file=c_host_dump_file,
                c_accelerator_dump_file=c_accelerator_dump_file,
            )

        # Compile C code for accelerator
        self._mlir_mppa_backend.compile_c_accelerator(
            c_accelerator_dump_file=c_accelerator_dump_file,
            obj_accelerator_dump_file=obj_accelerator_dump_file,
        )
        # Link KVX library
        self._mlir_mppa_backend.link_kvx_library(
            obj_accelerator_dump_file=obj_accelerator_dump_file,
            kvx_so_dump_file=kvx_so_dump_file,
            trace_enabled=self._mppa_config.mppa_trace_enable,
        )

        # Compile C code for host
        self._mlir_mppa_backend.compile_c_host(
            c_host_dump_file=c_host_dump_file,
            obj_host_dump_file=obj_host_dump_file,
            kvx_so_dump_file=kvx_so_dump_file,
            obj_traces_dump_file=obj_traces_dump_file,
        )

        # Link final shared library
        self._mlir_mppa_backend.link_shared_library(
            obj_host_dump_file=obj_host_dump_file,
            obj_accelerator_dump_file=obj_accelerator_dump_file,
            obj_traces_dump_file=obj_traces_dump_file,
            so_dump_file=so_dump_file,
        )

        # Remove intermediate files if needed
        if not self._config.save_temps:
            if not external_c:
                os.remove(mlir_bmppa_dump_file)
                os.remove(mlir_amppa_dump_file)
                os.remove(c_host_dump_file)
                os.remove(c_accelerator_dump_file)
            os.remove(obj_host_dump_file)
            os.remove(obj_accelerator_dump_file)
            os.remove(obj_traces_dump_file)

    def _generate_c(
        self,
        mlir_program: RawMlirProgram,
        *,
        double_buffering: bool,
        save_temp: Any,
        mlir_atrn_dump_file: str,
        mlir_sdist_com_dump_file: str,
        mlir_bmppa_dump_file: str,
        mlir_amppa_dump_file: str,
        c_host_dump_file: str,
        c_accelerator_dump_file: str,
    ) -> None:
        # Lower to MLIR with MPPA dialect
        save_temp(mlir_atrn_dump_file, mlir_program.mlir_module)
        external_mlir = self._config.mppa_mlir_file
        if external_mlir is None:
            mark_isolated_stage("SDist to MPPA lowering")
            self._mlir_to_mppa_pass(
                mlir_program,
                double_buffering=double_buffering,
                save_temp=save_temp,
                mlir_sdist_com_dump_file=mlir_sdist_com_dump_file,
            )
            mppa_ir = str(mlir_program.mlir_module)
        else:
            with open(external_mlir, "r") as inf:
                mppa_ir = inf.read()

        # Run MLIR MPPA backend
        with open(mlir_bmppa_dump_file, "w") as outf:
            outf.write(mppa_ir)
        self._mlir_mppa_backend.run_lowering(
            mlir_before_mppa_dump_file=mlir_bmppa_dump_file,
            mlir_after_mppa_dump_file=mlir_amppa_dump_file,
        )
        if self._config.print_lowered_ir:
            print(f"// -----// IR Dump After MPPA Opt //----- //", file=sys.stderr)
            with open(mlir_amppa_dump_file, "r") as inf:
                print(inf.read(), file=sys.stderr)

        # Generate C code for host and accelerator
        self._mlir_mppa_backend.generate_c_host(
            mlir_after_mppa_dump_file=mlir_amppa_dump_file,
            c_host_dump_file=c_host_dump_file,
        )
        self._mlir_mppa_backend.generate_c_accelerator(
            mlir_after_mppa_dump_file=mlir_amppa_dump_file,
            c_accelerator_dump_file=c_accelerator_dump_file,
        )

    @override
    def create_module(
        self,
        name: str,
        payload_name: str,
        file_name: str,
        file_type: str,
        graph: Graph | None = None,
        **kwargs: Any,
    ) -> itf.comp.Module:
        return MppaModule(
            name, payload_name, file_name, file_type, self._mppa_config, graph, **kwargs
        )

    @override
    def has_custom_vectorize(self) -> bool:
        return True

    @override
    def apply_custom_vectorize(self, handle: OpResult) -> None:
        transform.AnnotateOp(handle, "xtc.request_vectorization")

    @override
    def pack_at_padding_heuristic(
        self,
        *,
        schedule_dims: Sequence[str],
        input_idx: int,
        input_element_bytewidth: int,
        input_buffer_shape: Sequence[int],
    ) -> dict[str, int]:
        del input_idx
        print(f"Input buffer shape: {input_buffer_shape}")
        inner_extent = (
            int(input_buffer_shape[-1]) if len(input_buffer_shape) >= 1 else 0
        )
        # TVM CPU heuristic analog (`factor_offset` in TVMScheduleEmitter): sets × line fill on ``k``.
        # ``inner_extent`` is the tiled stride-1 span from the schedule (memref axis order).
        if len(schedule_dims) >= 3 and schedule_dims[-1] == "k":
            num_sets, line_size = 64, 64
            elts_per_line = max(1, line_size // max(1, input_element_bytewidth))
            slack_line = num_sets * elts_per_line
            if inner_extent > 0:
                slack_line += inner_extent % max(1, elts_per_line)
            return {"k": slack_line}
        return {}

    def dump_ir(self, mlir_program: RawMlirProgram, title: str):
        print(f"// -----// {title} //----- //", file=sys.stderr)
        print(str(mlir_program.mlir_module), file=sys.stderr)

    def _mlir_to_mppa_pass(
        self,
        mlir_program: RawMlirProgram,
        *,
        double_buffering: bool = True,
        save_temp: Callable[[str, Any], None] | None = None,
        mlir_sdist_com_dump_file: str | None = None,
    ) -> None:
        to_mppa_pass = MlirProgramToMlirMppaPass(
            mlir_program=mlir_program,
            double_buffering=double_buffering,
        )
        to_mppa_pass.run(
            save_temp=save_temp,
            mlir_sdist_com_dump_file=mlir_sdist_com_dump_file,
        )
        if self._config.print_lowered_ir:
            self.dump_ir(mlir_program, "IR Dump After MLIR Opt")

    @property
    def shared_libs(self):
        return system_libs + [
            f"{self._config.mlir_install_dir}/lib/{lib}" for lib in runtime_libs
        ]

    @property
    def shared_path(self):
        return [f"-Wl,-rpath,{self._config.mlir_install_dir}/lib/"]

    def _save_temp(self, fname: str, content: Any) -> None:
        if not self._config.save_temps:
            return
        os.makedirs(self._config.save_temps_dir, exist_ok=True)
        with open(f"{self._config.save_temps_dir}/{fname}", "w") as outf:
            outf.write(str(content))


class MlirProgramToMlirMppaPass:
    def __init__(
        self,
        mlir_program: RawMlirProgram,
        *,
        double_buffering: bool = True,
    ) -> None:
        self._mlir_program = mlir_program
        self._double_buffering = double_buffering

    def _with_canonicalize_cse(self, passes: list[str]) -> list[str]:
        new_passes = []
        for p in passes:
            new_passes.append(p)
            new_passes.append("canonicalize")
            new_passes.append("cse")
        return new_passes

    def _hw_independent_pipeline(self) -> list[str]:
        assert "sdist" in self._mlir_program.mlir_extensions
        passes = []
        passes.append("sccp")
        passes.append("linalg-specialize-generic-ops")
        passes.append("sdist-lower-distribution")
        passes.append("sdist-insert-kernel-ops")
        passes.append("func.func(sdist-fuse-linalg-fill-ops)")
        passes.append("sdist-remove-intermediate-subview-ops")
        if USE_SDIST_COM:
            passes.append("sdist-lower-systolic-loops")
            passes.append("convert-sdist-to-sdist-com{enable-broadcast=true}")
            passes.append("sdist-com-group-transfers")
            if self._double_buffering:
                passes.append("sdist-split-for-distributed")
                passes.append(
                    "sdist-com-apply-double-buffering{split-outer-transfers=true}"
                )
            passes.append("sdist-com-tokenize-group-transfers")
            passes.append("sdist-com-wait-broadcast")
            passes.append("sdist-utils-distribute-dequantization")
            passes.append("sdist-utils-lower-quantized-type")
        return self._with_canonicalize_cse(passes)

    def _hw_dependent_pipeline(self) -> list[str]:
        passes = []
        # HW dependant lowering
        if USE_SDIST_COM:
            passes.append("convert-sdist-com-to-mppa{reverse-horizontal-loads=false no-horizontal-noc=false balance-transfers-in-groups=false}")
        else:
            passes.append("convert-sdist-to-mppa{reverse-reads=false}")
        passes.append("convert-sdist-utils-to-mppa")
        return self._with_canonicalize_cse(passes)

    def _run_passes(self, passes: list[str]) -> None:
        pm = PassManager(context=self._mlir_program.mlir_context)
        pm.enable_verifier(False)
        for opt in passes:
            pm.add(opt)  # type: ignore # no attribute add?
        pm.run(self._mlir_program.mlir_module.operation)

    def run(
        self,
        *,
        save_temp: Callable[[str, Any], None] | None = None,
        mlir_sdist_com_dump_file: str | None = None,
    ) -> None:
        self._mlir_program.mlir_context.allow_unregistered_dialects = True
        self._run_passes(self._hw_independent_pipeline())
        if save_temp is not None and mlir_sdist_com_dump_file is not None:
            save_temp(mlir_sdist_com_dump_file, self._mlir_program.mlir_module)
        self._run_passes(self._hw_dependent_pipeline())
        self._mlir_program.mlir_context.allow_unregistered_dialects = False


class MlirMppaBackend:
    def __init__(self, config: MlirConfig):
        self._config = config
        try:
            import mlir_mppa
        except ImportError:
            raise ImportError(
                "mlir_mppa is not installed but is required for MPPA target"
            )
        try:
            self._csw_path = os.environ["KALRAY_TOOLCHAIN_DIR"]
        except KeyError:
            raise KeyError(
                "Please source the Kalray Accesscore Toolchain: https://www.kalrayinc.com/products/software/"
            )
        self._mlir_mppa_path = mlir_mppa.__path__[0]

    @property
    def cmd_mppa_opt(self):
        return [f"{self._mlir_mppa_path}/bin/mppa-opt"]

    @property
    def cmd_mppa_translate(self):
        return [f"{self._mlir_mppa_path}/bin/mppa-translate"]

    @property
    def cmd_kvx_cc(self):
        return [f"{self._csw_path}/bin/kvx-cos-{self._config.mppa_kvx_cc}"]

    @property
    def cmd_kvx_ld(self):
        return [f"{self._csw_path}/bin/kvx-cos-gcc"]

    @property
    def cmd_kvx_trace_util(self):
        return [f"{self._csw_path}/bin/kvx-trace-util"]

    @property
    def cmd_host_cc(self):
        return [cc_bin]

    def _execute_command(
        self,
        cmd: list[str],
        stage: str,
        input_pipe: str | None = None,
        pipe_stdoutput: bool = True,
    ) -> subprocess.CompletedProcess:
        mark_isolated_stage(stage)
        pretty_cmd = "| " if input_pipe else ""
        pretty_cmd += " ".join(cmd)
        if self._config.debug:
            print(f"> exec: {pretty_cmd}", file=sys.stderr)

        try:
            result = subprocess.run(
                cmd,
                input=input_pipe,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as exc:
            raise XtcCompileError(
                "Could not start external tool",
                stage=stage,
                command=cmd,
                diagnostic=str(exc),
            ) from exc
        if result.returncode != 0:
            raise XtcCompileError(
                "External tool failed",
                stage=stage,
                command=cmd,
                returncode=result.returncode,
                diagnostic=result.stderr or result.stdout,
            )
        if result.stderr:
            sys.stderr.write(result.stderr)
        if not pipe_stdoutput and result.stdout:
            sys.stdout.write(result.stdout)
        return result

    def _lowering_pipeline(self) -> str:
        passes = []
        # TODO run these only if sdist is not present
        # passes.append("func.func(mppa-launch{device=k300})")
        # passes.append("func.func(kvxcluster-scf-forall-distribute{num-clusters=1})")
        # passes.append("func.func(kvxcluster-launch)")
        passes.append("func.func(kalray-standardize-memory-spaces)")
        passes.append("canonicalize")
        passes.append("func.func(kvxcluster-lower-alloca)")  # FIXME TMP pass
        passes.append("func.func(mppa-load-weights)")
        passes.append("func.func(mppa-copy-buffers)")
        passes.append("canonicalize")
        passes.append("func.func(kalray-lift-strided-memref-copy-to-linalg)")
        passes.append("canonicalize")
        passes.append("func.func(kvxcluster-lower-promoted-memory)")
        passes.append("canonicalize")
        # passes.append(
        #    "func.func(kvxcluster-optimize-dma-transfers{bundle=true pipeline=true split-pipeline-outer-dma=false})"
        # )
        passes.append("canonicalize")
        passes.append("func.func(affine-expand-index-ops-as-affine)")
        passes.append("func.func(kvxcluster-basic-static-allocation)")
        passes.append("canonicalize")
        passes.append("func.func(kalray-remove-useless-initializations)")
        passes.append("canonicalize")
        # passes.append("func.func(libtensors-catch)")
        passes.append("canonicalize")
        passes.append("func.func(kvxpe-scf-forall-distribute{num-pes=1})")
        passes.append("func.func(kvxpe-launch)")
        passes.append("canonicalize")
        passes.append(
            #"func.func(kvxuks-catch{request-attribute=xtc.request_vectorization use-fake-kernels=true})"
            "func.func(kvxuks-catch{request-attribute=xtc.request_vectorization use-fake-kernels=false})"
        )
        passes.append("canonicalize")
        passes.append("convert-linalg-to-loops")
        passes.append("canonicalize")
        passes.append("func.func(kvxcluster-memcpy-on-spare-pes)")
        # passes.append("func.func(affine-super-vectorize)")
        passes.append("func.func(lower-affine)")
        passes.append("canonicalize")
        passes.append("func.func(expand-strided-metadata)")
        passes.append("func.func(kvx-non-canonical-vectorize)")
        passes.append("func.func(kvx-vectorize)")
        passes.append("func.func(scf-forall-to-for)")
        passes.append("convert-math-to-kvxisa")
        passes.append("convert-math-to-libm")
        passes.append("func.func(lower-affine)")
        passes.append("cse")
        # passes.append("func.func(kalray-request-benchmarks{target-op=kvxcluster.static_alloc})")
        # passes.append("func.func(kalray-request-benchmarks{target-op=kvxcluster.static_dealloc})")
        # passes.append("func.func(kalray-request-benchmarks{target-op=kvxcluster.barrier})")
        # passes.append("func.func(kalray-request-benchmarks{target-op=kvxcluster.dma_sync_noc})")
        # passes.append("func.func(kalray-request-benchmarks{target-op=kvxcluster.dma_wait})")
        # passes.append("func.func(kalray-request-benchmarks{target-op=kvxpe.launch})")
        # passes.append("func.func(kalray-request-benchmarks{target-op=libtensors.f16_matmul})")
        # passes.append("kalray-apply-instrumentation{use-traces=true}")
        passes.append("func.func(kvxcluster-outline-kernels{specialize=true})")
        passes.append("func.func(canonicalize)")
        passes.append("func.func(kvxcluster-mark-dma-loopback)")

        new_passes = []
        for p in passes:
            new_passes.append(p)
            new_passes.append("cse")
            # new_passes.append("canonicalize") # FIXME bug with kvxcluster.launch

        # No cse or canonicalize must run after
        new_passes.append(
            "func.func(kalray-clone-crossing-constants)"
        )  # TODO remove remaining useless
        passes = new_passes

        return "builtin.module(" + ",".join(passes) + ")"

    def run_lowering(
        self, mlir_before_mppa_dump_file: str, mlir_after_mppa_dump_file: str
    ) -> None:
        cmd = self.cmd_mppa_opt + [
            "-pass-pipeline=" + self._lowering_pipeline(),
            mlir_before_mppa_dump_file,
            "-o",
            mlir_after_mppa_dump_file,
        ]
        self._execute_command(cmd=cmd, stage="MPPA lowering (mppa-opt)")

    def generate_c_host(
        self, mlir_after_mppa_dump_file: str, c_host_dump_file: str
    ) -> None:
        cmd = self.cmd_mppa_translate + [
            "--mlir-to-c-host",
            mlir_after_mppa_dump_file,
            "-o",
            c_host_dump_file,
        ]
        self._execute_command(cmd=cmd, stage="Host C translation (mppa-translate)")

    def generate_c_accelerator(
        self, mlir_after_mppa_dump_file: str, c_accelerator_dump_file: str
    ) -> None:
        cmd = self.cmd_mppa_translate + [
            "--mlir-to-c-accelerator",
            mlir_after_mppa_dump_file,
            "-o",
            c_accelerator_dump_file,
        ]
        self._execute_command(
            cmd=cmd, stage="Accelerator C translation (mppa-translate)"
        )

    def compile_c_accelerator(
        self, c_accelerator_dump_file: str, obj_accelerator_dump_file: str
    ) -> None:
        cmd = self.cmd_kvx_cc + [
            "-O2",
            "-fPIC",
            f"-I{self._mlir_mppa_path}/include",
            f"-I{self._mlir_mppa_path}/include/ukernels",
            "-march=kv3-2",
            "-DBUILD_ID=0",
            # "-fvect-cost-model=cheap",
            "-fstack-limit-register=sr",
            "-DMPPA_TRACE_ENABLE",  # FIXME put under an option
            "-c",
            #*(["--save-temps=obj"] if self._config.save_temps else []),
            c_accelerator_dump_file,
            "-o",
            obj_accelerator_dump_file,
        ]
        self._execute_command(cmd=cmd, stage="Accelerator C compilation")

    def _compile_ukernel_assembly(self, kvx_so_dump_file: str) -> list[str]:
        asm_dir = f"{self._mlir_mppa_path}/include/ukernels/asm"
        objs: list[str] = []
        for asm_file in sorted(glob.glob(f"{asm_dir}/*.S")):
            name = os.path.splitext(os.path.basename(asm_file))[0]
            obj = f"{kvx_so_dump_file}.{name}.o"
            cmd = self.cmd_kvx_cc + [
                "-fPIC",
                "-march=kv3-2",
                "-c",
                asm_file,
                "-o",
                obj,
            ]
            self._execute_command(cmd=cmd, stage=f"Assembly ukernel {name}")
            objs.append(obj)
        return objs

    def link_kvx_library(
        self,
        obj_accelerator_dump_file: str,
        kvx_so_dump_file: str,
        trace_enabled: bool,
    ) -> None:
        libtensors_kernels = (
            self._mlir_mppa_path + "/include/libtensors/libtensor_tests_kernel.o"
        )
        libtensors_kernels_2 = (
            self._mlir_mppa_path + "/include/libtensors/libtensor_tests_kernel_2.o"
        )  # FIXME test
        asm_objs = self._compile_ukernel_assembly(kvx_so_dump_file)
        cmd = self.cmd_kvx_ld + [
            "-DMPPA_TRACE_ENABLE",  # FIXME put under an option
            "-lmppatrace",  # FIXME put under an option
            "-shared",
            "-fPIC",
            "-march=kv3-2",
            "-Wl,-soname=libkvx.so",
            obj_accelerator_dump_file,
            *asm_objs,
            # libtensors_kernels,
            # libtensors_kernels_2,
            "-o",
            kvx_so_dump_file,
        ]
        try:
            self._execute_command(cmd=cmd, stage="Accelerator library linking")
        finally:
            for obj in asm_objs:
                if os.path.exists(obj):
                    os.remove(obj)
        # Enable traces
        # cmd = self.cmd_kvx_trace_util + [
        #    "-s1",
        #    "-t",
        #    "\"kmt_kernel_0/.*\"",
        #    kvx_so_dump_file,
        # ]
        # exe_process = self._execute_command(cmd=cmd)
        # assert exe_process.returncode == 0
        if trace_enabled:
            try:
                self._execute_command(
                    cmd=self.cmd_kvx_trace_util
                    + ["-s1", "-t", "kmt_kernel_0/.*", kvx_so_dump_file],
                    stage="Accelerator trace instrumentation",
                )
            except XtcCompileError as exc:
                if (
                    exc.returncode != 255
                    or "Unable to find __kvx_tracepoints section" not in exc.diagnostic
                ):
                    raise
                print(exc.diagnostic.strip(), file=sys.stderr)
        # os.system(self.cmd_kvx_trace_util[0] + " -d long " + kvx_so_dump_file)

    def compile_c_host(
        self,
        c_host_dump_file: str,
        obj_host_dump_file: str,
        kvx_so_dump_file: str,
        obj_traces_dump_file: str,
    ) -> None:
        # generated host c code
        cmd = self.cmd_host_cc + [
            "-O2",
            "-fPIC",
            "-DMPPA_TRACE_ENABLE",  # FIXME put under an option
            "-Wall",
            "-Wextra",
            "-I" + self._mlir_mppa_path + "/include",
            "-I" + self._csw_path + "/include",
            "-DTARGET_KV3_2",
            '-DKERNEL_PATHNAME="' + kvx_so_dump_file + '"',
            "-c",
            c_host_dump_file,
            "-o",
            obj_host_dump_file,
        ]
        self._execute_command(cmd=cmd, stage="Host C compilation")
        # traces
        cmd = self.cmd_host_cc + [
            "-DMPPA_TRACE_ENABLE",  # FIXME put under an option
            "-O2",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-I" + self._mlir_mppa_path + "/include",
            "-I" + self._csw_path + "/include",
            "-DTARGET_KV3_2",
            '-DKERNEL_PATHNAME="' + kvx_so_dump_file + '"',
            "-c",
            self._mlir_mppa_path + "/src/runtime/traces.c",
            "-o",
            obj_traces_dump_file,
        ]
        self._execute_command(cmd=cmd, stage="Host trace C compilation")

    def link_shared_library(
        self,
        obj_host_dump_file: str,
        obj_accelerator_dump_file: str,
        obj_traces_dump_file: str,
        so_dump_file: str,
    ) -> None:
        cmd = self.cmd_host_cc + [
            "-shared",
            "-fPIC",
            "-O2",
            obj_host_dump_file,
            obj_traces_dump_file,
            "-o",
            so_dump_file,
            "-Wl,-rpath,$ORIGIN/../lib",
            "-L" + self._csw_path + "/lib",
            "-lmppa_offload_host",
            "-lmopd",
            "-lmppa_rproc_host",
            "-lpthread",
            "-L" + self._mlir_mppa_path + "/_mlir_libs",
            "-lmlir_c_runner_utils",
        ]
        self._execute_command(cmd=cmd, stage="Host library linking")

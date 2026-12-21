"""GPU test: swap the kernel behind captured CUDA-graph nodes on a real device."""

from __future__ import annotations

import ctypes
import unittest

import torch

from sglang.srt.model_executor.runner_backend_utils import (
    swappable_graph_kernels as swappable_module,
)
from sglang.srt.model_executor.runner_backend_utils.swappable_graph_kernels import (
    Geometry,
    KernelSwapError,
    SwappableGraphKernels,
    Tier,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

_N = 1000
_BLOCK = 128
_LAYERS = 3

_SOURCE = r"""
#define KERNEL(name, expr)                                              \
    extern "C" __global__ void name(const float* in, float* out, int n) \
    {                                                                   \
        int i = blockIdx.x * blockDim.x + threadIdx.x;                  \
        if (i < n) out[i] = expr;                                       \
    }
KERNEL(add_one, in[i] + 1.0f)
KERNEL(add_one_again, 1.0f + in[i])
KERNEL(add_one_ish, in[i] + 1.00001f)
KERNEL(add_two, in[i] + 2.0f)
extern "C" __global__ void other_params(const float* in, float* out, float* n)
{
}
"""


def _compile(source: str):
    from cuda.bindings import driver, nvrtc

    def ok(result, what):
        if int(result[0]) != 0:
            raise RuntimeError(f"{what} failed: {result[0]!r}")
        return result[1] if len(result) > 1 else None

    major, minor = torch.cuda.get_device_capability()
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode()]
    prog = ok(
        nvrtc.nvrtcCreateProgram(source.encode(), b"swap.cu", 0, [], []), "create"
    )
    try:
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(err) != 0:
            log = b" " * ok(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.decode(errors="replace"))
        cubin = b" " * ok(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
        ok(nvrtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    module = ok(driver.cuModuleLoadData(cubin), "load")

    def function(name: str):
        return ok(driver.cuModuleGetFunction(module, name.encode()), name)

    return module, function


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestSwappableGraphKernelsCuda(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.cuda.init()
        torch.zeros(1, device="cuda")  # make torch's context current
        cls.module, function = _compile(_SOURCE)
        cls.function = staticmethod(function)

    def _launch(self, name: str, src: torch.Tensor, dst: torch.Tensor, block=_BLOCK):
        from cuda.bindings import driver

        (err,) = driver.cuLaunchKernel(
            self.function(name),
            (_N + block - 1) // block,
            1,
            1,
            block,
            1,
            1,
            0,
            torch.cuda.current_stream().cuda_stream,
            (
                (src.data_ptr(), dst.data_ptr(), _N),
                (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int),
            ),
            0,
        )
        self.assertEqual(int(err), 0)

    def _op(self, name: str, block=_BLOCK):
        """A one-kernel op on a fixed input, returning a fresh output."""
        src = torch.zeros(_N, device="cuda")

        def run():
            dst = torch.empty(_N, device="cuda")
            self._launch(name, src, dst, block)
            return dst

        return run

    def _capture(self, mgr: SwappableGraphKernels):
        bufs = [torch.zeros(_N, device="cuda") for _ in range(_LAYERS + 1)]
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph), mgr.capturing():
            for layer in range(_LAYERS):
                with mgr.slot("add") as swappable:
                    self.assertTrue(swappable)
                    self._launch("add_one", bufs[layer], bufs[layer + 1])
        graph.instantiate()

        def replay() -> float:
            bufs[-1].fill_(-1.0)
            mgr.apply(graph)
            graph.replay()
            torch.cuda.synchronize()
            out = bufs[-1]
            self.assertTrue(bool((out == out[0]).all()))
            return float(out[0])

        return graph, replay

    def test_swap_and_rollback_in_place(self):
        mgr = SwappableGraphKernels()
        self.assertTrue(mgr.supported)
        graph, replay = self._capture(mgr)
        self.assertEqual(mgr.status()["slots"]["add"]["nodes"], _LAYERS)
        self.assertEqual(replay(), 3.0)

        version = mgr.publish("add", "two", launch=self._op("add_two"))
        self.assertEqual(version.tier, Tier.TRUSTED)
        self.assertEqual(replay(), 6.0)
        self.assertEqual(replay(), 6.0)

        # The kernel handle is enough when the caller already has it.
        mgr.publish("add", "one-by-handle", func=int(self.function("add_one_again")))
        self.assertEqual(replay(), 3.0)

        mgr.rollback("add")
        self.assertEqual(replay(), 6.0)
        mgr.rollback("add")
        self.assertEqual(replay(), 3.0)
        self.assertEqual(mgr.status()["slots"]["add"]["active"]["name"], "native")

        mgr.forget(graph)
        graph.reset()

    def test_reference_comparison_decides_the_tier(self):
        mgr = SwappableGraphKernels()
        graph, replay = self._capture(mgr)
        reference = self._op("add_one")

        exact = mgr.publish(
            "add", "again", launch=self._op("add_one_again"), reference=reference
        )
        self.assertEqual(exact.tier, Tier.VERIFIED)
        self.assertEqual(replay(), 3.0)

        with self.assertRaisesRegex(KernelSwapError, "differs"):
            mgr.publish(
                "add", "ish", launch=self._op("add_one_ish"), reference=reference
            )
        close = mgr.publish(
            "add",
            "ish",
            launch=self._op("add_one_ish"),
            reference=reference,
            atol=1e-3,
        )
        self.assertEqual(close.tier, Tier.TRUSTED)
        self.assertGreater(close.max_abs_err, 0.0)
        self.assertAlmostEqual(replay(), 3.00003, places=4)

        mgr.forget(graph)
        graph.reset()

    def test_other_parameter_layout_is_refused(self):
        if swappable_module._param_layout(int(self.function("add_one"))) is None:
            self.skipTest("this driver has no cuFuncGetParamInfo")
        mgr = SwappableGraphKernels()
        graph, replay = self._capture(mgr)
        with self.assertRaisesRegex(KernelSwapError, "parameter layout"):
            mgr.publish("add", "bad", func=int(self.function("other_params")))
        self.assertEqual(replay(), 3.0)
        mgr.forget(graph)
        graph.reset()

    def test_geometry_remap(self):
        mgr = SwappableGraphKernels()
        graph, replay = self._capture(mgr)

        def smaller_blocks(g: Geometry) -> Geometry:
            return Geometry(
                grid=((_N + 63) // 64, 1, 1),
                block=(64, 1, 1),
                shared_mem_bytes=g.shared_mem_bytes,
            )

        mgr.publish(
            "add", "two-64", launch=self._op("add_two", 64), geometry=smaller_blocks
        )
        self.assertEqual(replay(), 6.0)
        mgr.rollback("add")
        self.assertEqual(replay(), 3.0)
        mgr.forget(graph)
        graph.reset()


if __name__ == "__main__":
    unittest.main()

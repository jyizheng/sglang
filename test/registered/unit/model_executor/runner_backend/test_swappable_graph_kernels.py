"""CPU unit tests for ``SwappableGraphKernels`` and its ``FullCudaGraphBackend`` wiring."""

from __future__ import annotations

import contextlib
import copy
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import (
    full_cuda_graph_backend as full_backend_module,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils import (
    swappable_graph_kernels as swappable_module,
)
from sglang.srt.model_executor.runner_backend_utils.swappable_graph_kernels import (
    Geometry,
    KernelSwapError,
    SwappableGraphKernels,
    Tier,
    compare_outputs,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_KERNEL, _MEMCPY = 1, 2
_OK, _INVALID = 0, 1


class _FakeNode:
    def __init__(self, handle: int, kind: int = _KERNEL, func: int = 0):
        self._handle = handle
        self.kind = kind
        self.params = SimpleNamespace(
            func=func,
            gridDimX=8,
            gridDimY=1,
            gridDimZ=1,
            blockDimX=128,
            blockDimY=1,
            blockDimZ=1,
            sharedMemBytes=0,
        )

    def __int__(self) -> int:
        return self._handle


class _FakeGraph:
    def __init__(self, raw: int, graph_exec: int):
        self._raw = raw
        self._exec = graph_exec
        self.instantiated = False
        self.replays = 0
        self.reset_called = False

    def raw_cuda_graph(self) -> int:
        return self._raw

    def raw_cuda_graph_exec(self) -> int:
        return self._exec

    def instantiate(self) -> None:
        self.instantiated = True

    def replay(self) -> None:
        self.replays += 1

    def reset(self) -> None:
        self.reset_called = True


class _FakeRt:
    class cudaGraphNodeType:
        cudaGraphNodeTypeKernel = _KERNEL

    class cudaStreamCaptureStatus:
        cudaStreamCaptureStatusActive = 1

    def __init__(self, *, graph_handle: int, capture_id: int, nodes: list):
        self.graph_handle = graph_handle
        self.capture_id = capture_id
        self.nodes = nodes

    def cudaStreamGetCaptureInfo(self, _stream):
        return (_OK, 1, self.capture_id, self.graph_handle)

    def cudaGraphGetNodes(self, _graph, count):
        if count == 0:
            return (_OK, None, len(self.nodes))
        return (_OK, list(self.nodes), len(self.nodes))

    def cudaGraphNodeGetType(self, node: _FakeNode):
        return (_OK, node.kind)


class _FakeDrv:
    class CUresult:
        CUDA_SUCCESS = _OK
        CUDA_ERROR_INVALID_VALUE = _INVALID

    def __init__(self, layouts: dict):
        self.layouts = layouts
        # graph exec -> node handle -> params last written
        self.live: dict = {}
        self.set_calls = 0
        self.fail_funcs: set = set()

    def cuGraphKernelNodeGetParams(self, node: _FakeNode):
        return (_OK, copy.copy(node.params))

    def cuGraphExecKernelNodeSetParams(self, graph_exec, node, params):
        if params.func in self.fail_funcs:
            return (_INVALID,)
        self.set_calls += 1
        self.live.setdefault(graph_exec, {})[int(node)] = params
        return (_OK,)

    def cuFuncGetParamInfo(self, func, index):
        layout = self.layouts[func]
        if index >= len(layout):
            return (_INVALID, 0, 0)
        return (_OK, *layout[index])

    def funcs(self, graph_exec) -> dict:
        return {h: p.func for h, p in self.live.get(graph_exec, {}).items()}


_PTR_INT = ((0, 8), (8, 4))
_PTR_PTR = ((0, 8), (8, 8))


@contextlib.contextmanager
def _patched(fake_rt: _FakeRt, fake_drv: _FakeDrv):
    with (
        mock.patch.object(swappable_module, "rt", fake_rt),
        mock.patch.object(swappable_module, "drv", fake_drv),
        mock.patch.object(swappable_module, "_KERNEL_NODE", _KERNEL),
        mock.patch.object(swappable_module, "_SUCCESS", _OK),
        mock.patch.object(
            swappable_module,
            "checkCudaErrors",
            side_effect=lambda r: (
                None if len(r) == 1 else (r[1] if len(r) == 2 else r[1:])
            ),
        ),
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
        mock.patch(
            "torch.cuda.current_stream",
            return_value=SimpleNamespace(cuda_stream=99),
        ),
    ):
        yield


def _make_backend():
    device_module = SimpleNamespace(
        synchronize=mock.Mock(),
        graph=mock.Mock(side_effect=lambda **kw: contextlib.nullcontext()),
    )
    runner = SimpleNamespace(
        device_module=device_module,
        num_tokens_per_bs=1,
        capture_forward_mode=SimpleNamespace(name="DECODE"),
        enable_profile_cuda_graph=False,
    )
    tp_group = SimpleNamespace(barrier=mock.Mock())
    with mock.patch.object(
        full_backend_module,
        "get_parallel",
        return_value=SimpleNamespace(tp_group=tp_group),
    ):
        return FullCudaGraphBackend(runner)


class TestSwappableGraphKernels(CustomTestCase):
    def test_publish_apply_rollback_and_forget(self):
        nodes: list = []
        fake_rt = _FakeRt(graph_handle=100, capture_id=1, nodes=nodes)
        fake_drv = _FakeDrv({0xA: _PTR_INT, 0xB: _PTR_INT, 0xC: _PTR_INT})
        mgr = SwappableGraphKernels()
        graph = _FakeGraph(raw=100, graph_exec=200)

        with _patched(fake_rt, fake_drv):
            # Outside a kept-graph capture the slot stays fixed.
            with mgr.slot("attn") as swappable:
                self.assertFalse(swappable)
                nodes.append(_FakeNode(10, func=0xA))

            # Entered once per layer; non-kernel nodes are not part of the slot.
            for handle in (11, 12):
                with mgr.capturing(), mgr.slot("attn") as swappable:
                    self.assertTrue(swappable)
                    nodes.append(_FakeNode(handle, func=0xA))
                    nodes.append(_FakeNode(handle + 20, kind=_MEMCPY))
            self.assertEqual([int(n) for n in mgr._nodes[100]["attn"]], [11, 12])

            # Nothing published: replay does not touch the driver.
            mgr.apply(graph)
            self.assertEqual(fake_drv.set_calls, 0)

            v1 = mgr.publish("attn", "v1", func=0xB)
            self.assertEqual(v1.tier, Tier.TRUSTED)
            self.assertTrue(v1.signature_checked)
            mgr.apply(graph)
            mgr.apply(graph)  # deduplicated
            self.assertEqual(fake_drv.funcs(200), {11: 0xB, 12: 0xB})
            self.assertEqual(fake_drv.set_calls, 2)

            mgr.publish("attn", "v2", func=0xC)
            mgr.apply(graph)
            self.assertEqual(fake_drv.funcs(200), {11: 0xC, 12: 0xC})
            self.assertEqual(mgr.status()["slots"]["attn"]["active"]["name"], "v2")

            self.assertIs(mgr.rollback("attn"), v1)
            mgr.apply(graph)
            self.assertEqual(fake_drv.funcs(200), {11: 0xB, 12: 0xB})

            self.assertIsNone(mgr.rollback("attn"))
            mgr.apply(graph)
            self.assertEqual(fake_drv.funcs(200), {11: 0xA, 12: 0xA})
            self.assertEqual(
                mgr.status()["slots"]["attn"]["active"]["tier"], Tier.NATIVE.name
            )

            mgr.forget(graph)
            self.assertNotIn(100, mgr._nodes)
            self.assertEqual(mgr._state, {})

    def test_parameter_layout_mismatch_is_refused(self):
        nodes: list = []
        fake_rt = _FakeRt(graph_handle=100, capture_id=1, nodes=nodes)
        fake_drv = _FakeDrv({0xA: _PTR_INT, 0xB: _PTR_PTR})
        mgr = SwappableGraphKernels()
        graph = _FakeGraph(raw=100, graph_exec=200)

        with _patched(fake_rt, fake_drv):
            # Published before any capture: nothing to compare against yet.
            early = mgr.publish("attn", "early", func=0xB)
            self.assertFalse(early.signature_checked)

            with mgr.capturing(), mgr.slot("attn"):
                nodes.append(_FakeNode(11, func=0xA))

            # The first replay finds the mismatch, withdraws it, stays native.
            mgr.apply(graph)
            self.assertEqual(fake_drv.set_calls, 1)
            self.assertEqual(fake_drv.funcs(200), {11: 0xA})
            self.assertIsNone(mgr.active("attn"))
            self.assertEqual(mgr.status()["withdrawn"][0]["name"], "early")

            # Published after capture: refused up front.
            with self.assertRaisesRegex(KernelSwapError, "parameter layout"):
                mgr.publish("attn", "late", func=0xB)
            self.assertIsNone(mgr.active("attn"))

    def test_failed_apply_withdraws_and_restores_previous(self):
        nodes = [_FakeNode(11, func=0xA), _FakeNode(12, func=0xA)]
        fake_rt = _FakeRt(graph_handle=100, capture_id=1, nodes=[])
        fake_drv = _FakeDrv({0xA: _PTR_INT, 0xB: _PTR_INT, 0xC: _PTR_INT})
        mgr = SwappableGraphKernels()
        graph = _FakeGraph(raw=100, graph_exec=200)

        with _patched(fake_rt, fake_drv):
            with mgr.capturing(), mgr.slot("attn"):
                fake_rt.nodes.extend(nodes)
            good = mgr.publish("attn", "good", func=0xB)
            mgr.apply(graph)

            mgr.publish("attn", "other-context", func=0xC)
            fake_drv.fail_funcs.add(0xC)
            mgr.apply(graph)
            self.assertIs(mgr.active("attn"), good)
            self.assertEqual(fake_drv.funcs(200), {11: 0xB, 12: 0xB})
            self.assertEqual(
                [w["name"] for w in mgr.status()["withdrawn"]], ["other-context"]
            )

    def test_multi_kernel_slot_needs_replaces(self):
        fake_rt = _FakeRt(graph_handle=100, capture_id=1, nodes=[])
        fake_drv = _FakeDrv(
            {0xA: _PTR_INT, 0xB: _PTR_INT, 0xD: _PTR_PTR, 0xE: _PTR_PTR}
        )
        mgr = SwappableGraphKernels()
        graph = _FakeGraph(raw=100, graph_exec=200)

        with _patched(fake_rt, fake_drv):
            with mgr.capturing(), mgr.slot("mlp"):
                fake_rt.nodes.extend([_FakeNode(11, func=0xA), _FakeNode(12, func=0xD)])
            with self.assertRaisesRegex(KernelSwapError, "replaces_launch"):
                mgr.publish("mlp", "ambiguous", func=0xB)

            with mock.patch.object(mgr, "_probe_func", return_value=0xA):
                mgr.publish("mlp", "gate", func=0xB, replaces_launch=lambda: None)
            mgr.apply(graph)
            self.assertEqual(fake_drv.funcs(200), {11: 0xB, 12: 0xD})

            # The next version replaces the other kernel; the first one's
            # node returns to native.
            with mock.patch.object(mgr, "_probe_func", return_value=0xD):
                mgr.publish("mlp", "act", func=0xE, replaces_launch=lambda: None)
            mgr.apply(graph)
            self.assertEqual(fake_drv.funcs(200), {11: 0xA, 12: 0xE})

    def test_geometry_is_remapped_from_the_captured_launch(self):
        fake_rt = _FakeRt(graph_handle=100, capture_id=1, nodes=[])
        fake_drv = _FakeDrv({0xA: _PTR_INT, 0xB: _PTR_INT})
        mgr = SwappableGraphKernels()
        graph = _FakeGraph(raw=100, graph_exec=200)

        def halve_blocks(g: Geometry) -> Geometry:
            return Geometry(
                grid=(g.grid[0] * 2, 1, 1),
                block=(g.block[0] // 2, 1, 1),
                shared_mem_bytes=4096,
            )

        with _patched(fake_rt, fake_drv):
            with mgr.capturing(), mgr.slot("attn"):
                fake_rt.nodes.append(_FakeNode(11, func=0xA))
            mgr.publish("attn", "v1", func=0xB, geometry=halve_blocks)
            mgr.apply(graph)
            live = fake_drv.live[200][11]
            self.assertEqual((live.gridDimX, live.blockDimX), (16, 64))
            self.assertEqual(live.sharedMemBytes, 4096)

            mgr.rollback("attn")
            mgr.apply(graph)
            live = fake_drv.live[200][11]
            self.assertEqual((live.gridDimX, live.blockDimX), (8, 128))
            self.assertEqual(live.sharedMemBytes, 0)

    def test_reference_comparison_sets_the_tier(self):
        ref = torch.tensor([1.0, 2.0, float("nan")])
        self.assertEqual(compare_outputs(ref, ref.clone()), (Tier.VERIFIED, 0.0))
        self.assertEqual(compare_outputs((ref, [ref]), (ref, [ref]))[0], Tier.VERIFIED)

        near = ref + torch.tensor([1e-6, 0.0, 0.0])
        tier, err = compare_outputs(ref, near, atol=1e-4)
        self.assertEqual(tier, Tier.TRUSTED)
        self.assertGreater(err, 0.0)

        with self.assertRaisesRegex(KernelSwapError, "differs"):
            compare_outputs(ref, near)
        with self.assertRaisesRegex(KernelSwapError, "beyond the tolerance"):
            compare_outputs(ref, ref + 1.0, atol=1e-4)
        with self.assertRaisesRegex(KernelSwapError, "output mismatch"):
            compare_outputs(ref, ref.double())
        # -0.0 == 0.0 numerically but not bitwise.
        with self.assertRaises(KernelSwapError):
            compare_outputs(torch.tensor([0.0]), torch.tensor([-0.0]))

    def test_publish_runs_the_reference_and_enforces_min_tier(self):
        fake_rt = _FakeRt(graph_handle=100, capture_id=1, nodes=[])
        fake_drv = _FakeDrv({0xB: _PTR_INT})
        mgr = SwappableGraphKernels()
        out = torch.arange(4.0)

        with (
            _patched(fake_rt, fake_drv),
            mock.patch.object(mgr, "_probe_func", return_value=0xB),
        ):
            exact = mgr.publish(
                "attn", "exact", launch=lambda: out.clone(), reference=lambda: out
            )
            self.assertEqual(exact.tier, Tier.VERIFIED)

            with self.assertRaises(KernelSwapError):
                mgr.publish(
                    "attn", "wrong", launch=lambda: out + 1, reference=lambda: out
                )

            mgr.min_tier = Tier.VERIFIED
            with self.assertRaisesRegex(KernelSwapError, "requires VERIFIED"):
                mgr.publish("attn", "unchecked", launch=lambda: out)
            with self.assertRaisesRegex(KernelSwapError, "requires VERIFIED"):
                mgr.publish(
                    "attn",
                    "close",
                    launch=lambda: out + 1e-6,
                    reference=lambda: out,
                    atol=1e-3,
                )
            self.assertEqual(mgr.status()["slots"]["attn"]["published"], ["exact"])

            with self.assertRaisesRegex(KernelSwapError, "exactly one"):
                mgr.publish("attn", "both", launch=lambda: out, func=0xB)

    def test_full_cuda_graph_backend_wires_keep_graph_apply_and_forget(self):
        backend = _make_backend()
        fake_graph = _FakeGraph(raw=300, graph_exec=400)
        fake_swappable = mock.MagicMock(keep_graph=True, supported=True)
        fake_skippable = mock.MagicMock(keep_graph=False, supported=True)
        shape = ShapeKey(size=4)

        with (
            mock.patch.object(full_backend_module, "SWAPPABLE", fake_swappable),
            mock.patch.object(full_backend_module, "SKIPPABLE", fake_skippable),
            mock.patch("torch.cuda.CUDAGraph", return_value=fake_graph) as graph_cls,
            mock.patch.object(full_backend_module, "_upload_cuda_graph"),
            mock.patch.object(
                full_backend_module, "has_replay_hooks", return_value=False
            ),
            mock.patch.object(full_backend_module, "sync_graph_pool_reader_events"),
        ):
            backend.capture_one(shape, lambda: "ok")
            graph_cls.assert_called_once_with(keep_graph=True)
            fake_swappable.capturing.assert_called_once_with()
            fake_skippable.capturing.assert_not_called()
            self.assertTrue(fake_graph.instantiated)

            self.assertEqual(backend.replay(shape, SimpleNamespace()), "ok")
            fake_swappable.apply.assert_called_once_with(fake_graph)
            self.assertEqual(fake_graph.replays, 1)

            backend.cleanup()
            fake_swappable.forget.assert_called_once_with(fake_graph)


if __name__ == "__main__":
    unittest.main()

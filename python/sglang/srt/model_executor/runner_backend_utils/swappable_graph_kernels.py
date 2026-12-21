"""Hot-swap the kernel behind captured CUDA-graph nodes without a recapture.

A *slot* names the kernel launches recorded inside ``SWAPPABLE.slot(name)``
during a kept-graph capture. ``publish`` binds a replacement kernel to a slot;
the next replay of each graph rewrites its nodes in place with
``cuGraphExecKernelNodeSetParams``. ``rollback`` removes the newest
publication, and the nodes return to the previous one or to the captured
(native) kernel, whose parameters stay in the kept graph template.

Limits, all from the CUDA graph API:

* One node is replaced by one node. Fusing or splitting kernels changes the
  topology and needs a recapture.
* The replacement reuses the captured arguments, so it must take the same
  parameter layout. ``cuFuncGetParamInfo`` is compared when the driver has it.
* The replacement must live in the same CUDA context.
* A batch shares one replay, so the finest scope is a replay, not a request.

Call ``publish`` and ``rollback`` from any thread; nodes are only rewritten by
``apply`` on the thread that replays the graph, between replays.
"""

from __future__ import annotations

import contextlib
import enum
import logging
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.cuda_utils import (
    checkCudaErrors,
    rt,
)

try:
    from cuda.bindings import driver as drv
except ImportError:
    drv = None

logger = logging.getLogger(__name__)

_KERNEL_NODE = None
_SUCCESS = None
if rt is not None and drv is not None and torch.version.hip is None:
    try:
        _KERNEL_NODE = rt.cudaGraphNodeType.cudaGraphNodeTypeKernel
        _SUCCESS = drv.CUresult.CUDA_SUCCESS
        _ = (
            rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive,
            rt.cudaStreamGetCaptureInfo,
            rt.cudaGraphGetNodes,
            rt.cudaGraphNodeGetType,
            drv.cuGraphKernelNodeGetParams,
            drv.cuGraphExecKernelNodeSetParams,
        )
    except AttributeError:
        _KERNEL_NODE = None


class KernelSwapError(RuntimeError):
    """A publication was refused or could not be applied."""


class Tier(enum.IntEnum):
    """How much a publication was checked before it went live."""

    TRUSTED = 1  # unchecked, or equal to the reference only within a tolerance
    VERIFIED = 2  # bitwise equal to the reference on the given inputs
    NATIVE = 3  # the kernel that was captured


@dataclass(frozen=True)
class Geometry:
    grid: Tuple[int, int, int]
    block: Tuple[int, int, int]
    shared_mem_bytes: int


@dataclass
class KernelVersion:
    slot: str
    name: str
    func: int
    tier: Tier
    # Native kernel this version replaces; None means the slot's only kernel.
    replaces: Optional[int] = None
    # Maps the captured launch geometry to the replacement's.
    geometry: Optional[Callable[[Geometry], Geometry]] = None
    max_abs_err: float = 0.0
    signature_checked: bool = False
    # Keeps the replacement's module loaded for as long as it is published.
    keepalive: Any = field(default=None, repr=False)
    id: int = 0


def _drv_check(result) -> Any:
    if drv is None:
        raise KernelSwapError("cuda.bindings.driver is not available")
    if result[0] != _SUCCESS:
        raise KernelSwapError(f"CUDA driver error {result[0]!r}")
    if len(result) == 1:
        return None
    return result[1] if len(result) == 2 else result[1:]


def _graph_kernel_nodes(graph) -> List:
    _, n = checkCudaErrors(rt.cudaGraphGetNodes(graph, 0))
    if not n:
        return []
    nodes = checkCudaErrors(rt.cudaGraphGetNodes(graph, n))[0] or []
    return [
        node
        for node in nodes
        if checkCudaErrors(rt.cudaGraphNodeGetType(node)) == _KERNEL_NODE
    ]


def _node_func(node) -> int:
    return int(_drv_check(drv.cuGraphKernelNodeGetParams(node)).func)


def _param_layout(func: int) -> Optional[Tuple[Tuple[int, int], ...]]:
    """(offset, size) of every kernel parameter, or None when unknown."""
    get_info = getattr(drv, "cuFuncGetParamInfo", None)
    if get_info is None:
        return None
    layout: List[Tuple[int, int]] = []
    for index in range(4096):
        try:
            result = get_info(func, index)
        except Exception:
            return None
        if result[0] != _SUCCESS:
            invalid_value = getattr(drv.CUresult, "CUDA_ERROR_INVALID_VALUE", None)
            # Past the last parameter the driver reports an invalid value.
            return tuple(layout) if result[0] == invalid_value else None
        layout.append((int(result[1]), int(result[2])))
    return None


def _as_tensors(output: Any) -> List[torch.Tensor]:
    if torch.is_tensor(output):
        return [output]
    if isinstance(output, (list, tuple)):
        return [t for item in output for t in _as_tensors(item)]
    return []


def compare_outputs(
    reference: Any, candidate: Any, *, rtol: float = 0.0, atol: float = 0.0
) -> Tuple[Tier, float]:
    """Tier a candidate's outputs earn against the reference's.

    Bitwise-equal outputs are VERIFIED. Outputs within ``rtol``/``atol`` are
    TRUSTED. Anything else raises.
    """
    ref, cand = _as_tensors(reference), _as_tensors(candidate)
    if not ref or len(ref) != len(cand):
        raise KernelSwapError(
            f"reference returned {len(ref)} tensors and the candidate {len(cand)}"
        )
    bitwise, max_abs_err = True, 0.0
    for a, b in zip(ref, cand):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise KernelSwapError(
                f"output mismatch: {tuple(a.shape)} {a.dtype} vs "
                f"{tuple(b.shape)} {b.dtype}"
            )
        if a.numel() == 0:
            continue
        a, b = a.contiguous(), b.contiguous()
        if torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
            continue
        bitwise = False
        if not (rtol or atol) or not torch.allclose(
            a, b, rtol=rtol, atol=atol, equal_nan=True
        ):
            raise KernelSwapError(
                "candidate output differs from the reference"
                + (" beyond the tolerance" if rtol or atol else "")
            )
        diff = (a.double() - b.double()).abs()
        max_abs_err = max(max_abs_err, float(diff.nan_to_num(0.0).max()))
    return (Tier.VERIFIED if bitwise else Tier.TRUSTED), max_abs_err


class SwappableGraphKernels:
    def __init__(self) -> None:
        # Set before capture so backends keep the raw graph.
        self.keep_graph: bool = False
        # Publications below this tier are refused.
        self.min_tier: Tier = Tier.TRUSTED
        self._capturing = ContextVar("swappable_graph_capture", default=False)
        self._lock = threading.Lock()
        self._next_id = 1
        self._published: Dict[str, List[KernelVersion]] = {}
        self._withdrawn: List[Tuple[KernelVersion, str]] = []
        # raw graph -> slot -> kernel nodes
        self._nodes: Dict[int, Dict[str, List]] = {}
        # Guard against CUDA raw graph handle address reuse across recaptures.
        self._capture_id: Dict[int, int] = {}
        # (graph exec, capture id) -> slot -> applied version id (0 = native)
        self._state: Dict[Tuple[int, int], Dict[str, int]] = {}
        self._layout_ok: Dict[Tuple[int, int], Optional[bool]] = {}

    @property
    def supported(self) -> bool:
        return _KERNEL_NODE is not None and torch.cuda.is_available()

    # ---- capture ---------------------------------------------------------

    @contextlib.contextmanager
    def capturing(self) -> Iterator[None]:
        """Allow slots during a backend's kept-graph capture."""
        token = self._capturing.set(True)
        try:
            yield
        finally:
            self._capturing.reset(token)

    @contextlib.contextmanager
    def slot(self, name: str) -> Iterator[bool]:
        """Record the kernel nodes launched inside as slot ``name``.

        Yields whether the launches can be swapped on replay. A slot entered
        several times in one capture (once per layer) collects all of them.
        """
        before = None
        if (
            self._capturing.get()
            and self.supported
            and torch.cuda.is_current_stream_capturing()
        ):
            try:
                info = checkCudaErrors(
                    rt.cudaStreamGetCaptureInfo(torch.cuda.current_stream().cuda_stream)
                )
                status, capture_id, graph = info[0], int(info[1]), info[2]
                if (
                    status == rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
                    and graph
                    and int(graph)
                ):
                    before = {int(n) for n in _graph_kernel_nodes(graph)}
            except (RuntimeError, IndexError):
                logger.warning("Cannot read the capture graph; slot %s is fixed.", name)
        yield before is not None
        if before is None:
            return
        added = [n for n in _graph_kernel_nodes(graph) if int(n) not in before]
        if not added:
            return
        raw = int(graph)
        if self._capture_id.get(raw) != capture_id:
            self._nodes[raw] = {}
            self._capture_id[raw] = capture_id
        self._nodes[raw].setdefault(name, []).extend(added)

    # ---- publications ----------------------------------------------------

    def publish(
        self,
        slot: str,
        name: str,
        *,
        launch: Optional[Callable[[], Any]] = None,
        func: Optional[int] = None,
        reference: Optional[Callable[[], Any]] = None,
        replaces_launch: Optional[Callable[[], Any]] = None,
        geometry: Optional[Callable[[Geometry], Geometry]] = None,
        rtol: float = 0.0,
        atol: float = 0.0,
    ) -> KernelVersion:
        """Bind a replacement kernel to ``slot``; it takes effect on the next replay.

        ``launch`` launches the replacement once, on any arguments; its kernel
        handle is read from a scratch capture on the calling thread. Pass
        ``func`` instead when the ``CUfunction`` handle is already known.

        ``reference`` launches the kernel being replaced on the same inputs as
        ``launch``. When given, both run eagerly and their returned tensors are
        compared (see ``compare_outputs``); a mismatch refuses the publication.

        ``replaces_launch`` names the native kernel to replace in a slot that
        recorded more than one distinct kernel.
        """
        if not self.supported:
            raise KernelSwapError("kernel swapping needs CUDA and cuda.bindings")
        if (launch is None) == (func is None):
            raise KernelSwapError("pass exactly one of launch or func")

        tier, max_abs_err = Tier.TRUSTED, 0.0
        if reference is not None:
            if launch is None:
                raise KernelSwapError("reference needs launch to compare against")
            tier, max_abs_err = compare_outputs(
                reference(), launch(), rtol=rtol, atol=atol
            )
        if tier < self.min_tier:
            raise KernelSwapError(
                f"{slot}/{name} is {tier.name}; this process requires "
                f"{self.min_tier.name}"
            )

        version = KernelVersion(
            slot=slot,
            name=name,
            func=int(func) if func is not None else self._probe_func(launch),
            tier=tier,
            replaces=(
                self._probe_func(replaces_launch)
                if replaces_launch is not None
                else None
            ),
            geometry=geometry,
            max_abs_err=max_abs_err,
            keepalive=(launch, replaces_launch),
        )
        # Refuse now what apply() would refuse later, for graphs already captured.
        checked = [
            self._check_nodes(nodes, version)
            for groups in self._nodes.values()
            for nodes in [groups.get(slot)]
            if nodes
        ]
        version.signature_checked = bool(checked) and all(checked)
        with self._lock:
            version.id = self._next_id
            self._next_id += 1
            self._published.setdefault(slot, []).append(version)
        logger.info(
            "Published kernel %s/%s (id=%d, tier=%s, signature_checked=%s)",
            slot,
            name,
            version.id,
            tier.name,
            version.signature_checked,
        )
        return version

    def rollback(self, slot: str) -> Optional[KernelVersion]:
        """Remove the newest publication of ``slot``; returns the one now live."""
        with self._lock:
            stack = self._published.get(slot)
            if stack:
                stack.pop()
            return stack[-1] if stack else None

    def active(self, slot: str) -> Optional[KernelVersion]:
        stack = self._published.get(slot)
        return stack[-1] if stack else None

    def status(self) -> Dict[str, Any]:
        return {
            "slots": {
                slot: {
                    "graphs": sum(1 for g in self._nodes.values() if g.get(slot)),
                    "nodes": sum(len(g.get(slot, ())) for g in self._nodes.values()),
                    "active": (
                        {"name": v.name, "id": v.id, "tier": v.tier.name}
                        if (v := self.active(slot))
                        else {"name": "native", "id": 0, "tier": Tier.NATIVE.name}
                    ),
                    "published": [v.name for v in self._published.get(slot, ())],
                }
                for slot in sorted(
                    set(self._published) | {s for g in self._nodes.values() for s in g}
                )
            },
            "withdrawn": [
                {"slot": v.slot, "name": v.name, "reason": reason}
                for v, reason in self._withdrawn
            ],
        }

    # ---- replay ----------------------------------------------------------

    def apply(self, graph: torch.cuda.CUDAGraph) -> None:
        """Bring ``graph``'s nodes to the live publications. Call before replay."""
        if not self._nodes or not self.supported:
            return
        try:
            raw, graph_exec = (
                int(graph.raw_cuda_graph()),
                int(graph.raw_cuda_graph_exec()),
            )
        except RuntimeError:
            return
        groups = self._nodes.get(raw) if raw and graph_exec else None
        if not groups:
            return
        state = self._state.setdefault((graph_exec, self._capture_id.get(raw, 0)), {})
        for slot, nodes in groups.items():
            # A publication that cannot be applied is withdrawn, and the loop
            # settles on the one below it; native always applies.
            while True:
                version = self.active(slot)
                want = version.id if version is not None else 0
                if state.get(slot, 0) == want:
                    break
                try:
                    self._set_nodes(graph_exec, nodes, version)
                except Exception as exc:
                    if version is None:
                        raise
                    self._withdraw(version, str(exc))
                    # Some nodes may already carry the failed version.
                    state[slot] = -1
                    continue
                state[slot] = want
                break

    def forget(self, graph: torch.cuda.CUDAGraph) -> None:
        if not self._nodes and not self._state:
            return
        raw = 0
        with contextlib.suppress(RuntimeError):
            raw = int(graph.raw_cuda_graph())
        if raw:
            self._capture_id.pop(raw, None)
            self._nodes.pop(raw, None)
        with contextlib.suppress(RuntimeError):
            graph_exec = int(graph.raw_cuda_graph_exec())
            if graph_exec:
                for key in [k for k in self._state if k[0] == graph_exec]:
                    del self._state[key]

    # ---- internals -------------------------------------------------------

    def _probe_func(self, launch: Callable[[], Any]) -> int:
        """Kernel handle of the single kernel ``launch`` launches."""
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        # thread_local: a capture here must not fail CUDA calls on the replay thread.
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            launch()
        try:
            funcs = {_node_func(n) for n in _graph_kernel_nodes(graph.raw_cuda_graph())}
        finally:
            graph.reset()
        if len(funcs) != 1:
            raise KernelSwapError(
                f"the probe launch recorded {len(funcs)} distinct kernels; "
                "it must launch exactly one"
            )
        return funcs.pop()

    def _targets(self, nodes: Sequence, version: KernelVersion) -> List:
        """Nodes of a slot that ``version`` replaces."""
        natives = [(node, _node_func(node)) for node in nodes]
        distinct = {func for _, func in natives}
        if version.replaces is not None:
            if version.replaces not in distinct:
                raise KernelSwapError(
                    f"{version.slot}/{version.name}: the kernel it replaces was "
                    "not captured in this slot"
                )
            return [node for node, func in natives if func == version.replaces]
        if len(distinct) != 1:
            raise KernelSwapError(
                f"slot {version.slot} recorded {len(distinct)} distinct kernels; "
                "publish with replaces_launch"
            )
        return list(nodes)

    def _check_nodes(self, nodes: Sequence, version: KernelVersion) -> bool:
        """Raise when ``version`` cannot replace its targets; True when the
        parameter layouts were compared and match."""
        native = _node_func(self._targets(nodes, version)[0])
        key = (native, version.func)
        if key not in self._layout_ok:
            old, new = _param_layout(native), _param_layout(version.func)
            self._layout_ok[key] = None if old is None or new is None else old == new
        if self._layout_ok[key] is False:
            raise KernelSwapError(
                f"{version.slot}/{version.name}: parameter layout differs from "
                "the captured kernel"
            )
        return self._layout_ok[key] is True

    def _set_nodes(
        self, graph_exec: int, nodes: Sequence, version: Optional[KernelVersion]
    ) -> None:
        targets = set()
        if version is not None:
            targets = {int(node) for node in self._targets(nodes, version)}
            self._check_nodes(nodes, version)
        # Every node is rewritten, so the ones this version leaves alone drop
        # whatever an earlier version put there.
        for node in nodes:
            # The kept template still holds the captured parameters: start
            # from them every time, so native is always one call away.
            params = _drv_check(drv.cuGraphKernelNodeGetParams(node))
            if int(node) in targets:
                params.func = version.func
                if version.geometry is not None:
                    new = version.geometry(
                        Geometry(
                            grid=(params.gridDimX, params.gridDimY, params.gridDimZ),
                            block=(
                                params.blockDimX,
                                params.blockDimY,
                                params.blockDimZ,
                            ),
                            shared_mem_bytes=params.sharedMemBytes,
                        )
                    )
                    params.gridDimX, params.gridDimY, params.gridDimZ = new.grid
                    params.blockDimX, params.blockDimY, params.blockDimZ = new.block
                    params.sharedMemBytes = new.shared_mem_bytes
            _drv_check(drv.cuGraphExecKernelNodeSetParams(graph_exec, node, params))

    def _withdraw(self, version: KernelVersion, reason: str) -> None:
        with self._lock:
            stack = self._published.get(version.slot, [])
            if version in stack:
                stack.remove(version)
            self._withdrawn.append((version, reason))
        logger.error(
            "Withdrew kernel %s/%s (id=%d): %s",
            version.slot,
            version.name,
            version.id,
            reason,
        )


SWAPPABLE = SwappableGraphKernels()

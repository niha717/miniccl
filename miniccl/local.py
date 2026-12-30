"""Execute the C++ schedule on one CUDA device using a runtime-compiled kernel."""

import ctypes as ct
from functools import lru_cache

import torch
from cuda.bindings import driver as cu, nvrtc

from .schedule import ROOT, table


def checked(result):
    status, *values = result
    if int(status) != 0:
        raise RuntimeError(f"CUDA call failed: {status!r}")
    return values[0] if values else None


@lru_cache(maxsize=None)
def kernel(device):
    # Keep the module alive for the lifetime of the PyTorch primary context.
    major, minor = torch.cuda.get_device_capability(device)
    source = (ROOT / "src" / "local.cu").read_bytes()
    program = checked(nvrtc.nvrtcCreateProgram(source, b"local.cu", 0, [], []))
    try:
        opts = [f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++17"]
        result = nvrtc.nvrtcCompileProgram(program, len(opts), opts)
        if int(result[0]):
            log = b" " * checked(nvrtc.nvrtcGetProgramLogSize(program))
            checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace"))
        ptx = b" " * checked(nvrtc.nvrtcGetPTXSize(program))
        checked(nvrtc.nvrtcGetPTX(program, ptx))
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))
    module = checked(cu.cuModuleLoadData(ptx))
    return module, checked(cu.cuModuleGetFunction(module, b"ring_step"))


class LocalRing:
    """One in-place FP32 sum over rows. Use on the creating CUDA stream only."""

    def __init__(self, n, ranks):
        plan = table(n, ranks)
        self.device = torch.cuda.current_device()
        self.stream = torch.cuda.current_stream()
        self.shape = (ranks, n)
        self.plan = torch.tensor(list(plan), dtype=torch.int64, device=self.device)
        self.module, self.fn = kernel(self.device)
        self.blocks = min(65535, (n + ranks * 256 - 1) // (ranks * 256))
        self.handle = cu.CUstream(self.stream.cuda_stream)

    def sum_(self, rows, fused=True):
        if (rows.shape != self.shape or rows.dtype != torch.float32
                or not rows.is_contiguous() or rows.requires_grad
                or rows.device != self.stream.device or torch.cuda.current_stream() != self.stream):
            raise ValueError("expected detached contiguous CUDA FP32 rows on the creating stream")
        p, n = self.shape
        if not n or p == 1:
            return rows
        # In the baseline, dispatch each receiver separately. The optimized
        # path dispatches a 2D grid with one grid row per receiver.
        height = p if fused else 1
        for r in range(2 * (p - 1)):
            for first in range(0, p, height):
                args = (ct.c_void_p(rows.data_ptr()), ct.c_void_p(self.plan.data_ptr()),
                        ct.c_uint64(n), ct.c_int(p), ct.c_int(first), ct.c_int(r))
                ptrs = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
                checked(cu.cuLaunchKernel(self.fn, self.blocks, height, 1, 256, 1, 1,
                                          0, self.handle, ct.addressof(ptrs), 0))
        return rows

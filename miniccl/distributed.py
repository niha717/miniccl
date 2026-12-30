"""Single-node torchrun bootstrap and checked, in-place FP32 bindings."""

import argparse
import ctypes as ct
import json
import os
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

MODES = {"native": 0, "serial": 1, "pipeline": 2}


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser(description, training=False):
    cli = argparse.ArgumentParser(description=description)
    modes = (["stock"] if training else []) + list(MODES)
    cli.add_argument("--modes", nargs="+", choices=modes, default=modes)
    cli.add_argument("--tile", type=positive, default=65536, help="FP32 elements per tile")
    cli.add_argument("--warmup", type=positive, default=5 if training else 20)
    cli.add_argument("--iters", type=positive, default=20 if training else 100)
    cli.add_argument("--output", type=Path, help="also write JSON to this path on rank 0")
    return cli


def _library():
    default = Path(__file__).resolve().parents[1] / "build" / "libminiccl_nccl.so"
    lib = ct.CDLL(os.environ.get("MINICCL_NCCL_LIB", str(default)))
    ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int
    signatures = {
        "mc_error": (ct.c_char_p, []),
        "mc_id_bytes": (integer, []),
        "mc_unique_id": (integer, [ptr]),
        "mc_create": (ptr, [integer, integer, integer, ptr, size]),
        "mc_allreduce": (integer, [ptr, ptr, size, ptr, integer]),
        "mc_destroy": (integer, [ptr]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    return lib


class Ring:
    """One context per process. Calls enqueue work on the current CUDA stream."""

    def __init__(self, device, tile):
        self.device = device
        self.world = dist.get_world_size()
        self.lib = _library()
        if tile > ct.c_size_t(-1).value // 4:
            raise ValueError("tile would overflow byte count")
        uid = torch.empty(self.lib.mc_id_bytes(), dtype=torch.uint8, device="cpu")
        if dist.get_rank() == 0:
            self._check(self.lib.mc_unique_id(uid.data_ptr()))
        dist.broadcast(uid, src=0)
        self.ctx = self.lib.mc_create(dist.get_rank(), self.world, device.index, uid.data_ptr(), tile)
        self._check(not self.ctx)

    def _check(self, status):
        if status:
            msg = self.lib.mc_error() or b"unknown MiniCCL error"
            raise RuntimeError(msg.decode(errors="replace"))

    def sum_(self, tensor, mode):
        if not self.ctx:
            raise RuntimeError("context closed")
        if tensor.device != self.device or tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError("expected a contiguous local CUDA float32 buffer")
        if tensor.requires_grad:
            raise ValueError("call on detached buffers only")
        stream = torch.cuda.current_stream(self.device)
        self._check(self.lib.mc_allreduce(
            self.ctx, tensor.data_ptr(), tensor.numel(), stream.cuda_stream, MODES[mode]
        ))
        tensor.record_stream(stream)

    def close(self):
        if self.ctx:
            ctx, self.ctx = self.ctx, None
            self._check(self.lib.mc_destroy(ctx))


@contextmanager
def session(tile, training=False):
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("LOCAL_RANK", "-1"))
    if world < 2 or world != int(os.getenv("LOCAL_WORLD_SIZE", "0")):
        raise RuntimeError("use torchrun on one host with at least two GPU processes")
    if not 0 <= rank < world or torch.cuda.device_count() < world or not dist.is_nccl_available():
        raise RuntimeError("requires NCCL and one visible CUDA device per rank")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    # CPU control traffic never enters the custom communicator or CUDA timings.
    dist.init_process_group("gloo", timeout=timedelta(minutes=3))
    group, ring = None, None
    try:
        if training:
            group = dist.new_group(backend="nccl")
        ring = Ring(device, tile)
        yield ring, group
    finally:
        try:
            if ring is not None:
                ring.close()
        finally:
            if group is not None:
                dist.destroy_process_group(group)
            dist.destroy_process_group()


def slowest(values):
    data = torch.tensor(values, dtype=torch.float64, device="cpu")
    dist.all_reduce(data, op=dist.ReduceOp.MAX)
    return data


def timing(samples_ms):
    data = slowest(samples_ms)
    if not torch.isfinite(data).all() or data.min() <= 0:
        raise RuntimeError("invalid timing sample")
    return {
        "p50_ms": data.quantile(0.50).item(),
        "p95_ms": data.quantile(0.95).item(),
        "mean_ms": data.mean().item(),
    }


def report(args, rows, **metadata):
    devices = [None] * dist.get_world_size()
    dist.all_gather_object(devices, torch.cuda.get_device_name())
    if dist.get_rank() != 0:
        return
    result = {
        "devices": devices, "torch": torch.__version__, "cuda": torch.version.cuda,
        "torch_nccl": torch.cuda.nccl.version(),
        "config": {k: v for k, v in vars(args).items() if k != "output"},
        **metadata, "results": rows,
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)

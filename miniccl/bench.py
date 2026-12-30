"""Time in-place sums with CUDA events, excluding input reset and validation."""

import torch
import torch.distributed as dist

from .distributed import parser, positive, report, session, slowest, timing


def check(ring, mode, count):
    # Rank and index both vary. Integer-valued FP32 sums are exact here.
    rank, world = dist.get_rank(), ring.world
    index = torch.arange(count, device=ring.device, dtype=torch.int32).remainder_(251).float()
    data = (index + rank) * (rank + 1)
    ring.sum_(data, mode)
    expected = index * (world * (world + 1) // 2) + world * (world - 1) * (world + 1) // 3
    errors = (data != expected).sum().item()
    if slowest([errors]).item():
        raise AssertionError(f"{mode}: incorrect result on at least one rank for {count} elements")


def measure(ring, mode, count, args):
    data = torch.empty(count, dtype=torch.float32, device=ring.device)
    value = float(dist.get_rank() + 1)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
    # Prime lazy event allocation before measuring small transfers.
    for event in starts + stops:
        event.record()
    for _ in range(args.warmup):
        ring.sum_(data.fill_(value), mode)
    torch.cuda.synchronize()
    dist.barrier()
    with torch.cuda.nvtx.range(f"sum/{mode}/{count}"):
        for start, stop in zip(starts, stops):
            data.fill_(value)
            start.record()
            ring.sum_(data, mode)
            stop.record()
    torch.cuda.synchronize()
    stats = timing([a.elapsed_time(b) for a, b in zip(starts, stops)])
    if slowest([(data != ring.world * (ring.world + 1) // 2).sum().item()]).item():
        raise AssertionError("incorrect sum after repeated reductions")
    size = data.numel() * data.element_size()
    return {
        "mode": mode, "bytes": size, **stats,
        "algorithm_GB_s_at_p50": size / (stats["p50_ms"] * 1e6),
    }


def main():
    cli = parser(__doc__)
    cli.add_argument("--sizes", type=positive, nargs="+", help="FP32 element counts",
                     default=[1024, 16384, 262144, 1048576, 4194304, 16777216])
    args = cli.parse_args()
    with session(args.tile) as (ring, _):
        p = ring.world
        cases = sorted({0, 1, p - 1, p, p + 1, p * args.tile + 1, *args.sizes})
        rows = []
        for mode in args.modes:
            for count in cases:
                check(ring, mode, count)
            for count in args.sizes:
                rows.append(measure(ring, mode, count, args))
        report(args, rows, verified_elements=cases, clock="max rank per iteration, CUDA events")


if __name__ == "__main__":
    main()

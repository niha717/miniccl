"""Compare rank-wise and round-wise CUDA Graph replay on ONE physical GPU."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from .distributed import positive
from .local import LocalRing


def measure(n, p, warmup, iters):
    ring = LocalRing(n, p)
    inputs = torch.randint(-10, 11, (p, n), dtype=torch.float32, device="cuda")
    reference = inputs.sum(dim=0).expand_as(inputs)
    rows = torch.empty_like(inputs)
    graphs = {}
    for fused in (False, True):
        ring.sum_(rows.copy_(inputs), fused)
        # Capture only launches. Plan upload, tensor allocation, H2D, and
        # reset stay outside the timed region. Same data addresses per replay.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            ring.sum_(rows, fused)
        graphs[fused] = graph
        for _ in range(warmup):
            rows.copy_(inputs)
            graph.replay()
        torch.testing.assert_close(rows, reference, atol=0, rtol=0)

    pairs = {key: [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                   for _ in range(iters)] for key in graphs}
    for events in pairs.values():
        for begin, end in events:
            begin.record()
            end.record()
    torch.cuda.synchronize()
    for i in range(iters):
        for fused in (bool(i % 2), not bool(i % 2)):
            start, stop = pairs[fused][i]
            rows.copy_(inputs)
            start.record()
            graphs[fused].replay()
            stop.record()
    torch.cuda.synchronize()
    torch.testing.assert_close(rows, reference, atol=0, rtol=0)

    result = {"logical_ranks": p, "elements_per_rank": n}
    for fused, events in pairs.items():
        samples = [a.elapsed_time(b) * 1000 for a, b in events]
        if min(samples) <= 0:
            raise RuntimeError("event timing below clock precision")
        result["round" if fused else "rank"] = {
            "kernels": 2 * (p - 1) * (1 if fused else p),
            "p50_us": statistics.median(samples),
            "p95_us": statistics.quantiles(samples, n=100, method="inclusive")[94],
            "samples_us": samples,
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ranks", type=positive, default=4)
    cli.add_argument("--sizes", type=positive, nargs="+", default=[1024, 16384, 262144, 1186816, 4194304])
    cli.add_argument("--iters", type=positive, default=100)
    cli.add_argument("--warmup", type=positive, default=20)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.ranks < 2 or args.iters < 2:
        cli.error("require ranks >= 2 and iters >= 2")
    torch.manual_seed(717)
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = [measure(n, args.ranks, args.warmup, args.iters) for n in args.sizes]
    for row in rows:
        a, b = row["rank"], row["round"]
        print(f"{row['elements_per_rank']:>10} FP32/rank | rank vs round p50 (us) "
              f"{a['p50_us']:.3f} / {b['p50_us']:.3f} | p95 {a['p95_us']:.3f} / {b['p95_us']:.3f}")
    result = {"scope": "single-GPU CUDA Graph replay, simulated ranks only",
              "device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "cuda": torch.version.cuda, "seed": 717, "warmup": args.warmup,
              "iterations": args.iters, "results": rows}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Count actual kernel activities separately from timed replays. Requires CUPTI."""

import argparse
import json
from pathlib import Path

import torch

from .local import LocalRing


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    n, ranks = 1186816, 4
    ring = LocalRing(n, ranks)
    rows = torch.ones((ranks, n), device="cuda")
    ring.sum_(rows)
    torch.cuda.synchronize()
    counts = {}
    for fused in (False, True):
        rows.fill_(1)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            ring.sum_(rows, fused)
            torch.cuda.synchronize()
        events = [ev for ev in prof.events() if ev.device_type == torch.autograd.DeviceType.CUDA
                  and "ring_step" in ev.name]
        if len(events) != 2 * (ranks - 1) * (1 if fused else ranks):
            raise RuntimeError(f"unexpected CUDA activity count {len(events)}; check CUPTI support")
        torch.testing.assert_close(rows, torch.full_like(rows, ranks), rtol=0, atol=0)
        counts["round" if fused else "rank"] = len(events)
    report = {"scope": "single GPU, eager dispatch, torch.profiler CUDA activities",
              "device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "logical_ranks": ranks, "elements_per_rank": n, "ring_step_kernels": counts}
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

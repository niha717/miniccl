"""Validate a gradient hook against stock DDP, then time synthetic Transformer steps."""

import math
from time import perf_counter

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from .distributed import parser, positive, report, session, slowest, timing


class TinyTransformer(nn.Module):
    """Token classification workload. Every parameter participates in every step."""

    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(512, 128)
        self.positions = nn.Embedding(2048, 128)
        self.layers = nn.Sequential(*[
            nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True)
            for _ in range(4)
        ])
        self.head = nn.Linear(128, 512)

    def forward(self, tokens):
        positions = torch.arange(tokens.size(1), device=tokens.device)
        return self.head(self.layers(self.tokens(tokens) + self.positions(positions)))


def make_model() -> nn.Module:
    return TinyTransformer()


def average_hook(state, bucket):
    ring, mode, sizes, side_stream = state
    grad = bucket.buffer()
    sizes.append(grad.numel() * grad.element_size())
    # A custom DDP hook is responsible for averaging equal-size local batches.
    producer = torch.cuda.current_stream(grad.device)
    if side_stream is not None:
        side_stream.wait_stream(producer)
        grad.record_stream(side_stream)
    with torch.cuda.stream(side_stream if side_stream is not None else producer):
        ring.sum_(grad.detach().div_(ring.world), mode)
        if side_stream is None:
            producer.synchronize()
        # Set the result with the stream that waits on the transport current.
        # DDP's wait on a CUDA-aware Future orders subsequent gradient reads.
        future = torch.futures.Future(devices=[grad.device])
        future.set_result(grad)
    return future


def check_update(model, reference):
    params = list(model.parameters())
    current = (
        torch.cat([p.grad.flatten() for p in params]),
        torch.cat([p.detach().flatten() for p in params]),
    )
    if reference is None:
        if slowest([int(not torch.isfinite(x).all().item()) for x in current]).any():
            raise AssertionError("non-finite stock DDP result")
        return current, {}
    # Check each rank, then make every process fail together on any mismatch.
    stats = []
    for actual, expected in zip(current, reference):
        close = torch.isclose(actual, expected, rtol=1e-4, atol=1e-6)
        stats.extend([int(not close.all().item()), (actual - expected).abs().max().item()])
    bad_grad, grad_error, bad_param, param_error = slowest(stats).tolist()
    if bad_grad or bad_param:
        raise AssertionError(f"DDP mismatch: gradient={grad_error}, parameter={param_error}")
    return reference, {"max_grad_abs_error": grad_error, "max_param_abs_error": param_error}


def run(ring, group, args, mode, batch, reference):
    torch.manual_seed(7)
    model = DDP(make_model().to(ring.device), device_ids=[ring.device.index],
                process_group=group, bucket_cap_mb=args.bucket_mb)
    sizes = []
    if mode != "stock":
        side_stream = torch.cuda.Stream(device=ring.device) if args.async_hook else None
        model.register_comm_hook((ring, mode, sizes, side_stream), average_hook)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    tokens, targets = batch

    def step():
        sizes.clear()
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        optimizer.step()
        return loss.detach()

    # Exercise the initial DDP bucket and the next backward after bucket rebuild.
    step()
    step()
    reference, errors = check_update(model, reference)
    if mode not in args.modes:
        return reference, None
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    dist.barrier()
    samples = []
    with torch.cuda.nvtx.range(f"train/{mode}"):
        for _ in range(args.iters):
            start = perf_counter()
            last_loss = step()
            torch.cuda.synchronize()
            samples.append((perf_counter() - start) * 1000)
    stats = timing(samples)
    if slowest([int(not torch.isfinite(last_loss).item())]).item():
        raise AssertionError(f"non-finite loss after training in mode {mode}")
    # Stock DDP uses no hook. Report logged sizes only when PyTorch exposes them.
    if mode == "stock":
        logged = model._get_ddp_logging_data().get("rebuilt_bucket_sizes", "")
        sizes = [int(n) for n in logged.split(",") if n.strip()] if logged else None
    result = {
        "mode": mode, **stats, **errors, "bucket_bytes": sizes,
        "tokens_per_second": 1000 * tokens.numel() * ring.world / stats["mean_ms"],
    }
    return reference, result


def main():
    cli = parser(__doc__, training=True)
    cli.add_argument("--batch", type=positive, default=8, help="examples per rank")
    cli.add_argument("--seq", type=positive, default=128)
    cli.add_argument("--bucket-mb", type=float, default=1.0)
    cli.add_argument("--async-hook", action="store_true",
                     help="schedule custom reductions on a separate CUDA stream")
    args = cli.parse_args()
    if args.seq > 2048 or not math.isfinite(args.bucket_mb) or args.bucket_mb <= 0:
        cli.error("require seq <= 2048 and a finite positive bucket-mb")
    with session(args.tile, training=True) as (ring, group):
        generator = torch.Generator(device=ring.device).manual_seed(101 + dist.get_rank())
        batch = tuple(torch.randint(512, (args.batch, args.seq), device=ring.device,
                                    generator=generator) for _ in range(2))
        rows, reference = [], None
        for mode in dict.fromkeys(["stock", *args.modes]):
            reference, row = run(ring, group, args, mode, batch, reference)
            if row:
                rows.append(row)
        report(args, rows, clock="max rank per step, synchronized wall time",
               check="step 2 vs stock DDP, rtol=1e-4, atol=1e-6",
               workload="fixed synthetic token classification batch per rank, FP32 SGD",
               custom_hook="CUDA-aware Future on side stream" if args.async_hook
               else "synchronous caller stream")


if __name__ == "__main__":
    main()

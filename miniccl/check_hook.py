"""DDP hook integration on one GPU. Peers are synthetic, not network processes."""

import argparse
import copy
import json
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .local import LocalRing
from .train import make_model, average_hook


class ScaledPeers:
    """Construct 4 logical contributions g, 2g, 3g, 4g. Mean must be 2.5g."""

    world = 4

    def __init__(self):
        self.plans = {}

    def sum_(self, buf, mode):
        n = buf.numel()
        if n not in self.plans:
            self.plans[n] = LocalRing(n, self.world)
        rows = torch.stack([buf * k for k in range(1, self.world + 1)])
        buf.copy_(self.plans[n].sum_(rows)[0])


def run(use_side_stream):
    torch.manual_seed(717)
    device = torch.cuda.current_device()
    model = DDP(make_model().cuda(), device_ids=[device], bucket_cap_mb=1)
    reference = copy.deepcopy(model.module)
    stream = torch.cuda.Stream() if use_side_stream else None
    sizes = []
    model.register_comm_hook((ScaledPeers(), "local", sizes, stream), average_hook)
    optimizers = [torch.optim.SGD(m.parameters(), lr=0.01) for m in (model, reference)]
    worst = [0.0, 0.0]
    for _ in range(3):
        sizes.clear()
        x, y = torch.randint(512, (2, 2, 64), device="cuda")
        for opt, net in zip(optimizers, (model, reference)):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x).flatten(0, 1), y.flatten()).backward()
            if net is reference:
                for param in net.parameters():
                    param.grad.mul_(2.5)
            # Consume immediately, without synchronizing the side stream here.
            opt.step()
        for i, attr in enumerate(("grad", "data")):
            got, expected = [torch.cat([getattr(p, attr).flatten() for p in net.parameters()])
                             for net in (model, reference)]
            torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-6)
            worst[i] = max(worst[i], (got - expected).abs().max().item())
    if sum(sizes) != sum(p.numel() * 4 for p in model.parameters()):
        raise AssertionError("missing DDP bucket")
    return {"side_stream": use_side_stream, "last_bucket_bytes": sizes,
            "gradient_max_abs": worst[0], "parameter_max_abs": worst[1]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        store = dist.FileStore(str(Path(folder) / "group"), 1)
        dist.init_process_group("gloo", rank=0, world_size=1, store=store)
        try:
            results = [run(False), run(True)]
        finally:
            dist.destroy_process_group()
            del store
    data = {"scope": "one DDP process, one GPU, scaled synthetic peer gradients",
            "device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "steps_per_mode": 3, "checks": results}
    text = json.dumps(data, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()

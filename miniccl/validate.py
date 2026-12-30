"""Self-contained single-GPU correctness suite with an independent training oracle."""

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .local import LocalRing
from .train import make_model


def check_cases():
    count = 0
    for p in (1, 2, 3, 4, 5, 8):
        for n in (0, 1, 2, 3, 4, 5, 7, 8, 63, 255, 256, 257, 1025, 65537, 1048583):
            inputs = torch.randint(-100, 101, (p, n), dtype=torch.float32)
            expected = inputs.sum(dim=0).cuda().expand(p, -1)
            ring = LocalRing(n, p)
            for fused in (False, True):
                rows = ring.sum_(inputs.cuda(), fused)
                torch.testing.assert_close(rows, expected, atol=0, rtol=0)
                count += 1
    return count


def gradients(model, x, y):
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    return torch.cat([p.grad.detach().flatten() for p in model.parameters()])


def validate_training(ranks=4, steps=5, batch=2, seq=64):
    # All ranks use the same model state. Evaluate local batches sequentially
    # and compare their reduced gradients to one full global-batch backward.
    model = make_model().cuda()
    reference = copy.deepcopy(model)
    lr = 0.01
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    baseline = torch.optim.SGD(reference.parameters(), lr=lr)
    params = sum(p.numel() for p in model.parameters())
    ring = LocalRing(params, ranks)
    errors = []
    for _ in range(steps):
        tokens, targets = torch.randint(512, (2, ranks * batch, seq), device="cuda")
        global_grad = gradients(reference, tokens, targets)
        rows = torch.stack([gradients(model, x, y) for x, y in
                            zip(tokens.chunk(ranks), targets.chunk(ranks))])
        local_mean = rows.mean(0)
        ring.sum_(rows).div_(ranks)
        torch.testing.assert_close(rows, local_mean.expand_as(rows), atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(rows, global_grad.expand_as(rows), atol=1e-6, rtol=1e-4)
        offset = 0
        for p in model.parameters():
            p.grad.copy_(rows[0, offset:offset+p.numel()].view_as(p))
            offset += p.numel()
        optimizer.step()
        baseline.step()
        actual = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        expected = torch.nn.utils.parameters_to_vector(reference.parameters()).detach()
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)
        errors.append({
            "vs_local_mean_max_abs": (rows - local_mean).abs().max().item(),
            "vs_global_grad_max_abs": (rows - global_grad).abs().max().item(),
            "vs_global_params_max_abs": (actual - expected).abs().max().item(),
        })
    return {"model": "4-layer Transformer encoder, synthetic token classification",
            "parameters": params, "steps": steps, "logical_ranks": ranks,
            "local_batch": batch, "sequence": seq, "sgd_lr": lr,
            "global_rtol": 1e-4, "global_atol": 1e-6, "errors": errors}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    torch.manual_seed(717)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {"scope": "single GPU, no interconnect", "device": torch.cuda.get_device_name(),
              "torch": torch.__version__, "cuda": torch.version.cuda, "seed": 717,
              "exact_checks": check_cases(), "training": validate_training()}
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

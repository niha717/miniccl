"""Validate stored event samples and generate a compact chart using the stdlib."""

import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles
import sys
from xml.sax.saxutils import escape


def summarize(root):
    runs = [json.loads(file.read_text(encoding="utf8"))
            for file in sorted(root.glob("replay*.json"))]
    if not runs:
        raise ValueError("no replay samples")
    meta = {k: v for k, v in runs[0].items() if k != "results"}
    table = []
    for run in runs:
        if {k: v for k, v in run.items() if k != "results"} != meta:
            raise ValueError("incompatible runs")
        keys = []
        for row in run["results"]:
            p = row["logical_ranks"]
            keys.append((p, row["elements_per_rank"]))
            for name, factor in (("rank", p), ("round", 1)):
                record = row[name]
                values = record["samples_us"]
                if (record["kernels"] != 2 * (p - 1) * factor
                        or len(values) != meta["iterations"]
                        or not all(math.isfinite(v) and v > 0 for v in values)
                        or median(values) != record["p50_us"]
                        or not math.isclose(quantiles(values, n=100, method="inclusive")[94],
                                            record["p95_us"])):
                    raise ValueError(f"bad {name} record for {keys[-1]}")
        if run is runs[0]:
            expected = keys
        if keys != expected:
            raise ValueError("inconsistent workloads")
    for i, (ranks, n) in enumerate(expected):
        a, b, c, d = (median(run["results"][i][mode][metric] for run in runs)
                       for metric in ("p50_us", "p95_us") for mode in ("rank", "round"))
        table.append((ranks, n, a, b, c, d))
    return table, len(runs), meta["iterations"], meta["device"]


def chart(table, runs, iters, device):
    if len(set(row[0] for row in table)) != 1:
        raise ValueError("use one rank count per chart")
    height = 177 + len(table) * 54
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="860" height="{height}" '
           f'viewBox="0 0 860 {height}" role="img" aria-labelledby="title">',
           '<title id="title">Single-GPU CUDA replay latency by dispatch method</title>',
           '<style>text{font-family:Arial,sans-serif;fill:#142c45;font-size:15px}'
           '.big{font-size:23px;font-weight:700}.dim{fill:#50677f;font-size:14px}'
           '.gain{fill:#006952;font-weight:bold}</style>',
           f'<rect width="860" height="{height}" fill="#f5f8fc" rx="12"/>']

    def label(x, y, value, kind="", align="start"):
        svg.append(f'<text x="{x}" y="{y}" class="{kind}" text-anchor="{align}">{escape(value)}</text>')

    label(26, 39, "CUDA Graph replay   /   single GPU", "big")
    label(26, 68, f"{device}   ·   {table[0][0]} logical ranks   ·   "
          f"{runs} runs × {iters} samples   ·   median of run P50s", "dim")
    label(26, 109, "FP32 / rank", "dim")
    label(175, 109, "Round-wise time relative to rank-wise", "dim")
    label(638, 109, "P50 (µs)", "dim", "end")
    label(822, 109, "Reduction", "dim", "end")
    for i, (_, n, a, b, _, _) in enumerate(table):
        y = 143 + i * 54
        label(26, y+4, f"{n:,}")
        for ratio, color in ((1, "#d2deeb"), (b/a, "#087e76")):
            width = 298*ratio/max(1,b/a)
            svg.append(f'<rect x="175" y="{y-9}" width="{width:.1f}" height="15" rx="4" fill="{color}"/>')
        label(684, y+4, f"{a:.2f} → {b:.2f}", "", "end")
        label(822, y+4, f"{1-b/a:.1%}", "gain", "end")
    label(26, height-22, "Independent scale per row. Timings exclude input reset, graph capture and model compute.", "dim")
    return "\n".join(svg + ["</svg>", ""])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    table, runs, iters, device = summarize(args.root)
    path = args.root / "latency.svg"
    rendered = chart(table, runs, iters, device)
    if args.check:
        if path.read_text(encoding="utf8") != rendered:
            sys.exit("chart differs from recorded measurements")
    else:
        path.write_text(rendered, encoding="utf8")
    print("ranks  elements   rank_p50  round_p50  rank_p95  round_p95   p50_drop")
    for p, n, a, b, c, d in table:
        print(f"{p:5} {n:9} {a:10.3f} {b:10.3f} {c:9.3f} {d:10.3f} {1-b/a:10.1%}")


if __name__ == "__main__":
    main()

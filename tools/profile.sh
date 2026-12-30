#!/usr/bin/env bash
# Run on a single Linux host with at least two GPUs. Keep tracing separate from timing.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
nvidia-smi topo -m > runs/topology.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > runs/devices.csv
# Each rank traces only its own process. Distinct report names prevent concurrent writes.
torchrun --standalone --nproc-per-node="${GPUS:-2}" --no-python \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --output="runs/train-%q{LOCAL_RANK}-%p" \
  python -m miniccl.train --batch 8 --seq 128 --warmup 2 --iters 5 "$@"

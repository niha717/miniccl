"""ctypes adapter for the exact same Plan that drives the NCCL transport."""

import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_plan():
    filename = "miniccl_plan.dll" if os.name == "nt" else "libminiccl_plan.so"
    build = ROOT / "build"
    candidates = [build / filename, build / "Release" / filename, build / "Debug" / filename]
    path = os.getenv("MINICCL_PLAN_LIB") or next((p for p in candidates if p.exists()), candidates[0])
    lib = ct.CDLL(str(path))
    lib.mc_plan.argtypes = (ct.c_size_t, ct.c_int, ct.POINTER(ct.c_size_t))
    lib.mc_plan.restype = ct.c_int
    return lib.mc_plan


def table(n: int, ranks: int):
    """Flat records [round][rank][send_start, send_len, recv_start, recv_len]."""
    if not (1 <= ranks <= 256 and 0 <= n <= 2**63 - 1):
        raise ValueError("expected 1..256 simulated ranks and a non-negative int64 length")
    rows = (ct.c_size_t * (2 * (ranks - 1) * ranks * 4))()
    if load_plan()(n, ranks, rows):
        raise ValueError("C++ schedule rejected parameters")
    return rows

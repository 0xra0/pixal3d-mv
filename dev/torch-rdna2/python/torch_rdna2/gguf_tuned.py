# SPDX-License-Identifier: MIT
"""Offline-selected kernel table for repacked Q8_0 GEMM shapes.

Runtime never benchmarks.  The selectors key on GPU architecture, kernel and
packed-layout versions, M/N/K and output dtype; unknown shapes use the measured
default candidate.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

PACKED_LAYOUT_VERSION = 1
KERNEL_VERSION = "q8_packed_v1"
CANDIDATES = (1, 2, 4, 8)  # M-tile CTA group sizes, candidate_id 0..3
DEFAULT_CANDIDATE = 0

_TABLE_PATH = Path(__file__).resolve().parent / "data" / "gguf_tuned_v1.json"


def arch_key(device) -> str:
    import torch

    props = torch.cuda.get_device_properties(device)
    return f"{props.gcnArchName}|{props.multi_processor_count}"


@lru_cache(maxsize=1)
def _load_table():
    env = os.environ.get("TORCH_RDNA2_GGUF_TABLE")
    path = Path(env) if env else _TABLE_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (data.get("schema") != 1 or data.get("kernel") != KERNEL_VERSION
            or data.get("layout") != PACKED_LAYOUT_VERSION):
        return None
    return data


def select_candidate(m: int, n: int, k: int, out_dtype: str, device) -> int:
    table = _load_table()
    if not table:
        return DEFAULT_CANDIDATE
    arch = arch_key(device)
    if table.get("arch") != arch:
        return DEFAULT_CANDIDATE
    key = f"{m}x{n}x{k}:{out_dtype}"
    entry = table.get("decisions", {}).get(key)
    if not entry:
        return DEFAULT_CANDIDATE
    cand = int(entry.get("candidate", DEFAULT_CANDIDATE))
    return cand if 0 <= cand < len(CANDIDATES) else DEFAULT_CANDIDATE

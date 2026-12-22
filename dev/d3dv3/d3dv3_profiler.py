"""Optional deep profiler for the Direct3D-V3 cascade (PA_D3DV3_PROFILE=1).

Off by default; when enabled it records per-stage timings, denoising step
timings, sparse marching-cubes sub-stages, attention time, explicit CPU
transfers and VRAM pressure.  It does not change generation behavior.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

ENABLED = os.environ.get("PA_D3DV3_PROFILE") == "1"


class Recorder:
    def __init__(self):
        self.data = {"schema": 1, "enabled": ENABLED, "stages": [], "events": {}}
        self.step_events = []
        self.attention_events = []
        self.section_events = []

    def sync(self):
        if ENABLED:
            torch.cuda.synchronize()

    def timed(self, name, fn, *args, **kwargs):
        if not ENABLED:
            return fn(*args, **kwargs), None
        submitted = time.perf_counter()
        self.sync()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        returned = time.perf_counter()
        self.sync()
        finished = time.perf_counter()
        self._timeline(name, submitted, t0, returned, finished)
        dt = finished - t0
        self.data["events"][name] = self.data["events"].get(name, 0.0) + dt
        return out, dt

    def event_start(self):
        if not ENABLED:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def timed_gpu(self, name, fn, *args, **kwargs):
        """Time a GPU section with CUDA events; no per-section synchronization."""
        if not ENABLED:
            return fn(*args, **kwargs), None
        submitted = time.perf_counter()
        st = torch.cuda.Event(enable_timing=True); st.record()
        out = fn(*args, **kwargs)
        en = torch.cuda.Event(enable_timing=True); en.record()
        self.section_events.append((name, st, en))
        self._timeline(name, submitted, submitted, time.perf_counter())
        return out, None

    def _timeline(self, name, submitted, started, returned, synchronized=None):
        self.data.setdefault("timeline", []).append({
            "name": name, "submitted": submitted, "started": started,
            "returned": returned, "synchronized": synchronized,
        })

    def event_end(self, start, name):
        if not ENABLED or start is None:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.step_events.append((name, start, ev))
        return ev

    def attention(self, start, end):
        if ENABLED:
            self.attention_events.append((start, end))

    def step_callback(self, stage, started_at):
        if not ENABLED:
            return None
        stamps = self.data.setdefault("stage_steps", {}).setdefault(str(stage), [])
        stamps.append(started_at)
        start = self.event_start()

        def cb(_resolution, _step, _total):
            nonlocal start
            stamps.append(time.perf_counter())
            end = self.event_start()
            self.step_events.append((f"stage_{stage}_step", start, end))
            start = end
            self.data.setdefault("step_memory", {}).setdefault(str(stage), []).append({
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
            })

        return cb

    def memory(self, label):
        if not ENABLED:
            return
        torch.cuda.synchronize()
        self.data.setdefault("memory", {})[label] = {
            "allocated_mb": torch.cuda.memory_allocated() / 1e6,
            "reserved_mb": torch.cuda.memory_reserved() / 1e6,
            "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1e6,
        }

    def resolve_events(self):
        if not ENABLED:
            return
        torch.cuda.synchronize()
        groups = {}
        for name, start, end in self.step_events + self.section_events:
            groups.setdefault(name, []).append(start.elapsed_time(end))
        self.data["gpu_kernel_ms"] = groups
        for stage in self.data["stages"]:
            for field, value in tuple(stage.items()):
                label = f"stage_{stage['resolution']}_{field.removesuffix('_seconds')}"
                if value is None and field.endswith("_seconds") and label in groups:
                    stage[field] = sum(groups[label]) / 1e3
        self.data["attention_gpu_ms"] = [
            s.elapsed_time(e) for s, e in self.attention_events
        ]

    def dump(self, path=None):
        if not ENABLED:
            return
        self.resolve_events()
        out = Path(path or os.environ.get(
            "PA_D3DV3_PROFILE_OUT", ".benchmarks/phase3_d3dv3_deep_profile.json"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
        print(f"[d3dv3-profile] wrote {out}", flush=True)


RECORDER = Recorder()


def install_sparse_mc_hooks():
    """Wrap marching-cubes sub-stages when profiling is enabled."""
    if not ENABLED:
        return
    import direct3d.utils.sparse_mc as sm

    for name in ("surface_cells", "get_mesh", "fill_holes_torch"):
        original = getattr(sm, name)
        if getattr(original, "_profiled", False):
            continue

        def wrapped(*args, _name=name, _fn=original, **kwargs):
            out, _ = RECORDER.timed_gpu(f"mesh_{_name}", _fn, *args, **kwargs)
            return out

        wrapped._profiled = True
        setattr(sm, name, wrapped)

# SPDX-License-Identifier: Apache-2.0
"""In-process generation helper for the motionbricks runner.

Placed into motionbricks/docs/examples/ by setup_motionbricks.sh. Reads its job
from the environment (PA_MB_MODEL, PA_MB_SEGMENTS, PA_MB_CLIP, PA_MB_OUTPUT)
and writes a single NPZ containing the generated pose arrays plus the skeleton
used for BVH export. Upstream's generate_once.py is the reference for the loop.
Backend/precision are recorded in the report for provenance; the upstream rig
uses backend="auto" (CPU on Linux, DirectML on Windows, TensorRT on NVIDIA).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _rig import load_rig, sample_window  # noqa: E402
from motionbricks.model.contract import MODEL_POSES_PER_TOKEN, MODEL_SAMPLE_RATE  # noqa: E402


def main():
    model = os.environ["PA_MB_MODEL"]
    out = Path(os.environ["PA_MB_OUTPUT"])
    segments = int(os.environ["PA_MB_SEGMENTS"])
    clip_time = float(os.environ.get("PA_MB_CLIP_TIME", "1.0"))
    target_times = [float(t) for t in os.environ["PA_MB_TARGETS"].split(",")]
    clip = os.environ.get("PA_MB_CLIP") or None

    wp.init()
    if wp.is_cuda_available():
        wp.set_device("cuda:0")

    kwargs = {"clip_name": clip} if clip else {}
    rig = load_rig(model, **kwargs)
    engine = rig.engine
    motions = []
    with engine:
        skeleton_args = (rig.skeleton,) if rig.skeleton is not None else ()
        context = engine.create_input(*skeleton_args)
        target = engine.create_input(*skeleton_args)
        output = engine.create_output(*skeleton_args)
        context_poses = wp.empty_like(context.poses)
        target_poses = wp.empty_like(context.poses)
        sample_window(rig, clip_time - (MODEL_POSES_PER_TOKEN - 1) / MODEL_SAMPLE_RATE, context_poses)
        for target_time in target_times[:segments]:
            sample_window(rig, target_time, target_poses)
            context.update_from_poses(context_poses, stream=engine.stream)
            target.update_from_poses(target_poses, stream=engine.stream)
            engine.generate_animation(context, target, output)
            engine.synchronize()
            frames = output.num_frames
            motions.append(output.poses[:frames].numpy().copy())
            context_poses = wp.clone(output.poses[frames - MODEL_POSES_PER_TOKEN:frames])

    names = []
    parents = []
    if rig.skeleton is not None:
        names = list(rig.skeleton.joint_names)
        parents = [rig.skeleton.joint_parent(i) for i in range(len(names))]
    from motionbricks.model.contract import ModelRig
    is_soma = ModelRig(model) is ModelRig.SOMA
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        **{f"motion_{i}": a for i, a in enumerate(motions)},
        joint_names=np.array(names),
        joint_parents=np.array(parents, dtype=np.int32),
        sample_rate=np.array(MODEL_SAMPLE_RATE),
        meta=json.dumps({"model": model, "segments": len(motions),
                         "backend": os.environ["PA_MB_BACKEND"],
                         "layout": "transforms" if is_soma else "dof"}),
    )
    print(f"motionbricks generated {len(motions)} segment(s): {[a.shape[0] for a in motions]}", flush=True)


if __name__ == "__main__":
    main()

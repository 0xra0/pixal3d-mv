"""Generate a HumanML3D motion clip with AlayaLab FloodDiffusion2."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


FPS = 20
JOINTS = (
    "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1",
    "LeftFoot", "RightFoot", "Spine2", "LeftToeBase", "RightToeBase", "Neck",
    "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm", "LeftForeArm",
    "RightForeArm", "LeftHand", "RightHand",
)


def generate(repo, prompts, ends, seed):
    from collections import defaultdict
    from typing import Any

    import torch
    from omegaconf import DictConfig, ListConfig, OmegaConf
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode
    from models.diffusion_forcing_wan import DiffForcingWanModel

    cfg = OmegaConf.load(repo / "configs/df_humanml3d_263.yaml")
    cfg.dirs = {"deps": str(repo / "deps"), "checkpoints": str(repo / "checkpoints")}
    print("Loading HumanML3D and UMT5")
    model = DiffForcingWanModel(**OmegaConf.to_container(cfg.model.params, resolve=True)).eval()
    # Lightning bundled the OmegaConf training configuration with these weights.
    with torch.serialization.safe_globals([DictConfig, ListConfig, ContainerMetadata, Metadata,
                                           AnyNode, defaultdict, dict, int, list, Any]):
        checkpoint = torch.load(cfg.test_ckpt, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(checkpoint["state_dict"])
    # Upstream evaluation uses EMA parameters and the regular state dict's buffers.
    with torch.no_grad():
        for param, average in zip(model.parameters(), checkpoint["ema_state"]["shadow_params"], strict=True):
            param.copy_(average)
    del checkpoint

    with torch.inference_mode():
        # Cache the captions and unconditional embedding before moving the denoiser to VRAM.
        print("Encoding motion prompts")
        for text in [*prompts, ""]:
            model.text_module.encode([text], "cuda")
        model.text_module.text_encoder.model.cpu()
        model.cuda()
        batch = {"feature_length": torch.tensor([ends[-1]]), "text": [prompts], "feature_text_end": [ends]}
        torch.manual_seed(seed)
        print(f"Generating {ends[-1]} frames at {FPS} fps")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.generate(batch)
        features = output["generated"][0].float().cpu().numpy()
    if features.shape != (ends[-1], 263) or not np.isfinite(features).all():
        raise ValueError(f"Invalid HumanML3D output, expected {ends[-1]} finite 263D frames")
    return features


def write_bvh(path, parents, rest, rotations, translation):
    """Write local rotations in depth-first channel order, Y up, centimetres."""
    from scipy.spatial.transform import Rotation

    hierarchy = ["HIERARCHY"]
    order = []

    def xyz(vector):
        return " ".join(f"{v * 100:.6f}" for v in vector)

    def joint(j, indent):
        order.append(j)
        offset = rest[j] - rest[parents[j]] if j else np.zeros(3)
        channels = "3" if j else "6 Xposition Yposition Zposition"
        hierarchy.extend([
            f"{indent}{'JOINT' if j else 'ROOT'} {JOINTS[j]}", indent + "{",
            f"{indent}  OFFSET {xyz(offset)}",
            f"{indent}  CHANNELS {channels} Zrotation Xrotation Yrotation",
        ])
        children = [c for c, p in enumerate(parents) if p == j]
        for child in children:
            joint(child, indent + "  ")
        if not children:
            hierarchy.extend([indent + "  End Site", indent + "  {",
                              f"{indent}    OFFSET {xyz(offset * 0.35)}", indent + "  }"])
        hierarchy.append(indent + "}")

    joint(0, "")
    frames = len(translation)
    angles = Rotation.from_matrix(rotations[:, order].reshape(-1, 3, 3)).as_euler("ZXY")
    angles = np.degrees(np.unwrap(angles.reshape(frames, -1), axis=0))
    hierarchy.extend(["MOTION", f"Frames: {frames}", f"Frame Time: {1 / FPS:.8f}"])
    np.savetxt(path, np.column_stack([translation * 100, angles]), fmt="%.6f",
               header="\n".join(hierarchy), comments="")


def preview(path, poses, parents):
    """Render the exported skeleton from an oblique angle, with a stationary ground grid."""
    import cv2

    width, height = 960, 540
    view = np.array([[0.8, 0, -0.6], [0.12, -0.98, 0.16], [0.6, 0.2, 0.8]])
    camera = poses @ view.T
    lo, hi = camera.min(axis=(0, 1)), camera.max(axis=(0, 1))
    scale = min((width - 100) / (hi[0] - lo[0]), (height - 120) / (hi[1] - lo[1]))
    center = (lo[:2] + hi[:2]) / 2
    origin = np.array([width / 2, height / 2 + 12]) - center * scale
    pixels = np.rint(camera[:, :, :2] * scale + origin).astype(np.int32)
    base = np.full((height, width, 3), (32, 24, 18), np.uint8)
    floor = poses[:, [10, 11], 1].min()
    extent = int(np.abs(poses).max()) + 12
    for i in range(-extent, extent + 1):
        for segment in ([[i, floor, -extent], [i, floor, extent]],
                        [[-extent, floor, i], [extent, floor, i]]):
            a, b = np.rint(np.array(segment) @ view[:2].T * scale + origin).astype(np.int32)
            cv2.line(base, a, b, (52, 42, 32), 1, cv2.LINE_AA)

    command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
               "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for t, xy in enumerate(pixels):
            frame = base.copy()
            for j in np.argsort(camera[t, 1:, 2]) + 1:
                color = (238, 235, 225)
                if JOINTS[j].startswith("Left"):
                    color = (196, 218, 64)
                elif JOINTS[j].startswith("Right"):
                    color = (92, 161, 255)
                a, b = xy[parents[j]], xy[j]
                radius = max(3, round(scale * (0.085 if j == 15 else 0.03)))
                cv2.line(frame, a, b, color, max(3, round(scale * 0.045)), cv2.LINE_AA)
                cv2.circle(frame, b, radius, color, -1, cv2.LINE_AA)
            cv2.putText(frame, f"{(t + 1) / FPS:05.2f} s    {t + 1} / {len(poses)}",
                        (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (194, 185, 170), 1, cv2.LINE_AA)
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def main():
    parser = argparse.ArgumentParser(prog="pa.py flooddiffusion2", allow_abbrev=False)
    parser.add_argument("name")
    parser.add_argument("prompts", nargs="+", help="motion descriptions, one per equal-length segment")
    parser.add_argument("--frames", type=int, default=80, help="total frames at 20 fps (default 80)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rig", type=Path, help="also animate a SkinTokens Mixamo humanoid GLB in Blender")
    parser.add_argument("--no-preview", action="store_true", help="skip the MP4 and ffmpeg dependency")
    args = parser.parse_args()
    if args.frames < len(args.prompts) or not all(p.strip() for p in args.prompts):
        parser.error("each prompt needs text and at least one frame")
    if not 0 <= args.seed < 2**63:
        parser.error("seed must be in [0, 2^63)")
    if not args.no_preview and not shutil.which("ffmpeg"):
        parser.error("install ffmpeg or use --no-preview")
    if args.rig:
        from retarget import check_rig, retarget
        check_rig(args.rig)
    root = Path(__file__).resolve().parent / "dev/flooddiffusion2"
    repo = Path(os.environ.get("PA_FLOODDIFFUSION2_ROOT", root)) / "FloodDiffusion2"
    for asset in ("configs/df_humanml3d_263.yaml", "checkpoints/humanml3d_fk_60k/model.ckpt",
                  "deps/t5_umt5-xxl-enc-bf16/models_t5_umt5-xxl-enc-bf16.pth"):
        if not (repo / asset).is_file():
            parser.error(f"missing {repo / asset} - run setup_flooddiffusion2.sh first")
    sys.path.insert(0, str(repo))
    from visualization.HumanML3D263 import recover_joint_positions, recover_smpl
    from visualization.tools.smpl_skeleton import SMPL_22_PARENTS, SMPL_NEUTRAL_REST_JOINTS, fk_neutral_22

    ends = [(i + 1) * args.frames // len(args.prompts) for i in range(len(args.prompts))]
    features = generate(repo, args.prompts, ends, args.seed)
    root_rot, body_rot, position = recover_smpl(features)
    rotations = np.concatenate([root_rot[:, None], body_rot], axis=1)
    folder = Path(os.environ["COMFY_DIR"]) / "output/FloodDiffusion2" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    clip = Path(tempfile.mkdtemp(prefix="run_", dir=folder)) / args.name
    np.savez_compressed(clip.with_suffix(".npz"), features=features, joints=recover_joint_positions(features),
                        prompts=args.prompts, ends=ends, seed=args.seed, fps=FPS)
    write_bvh(clip.with_suffix(".bvh"), SMPL_22_PARENTS, SMPL_NEUTRAL_REST_JOINTS, rotations, position)
    print("Motion:", clip.with_suffix(".bvh"))
    if not args.no_preview:
        preview(clip.with_suffix(".mp4"), fk_neutral_22(root_rot, body_rot, position), SMPL_22_PARENTS)
        print("Preview:", clip.with_suffix(".mp4"))
    if args.rig:
        retarget(args.name, args.rig, clip.with_suffix(".bvh"), os.environ["COMFY_DIR"])


if __name__ == "__main__":
    main()

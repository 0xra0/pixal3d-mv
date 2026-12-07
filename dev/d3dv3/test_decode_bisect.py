"""VecShape decode bisect: GPU vs CPU decoding of the same latents.

Run 1 (GPU): sample the DiT (fp16 autocast, cond32), save final latents, decoded
shape_features, and field values on a small fixed query grid.
Run 2 (CPU): decode the same latents with the ShapeVAEDecoder on CPU fp32 and
evaluate the same query grid; compare.
"""
import sys
import numpy as np
import torch

MODE = sys.argv[1]  # gpu | cpu
QS = 24  # query grid per axis

from vecshape import VecShapePipeline
from vecshape.utils.image import prepare_image
from vecshape.models.image_encoder import DINOv2FeatureExtractor
from vecshape.pipeline import _active
from vecshape.schedulers.velocity_prediction_sampler import sample_velocity

pipe = VecShapePipeline.from_pretrained("/mnt/ssd/ComfyUI/models/vecshape")
IMG = "/mnt/ssd/ComfyUI/input/pa_lantern_hi3d_ref.png"

if MODE == "gpu":
    pipe.to("cuda")
    pipe.image_encoder = DINOv2FeatureExtractor(
        pipe.vision["model"], pipe.vision.get("revision"), pipe.vision["image_size"], pipe.local_files_only)
    pipe.image_encoder.to(pipe.device)
    pixels = prepare_image(IMG, pipe.device, pipe.vision, pipe.remove_background)
    cond = pipe.image_encoder(pixels.float())  # fp32 encoder
    g = torch.Generator(device=pipe.device).manual_seed(7)
    latents = torch.randn(1, 4096, pipe.dit.latent_dim, device=pipe.device,
                          dtype=torch.float32, generator=g)
    pipe.dit.to(pipe.device)
    with torch.autocast("cuda", torch.float16, cache_enabled=False):
        latents = sample_velocity(pipe.dit, latents, cond, steps=25, guidance_scale=5.0,
                                  training_timesteps=pipe.sampling["training_timesteps"])
    torch.save({"latents": latents[:1].float().cpu()}, "/tmp/vs_latents.pt")
    print("latents: min %.3f max %.3f nan %d" % (latents.min(), latents.max(), torch.isnan(latents).sum()), flush=True)
    pipe.dit.cpu(); torch.cuda.empty_cache()
    with _active(pipe.decoder, pipe.device):
        feats = pipe.decoder((1.0 / pipe.latent_scale) * latents[:1] + pipe.latent_shift).float()
    torch.save({"feats_gpu": feats.cpu()}, "/tmp/vs_feats_gpu.pt")
    pipe.decoder.cpu(); torch.cuda.empty_cache()
    # field on a small query grid with the decoder back on GPU fp32 (no autocast)
    pipe.decoder.to(pipe.device)
    axis = torch.linspace(-1.0, 1.0, QS, device=pipe.device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(1, -1, 3)
    with torch.no_grad():
        field_gpu = pipe.decoder.field(xyz, feats.expand(1, -1, -1), None, chunk_size=2_000_000)[0].float().tanh()
    torch.save({"field_gpu": field_gpu.cpu()}, "/tmp/vs_field_gpu.pt")
    f = field_gpu.cpu().numpy()
    print("field gpu fp32: min %.4f max %.4f frac>0 %.4f" % (f.min(), f.max(), (f > 0).mean()), flush=True)
    sys.exit(0)

# CPU mode
pipe.to("cpu")
d = torch.load("/tmp/vs_latents.pt")
latents = d["latents"]
with torch.no_grad():
    feats = pipe.decoder((1.0 / pipe.latent_scale) * latents + pipe.latent_shift).float()
torch.save({"feats_cpu": feats}, "/tmp/vs_feats_cpu.pt")
axis = torch.linspace(-1.0, 1.0, QS)
xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(1, -1, 3)
with torch.no_grad():
    field_cpu = pipe.decoder.field(xyz, feats.expand(1, -1, -1), None, chunk_size=4_000_000)[0].float().tanh()
torch.save({"field_cpu": field_cpu}, "/tmp/vs_field_cpu.pt")
f = field_cpu.numpy()
print("field cpu fp32: min %.4f max %.4f frac>0 %.4f" % (f.min(), f.max(), (f > 0).mean()), flush=True)

g_ = torch.load("/tmp/vs_field_gpu.pt")
fg = g_["field_gpu"].numpy()
diff = np.abs(fg - f)
print(f"field |gpu-cpu|: max {diff.max():.4f} mean {diff.mean():.6f}")
if "feats_gpu" in torch.load("/tmp/vs_feats_gpu.pt"):
    fgf = torch.load("/tmp/vs_feats_gpu.pt")["feats_gpu"].numpy()
    fd = np.abs(fgf - feats.numpy())
    print(f"feats |gpu-cpu|: max {fd.max():.4f} mean {fd.mean():.6f}")

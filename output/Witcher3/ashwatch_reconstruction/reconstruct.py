"""Generate a textured 3D reconstruction from an inspected RGBA reference."""
import json
from pathlib import Path
import shutil
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[2]))
from pa import run

subject = sys.argv[1]
resolution = sys.argv[2] if len(sys.argv)>2 else "1536_cascade"
prefix = f"3D/ashwatch_recon_{subject}_{resolution}"
prompt = {}
def node(i, kind, **inputs):
    prompt[str(i)] = {"class_type": kind+"_GGUF", "inputs": inputs}
    return [str(i), 0]

image = node(1,"Trellis2LoadImageWithTransparency",image=f"ashwatch_recon_{subject}_cutout.png")
prepared = node(2,"Trellis2PreProcessImage",image=[image[0],2],padding=24,remove_background=False)
pipeline = node(3,"Trellis2LoadModel",modelname="TRELLIS.2-4B",model_format="GGUF Q8_0",
                backend="sdpa",device="cuda",low_vram=True,keep_models_loaded=False)
geometry = node(4,"Trellis2MeshWithVoxelGenerator",pipeline=pipeline,image=prepared,seed=86752864,
                pipeline_type=resolution,sparse_structure_steps=18,shape_steps=24,texture_steps=24,
                max_num_tokens=49152,sparse_structure_resolution=32,max_views=1,
                generate_texture_slat=True,use_tiled_decoder=True,sampler="euler")
mesh = node(5,"Trellis2PostProcessAndUnWrapAndRasterizer",mesh=geometry,bvh=[geometry[0],1],
            mesh_cluster_threshold_cone_half_angle_rad=60.0,mesh_cluster_refine_iterations=0,
            mesh_cluster_global_iterations=1,mesh_cluster_smooth_strength=1,texture_size=4096,
            remesh=False,remesh_band=1.0,remesh_project=0.0,target_face_num=180000,
            simplify_method="Meshlib",fill_holes=False,texture_alpha_mode="OPAQUE",
            dual_contouring_resolution="Auto",double_side_material=False,remove_floaters=True,
            bake_on_vertices=False,use_custom_normals=False,uv_unwrap_method="Xatlas",
            remove_inner_faces=False)
node(6,"Trellis2ExportMesh",trimesh=mesh,filename_prefix=prefix,file_format="glb")
(root/f"{subject}-{resolution}.json").write_text(json.dumps(prompt,indent=2)+"\n")
files = [Path(path) for path in run(prompt) if path.endswith(".glb")]
existing = [path for path in files if path.is_file() and path.stat().st_size > 512]
if len(existing) != 1:
    raise RuntimeError(f"Expected one new GLB, got {files}")
shutil.copy2(existing[0],root/f"{subject}-{resolution}.glb")

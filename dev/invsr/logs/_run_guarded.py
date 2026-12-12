import sys
sys.path.insert(0, "/mnt/ssd/ComfyUI/.runtime-deps")
sys.path.insert(0, "/mnt/ssd/ComfyUI")
sys.path.insert(0, "/mnt/ssd/ComfyUI/custom_nodes")
exec(compile(open("/mnt/sata/projects/pixal3d-mv/dev/invsr/test_gpu_vae.py").read(),
             "/mnt/sata/projects/pixal3d-mv/dev/invsr/test_gpu_vae.py", "exec"))

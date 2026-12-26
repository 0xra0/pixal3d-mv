# Pixal3D-MV safety patch (partial)
Copy the six Python files over originals after backup. Do not modify HIP/GEMM/Ideogram.
Legacy run_pipeline reconstruction/all/iterate intentionally fail closed until perspective refinement and orchestration are integrated.
Run from project root using the ComfyUI Python environment:
```
python dev/multiview_pipeline/render_perspective_views.py --mesh output/Multiview/helmet/anchor/selected_anchor.glb --out output/Multiview/helmet/anchor_perspective_fixed --distance 4.2 --fov 20
python dev/multiview_pipeline/reconstruct_mv_generic.py --tag C_fixed --views-dir output/Multiview/helmet/anchor_perspective_fixed --camera-json output/Multiview/helmet/anchor_perspective_fixed/cameras_perspective.json --labels 000,090,180,270 --pipeline-type 1024_cascade --flip-axis x
```
The x flip is an explicit experimental choice, not a universal verified convention. Verify orientation visually. UV baking requested, not guaranteed by custom node. Camera metadata is checked but actual custom node projection is not audited. Compare script rerenders and computes true F1; normalized metrics remain normalized, not absolute. Gate retains anchor pending independent review. No GPU inference or Blender tests performed. No E/F implementation included.

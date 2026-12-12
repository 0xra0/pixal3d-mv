"""Quick VecShape smoke test through the ComfyUI API (lantern front ref)."""
import json, sys, time, urllib.request

HOST = "http://127.0.0.1:8188"

wf = {
    "1": {"class_type": "VecShapeModelLoader", "inputs": {"model": "wushuang98/VecShape"}},
    "2": {"class_type": "LoadImage", "inputs": {"image": "pa_lantern_hi3d_ref.png"}},
    "3": {"class_type": "VecShapeImageToMesh", "inputs": {
        "vecshape_model": ["1", 0], "image": ["2", 0],
        "seed": 1234, "steps": 25, "guidance_scale": 5.0, "num_latents": 4096,
        "resolution": "512", "target_faces": 100000, "fix_normals": True}},
    "4": {"class_type": "SaveGLB", "inputs": {
        "mesh": ["3", 0], "filename_prefix": "3d/vecshape_lantern"}},
}

req = urllib.request.Request(HOST + "/prompt", json.dumps({"prompt": wf}).encode(),
                             {"Content-Type": "application/json"})
pid = json.loads(urllib.request.urlopen(req, timeout=30).read())["prompt_id"]
print("prompt", pid, flush=True)
t0 = time.time()
while time.time() - t0 < 3600:
    time.sleep(10)
    try:
        h = json.loads(urllib.request.urlopen(f"{HOST}/history/{pid}", timeout=10).read())
    except Exception:
        continue
    if pid in h:
        st = h[pid]["status"]
        print("status:", st.get("status_str"), f"{time.time()-t0:.0f}s", flush=True)
        if st.get("completed"):
            outs = h[pid]["outputs"]
            for nid, o in outs.items():
                for k, v in o.items():
                    if isinstance(v, list) and v and isinstance(v[0], str):
                        print(nid, k, v)
            sys.exit(0 if not st.get("messages") else 0)
        if st.get("status_str") == "error":
            for m in st.get("messages", []):
                print(json.dumps(m)[:800])
            sys.exit(1)
print("timeout")
sys.exit(2)

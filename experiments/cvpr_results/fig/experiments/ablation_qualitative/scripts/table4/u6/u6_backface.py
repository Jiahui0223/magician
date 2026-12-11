"""Back-face share (camera inside / under the GT mesh) of every service record t = 0..96 of one V3-DV2-KSV episode (MAGICIAN env,
1 GPU, read-only). Same test as experiments/cvpr_results/fig/scripts/fig4/fig4_backface.py: share of rasterized pixels whose face normal
points away from the camera. Usage: $MAGICIAN_PYTHON u6_backface.py --scene S --start K -> W6/backface/<scene>_s<k>.json"""
import argparse
import glob
import json
import os
import sys

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer"))
import m_magician_replay as RP  # noqa: E402
import exp3b_paths as P  # noqa: E402

np, torch = RP.np, RP.torch
from pytorch3d.renderer import FoVPerspectiveCameras, MeshRasterizer, RasterizationSettings  # noqa: E402

W6 = os.path.join(REPO, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "table4", "fixed_u6")
RUN = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-DV2-KSV", "V2M")
ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--start", type=int, required=True)
a = ap.parse_args()
dev = torch.device("cuda")
params = RP.load_params(os.path.join(P.MAGICIAN_CLEAN_ROOT, "configs", "macarons", "macarons_default_training_config.json"))
obj = sorted(glob.glob(os.path.join(P.scene_dir(a.scene), "*.obj")))[0]
mesh = RP.load_scene(obj, params.scene_scale_factor, dev, mirror=False, mirrored_axis=None)
v, f = mesh.verts_packed(), mesh.faces_packed()
fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=-1)
fc = v[f].mean(1)
rs = RasterizationSettings(image_size=(256, 456), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=3000000)
out = []
for t in range(97):
    r = np.load(os.path.join(RUN, "svc", f"V2M_{a.scene}_s{a.start}_r0", f"svc_{a.scene}_s{a.start}_t{t}.npz"))
    cam = FoVPerspectiveCameras(R=torch.as_tensor(r["R"][None], dtype=torch.float32, device=dev), T=torch.as_tensor(r["T"][None], dtype=torch.float32, device=dev),
                                zfar=params.zfar, device=dev)
    with torch.no_grad():
        p2f = MeshRasterizer(cameras=cam, raster_settings=rs)(mesh).pix_to_face[0, ..., 0]
    hit = p2f >= 0
    c = cam.get_camera_center()[0]
    bs = ((fn[p2f[hit]] * (fc[p2f[hit]] - c[None])).sum(-1) > 0).float().mean().item() if hit.any() else 0.0
    out.append({"t": t, "back_share": bs, "sky_share": 1.0 - hit.float().mean().item()})
os.makedirs(os.path.join(W6, "backface"), exist_ok=True)
json.dump({"scene": a.scene, "start": a.start, "episode": "V3-DV2-KSV rep 0", "records": out}, open(os.path.join(W6, "backface", f"{a.scene}_s{a.start}.json"), "w"))
print("backface done", a.scene, a.start, "max", max(o["back_share"] for o in out), flush=True)

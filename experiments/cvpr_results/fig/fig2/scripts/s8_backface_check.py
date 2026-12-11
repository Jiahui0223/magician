"""Fig. 2 check: is a stored camera in free space or behind / inside the mesh surface? (magician env, read-only)
For the stored pose of each record: share of the image that shows BACK faces (the surface seen from behind = the camera is inside or
under the mesh; the simulator's renderer does not cull them), share of sky, median depth. Listed per step of an episode."""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_scene_thumbs as S1  # noqa: E402
import s2_stage1_map as S2  # noqa: E402
np, torch = S1.np, S1.torch
from pytorch3d.renderer import FoVPerspectiveCameras, RasterizationSettings, MeshRasterizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--starts", type=int, nargs="+", default=[0, 1, 2, 3, 4]); ap.add_argument("--steps", type=int, nargs="+", default=[0, 4, 10, 18, 19, 30, 60])
a = ap.parse_args()
dev = torch.device("cuda")
params, sj, mesh, lo, hi = S1.load(a.scene, dev)
v, f = mesh.verts_packed(), mesh.faces_packed()
fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=-1)
fc = v[f].mean(1)
rs = RasterizationSettings(image_size=(256, 456), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=600000)
for k in a.starts:
    row = []
    for t in a.steps:
        r = S2.svc(a.scene, k, t)
        cam = FoVPerspectiveCameras(R=torch.as_tensor(r["R"][None], dtype=torch.float32, device=dev), T=torch.as_tensor(r["T"][None], dtype=torch.float32, device=dev), zfar=params.zfar, device=dev)
        with torch.no_grad():
            p2f = MeshRasterizer(cameras=cam, raster_settings=rs)(mesh).pix_to_face[0, ..., 0]
        hit = p2f >= 0
        c = cam.get_camera_center()[0]
        back = ((fn[p2f[hit]] * (fc[p2f[hit]] - c[None])).sum(-1) > 0).float().mean().item() if hit.any() else 0.0
        row.append(f"t{t}: back {back:.2f} sky {1 - hit.float().mean().item():.2f}")
    print(f"start {k} |", " | ".join(row), flush=True)

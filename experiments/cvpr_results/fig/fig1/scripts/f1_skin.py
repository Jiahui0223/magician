"""Fig. 1 v3, left panel 'observation skin' (magician env, light rasterisation, read-only, no model inference).
For every surface pixel of the left-panel render (same camera as an earlier f1_render_left.py npz), the episode step at which it was
FIRST observed by the executed views: exact shadow-map test of the pixel's surface point against the STORED depth of every executed view
(svc records t = 0..99: zbuf / mask / R / T, what the simulator really returned) and, for t = 100 (no svc record), the depth rendered
with the simulator's sensor camera at the executed pose (pose table). Only in-range observations count (depth < 70 scene units = the
benchmark sensor range: farther depth is not fused and not counted by the coverage metric).
Display-only texture fix as in f1_render_left.pad_texture.
Output: work_dirs/cvpr_results/figs/fig1/skin/<scene>_s<k>_<method>_<tag>.npz with rgb (render), alpha, t_first (-1 = never) at the
final size, the evaluation-ROI mask (scene box of settings.json, = the coverage domain) and the share of visible ROI surface
pixels first seen at each step (curve).
Usage: f1_skin.py --left redeemer_s3_v2_az128 --method V3-T0-D1|MAG-B [--ss 2] [--tag v3]"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f1_render_left as FL  # noqa: E402
np, torch, P, RP = FL.np, FL.torch, FL.P, FL.RP
from pytorch3d.renderer import (FoVPerspectiveCameras, look_at_view_transform, RasterizationSettings, MeshRasterizer,  # noqa: E402
                                MeshRendererWithFragments, SoftPhongShader, AmbientLights)
from macarons.utility.macarons_utils import adjust_contrast, transpose_channels  # noqa: E402
from PIL import Image  # noqa: E402

REPO = FL.REPO
OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1", "skin")
RANGE = 70.0


def run_dir(method):
    return os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", method, "V2M" if method != "MAG-B" else "MAG-B")


def render_full(mesh, amb, contrast, cam, H, W, dev):
    rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, bin_size=max(32, -(-max(H, W) // 20)),
                               max_faces_per_bin=int(mesh.faces_packed().shape[0]))
    rnd = MeshRendererWithFragments(rasterizer=MeshRasterizer(cameras=cam, raster_settings=rs),
                                    shader=SoftPhongShader(device=dev, cameras=cam, lights=AmbientLights(ambient_color=((amb,) * 3,), device=dev)))
    with torch.no_grad():
        img, frag = rnd(mesh, cameras=cam)
        rgb = transpose_channels(adjust_contrast(transpose_channels(img[..., :3], True), contrast), False)[0].clamp(0, 1)
        p2f = frag.pix_to_face[0, ..., 0]
        hit = p2f >= 0
        v, f = mesh.verts_packed(), mesh.faces_packed()
        world = (frag.bary_coords[0, ..., 0, :, None] * v[f[p2f.clamp(min=0)]]).sum(-2)
    return rgb, hit, world


def sensor_depth(mesh, R, T, dev):
    """depth of the simulator's sensor camera (fov 60, znear 1, zfar 750, 256 x 456) at pose R, T: zbuf, mask."""
    cam = FoVPerspectiveCameras(R=torch.as_tensor(np.asarray(R)[None], dtype=torch.float32, device=dev),
                                T=torch.as_tensor(np.asarray(T)[None], dtype=torch.float32, device=dev), fov=60.0, znear=1.0, zfar=750.0, device=dev)
    rs = RasterizationSettings(image_size=(256, 456), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=int(mesh.faces_packed().shape[0]))
    with torch.no_grad():
        frag = MeshRasterizer(cameras=cam, raster_settings=rs)(mesh, cameras=cam)
    z = frag.zbuf[0, ..., 0].cpu().numpy()
    return z.astype(np.float32), z > 0


def seen(pts, z, mask, R, T, dev, rel=0.02, abs_tol=0.4):
    H, W = z.shape
    cam = FoVPerspectiveCameras(R=torch.as_tensor(np.asarray(R)[None], dtype=torch.float32, device=dev),
                                T=torch.as_tensor(np.asarray(T)[None], dtype=torch.float32, device=dev), zfar=750.0, device=dev)
    zv = cam.get_world_to_view_transform().transform_points(pts)[:, 2]
    s = cam.transform_points_screen(pts, image_size=((H, W),))
    u, v = s[:, 0].floor().long(), s[:, 1].floor().long()
    ok = (zv > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zb = torch.as_tensor(z, device=dev)[v.clamp(0, H - 1), u.clamp(0, W - 1)]
    mk = torch.as_tensor(mask, device=dev)[v.clamp(0, H - 1), u.clamp(0, W - 1)]
    return ok & mk & (zb < RANGE) & ((zv - zb).abs() < torch.clamp(rel * zv, min=abs_tol))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--method", default="V3-T0-D1")
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--tag", default="v3")
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    L0 = np.load(os.path.join(FL.OUT, a.left + ".npz"))
    m0 = json.loads(str(L0["meta"]))
    scene, k = m0["scene"], m0["start"]
    params, sj, mesh = FL.load_scene(scene, dev)
    FL.pad_texture(mesh, m0.get("pad_tex", 0.75))
    mesh_fig = FL.crop_mesh(mesh, sj, m0["crop"], m0.get("crop_seed", 0), m0.get("crop_floor"))[0] if m0.get("crop", 0) > 0 else mesh   # V4.1 island (figure render only)
    H, W = m0["size"][0] * a.ss, m0["size"][1] * a.ss
    R, T = look_at_view_transform(eye=(tuple(L0["eye"]),), at=(tuple(L0["tgt"]),), up=((0.0, 1.0, 0.0),), device=dev)
    cam = FoVPerspectiveCameras(R=R, T=T, fov=float(L0["fov"]), znear=0.5, zfar=4 * m0["dist"] + 2 * params.zfar, device=dev)
    rgb, hit, world = render_full(mesh_fig, params.ambient_light_intensity, float(sj["camera"]["contrast_factor"]), cam, H, W, dev)
    pts = world[hit]
    tfirst = torch.full((pts.shape[0],), -1, dtype=torch.long, device=dev)
    rd = run_dir(a.method)
    tag = f"{'V2M' if a.method != 'MAG-B' else 'MAG-B'}_{scene}_s{k}_r0"
    ep = json.load(open(os.path.join(rd, "episodes", f"ep_{tag}.json")))
    keys = [json.loads(x) if isinstance(x, str) else x for x in ep["executed_keys"]]
    pt = np.load(os.path.join(REPO, "work_dirs", "exp6_v3", "H", "pose_tables", f"{scene}.npz"))
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
    guard = []
    for t in range(len(keys)):
        f = os.path.join(rd, "svc", tag, f"svc_{scene}_s{k}_t{t}.npz")
        if os.path.exists(f):
            z = np.load(f)
            zb, mk, Rt, Tt = z["zbuf"], z["mask"], z["R"], z["T"]
            if t in (0, 50):                                                # guard: pose table + sensor render == stored record
                j = lut[tuple(int(x) for x in keys[t])]
                zr, mr = sensor_depth(mesh, pt["R"][j], pt["T"][j], dev)
                both = mr & mk
                guard.append({"t": t, "mask_agree": float((mr == mk).mean()), "max_abs_dz": float(np.abs(zr[both] - zb[both]).max()) if both.any() else None})
        else:
            j = lut[tuple(int(x) for x in keys[t])]
            Rt, Tt = pt["R"][j], pt["T"][j]
            zb, mk = sensor_depth(mesh, Rt, Tt, dev)
            guard.append({"t": t, "rendered": True})
        s = seen(pts, zb, mk, Rt, Tt, dev)
        tfirst = torch.where((tfirst < 0) & s, torch.full_like(tfirst, t), tfirst)
    tf = torch.full(hit.shape, -2, dtype=torch.long, device=dev)            # -2 background, -1 never observed
    tf[hit] = tfirst
    tf = tf.cpu().numpy()
    lo = torch.as_tensor(10.0 * np.asarray(sj["scene"]["x_min"]), dtype=world.dtype, device=dev)   # evaluation ROI (scene box)
    hi = torch.as_tensor(10.0 * np.asarray(sj["scene"]["x_max"]), dtype=world.dtype, device=dev)
    roi = (hit & ((world >= lo) & (world <= hi)).all(-1)).cpu().numpy()
    rgb8 = (rgb.cpu().numpy() * 255).round().astype(np.uint8)
    hit_np = hit.cpu().numpy()
    vis = tf[roi]
    curve = np.array([(vis == t).mean() for t in range(len(keys))])
    np.savez_compressed(os.path.join(OUT, f"{scene}_s{k}_{a.method}_{a.tag}.npz"), rgb_ss=rgb8, hit_ss=hit_np, roi_ss=roi, tfirst_ss=tf.astype(np.int16), ss=a.ss,
                        curve=curve, never=float((vis == -1).mean()), cov=np.array(ep["coverage"]), guard=json.dumps(guard), left=a.left, method=a.method)
    print(a.method, "visible surface px", int(hit_np.sum()), "in ROI", int(roi.sum()), "| ROI px first seen by t=0/5/10/20/50/100:",
          [round(float(curve[:t + 1].sum()), 3) for t in (0, 5, 10, 20, 50, len(keys) - 1)], "| never", round(float((vis == -1).mean()), 3),
          "| guard", json.dumps(guard), flush=True)


if __name__ == "__main__":
    main()

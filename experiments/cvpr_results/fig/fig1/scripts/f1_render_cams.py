"""Fig. 1 v3.4: render the DSLR-style camera markers (f1_camera_mesh) as a separate RGBA layer with PyTorch3D (Phong shading,
directional light from the viewer's upper side, specular), with the SAME figure camera as the main panel (f1_render_left npz) or
the close-up (f1_render_inset npz). magician env, light rasterisation, read-only.
  main : cameras at the executed poses of --steps (body colour = trajectory colour of the step, as in the band)
  inset: the legal candidates --cands of decision step --step (chosen = gold, others light grey)
Output: work_dirs/cvpr_results/figs/fig1/cams/<name>.npz with rgba [H,W,4] float (final size, supersampled) and the pose list."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f1_render_left as FL  # noqa: E402
import f1_camera_mesh as CM  # noqa: E402
np, torch = FL.np, FL.torch
from pytorch3d.renderer import (FoVPerspectiveCameras, look_at_view_transform, RasterizationSettings, MeshRasterizer, MeshRenderer,  # noqa: E402
                                SoftPhongShader, DirectionalLights, Materials, TexturesVertex, BlendParams)
from pytorch3d.structures import Meshes  # noqa: E402
from PIL import Image  # noqa: E402

OUT = os.path.join(FL.REPO, "work_dirs", "cvpr_results", "figs", "fig1", "cams")
TRAJ = ["#3D4BD8", "#8A3FD6", "#D93E9C", "#F06A3A", "#F2A900"]       # = f1_compose_v21.TRAJ (path band)


def traj_rgb(t, palette="traj"):
    from matplotlib.colors import LinearSegmentedColormap
    if palette == "pal4":                                               # v3.7: path gradient matched to the 4 skin colours
        import f1_palette as FP
        return FP.traj_cmap()(t / 100.0)[:3]
    return LinearSegmentedColormap.from_list("traj", TRAJ)(t / 100.0)[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("main", "inset"), required=True)
    ap.add_argument("--left", required=True, help="left-panel npz name (camera of the main view, trajectory)")
    ap.add_argument("--inset", default="", help="inset npz name (mode inset)")
    ap.add_argument("--steps", type=int, nargs="*", default=[31, 44, 53, 79, 100])
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--cands", type=int, nargs="*", default=[2, 3, 0, 1])
    ap.add_argument("--pick", type=int, default=2)
    ap.add_argument("--size", type=float, default=4.2)
    ap.add_argument("--ss", type=int, default=3)
    ap.add_argument("--palette", default="traj", choices=("traj", "pal4"), help="main-view body colours: v2-v3.6 path gradient or v3.7 pal4")
    ap.add_argument("--const_screen", action="store_true", help="V4.3: scale each camera by its view depth / figure distance (same on-screen size)")
    ap.add_argument("--snap", action="store_true", help="V4.3: move each camera centre onto the nearest point of the sweep display curve")
    ap.add_argument("--occlude", type=float, default=-1.0, help="V4.4: camera pixels behind the scene surface (left npz zbuf) get alpha x this (-1 = off)")
    ap.add_argument("--tag", default="v34")
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    L0 = np.load(os.path.join(FL.OUT, a.left + ".npz"))
    m0 = json.loads(str(L0["meta"]))
    scene, k = m0["scene"], m0["start"]
    if a.mode == "main":
        eye, at, fov = np.asarray(L0["eye"]), np.asarray(L0["tgt"]), float(L0["fov"])
        H, W = m0["size"]
        Rs, Ts, Cs, _ = FL.trajectory(scene, k)
        poses = [(Rs[s], Ts[s], traj_rgb(s, a.palette)) for s in a.steps]
        sizes = [a.size] * len(poses)
        if a.snap:                                                      # display-only translation onto the drawn curve
            assert m0.get("smooth_mode") == "sweep", "--snap needs a sweep display curve"
            FL.sweep_path(Cs, m0["sweep_frac"], m0["sweep_rmax"], sharp_steps=tuple(m0.get("sharp_steps", [])))
            snap = FL.sweep_path.snap                                    # V4.4: snap point on the step's OWN part of the curve
            out = []
            for (R_, T_, col), s in zip(poses, a.steps):
                q = snap[s]
                d = q - Cs[s]
                print("snap step", s, "shift (scene units)", round(float(np.linalg.norm(d)), 3), flush=True)
                out.append((R_, T_ - d @ R_, col))                        # PyTorch3D: X_view = X R + T, centre c = -T R^T
            poses = out
        if a.const_screen:
            dist = float(np.linalg.norm(eye - at))
            fwd = (at - eye) / dist
            sizes = []
            for (R_, T_, _), s in zip(poses, a.steps):
                c = -T_ @ R_.T
                sizes.append(a.size * float(np.clip((c - eye) @ fwd / dist, 0.45, 1.3)))
            print("const_screen sizes", [round(x, 2) for x in sizes], flush=True)
    else:
        I0 = np.load(os.path.join(FL.REPO, "work_dirs", "cvpr_results", "figs", "fig1", "inset", a.inset + ".npz"))
        mi = json.loads(str(I0["meta"]))
        at, fov = np.asarray(I0["aim"]), float(I0["fov"])
        el, th = np.deg2rad(mi["view_el"]), np.deg2rad(mi["view_az"])
        eye = at + mi["view_dist"] * np.array([np.cos(el) * np.cos(th), np.sin(el), np.cos(el) * np.sin(th)])
        H, W = mi["size"]
        z = np.load(os.path.join(FL.RUN, "svc", f"V2M_{scene}_s{k}_r0", f"svc_{scene}_s{k}_t{a.step}.npz"))
        poses = [(z["legal_R"][c], z["legal_T"][c], (0.95, 0.66, 0.0) if c == a.pick else (0.90, 0.91, 0.93)) for c in a.cands]
        sizes = [a.size] * len(poses)
    V, F, Cl = [], [], []
    off = 0
    for (R_, T_, col), sz in zip(poses, sizes):
        v, f, c = CM.camera_mesh(R_, T_, sz, col)
        V.append(v); F.append(f + off); Cl.append(c); off += len(v)
    V = torch.as_tensor(np.concatenate(V), dtype=torch.float32, device=dev)
    F = torch.as_tensor(np.concatenate(F), dtype=torch.int64, device=dev)
    Cl = torch.as_tensor(np.concatenate(Cl), dtype=torch.float32, device=dev)
    mesh = Meshes(verts=[V], faces=[F], textures=TexturesVertex(verts_features=[Cl]))
    R, T = look_at_view_transform(eye=(tuple(eye),), at=(tuple(at),), up=((0.0, 1.0, 0.0),), device=dev)
    cam = FoVPerspectiveCameras(R=R, T=T, fov=fov, znear=0.1, zfar=5000.0, device=dev)
    d = (eye - at) / np.linalg.norm(eye - at)
    left = np.cross(np.array([0.0, 1.0, 0.0]), d); left /= np.linalg.norm(left)
    ldir = d + 0.9 * np.array([0.0, 1.0, 0.0]) + 0.35 * left
    ldir = ldir / np.linalg.norm(ldir)
    lights = DirectionalLights(direction=(tuple(ldir),), ambient_color=((0.50,) * 3,), diffuse_color=((0.55,) * 3,),
                               specular_color=((0.35,) * 3,), device=dev)
    mat = Materials(shininess=40.0, device=dev)
    Hs, Ws = H * a.ss, W * a.ss
    rs = RasterizationSettings(image_size=(Hs, Ws), blur_radius=0.0, faces_per_pixel=1, bin_size=0)
    rnd = MeshRenderer(rasterizer=MeshRasterizer(cameras=cam, raster_settings=rs),
                       shader=SoftPhongShader(device=dev, cameras=cam, lights=lights, materials=mat, blend_params=BlendParams(sigma=1e-6, gamma=1e-6, background_color=(1, 1, 1))))
    with torch.no_grad():
        img = rnd(mesh)[0].clamp(0, 1).cpu().numpy()                    # [Hs, Ws, 4]
        zc = rnd.rasterizer(mesh).zbuf[0, ..., 0].cpu().numpy() if a.occlude >= 0 else None
    rgb, al = img[..., :3], (img[..., 3] > 0.5).astype(np.float32)
    if a.occlude >= 0:                                                  # scene depth (final size) -> nearest upsample to the camera layer
        assert a.mode == "main"
        zs = np.asarray(L0["zbuf"], np.float32)
        zs = zs[np.minimum(np.arange(Hs) * zs.shape[0] // Hs, zs.shape[0] - 1)][:, np.minimum(np.arange(Ws) * zs.shape[1] // Ws, zs.shape[1] - 1)]
        hid = (al > 0) & (zs > 0) & (zc > zs * 1.01)
        al = np.where(hid, al * a.occlude, al)
        print("occluded camera pixels", round(float(hid.sum() / max((al > 0).sum(), 1)), 3), flush=True)
    pre = np.dstack([rgb * al[..., None], al])                          # premultiplied -> box downsample -> unpremultiply
    pre = pre.reshape(H, a.ss, W, a.ss, 4).mean((1, 3))
    alpha = pre[..., 3]
    rgb_o = np.where(alpha[..., None] > 1e-6, pre[..., :3] / np.maximum(alpha[..., None], 1e-6), 1.0)
    name = f"{a.left}_{a.mode}{'_t' + str(a.step) if a.mode == 'inset' else ''}_{a.tag}"
    np.savez_compressed(os.path.join(OUT, name + ".npz"), rgba=np.dstack([rgb_o, alpha]).astype(np.float32), meta=json.dumps(vars(a)))
    Image.fromarray((np.dstack([rgb_o, alpha]) * 255).round().astype(np.uint8)).save(os.path.join(OUT, name + ".png"))
    print(name, "cameras", len(poses), "covered px", int((alpha > 0).sum()), flush=True)


if __name__ == "__main__":
    main()

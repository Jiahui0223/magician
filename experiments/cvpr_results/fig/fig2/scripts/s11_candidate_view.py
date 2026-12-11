"""Fig. 2 check: what a CANDIDATE view (not executed) really looks like (magician env, light rasterisation, read-only).
For candidate c of an exact planner replay: RGB render and ground-truth z-depth from the candidate pose (simulator renderer, same image
orientation as the stored depth), share of BACK faces (camera inside / under the mesh), sky share, and how far the K hypotheses are from
the ground truth. Output: <out>/<scene>_s<k>_t<t>_c<c>_check.png (RGB | GT depth | 4 hypotheses)."""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_scene_thumbs as S1  # noqa: E402
np, torch = S1.np, S1.torch
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pytorch3d.renderer import FoVPerspectiveCameras, RasterizationSettings, MeshRasterizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--states", nargs="+", required=True, help="start:t:cand")
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = torch.device("cuda")
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
params, sj, mesh, lo, hi = S1.load(a.scene, dev)
v, f = mesh.verts_packed(), mesh.faces_packed()
fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=-1)
fc = v[f].mean(1)
rs = RasterizationSettings(image_size=(256, 456), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=600000)
os.makedirs(a.out, exist_ok=True)
for s in a.states:
    k, t, c = map(int, s.split(":"))
    z = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model", f"{a.scene}_s{k}_t{t}_replay.npz"))
    R = torch.as_tensor(z["legal_R"][c][None], dtype=torch.float32, device=dev)
    T = torch.as_tensor(z["legal_T"][c][None], dtype=torch.float32, device=dev)
    cam = FoVPerspectiveCameras(R=R, T=T, zfar=params.zfar, device=dev)
    with torch.no_grad():
        fr = MeshRasterizer(cameras=cam, raster_settings=rs)(mesh)
    p2f, zb = fr.pix_to_face[0, ..., 0], fr.zbuf[0, ..., 0]
    hit = p2f >= 0
    cc = cam.get_camera_center()[0]
    back = ((fn[p2f[hit]] * (fc[p2f[hit]] - cc[None])).sum(-1) > 0).float().mean().item() if hit.any() else 0.0
    rgb, world, hit2, _ = S1.render(mesh, params, float(sj["camera"]["contrast_factor"]), R, T, 256, 456, dev)
    gt = zb.cpu().numpy(); gm = hit.cpu().numpy() & (gt < 70.0)
    D = (z["t_dec"][c] * float(z["k_M"]) * z["dz"][c][None]).reshape(-1, 64, 114)
    fin = np.isfinite(D)
    g4 = gt.reshape(64, 4, 114, 4)[:, 1, :, 1]                     # GT on the 64 x 114 ray grid (nearest)
    m4 = gm.reshape(64, 4, 114, 4)[:, 1, :, 1]
    agree = [float(((fin[q] == m4)).mean()) for q in range(len(D))]
    err = [float(np.median(np.abs(D[q] - g4)[fin[q] & m4])) if (fin[q] & m4).any() else np.nan for q in range(len(D))]
    print(f"s{k} t{t} c{c}: cam {np.round(z['legal_center'][c], 1)} | back faces {back:.2f} | sky {1 - hit.float().mean().item():.2f} | GT median depth "
          f"{np.median(gt[gm]) if gm.any() else 0:.1f} | hit agreement with GT per sample {np.round(agree, 2)} | median |err| {np.round(err, 1)}", flush=True)
    fig, axs = plt.subplots(1, 6, figsize=(12, 1.5))
    axs[0].imshow(rgb); axs[0].set_title("RGB (candidate pose)", fontsize=6)
    im = plt.get_cmap("turbo_r")(np.clip(gt / 70, 0, 1)); im[~gm] = (1, 1, 1, 1)
    axs[1].imshow(im); axs[1].set_title(f"GT depth | back {back:.2f}", fontsize=6)
    for q in range(4):
        im = plt.get_cmap("turbo_r")(np.clip(np.where(fin[q], D[q], 0) / 70, 0, 1)); im[~fin[q]] = (1, 1, 1, 1)
        axs[2 + q].imshow(im, interpolation="nearest"); axs[2 + q].set_title(f"sample {q} | hit agr. {agree[q]:.2f}", fontsize=6)
    for x in axs:
        x.set_xticks([]); x.set_yticks([])
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(a.out, f"{a.scene}_s{k}_t{t}_c{c}_check.png"), dpi=130); plt.close(fig)

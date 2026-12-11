"""Fig. 2 check / asset: what a stored view really looks like (magician env, light rasterisation, read-only).
For records t of an episode: RGB render from the stored pose with the simulator's renderer (same image orientation as the stored
depth), the stored REAL depth (same colour scale as the hypothesis images, range 70), and both side by side.
Outputs: assets/stage3/<scene>_s<k>_t<t>_view_rgb.png, _view_depth.png, _view_pair.jpg"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_scene_thumbs as S1  # noqa: E402
import s2_stage1_map as S2  # noqa: E402
np, torch = S1.np, S1.torch
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=4); ap.add_argument("--steps", type=int, nargs="+", default=[18, 19])
a = ap.parse_args()
dev = torch.device("cuda")
params, sj, mesh, lo, hi = S1.load(a.scene, dev)
out = os.path.join(os.path.dirname(HERE), "assets", "stage3")
for t in a.steps:
    r = S2.svc(a.scene, a.start, t)
    R, T = torch.as_tensor(r["R"][None], dtype=torch.float32, device=dev), torch.as_tensor(r["T"][None], dtype=torch.float32, device=dev)
    rgb, world, hit, cam = S1.render(mesh, params, float(sj["camera"]["contrast_factor"]), R, T, 768, 1368, dev)
    zb, mk = np.asarray(r["zbuf"], np.float32), np.asarray(r["mask"], bool)
    dm = plt.get_cmap("turbo_r")(np.clip(zb / 70.0, 0, 1)); dm[~(mk & (zb < 70.0))] = (1, 1, 1, 0)
    name = os.path.join(out, f"{a.scene}_s{a.start}_t{t}_view_")
    Image.fromarray(np.dstack([rgb, (hit * 255).astype(np.uint8)])).save(name + "rgb.png")
    D = Image.fromarray((dm * 255).round().astype(np.uint8)).resize((1368, 768), Image.NEAREST); D.save(name + "depth.png")
    pair = Image.new("RGB", (1368 * 2 + 20, 768), "white")
    bg = Image.new("RGBA", (1368, 768), "white"); bg.alpha_composite(Image.open(name + "rgb.png")); pair.paste(bg.convert("RGB"), (0, 0))
    bg = Image.new("RGBA", (1368, 768), "white"); bg.alpha_composite(D); pair.paste(bg.convert("RGB"), (1388, 0))
    pair.save(name + "pair.jpg", quality=92)
    fwd, up = np.asarray(r["R"])[:, 2], np.asarray(r["R"])[:, 1]
    zr = np.zeros(hit.shape, np.float32); zr[hit] = cam.get_world_to_view_transform().transform_points(torch.as_tensor(world[hit], device=dev))[:, 2].cpu().numpy()
    print(f"t {t}: camera {np.round(r['cam_center'], 1)} pose_idx {r['pose_idx']} forward {np.round(fwd, 2)} image-up axis in the world {np.round(up, 2)} | pitch {np.degrees(np.arcsin(fwd[1])):.0f} deg",
          "| sky share", round(float(1 - mk.mean()), 2), "| depth min / median", round(float(zb[mk].min()), 1), round(float(np.median(zb[mk])), 1))

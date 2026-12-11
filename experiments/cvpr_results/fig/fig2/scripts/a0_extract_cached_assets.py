"""Fig. 2 asset extraction, step 0 (CPU only, read-only): turn the cached real renders of the geometry/ROI audit
(work_dirs/cvpr_results/geometry_roi_audit/k, simulator renderer, colosseum, Table 1 D1 poses) into standalone images:
scene beauty shots, candidate-view RGB, GT depth, and the model's predicted first-hit depth on the 64x114 ray grid."""
import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
K = os.path.join(REPO, "work_dirs", "cvpr_results", "geometry_roi_audit", "k")
OUT = os.path.join(os.path.dirname(HERE), "assets")
CMAP = plt.get_cmap("turbo_r")


def depth_png(d, valid, path, vmin, vmax):
    x = np.clip((d - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    rgba = CMAP(x)
    rgba[..., 3] = valid.astype(float)          # transparent where no surface / no prediction
    Image.fromarray((rgba * 255).astype(np.uint8)).save(path)


for f in sorted(glob.glob(os.path.join(K, "render_*.npz"))):
    z = np.load(f, allow_pickle=True)
    name = os.path.basename(f)[len("render_"):-4]
    rgb, dep = z["rgb"], z["depth"]
    valid = z["cls"] > 0
    rgba = np.dstack([rgb, (valid * 255).astype(np.uint8)])
    Image.fromarray(rgba).save(os.path.join(OUT, f"{name}_rgb.png"))
    if not name.startswith("view_"):
        continue
    vmin, vmax = np.percentile(dep[valid], [1, 99])
    depth_png(dep, valid, os.path.join(OUT, f"{name}_depth_gt.png"), vmin, vmax)
    m = np.load(os.path.join(K, f"masks_{name[5:]}.npz"))
    u, v, t = m["u"], m["v"], m["t_pred"]
    us, vs = np.unique(u), np.unique(v)
    grid = np.full((len(vs), len(us)), np.nan)
    grid[np.searchsorted(vs, v), np.searchsorted(us, u)] = t
    print(name, "pred grid", grid.shape, "finite", np.isfinite(grid).mean().round(3),
          "gt range", vmin.round(1), vmax.round(1), "pred range", np.nanmin(t).round(1), np.nanmax(t).round(1))
    ok = np.isfinite(grid) & (grid > 0)
    depth_png(np.nan_to_num(grid), ok, os.path.join(OUT, f"{name}_depth_pred.png"), vmin, vmax)

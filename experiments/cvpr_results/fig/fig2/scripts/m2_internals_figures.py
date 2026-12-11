"""Fig. 2, images of the model internals of one state (CPU; reads the npz of m1_model_internals.py).

  geo_*      the deterministic projection channels of the executed candidate c_i (64 x 114 rays): ray class, distance to the known
             surface, length of the unknown segment
  rayfeat_*  the 64 ray-feature channels (output of the ray encoder): PCA -> RGB, and the first channels as small maps
  latent_*   the latent mu_t (16 channels): PCA -> RGB on horizontal slices (cells supported by observations)
  depth_*    K decoded first-hit depth hypotheses of c_i, and the decoded depth along the Euler steps (for Stage 2)
Output: assets/stage2/<scene>_s<k>_t<t>_*.png"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
GH, GW = 64, 114
ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=1); ap.add_argument("--t", type=int, default=4)
ap.add_argument("--up", type=int, default=12, help="nearest-neighbour upscale of the 64 x 114 maps")
ap.add_argument("--cand", type=int, default=-1, help="-1: the executed candidate; else read / write the <state>_c<cand> files of m1_model_internals.py --cand")
a = ap.parse_args()
TAG = f"_c{a.cand}" if a.cand >= 0 else ""
z = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model", f"{a.scene}_s{a.start}_t{a.t}{TAG}.npz"))
out = os.path.join(os.path.dirname(HERE), "assets", "stage2", f"{a.scene}_s{a.start}_t{a.t}{TAG}_")
p = int(z["pick"])
cond = z["cond"][p].astype(np.float32)[:, :, :GW]                    # [76, 64, 114]
proj, feat = cond[:11], cond[11:75]


def save(img, name, up=None):
    """img float [H, W, 3 or 4] in [0, 1] -> png, nearest-neighbour upscaled (ray grid stays crisp)."""
    im = Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8))
    u = a.up if up is None else up
    im.resize((im.size[0] * u, im.size[1] * u), Image.NEAREST).save(out + name + ".png")


def pca_rgb(x, mask=None, q=(1, 99)):
    """x [N, C] -> [N, 3] in [0, 1]: first three principal components (fitted on mask), robustly scaled."""
    m = np.ones(len(x), bool) if mask is None else mask
    mu = x[m].mean(0)
    _, _, vt = np.linalg.svd(x[m] - mu, full_matrices=False)
    y = (x - mu) @ vt[:3].T
    lo, hi = np.percentile(y[m], q[0], axis=0), np.percentile(y[m], q[1], axis=0)
    return np.clip((y - lo) / np.maximum(hi - lo, 1e-9), 0, 1)


def cmap(x, name, vmin, vmax, mask=None, bg=(1, 1, 1, 0)):
    im = plt.get_cmap(name)(np.clip((x - vmin) / max(vmax - vmin, 1e-9), 0, 1))
    if mask is not None:
        im[~mask] = bg
    return im


# ---------------- explicit geometry (projection channels): [onehot cls x3, t_known, d_lo, d_hi, L_u (all / t_cap), n_seg / 3, d_z, cam_z, log t_cap]
cls = z["cls"][p].reshape(GH, GW)                                    # 0 UNKNOWN (model predicts) / 1 KNOWN surface / 2 EMPTY (see geometry.CLS_*)
names = {int(k): v for k, v in (("0", "unknown"), ("1", "known"), ("2", "empty"))}
col = np.array([[0.60, 0.62, 0.66, 1], [0.55, 0.36, 0.80, 1], [0.50, 0.86, 0.61, 1]], np.float32)
save(col[cls], "geo_class")
tk, lu = proj[3], proj[6]
save(cmap(tk, "turbo_r", 0, 1, cls == CLS_KNOWN if (CLS_KNOWN := 1) is not None else None), "geo_known_depth")
save(cmap(lu, "magma", 0, max(float(lu.max()), 1e-6), cls == 0), "geo_unknown_length")
# ---------------- ray features (64 ch)
save(pca_rgb(feat.reshape(64, -1).T).reshape(GH, GW, 3), "rayfeat_pca")
fig, axs = plt.subplots(4, 8, figsize=(8 * 1.9, 4 * 1.1), dpi=200)
for i, ax in enumerate(axs.ravel()):
    f = feat[i]
    ax.imshow(f, cmap="viridis", vmin=np.percentile(f, 1), vmax=np.percentile(f, 99), interpolation="nearest"); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1, 0.03, 0.03)
fig.savefig(out + "rayfeat_channels.png", transparent=True); plt.close(fig)
# ---------------- latent mu (16 ch): PCA on observation-supported cells, horizontal slices (k = height)
mu, sup = z["mu"], (z["band8"] > 0) | (z["free8"] > 0)
rgb = pca_rgb(mu.reshape(16, -1).T, sup.reshape(-1)).reshape(*mu.shape[1:], 3)
vol = np.concatenate([rgb, sup[..., None].astype(np.float32)], -1)   # RGBA, unsupported cells transparent
np.save(out[:-1] + "_latent_rgba.npy", vol.astype(np.float32))
ks = np.flatnonzero(sup.any((0, 1)))
for k in ks[np.linspace(0, len(ks) - 1, 6).round().astype(int)]:
    save(np.transpose(vol[:, ::-1, k], (1, 0, 2)), f"latent_slice_k{k:02d}", up=16)       # x right, world z up in the image
fig, axs = plt.subplots(2, 8, figsize=(8 * 1.7, 2 * 1.05), dpi=200)
k0 = int(ks[len(ks) // 2])
for i, ax in enumerate(axs.ravel()):
    f = np.where(sup[:, :, k0], mu[i, :, :, k0], np.nan).T[::-1]
    ax.imshow(f, cmap="coolwarm", vmin=np.nanpercentile(f, 2), vmax=np.nanpercentile(f, 98), interpolation="nearest"); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1, 0.03, 0.05)
fig.savefig(out + "latent_channels.png", transparent=True); plt.close(fig)
# ---------------- depth hypotheses of c_i (z-depth, runtime units) + Euler trajectory of sample 0
dz, kM = z["dz"][p], float(z["k_M"])
dep = lambda t: (t * kM * dz[None]).reshape(-1, GH, GW)  # noqa: E731
D = dep(z["t_dec"][p])
known = np.isfinite(z["t_known"][p]).reshape(GH, GW)
vmax = 70.0
for k in range(D.shape[0]):
    save(cmap(D[k], "turbo_r", 0, vmax, np.isfinite(D[k])), f"depth_hyp{k}")
save(cmap(np.where(known, dep(z["t_known"][p][None])[0], np.nan), "turbo_r", 0, vmax, known), "depth_known_only")
T = z["traj"]
for i in (0, 2, 4, 6, 8, 10):
    Di = dep(T[i, 0])[0]
    save(cmap(Di, "turbo_r", 0, vmax, np.isfinite(Di)), f"euler_step{i:02d}")
print("class share unknown / known / empty:", [round(float((cls == c).mean()), 3) for c in (0, 1, 2)], "| latent supported cells", int(sup.sum()), "of", sup.size,
      "| hyp hit share", [round(float(np.isfinite(d).mean()), 3) for d in D], "| slices", list(ks[np.linspace(0, len(ks) - 1, 6).round().astype(int)]))

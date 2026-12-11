"""Fig. 2: depth images of the exact planner replay (CPU): the K hypotheses the planner really scored for the chosen candidate, their
spread, and the REAL depth observed after executing it (same colour scale, sensor range 70)."""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=1); ap.add_argument("--t", type=int, default=4)
ap.add_argument("--cand", type=int, default=-1, help="candidate whose hypotheses are drawn (-1 = the chosen one); another candidate writes hyp{k}_c<cand>.png and stops")
a = ap.parse_args()
z = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model", f"{a.scene}_s{a.start}_t{a.t}_replay.npz"))
out = os.path.join(os.path.dirname(HERE), "assets", "stage3", f"{a.scene}_s{a.start}_t{a.t}_")
p, R = (int(z["pick"]) if a.cand < 0 else a.cand), 70.0
SUF = "" if p == int(z["pick"]) else f"_c{p}"


def save(d, mask, name, up, cmap="turbo_r", vmax=R):
    im = plt.get_cmap(cmap)(np.clip(d / vmax, 0, 1)); im[~mask] = (1, 1, 1, 0)
    I = Image.fromarray((im * 255).round().astype(np.uint8))
    I.resize((I.size[0] * up, I.size[1] * up), Image.NEAREST).save(out + name + ".png")


D = (z["t_dec"][p] * float(z["k_M"]) * z["dz"][p][None]).reshape(-1, 64, 114)
fin = np.isfinite(D)
for k in range(len(D)):
    save(np.where(fin[k], D[k], 0.0), fin[k], f"hyp{k}{SUF}", 12)
sd = np.where(fin.all(0), np.where(fin, D, 0.0).std(0), 0) + 6.0 * (fin.any(0) & ~fin.all(0))       # depth spread; hit / no-hit disagreement shown as a large value
save(sd, fin.any(0), f"hyp_spread{SUF}", 12, "magma", 6.0)
if SUF:
    print("hypotheses of candidate", p, "written (not the chosen view: no real-depth comparison)"); raise SystemExit
zb, mk = z["next_zbuf"], z["next_mask"] & (z["next_zbuf"] < R)
save(zb, mk, "real_depth", 3)
real = zb[2::4, 2::4][:, :114]; rm = mk[2::4, 2::4][:, :114]                                  # real depth at the 64 x 114 ray grid (4 x 4 block centres)
both = rm & fin[0]
print("pred sample 0 vs real depth on rays where both hit: median abs error", float(np.median(np.abs(D[0][both] - real[both]))).__round__(2), "units; rays compared", int(both.sum()),
      "| hit agreement", float((rm == fin[0]).mean()).__round__(3), "| next view is the pick:", bool(z["next_is_pick"]))

"""Fig. 2: find decision steps whose K = 4 depth hypotheses look CLEARLY different (CPU, read-only).

Input: exact planner replays model/<scene>_s<k>_t<t>_replay.npz (m3_planner_replay.py: decoded first-hit depth of every legal candidate
and every sample, frozen noise keys of the closed loop). For every candidate: pixels that VISIBLY differ between two samples = hit / no-hit
disagreement, or both hit and the depth differs by more than 10 % of the sensor range (7 units, ~ one colour step of turbo).
  vis_min  = smallest pairwise share over the 6 pairs (all four images differ from each other)
  vis_mean = mean pairwise share
  hit      = share of rays with a hit in at least one sample (an almost empty image is not useful)
  med      = median hit depth (a camera glued to a wall gives ~1)
Writes a ranking (stdout) and a contact sheet of the 4 hypotheses of the top candidates: scratch dir given by --out."""
import argparse, glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--skip_starts", type=int, nargs="*", default=[2, 4])   # 2 / 4: camera inside the mesh
ap.add_argument("--top", type=int, default=12); ap.add_argument("--out", required=True)
a = ap.parse_args()
R = 70.0
rows = []
for f in sorted(glob.glob(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model", f"{a.scene}_s*_t*_replay.npz"))):
    k, t = map(int, re.search(r"_s(\d+)_t(\d+)_replay", f).groups())
    if k in a.skip_starts:
        continue
    z = np.load(f)
    for c in range(len(z["t_dec"])):
        D = (z["t_dec"][c] * float(z["k_M"]) * z["dz"][c][None]).reshape(-1, 64, 114)
        fin = np.isfinite(D)
        Dv = np.where(fin, D, R)
        pv = []
        for i in range(4):
            for j in range(i + 1, 4):
                pv.append(float(((fin[i] != fin[j]) | (fin[i] & fin[j] & (np.abs(Dv[i] - Dv[j]) > 0.1 * R))).mean()))
        hd = Dv[fin]
        rows.append(dict(k=k, t=t, c=c, pick=int(z["pick"]) == c, vis_min=min(pv), vis_mean=float(np.mean(pv)), hit=float(fin.any(0).mean()),
                         med=float(np.median(hd)) if hd.size else 0.0, D=D, fin=fin, score=float(z["scores_logged"][c])))
rows.sort(key=lambda r: -r["vis_min"])
print(f"{len(rows)} candidates")
print(" rank state      cand pick  vis_min vis_mean  hit   med_depth")
for n, r in enumerate(rows[:30]):
    print(f" {n:3d}  s{r['k']} t{r['t']:<3d}   c{r['c']}  {int(r['pick'])}    {r['vis_min']:.3f}   {r['vis_mean']:.3f}   {r['hit']:.2f}  {r['med']:.1f}")
os.makedirs(a.out, exist_ok=True)
good = [r for r in rows if r["hit"] > 0.3 and r["med"] > 5.0][:a.top]           # visible structure, not a camera glued to a wall
fig, axs = plt.subplots(len(good), 4, figsize=(4 * 2.0, len(good) * 1.25))
for n, r in enumerate(good):
    for i in range(4):
        im = plt.get_cmap("turbo_r")(np.clip(np.where(r["fin"][i], r["D"][i], 0) / R, 0, 1)); im[~r["fin"][i]] = (1, 1, 1, 1)
        axs[n, i].imshow(im, interpolation="nearest"); axs[n, i].set_xticks([]); axs[n, i].set_yticks([])
    axs[n, 0].set_ylabel(f"s{r['k']} t{r['t']} c{r['c']}{'*' if r['pick'] else ''}\nmin {r['vis_min']:.2f} mean {r['vis_mean']:.2f}", fontsize=6)
fig.tight_layout(pad=0.2)
fig.savefig(os.path.join(a.out, f"{a.scene}_hyp_gallery.png"), dpi=150)
print("sheet:", os.path.join(a.out, f"{a.scene}_hyp_gallery.png"), "| shown:", [(r["k"], r["t"], r["c"]) for r in good])

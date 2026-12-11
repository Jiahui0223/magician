"""Fig. 1 v2.1: rank the decision steps of the left-panel episode for the right panel (CPU, reads f1_step_views.py outputs).
Per step t and candidate c (64 x 114 scoring rays, K = 4 samples of the exact planner replay; depth >= 70 = out of sensor range):
  known_hit  share of rays already KNOWN to the map with a surface in range       (grey in the figure: observed)
  imag_hit   share of UNKNOWN rays where hypothesis 1 predicts a surface in range (colour in the figure: imagined)
  imag_frac  imag_hit / (imag_hit + known_hit)                                    ("observe little, imagine a lot")
  agree_unk  hit / no-hit agreement of hypothesis 1 with the real depth on UNKNOWN rays
  relerr     median |depth error| / depth where both hit, unknown rays
  vis_min    smallest pairwise share (over the 6 hypothesis pairs) of visibly different unknown rays (hit/no-hit or |dz| > 7)
Output: work_dirs/cvpr_results/figs/fig1/step_ranking.csv and a printed table of the chosen candidate per step."""
import csv, glob, json, os, re, sys
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 5))
D = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1", "step")
CASE = sys.argv[1] if len(sys.argv) > 1 else "redeemer_s3"                       # v3.5: any episode (default = the v2.1-v3.4 one)
EP = json.load(open(os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes", "V3-T0-D1", f"{CASE}.json")))
cov = np.array(EP["coverage_official"])
R = 70.0
rows = []
for f in sorted(glob.glob(os.path.join(D, f"{CASE}_t*.npz")), key=lambda p: int(re.search(r"_t(\d+)", p).group(1))):
    t = int(re.search(r"_t(\d+)", f).group(1))
    z = np.load(f)
    pick = int(z["pick"])
    for c in range(len(z["scores"])):
        u = z["unknown"][c]
        h = z["hyp"][c]
        hh = np.isfinite(h) & (h > 0) & (h < R)
        g = z[f"z_{c}"][1::4, 1::4]
        gh = (g > 0) & (g < R)
        known_hit = float((~u & hh[0]).mean())
        imag_hit = float((u & hh[0]).mean())
        agree = float(((gh == hh[0]) & u).sum() / max(u.sum(), 1))
        both = gh & hh[0] & u
        rel = float(np.median(np.abs(h[0][both] - g[both]) / g[both])) if both.any() else np.nan
        pv = []
        for i in range(4):
            for j in range(i + 1, 4):
                d = (hh[i] != hh[j]) | (hh[i] & hh[j] & (np.abs(np.where(hh[i], h[i], 0) - np.where(hh[j], h[j], 0)) > 7))
                pv.append(float((d & u).sum() / max(u.sum(), 1)))
        rows.append(dict(t=t, cand=c, chosen=int(c == pick), score=float(z["scores"][c]), rank=int((z["scores"] > z["scores"][c]).sum()) + 1,
                         n_cand=len(z["scores"]), unknown=float(u.mean()), known_hit=known_hit, imag_hit=imag_hit,
                         imag_frac=imag_hit / max(imag_hit + known_hit, 1e-9), gt_hit_unk=float((gh & u).sum() / max(u.sum(), 1)),
                         agree_unk=agree, relerr=rel, vis_min=min(pv), vis_mean=float(np.mean(pv)),
                         gain_real=float(cov[t + 1] - cov[t]) if c == pick else np.nan))
with open(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1", "step_ranking.csv" if CASE == "redeemer_s3" else f"step_ranking_{CASE}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(" t  n  chosen: score  unknown known_hit imag_hit imag_frac agree_unk relerr vis_min | real gain | others: imag_frac (score)")
for t in sorted({r["t"] for r in rows}):
    rr = [r for r in rows if r["t"] == t]
    p = [r for r in rr if r["chosen"]][0]
    oth = " ".join(f"{r['imag_frac']:.2f}({r['score']:.0f})" for r in sorted(rr, key=lambda r: -r["score"]) if not r["chosen"])
    print(f"{t:2d} {p['n_cand']:2d}  c{p['cand']} {p['score']:6.0f}  {p['unknown']:.2f}    {p['known_hit']:.2f}     {p['imag_hit']:.2f}     {p['imag_frac']:.2f}"
          f"     {p['agree_unk']:.2f}   {p['relerr']:.3f}  {p['vis_min']:.3f} | {p['gain_real']:+.3f} | {oth}")

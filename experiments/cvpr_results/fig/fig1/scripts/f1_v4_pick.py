"""Fig. 1 teaser V4: pick the executed steps that get a camera model in each slot (CPU, reads the f1_render_left npz).
Two cameras per skin colour (bins 0-20 | 21-50 | 51-70 | 71-100): on-curve executed positions, visible, inside the slot's visible
region (f1_v4_layout) at least MARGIN in from the seam, outside the legend box, at least MIN_D apart; within a bin the step closest to the
bin's pure-colour step (path gradient, f1_palette) comes first. Also prints the camera model size that gives the same printed size as
v3.8 (size ~ margin * rad / short image side). Output: printed table + work_dirs/cvpr_results/figs/fig1/v4_cams.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f1_v4_layout as L  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
LEFT = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1", "left")
SLOTS = {"A": "alhambra_s1_v4_az135", "B": "pantheon_s1_v4_az000", "C": "dunnottar_s2_v4_az225", "D": "redeemer_s0_v4_az315"}
LEGEND = (5.62, 0.04, 1.22, 0.50)                                        # x, y, w, h inches (top of slot D, white sky)
EDGES = (0, 21, 51, 71, 101)
PURE = (10, 35.5, 60.5, 85.5)
MARGIN, MIN_D = 0.10, 0.24
REF = 4.8 * 2.62 / (0.85 * 62.9) * 0.85                                  # v3.8 printed camera size, x 0.85 for the busier collage


def main():
    out = {}
    for s, name in SLOTS.items():
        z = np.load(os.path.join(LEFT, name + ".npz"))
        m = json.loads(str(z["meta"]))
        H, W = m["size"]
        x0, y0, w, h = L.bbox(s)
        p = z["traj_xy"] / np.array([W, H]) * np.array([w, h]) + np.array([x0, y0])
        lx, ly, lw, lh = LEGEND
        ok = z["on_curve"] & z["traj_vis"] & L.inside(s, p, MARGIN)
        ok &= ~((p[:, 0] > lx - 0.05) & (p[:, 0] < lx + lw + 0.05) & (p[:, 1] > ly - 0.05) & (p[:, 1] < ly + lh + 0.05))
        pick = []
        cands = [sorted([t for t in range(e0, min(e1, 101)) if ok[t]], key=lambda t: abs(t - pc)) for e0, e1, pc in zip(EDGES[:-1], EDGES[1:], PURE)]
        for _round in range(2):                                          # one camera per colour first, then a second one
            for cand in cands:
                for t in cand:
                    if t not in pick and all(np.linalg.norm(p[t] - p[q]) >= MIN_D for q in pick):
                        pick.append(t)
                        break
        size = REF * m["margin"] * m["rad"] / min(w, h)
        out[s] = {"left": name, "steps": sorted(pick), "size": round(size, 2)}
        print(s, name, "steps", sorted(pick), "size", round(size, 2))
    json.dump(out, open(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1", "v4_cams.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

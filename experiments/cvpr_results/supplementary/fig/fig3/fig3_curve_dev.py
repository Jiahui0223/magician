"""Supplementary Fig. 3: deviation of the drawn (smoothed) camera path from the executed camera positions, per panel (magician env, CPU
only: f1_render_left.sweep_path on the 101 pose-table camera centres stored in the renders). Distances in grid steps (grid step = median
length of the cleaned polyline's segments); 'spur tips' = the far end of one-step out-and-back moves A -> B -> A, which sweep_path does
not draw (the curve stays at A). Output: fig3_curve_dev.json next to this script.
Usage: CUDA_VISIBLE_DEVICES= python fig3_curve_dev.py"""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "fig1", "scripts"))
import f1_render_left as FL  # noqa: E402
np = FL.np
REN = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "renders", "fig3")


def main():
    out = {}
    for r in csv.DictReader(open(os.path.join(HERE, "selection.csv"))):
        name = f"{r['scene']}_s{r['start']}"
        z = np.load(os.path.join(REN, f"f3_{name}.npz"))
        out[name] = {}
        for i, lab in enumerate(("Seen2Map", "MAGICIAN")):
            C = z[f"centres_{i}"]
            _, _, runs, n_spur, dev, step = FL.sweep_path(C, 0.5, 2.0)
            assert np.allclose(dev, z[f"curve_dev_{i}"]), name
            run_start = np.zeros(len(C), int)
            for a, b, _o in runs:
                run_start[a:b + 1] = a
            tip = np.linalg.norm(C - C[run_start], axis=1) > 1e-3          # position merged into a run it does not sit at
            q = lambda v: {"median": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3), "max": round(float(v.max()), 3)}  # noqa: E731
            out[name][lab] = {"grid_step": round(float(step), 3), "all_101": q(dev), "without_spur_tips": q(dev[~tip]),
                              "n_spurs_hidden": int(n_spur), "n_spur_tip_steps": int(tip.sum()),
                              "share_on_curve_le_0.02": round(float((dev <= 0.02).mean()), 3)}
            print(name, lab, json.dumps(out[name][lab]), flush=True)
    json.dump(out, open(os.path.join(HERE, "fig3_curve_dev.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

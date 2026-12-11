"""CVPR Fig. 3 V3 (CPU) = Fig. 3 V2 (same panels, styles, zoom inset, scene-bootstrap 95 % bands) computed on a SCENE SUBSET
(user request 2026-11-14: show the scenes no method was trained on).

Scene groups (training audit, CVPR_RESULTS_AUDIT_AND_VISUALIZATION_REPORT.md section 4):
  unseen6 : scenes in NEITHER training set = the 14 evaluation scenes minus MAGICIAN/MACARONS' 8 training scenes (dunnottar, pisa,
            bannerman, redeemer, pantheon, fushimi, liberty, colosseum); our Train-6 is a subset of those 8, so this is also 'unseen by
            MAGICIAN' -> alhambra, neuschwanstein, eiffel, bridge, barts, sestino_museum.
            Caveats: alhambra / neuschwanstein are MACARONS' 'val' scenes (use unknown); eiffel / barts / sestino_museum are in our Dev-5
            (planner D1 / checkpoint selected on Dev-5, no training data).
  all14   : the V2 set (sanity check: reproduces fig3_data.csv means and bands).
Curves: scene-equal mean of the per-scene 5-start mean coverage curves (cvpr_lib.mean_curve). AUC@T = trapz(C[0..T]) / T, AUC@0 := C[0].
Bands: resample the scenes of the group with replacement (10,000 draws, seed 0), 2.5 / 97.5 percentiles of the resampled scene-equal
mean per step (coverage) and per horizon (AUC). With 6 scenes the band is coarse (few resampling units); stated in the caption.
Outputs: fig/fig3/fig3_v3[_<group>].{pdf,png}, fig/fig3/fig3_v3[_<group>]_excel_data.csv"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvpr_lib as L  # noqa: E402
import make_fig3_v1 as V1  # noqa: E402
import make_fig3_v2 as V2  # noqa: E402
import render as RD  # noqa: E402

MAG_TRAIN = ("dunnottar", "pisa", "bannerman", "redeemer", "pantheon", "fushimi", "liberty", "colosseum")
GROUPS = {"unseen6": [s for s in L.GROUPS["All-14"] if s not in MAG_TRAIN], "all14": list(L.GROUPS["All-14"])}
NOTE = {"unseen6": "6 scenes unseen in training (all methods)", "all14": "All 14 scenes"}


def auc_curve(c):
    return np.array([c[0]] + [L.auc(c, T) for T in range(1, 101)])


def compute(group, n=10000, seed=0):
    scenes = GROUPS[group]
    cov, auc, band = {}, {}, {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scenes), (n, len(scenes)))                 # same draws for every method (paired resampling)
    for m in V1.ORDER:
        mc, per = L.mean_curve(L.load(m), scenes)
        assert len(per) == len(scenes), (m, sorted(set(scenes) - set(per)))
        P = np.stack([per[s] for s in scenes])                           # [S, 101]
        cov[m], auc[m] = mc, auc_curve(mc)
        B = P[idx].mean(1)                                               # [n, 101] resampled scene-equal means
        BA = np.concatenate([B[:, :1], np.cumsum((B[:, 1:] + B[:, :-1]) / 2, 1) / np.arange(1, 101)], 1)
        band[m] = {"cov_lo": np.percentile(B, 2.5, 0), "cov_hi": np.percentile(B, 97.5, 0),
                   "auc_lo": np.percentile(BA, 2.5, 0), "auc_hi": np.percentile(BA, 97.5, 0)}
    return cov, auc, band


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="unseen6", choices=list(GROUPS))
    ap.add_argument("--check", action="store_true", help="all14 only: compare with fig3_data.csv (V2 means and bands)")
    a = ap.parse_args()
    cov, auc, band = compute(a.group)
    if a.check:
        c1, a1 = V1.load()
        b1 = V2.load_bands()
        for m in cov:
            print(m, "max |mean - V2|", max(abs(cov[m] - c1[m]).max(), abs(auc[m] - a1[m]).max()),
                  "max |band - V2|", max(abs(band[m][k] - b1[m][k]).max() for k in band[m]))
        return
    fig = V2.draw(cov, auc, band)
    fig.axes[0].text(0.02, 0.97, NOTE[a.group], transform=fig.axes[0].transAxes, fontsize=7.0, color="#555555", ha="left", va="top")
    name = "fig3_v3" if a.group == "unseen6" else f"fig3_v3_{a.group}"
    RD.save(fig, os.path.join(V1.OUT, name))
    ms = [m for m in V1.LEGEND_ORDER if m in cov]
    head = ["step"]
    for m in ms:
        head += [f"Coverage {V1.LABEL[m]}", f"Coverage {V1.LABEL[m]} CI95 low", f"Coverage {V1.LABEL[m]} CI95 high"]
    for m in ms:
        head += [f"AUC {V1.LABEL[m]}", f"AUC {V1.LABEL[m]} CI95 low", f"AUC {V1.LABEL[m]} CI95 high"]
    rows = []
    for t in range(101):
        r = [t]
        for m in ms:
            r += [f"{cov[m][t]:.6f}", f"{band[m]['cov_lo'][t]:.6f}", f"{band[m]['cov_hi'][t]:.6f}"]
        for m in ms:
            r += [f"{auc[m][t]:.6f}", f"{band[m]['auc_lo'][t]:.6f}", f"{band[m]['auc_hi'][t]:.6f}"]
        rows.append(r)
    L.write_csv(os.path.join(V1.OUT, f"{name}_excel_data.csv"), head, rows)
    print(name, GROUPS[a.group], {V1.LABEL[m]: f"AUC@20 {auc[m][20]:.3f} AUC@100 {auc[m][100]:.3f} [{band[m]['auc_lo'][100]:.3f}, {band[m]['auc_hi'][100]:.3f}] Final {cov[m][100]:.3f}" for m in ms})


if __name__ == "__main__":
    main()

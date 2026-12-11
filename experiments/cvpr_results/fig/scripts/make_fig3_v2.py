"""CVPR Fig. 3 V2 (CPU) = Fig. 3 V1 (make_fig3_v1.py: legend "Ours", axes from the origin, AUC@0 := C[0]) + scene-bootstrap 95 %
confidence bands (user request 2026-11-11).

Bands: fig/fig3/fig3_data.csv cov_ci95_lo / cov_ci95_hi and auc_ci95_lo / auc_ci95_hi, written by make_figures.py from the validated
canonical records: the 14 scene-mean curves are resampled with replacement (resampling unit = scene, 10,000 draws, seed 0) and the
2.5 / 97.5 percentiles of the resampled scene-equal mean are taken per step / per horizon. At T = 0 the AUC band equals the coverage
band at step 0 (AUC@0 := C[0]). Nothing is recomputed or smoothed here. Outputs: fig/fig3/fig3_v2.{pdf,png} and
fig/fig3/fig3_v2_excel_data.csv (means + band limits per method, one row per step)."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvpr_lib as L  # noqa: E402
import make_fig3_v1 as V1  # noqa: E402
import render as RD  # noqa: E402

plt = RD.plt
OUT = V1.OUT


def load_bands():
    b = {}
    for r in csv.DictReader(open(os.path.join(OUT, "fig3_data.csv"))):
        m, t = r["method_id"], int(r["step"])
        d = b.setdefault(m, {k: np.full(101, np.nan) for k in ("cov_lo", "cov_hi", "auc_lo", "auc_hi")})
        d["cov_lo"][t], d["cov_hi"][t] = float(r["cov_ci95_lo"]), float(r["cov_ci95_hi"])
        if t == 0:
            d["auc_lo"][0], d["auc_hi"][0] = d["cov_lo"][0], d["cov_hi"][0]
        else:
            d["auc_lo"][t], d["auc_hi"][t] = float(r["auc_ci95_lo"]), float(r["auc_ci95_hi"])
    for m, d in b.items():
        assert all(not np.isnan(v).any() for v in d.values()), m
    return b


def draw(cov, auc, band):
    ms = [m for m in V1.ORDER if m in cov]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"wspace": 0.28})
    x = np.arange(101)
    ax = axs[0]
    for m in ms:
        s = V1.style(m)
        ax.fill_between(x, band[m]["cov_lo"], band[m]["cov_hi"], color=s["color"], alpha=0.14, lw=0)
        ax.plot(x, cov[m], **s)
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.0); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Exploration step"); ax.set_ylabel("Surface coverage (official)")
    ax.grid(color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
    ia = ax.inset_axes([0.535, 0.075, 0.44, 0.27])
    top = max(float(band[m]["cov_hi"][20]) for m in ms)
    for m in ms:
        s = V1.style(m)
        ia.fill_between(x[:21], band[m]["cov_lo"][:21], band[m]["cov_hi"][:21], color=s["color"], alpha=0.14, lw=0)
        ia.plot(x[:21], cov[m][:21], color=s["color"], ls=s["ls"], lw=s["lw"] * 0.9)
    ymax = 0.8 if top < 0.8 else 1.0
    ia.set_xlim(0, 20); ia.set_xticks([0, 5, 10, 15, 20]); ia.set_ylim(0, ymax); ia.set_yticks([0.0, 0.2, 0.4, 0.6] + ([0.8] if ymax > 0.8 else []))
    ia.tick_params(labelsize=6.0, length=2, pad=1.5); ia.grid(color="#E3E3E3", lw=0.4); ia.set_title("zoom: steps 0–20", fontsize=6.5, pad=1.5)
    for sp in ia.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5)
    ax = axs[1]
    for m in ms:
        s = V1.style(m)
        ax.fill_between(x, band[m]["auc_lo"], band[m]["auc_hi"], color=s["color"], alpha=0.14, lw=0)
        ax.plot(x, auc[m], **s)
    ax.set_xlim(0, 100); ax.set_ylim(0, 0.9); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Horizon $T$ (steps)"); ax.set_ylabel("Cumulative AUC@$T$")
    ax.grid(color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
    axs[0].set_title("(a) Coverage vs. step", fontsize=9); axs[1].set_title("(b) Cumulative AUC@$T$", fontsize=9)
    h = dict(zip(axs[1].get_legend_handles_labels()[1], axs[1].get_legend_handles_labels()[0]))
    axs[1].legend([h[V1.LABEL[m]] for m in V1.LEGEND_ORDER if V1.LABEL[m] in h], [V1.LABEL[m] for m in V1.LEGEND_ORDER if V1.LABEL[m] in h],
                  fontsize=7.5, loc="lower right", handlelength=2.6)
    for a in axs:
        a.set_xticklabels([f"{int(t)}" for t in a.get_xticks()]); a.set_yticklabels([f"{t:.1f}" for t in a.get_yticks()])
    return fig


if __name__ == "__main__":
    cov, auc = V1.load()
    band = load_bands()
    for m in cov:                                                   # the mean must lie inside its own band
        assert (band[m]["cov_lo"] <= cov[m] + 1e-9).all() and (cov[m] <= band[m]["cov_hi"] + 1e-9).all(), m
        assert (band[m]["auc_lo"] <= auc[m] + 1e-9).all() and (auc[m] <= band[m]["auc_hi"] + 1e-9).all(), m
    RD.save(draw(cov, auc, band), os.path.join(OUT, "fig3_v2"))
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
    L.write_csv(os.path.join(OUT, "fig3_v2_excel_data.csv"), head, rows)
    print("fig3_v2 written;", {V1.LABEL[m]: f"AUC@100 {auc[m][100]:.3f} [{band[m]['auc_lo'][100]:.3f}, {band[m]['auc_hi'][100]:.3f}]" for m in ms})

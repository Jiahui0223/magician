"""CVPR Fig. 3 V1 (CPU): the fig3_combined layout chosen by the user on 2026-11-11, with corrected details.

Changes vs fig/fig3/fig3_combined.*:
  * legend says "Ours" (no "V3-T0 + D1");
  * both panels start at the origin: (a) x = 0..100 steps, y = 0..1; (b) x = 0..100 instead of 1..100. AUC@T = mean of C over [0, T]
    (trapezoid on the piecewise-linear curve), so its value at T -> 0 is C[0]; panel (b) therefore starts at T = 0 with AUC@0 := C[0]
    (exact limit, not an imputed value). The curves do NOT pass through (0, 0): C[0] = 0.040 is the real coverage of the initial view;
  * the unexplained dotted verticals at T = 20 / 50 / 100 in panel (b) are removed; inset title uses an en dash.
Data: fig/fig3/fig3_data.csv (written by make_figures.py from the validated canonical records; nothing recomputed here).
Outputs: fig/fig3/fig3_v1.{pdf,png} and fig/fig3/fig3_v1_excel_data.csv (wide: one column per method, ready for Excel)."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvpr_lib as L  # noqa: E402
import render as RD  # noqa: E402

plt = RD.plt
OUT = os.path.join(L.FIG, "fig3")
ORDER = ["RANDOM", "MACARONS", "MAG-B", "V3-T0-D1"]                 # drawing order (Ours last = on top)
LABEL = {"V3-T0-D1": "Ours", "MAG-B": "MAGICIAN", "MACARONS": "MACARONS", "RANDOM": "Random Walk"}
LEGEND_ORDER = ["V3-T0-D1", "MAG-B", "MACARONS", "RANDOM"]


def load():
    cov, auc = {}, {}
    for r in csv.DictReader(open(os.path.join(OUT, "fig3_data.csv"))):
        m, t = r["method_id"], int(r["step"])
        cov.setdefault(m, np.full(101, np.nan))[t] = float(r["mean_coverage"])
        auc.setdefault(m, np.full(101, np.nan))[t] = float(r["mean_coverage"]) if t == 0 else float(r["AUC@step"])   # AUC@0 := C[0] (limit)
    for m in cov:
        assert not np.isnan(cov[m]).any() and not np.isnan(auc[m]).any(), m
        c = cov[m]                                                                                   # self-check: AUC@T == trapz(C[0..T]) / T
        assert max(abs(auc[m][T] - L.auc(c, T)) for T in range(1, 101)) < 1e-9, m
    return cov, auc


def style(m):
    st = dict(RD.STYLE[m])
    return dict(color=st["color"], ls=st["ls"], lw=st["lw"], label=LABEL[m])


def draw(cov, auc):
    ms = [m for m in ORDER if m in cov]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"wspace": 0.28})
    x = np.arange(101)
    ax = axs[0]
    for m in ms:
        ax.plot(x, cov[m], **style(m))
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.0); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Exploration step"); ax.set_ylabel("Surface coverage (official)")
    ax.grid(color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
    ia = ax.inset_axes([0.535, 0.075, 0.44, 0.27])                                   # lower right, below every full curve
    for m in ms:
        s = style(m)
        ia.plot(x[:21], cov[m][:21], color=s["color"], ls=s["ls"], lw=s["lw"] * 0.9)
    ia.set_xlim(0, 20); ia.set_xticks([0, 5, 10, 15, 20]); ia.set_ylim(0, 0.7); ia.set_yticks([0.0, 0.2, 0.4, 0.6])
    assert max(cov[m][20] for m in ms) < 0.7
    ia.tick_params(labelsize=6.0, length=2, pad=1.5); ia.grid(color="#E3E3E3", lw=0.4); ia.set_title("zoom: steps 0–20", fontsize=6.5, pad=1.5)
    for sp in ia.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5)
    ax = axs[1]
    for m in ms:
        ax.plot(x, auc[m], **style(m))
    ax.set_xlim(0, 100); ax.set_ylim(0, 0.85); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Horizon $T$ (steps)"); ax.set_ylabel("Cumulative AUC@$T$")
    ax.grid(color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
    axs[0].set_title("(a) Coverage vs. step", fontsize=9); axs[1].set_title("(b) Cumulative AUC@$T$", fontsize=9)
    h = dict(zip([l for l in axs[1].get_legend_handles_labels()[1]], axs[1].get_legend_handles_labels()[0]))
    axs[1].legend([h[LABEL[m]] for m in LEGEND_ORDER if LABEL[m] in h], [LABEL[m] for m in LEGEND_ORDER if LABEL[m] in h],
                  fontsize=7.5, loc="lower right", handlelength=2.6)
    for a in axs:                                                                    # tick labels "0" and "0.0" meet at the origin
        a.set_xticklabels([f"{int(t)}" for t in a.get_xticks()]); a.set_yticklabels([f"{t:.1f}" for t in a.get_yticks()])
    return fig


if __name__ == "__main__":
    cov, auc = load()
    RD.save(draw(cov, auc), os.path.join(OUT, "fig3_v1"))
    ms = [m for m in LEGEND_ORDER if m in cov]
    head = ["step"] + [f"Coverage {LABEL[m]}" for m in ms] + [f"AUC {LABEL[m]}" for m in ms]
    rows = [[t] + [f"{cov[m][t]:.6f}" for m in ms] + [f"{auc[m][t]:.6f}" for m in ms] for t in range(101)]
    L.write_csv(os.path.join(OUT, "fig3_v1_excel_data.csv"), head, rows)
    print("fig3_v1 written; C[0] =", {LABEL[m]: round(cov[m][0], 4) for m in ms}, "AUC@100 =", {LABEL[m]: round(auc[m][100], 3) for m in ms})

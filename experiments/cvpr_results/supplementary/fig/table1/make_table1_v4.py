"""Supplementary Table 1 v4 (user 2026-11-20, "option A"): the three variables (horizon x method x unseen unit) as annotated heat maps.
Top: Macarons++ Unseen-6 (100 steps, mean of 5 starts) -- three heat maps side by side, AUC@20 | AUC@50 | AUC@100.
Bottom: MP3D HO-12 (150 steps, mean of 2 starts) -- three full-width heat maps stacked, AUC@20 | AUC@50 | AUC@150.
In every heat map: rows = methods in full name (Seen2Map (Ours), MAGICIAN, FisherRF, MACARONS, SCONE), columns = units + Mean.
Cell text = AUC x 100 (one decimal); cell colour = single-hue blue scaled WITHIN each column (min -> max over the methods of that unit and
horizon), so the darkest cell of a column is the best method there; best cell bold + framed. MACARONS has no indoor runner (grey "--").
Mean columns equal main Table 1 v4 (asserted). Outputs table1_v4.{png,pdf}, table1_v4.csv. Usage: python make_table1_v4.py"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_table1_v2 as V2  # noqa: E402  (puts supplementary/scripts and fig/scripts on sys.path)
import make_table1 as V1  # noqa: E402
import supp_data as D  # noqa: E402
import render as RD  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

METHODS, FULL = V2.METHODS, V2.FULL
OUT_H, IN_H = V2.OUT_H, V2.IN_H
CMAP = plt.get_cmap("Blues")
SHORT = {"alhambra": "Alhambra", "neuschwanstein": "Neuschwanstein", "eiffel": "Eiffel Tower", "bridge": "Manhattan Bridge",
         "barts": "Barts", "sestino_museum": "Sestino Museum"}


def heat(ax, tab, units, T, labels, show_methods, fs=6.3, col_rot=35, show_cols=True):
    cols = units + ["Mean"]
    n_r, n_c = len(METHODS), len(cols)
    gapx = 0.25                                                         # gap before the Mean column
    xs = [j + (gapx if c == "Mean" else 0.0) for j, c in enumerate(cols)]
    for j, c in enumerate(cols):
        vals = {m: 100 * tab[c][(T, m)] for m in METHODS if (T, m) in tab[c]}
        lo, hi = min(vals.values()), max(vals.values())
        best = max(round(v, 1) for v in vals.values())
        for i, m in enumerate(METHODS):
            y = n_r - 1 - i
            if m not in vals:
                ax.add_patch(Rectangle((xs[j], y), 1, 1, facecolor="#F2F2F2", edgecolor="white", lw=0.8))
                ax.text(xs[j] + 0.5, y + 0.5, "–", ha="center", va="center", fontsize=fs, color="#9A9A9A")
                continue
            f = 0.0 if hi - lo < 1e-9 else (vals[m] - lo) / (hi - lo)
            col = CMAP(0.10 + 0.70 * f)
            ax.add_patch(Rectangle((xs[j], y), 1, 1, facecolor=col, edgecolor="white", lw=0.8))
            isbest = round(vals[m], 1) == best
            ax.text(xs[j] + 0.5, y + 0.5, f"{vals[m]:.1f}", ha="center", va="center", fontsize=fs,
                    color="white" if f > 0.62 else "#1A1A1A", fontweight="bold" if isbest else "normal")
            if isbest:
                ax.add_patch(Rectangle((xs[j] + 0.04, y + 0.04), 0.92, 0.92, facecolor="none", edgecolor="#111111", lw=0.9, zorder=5))
    ax.set_xlim(-0.02, xs[-1] + 1.02)
    ax.set_ylim(-0.02, n_r + 0.02)
    ax.set_xticks([x + 0.5 for x in xs])
    ax.xaxis.tick_top()
    if show_cols:
        ax.set_xticklabels([labels.get(c, c) if c != "Mean" else "Mean" for c in cols], rotation=col_rot, ha="left" if col_rot else "center",
                           fontsize=fs + 0.2, rotation_mode="anchor", linespacing=0.95)
        for t, c in zip(ax.get_xticklabels(), cols):
            if c == "Mean":
                t.set_fontweight("bold")
    else:
        ax.set_xticklabels([])
    ax.set_yticks([n_r - 1 - i + 0.5 for i in range(n_r)])
    if show_methods:
        ax.set_yticklabels([FULL[m] for m in METHODS], fontsize=fs + 0.6)
        for t, m in zip(ax.get_yticklabels(), METHODS):
            if m == "V3-T0-D1":
                t.set_fontweight("bold")
                t.set_color("#C24E00")
    else:
        ax.set_yticklabels([])
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    co = D.outdoor()
    ci, split = D.indoor()
    HO = sorted(u for u, s in split.items() if s == "HO")
    To = V1.block(co, D.UNSEEN6, METHODS, OUT_H)
    Ti = V1.block(ci, HO, [m for m in METHODS if m != "MACARONS"], IN_H)
    t1 = {r["method"]: r for r in csv.DictReader(open(V1.T1))}
    disp = {"SCONE": "SCONE", "MACARONS": "MACARONS†", "FISHERRF": "FisherRF (Full)", "MAG-B": "MAGICIAN", "V3-T0-D1": "Seen2Map (Ours)"}
    for m in METHODS:
        for T in OUT_H:
            assert f"{To['Mean'][(T, m)]:.3f}" == t1[disp[m]][f"outdoor_AUC@{T}"], (m, T)
        if m != "MACARONS":
            for T in IN_H:
                assert f"{Ti['Mean'][(T, m)]:.3f}" == t1[disp[m]][f"indoor_AUC@{T}"], (m, T)
    fl = {lv: f"{lv.rsplit('_', 1)[0][:5]}\n{lv.rsplit('_', 1)[1]}" for lv in HO}
    W, H = 7.0, 6.75
    fig = plt.figure(figsize=(W, H))
    ax_in = lambda x, y_top, w, h: fig.add_axes([x / W, (H - y_top - h) / H, w / W, h / H])  # noqa: E731  (inches, from top)
    xl, wpan, gpan = 1.22, 1.86, 0.06                                   # left of heat maps, outdoor panel width / gap
    fig.text(0.05 / W, 1 - 0.06 / H, "(a) Macarons++, unseen scenes (100 steps, mean of 5 starts)", fontsize=8.6, fontweight="bold", va="top")
    for g, T in enumerate(OUT_H):
        x = xl + g * (wpan + gpan)
        fig.text((x + wpan / 2) / W, 1 - 0.34 / H, f"AUC@{T}", fontsize=8.2, fontweight="bold", ha="center", va="top")
        ax = ax_in(x, 1.02, wpan, 1.20)
        heat(ax, To, D.UNSEEN6, T, SHORT, g == 0, fs=6.0, col_rot=45)
    fig.text(0.05 / W, 1 - 2.42 / H, "(b) MP3D, held-out floors HO-12 (150 steps, mean of 2 starts)", fontsize=8.6, fontweight="bold", va="top")
    y = 2.98
    for g, T in enumerate(IN_H):
        ax = ax_in(xl, y, W - xl - 0.06, 1.08)
        heat(ax, Ti, HO, T, fl, True, fs=6.0, col_rot=0, show_cols=(g == 0))
        fig.text(0.10 / W, 1 - (y + 0.54) / H, f"AUC@{T}", fontsize=8.0, fontweight="bold", rotation=90, ha="center", va="center")
        y += 1.08 + 0.12
    fig.text(0.05 / W, 1 - (y + 0.02) / H, "Cell: AUC@T × 100. Colour: darker = higher within the column (scene or floor, horizon); framed bold = best method "
             "of the column. MACARONS has no indoor runner.", fontsize=6.2, color="#444444", va="top")
    RD.save(fig, os.path.join(HERE, "table1_v4"))
    with open(os.path.join(HERE, "table1_v4.csv"), "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["domain", "unit", "horizon", "method", "AUC"])
        for dom, tab, units, hs in (("Macarons++ Unseen-6", To, D.UNSEEN6, OUT_H), ("MP3D HO-12", Ti, HO, IN_H)):
            for u in units + ["Mean"]:
                for T in hs:
                    for m in METHODS:
                        if (T, m) in tab[u]:
                            wcsv.writerow([dom, u, f"AUC@{T}", FULL[m], f"{tab[u][(T, m)]:.6f}"])
    print("table1_v4 written; mean columns match main Table 1 v4")


if __name__ == "__main__":
    main()

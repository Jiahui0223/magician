"""Supplementary Fig. S1 -- per-scene radar of Macarons++ (RUN_PLAN v1 §3.3, user 2026-11-19). CPU only, reads canonical records.

Methods (fixed paper colours, render.STYLE; line style + marker as second encoding): Seen2Map (Ours) = V3-T0-D1, MAGICIAN = MAG-B,
MACARONS, SCONE (official MACARONS SCONE code + weights, zero-shot). Value per scene = mean over its 5 official starts.
Scenes: the 14 Table 1 scenes; sofia_church (B3, protocol v1.1) is added automatically once all four methods have its 5 records in
work_dirs/cvpr_results/supplementary/episodes/<model>/. Order: unseen by every method | seen only by MAGICIAN | Train-6.

Layouts: A = AUC@20 | AUC@100 | Final; B = AUC@20 | AUC@100. Radial scales (rules fixed before drawing, RUN_PLAN §3.3):
  zoom      one interval per panel, same for all axes: lo = floor((min - 0.05) / 0.1) * 0.1, hi = min(1, ceil((max + 0.03) / 0.1) * 0.1),
            min / max over the four methods and all scenes of that metric.
  per_axis  each scene axis has its own interval: lo = min - 0.15 * span, hi = max + 0.05 * span (span = max - min over the four
            methods on that axis, at least 0.02; hi capped at 1, added after the first draft); the axis label prints the interval. Exaggerates small gaps (caption must say so).
Outputs: fig_s1_radar/{A_zoom,A_per_axis,B_zoom,B_per_axis}/ with the combined figure, one file per panel, values.csv, README.md.
Usage: python make_fig_s1_radar.py"""
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "scripts"))
import cvpr_lib as L  # noqa: E402
import render as RD  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SUPP_EPI = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "episodes")
SCONE_EP = os.path.join(REPO, "work_dirs", "cvpr_results", "scone_baseline", "outdoor", "closed_loop", "episodes")
METHODS = ["V3-T0-D1", "MAG-B", "MACARONS", "SCONE"]
LABEL = {"V3-T0-D1": "Seen2Map (Ours)", "MAG-B": "MAGICIAN", "MACARONS": "MACARONS", "SCONE": "SCONE"}
STY = {m: RD.STYLE[m] for m in ("V3-T0-D1", "MAG-B", "MACARONS")}
STY["SCONE"] = dict(color="#009E73", ls=(0, (1.2, 1.2)), marker="v", lw=1.3)
GROUPS = [("Unseen by all methods", ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum", "sofia_church"]),
          ("Seen by MAGICIAN only", ["colosseum", "pantheon"]),
          ("Train-6 (seen by both)", ["dunnottar", "bannerman", "redeemer", "liberty", "pisa", "fushimi"])]
SHORT = {"alhambra": "Alhambra", "neuschwanstein": "Neuschwanstein", "eiffel": "Eiffel", "bridge": "Bridge",
         "barts": "St Barts", "sestino_museum": "Sestino", "sofia_church": "St. Sofia", "colosseum": "Colosseum",
         "pantheon": "Pantheon", "dunnottar": "Dunnottar", "bannerman": "Bannerman", "redeemer": "Redeemer",
         "liberty": "Liberty", "pisa": "Pisa", "fushimi": "Fushimi"}
LAYOUTS = {"A": ["AUC@20", "AUC@100", "Final"], "B": ["AUC@20", "AUC@100"]}
TITLE = {"AUC@20": "AUC@20 (early)", "AUC@100": "AUC@100", "Final": "Final coverage (step 100)"}


def curves():
    """{method: {(scene, start): official coverage[101]}}"""
    out = {}
    for m in ("V3-T0-D1", "MAG-B", "MACARONS"):
        out[m] = {k: r["coverage_official"] for k, r in L.load(m).items()}
    out["SCONE"] = {}
    for s in L.SCENE_ORDER:
        for k in range(5):
            out["SCONE"][(s, k)] = json.load(open(os.path.join(SCONE_EP, f"ep_scone_{s}_s{k}_r0.json")))["coverage"]
    sofia = {m: [os.path.join(SUPP_EPI, m, f"sofia_church_s{k}.json") for k in range(5)] for m in METHODS}
    if all(os.path.exists(p) for ps in sofia.values() for p in ps):
        for m, ps in sofia.items():
            for k, p in enumerate(ps):
                out[m][("sofia_church", k)] = json.load(open(p))["coverage_official"]
    for m in METHODS:
        assert all(len(c) == 101 for c in out[m].values()), m
    return out


def table(cv):
    scenes = [s for _, ss in GROUPS for s in ss if all((s, k) in cv[m] for m in METHODS for k in range(5))]
    val = {met: {m: {s: float(np.mean([L.metric(cv[m][(s, k)], met) for k in range(5)])) for s in scenes} for m in METHODS}
           for met in ("AUC@20", "AUC@100", "Final")}
    return scenes, val


def zoom_range(val, met):
    v = [x for m in METHODS for x in val[met][m].values()]
    return math.floor(round((min(v) - 0.05) * 10, 9)) / 10, min(1.0, math.ceil(round((max(v) + 0.03) * 10, 9)) / 10)


def axis_ranges(val, met, scenes):
    out = {}
    for s in scenes:
        v = [val[met][m][s] for m in METHODS]
        span = max(max(v) - min(v), 0.02)
        out[s] = (min(v) - 0.15 * span, min(1.0, max(v) + 0.05 * span))
    return out


def panel(ax, val, met, scenes, scale, show_labels=True):
    n = len(scenes)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    if scale == "zoom":
        lo, hi = zoom_range(val, met)
        r = {s: (lambda x, lo=lo, hi=hi: (x - lo) / (hi - lo)) for s in scenes}
        ticks = np.round(np.arange(lo, hi + 1e-9, 0.1 if hi - lo <= 0.6 else 0.2), 2)
        ticks = [t for t in ticks if t > lo + 1e-9]
        ax.set_yticks([(t - lo) / (hi - lo) for t in ticks])
        ax.set_yticklabels([f"{t:.1f}" for t in ticks], fontsize=5.2, color="#444444")
        rng = (lo, hi)
    else:
        ar = axis_ranges(val, met, scenes)
        r = {s: (lambda x, a=ar[s]: (x - a[0]) / (a[1] - a[0])) for s in scenes}
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels([])
        rng = ar
    ax.set_ylim(0, 1.0)
    for m in METHODS:
        st = STY[m]
        v = [r[s](val[met][m][s]) for s in scenes]
        ax.plot(np.r_[ang, ang[0]], np.r_[v, v[0]], color=st["color"], ls=st["ls"], lw=st["lw"] * 0.8, marker=st["marker"], ms=2.6,
                label=LABEL[m], zorder=4 if m == "V3-T0-D1" else 3)
        if m == "V3-T0-D1":
            ax.fill(np.r_[ang, ang[0]], np.r_[v, v[0]], color=st["color"], alpha=0.10, lw=0, zorder=2)
    if scale == "zoom":
        vmax = [max(r[s](val[met][m][s]) for m in METHODS) for s in scenes]
        gap = min(range(n), key=lambda i: max(vmax[i], vmax[(i + 1) % n]))
        ax.set_rlabel_position(np.degrees(ang[gap] + np.pi / n))
        for t in ax.get_yticklabels():
            t.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.4))
    ax.set_xticks(ang)
    ax.set_xticklabels([])
    ax.grid(color="#D5D5D5", lw=0.45)
    ax.spines["polar"].set_linewidth(0.5)
    if show_labels:
        grp = {s: g for g, ss in GROUPS for s in ss}
        for a, s in zip(ang, scenes):
            ha = "center" if abs(np.sin(a)) < 0.15 else ("left" if np.sin(a) > 0 else "right")
            txt = SHORT[s]
            if scale == "per_axis":
                txt += f"\n[{rng[s][0]:.2f}, {rng[s][1]:.2f}]"
            unseen = grp[s] == GROUPS[0][0]
            ax.text(a, 1.13, txt, ha=ha, va="center", fontsize=5.8 if scale == "zoom" else 5.3, linespacing=0.95,
                    color="#111111" if unseen else ("#555555" if grp[s] == GROUPS[1][0] else "#888888"),
                    fontweight="bold" if unseen else "normal", fontstyle="normal" if unseen else "italic")
    title = TITLE[met] + (f"  (radial {rng[0]:.1f}–{rng[1]:.1f})" if scale == "zoom" else "  (per-axis scale)")
    ax.set_title(title, fontsize=7.6, pad=26)
    return rng


def write_folder(layout, scale, scenes, val, out):
    os.makedirs(out, exist_ok=True)
    mets = LAYOUTS[layout]
    fig, axs = plt.subplots(1, len(mets), figsize=(3.75 * len(mets), 3.45), subplot_kw=dict(polar=True))
    ranges = {met: panel(ax, val, met, scenes, scale) for ax, met in zip(axs, mets)}
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7.2, handlelength=2.6, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.5, 0.035, "Bold: scenes no method was trained on;  grey italics: scenes in MAGICIAN's training set (Colosseum, Pantheon) "
             "or in both training sets (Train-6).", ha="center", fontsize=6.0, color="#555555")
    fig.subplots_adjust(wspace=0.62, bottom=0.10, top=0.84)
    RD.save(fig, os.path.join(out, f"fig_s1_radar_{layout}_{scale}"))
    for met in mets:
        f, ax = plt.subplots(figsize=(3.9, 4.1), subplot_kw=dict(polar=True))
        panel(ax, val, met, scenes, scale)
        ax.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, handlelength=2.4)
        RD.save(f, os.path.join(out, f"panel_{met.replace('@', '')}_{scale}"))
    with open(os.path.join(out, "values.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "group", "metric"] + [LABEL[m] for m in METHODS] + ["axis_lo", "axis_hi"])
        grp = {s: g for g, ss in GROUPS for s in ss}
        for met in mets:
            for s in scenes:
                lo, hi = ranges[met] if scale == "zoom" else ranges[met][s]
                w.writerow([s, grp[s], met] + [f"{val[met][m][s]:.4f}" for m in METHODS] + [f"{lo:.4f}", f"{hi:.4f}"])
    rule = ("zoom: one radial interval per panel, lo = floor((min - 0.05)/0.1)*0.1, hi = min(1, ceil((max + 0.03)/0.1)*0.1) over the four "
            "methods and all scenes" if scale == "zoom" else
            "per_axis: each scene axis its own interval, lo = min - 0.15*span, hi = min(1, max + 0.05*span) (span over the four methods, >= 0.02; the cap at 1 was added after the first draft because coverage cannot exceed 1); "
            "the interval is printed under the scene name. Small gaps look large: the caption must say so.")
    rng_txt = "\n".join(f"- {met}: {ranges[met][0]:.1f}–{ranges[met][1]:.1f}" for met in mets) if scale == "zoom" else "- see values.csv (axis_lo / axis_hi)"
    open(os.path.join(out, "README.md"), "w").write(
        f"# Fig. S1 radar, layout {layout} ({' | '.join(mets)}), scale {scale}\n\n"
        f"Generated by `../make_fig_s1_radar.py` (CPU, canonical records). {len(scenes)} scenes"
        f"{' (incl. St. Sofia, protocol v1.1)' if 'sofia_church' in scenes else ' (St. Sofia added after B3)'}; value = mean over 5 starts.\n\n"
        f"- Methods: {', '.join(LABEL[m] for m in METHODS)} (paper colours; line style + marker as second encoding).\n"
        f"- Scale rule (fixed before drawing): {rule}\n"
        f"- Radial intervals:\n{rng_txt}\n\n"
        f"Files: `fig_s1_radar_{layout}_{scale}.pdf/png` (combined), `panel_<metric>_{scale}.pdf/png` (single panels), `values.csv`.\n")


def main():
    cv = curves()
    scenes, val = table(cv)
    print(len(scenes), "scenes:", scenes)
    for layout in LAYOUTS:
        for scale in ("zoom", "per_axis"):
            write_folder(layout, scale, scenes, val, os.path.join(HERE, f"{layout}_{scale}"))
            print("wrote", f"{layout}_{scale}")
    for met in ("AUC@20", "AUC@100", "Final"):
        print(met, "zoom interval", zoom_range(val, met))


if __name__ == "__main__":
    main()

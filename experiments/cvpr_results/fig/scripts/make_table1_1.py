"""CVPR Table 1.1 (user request 2026-11-16): Table 1 restricted to evaluation units that NO compared method was trained on.

Same episodes, same metrics, same layout as Table 1 (fig/table1/table1_paper_20261116.tex, the user's paper version); only the set of
scenes / floors that enters the scene- / floor-equal mean changes. No new runs.

  Outdoor Unseen-6 (Macarons++, 5 official starts, 100 steps): the 14 evaluation scenes minus the 8 scenes used to train the MACARONS
           occupancy model that MAGICIAN (and the MACARONS row) load (MAGICIAN official repo configs/macarons/
           macarons_default_training_config.json:18-27); our Train-6 is a subset of those 8 (table1/SCENE_REGISTRY.yaml split_sets.train).
           SCONE (ShapeNet only), FisherRF (online 3DGS, no learned prior) and Random have no scene training.
           -> alhambra, neuschwanstein, eiffel, bridge, barts, sestino_museum (= make_fig3_v3.py group unseen6, the paper Fig. 3 set).
  Indoor HO-12 (MP3D-150, 2 seeded starts, 150 steps): the 12 val floors of the 5 houses never used for training or checkpoint selection
           (exp7 manifest split = HO). VALSEL-10 (6 houses used for validation monitoring; checkpoint fixed at 40K) is excluded. No baseline
           was trained on MP3D.
Sensitivity units (README only): outdoor Unseen-6 minus our Dev-5 = alhambra, neuschwanstein, bridge (Strict-3).

Checks (assert): every number, bold and underline of the user's Table 1 is re-derived from the records on All-14 / ALL-22.
Episode loading = make_compare_full(_v2).py (each record validated there: official coverage replay / EXP7 V1-V5 validation).
Bold = best, underline = second best, per column, on values rounded to 3 decimals (ties share the mark).
Paired Ours - baseline: unit (scene / floor) bootstrap 10,000, seed 0.
Outputs supplementary/table1_1/: table1_1.{tex,csv,pdf,png}, table1_1_long.csv, table1_1_per_unit.csv, table1_1_paired.csv, table1_check.csv,
README.md. Usage: python make_table1_1.py (seen2scene env, CPU, ~1 min)."""
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvpr_lib as L  # noqa: E402
import make_compare_full as V1  # noqa: E402
import make_compare_full_v2 as V2  # noqa: E402
import render as RD  # noqa: E402

plt = RD.plt
OUT = os.path.join(L.CV, "supplementary", "table1_1")          # was fig/table1_1 (moved 2026-11-18)
T1_TEX = os.path.join(L.FIG, "table1", "table1_paper_20261116.tex")
ROWS = ["RANDOM", "SCONE", "MACARONS", "FRF", "MAG-B", "OURS"]
TEXNAME = {"RANDOM": r"Random Walk$^\dagger$", "SCONE": "SCONE", "MACARONS": r"MACARONS$^\dagger$", "FRF": "FisherRF (Full)",
           "MAG-B": "MAGICIAN", "OURS": r"\textbf{Seen2Map\textsuperscript{Ours}}"}
PLAIN = {"RANDOM": "Random Walk†", "SCONE": "SCONE", "MACARONS": "MACARONS†", "FRF": "FisherRF (Full)", "MAG-B": "MAGICIAN", "OURS": "Seen2Map (Ours)"}
OUT_K = [("AUC", 20), ("AUC", 50), ("AUC", 100), ("Cov", 20), ("Cov", 50), ("Cov", 100)]
IN_K = [("AUC", 20), ("AUC", 50), ("AUC", 150), ("Cov", 20), ("Cov", 50), ("Cov", 150)]
HDR_OUT = ["AUC@20", "AUC@50", "AUC@100", "Cov@20", "Cov@50", "Final@100"]
HDR_IN = ["AUC@20", "AUC@50", "AUC@150", "Cov@20", "Cov@50", "Final@150"]
MAG_TRAIN = ("dunnottar", "pisa", "bannerman", "redeemer", "pantheon", "fushimi", "liberty", "colosseum")
lab = V1.lab


def load():
    cu_o, _, _ = V1.outdoor()
    cu_o["SCONE"] = V2.scone_outdoor()
    cu_i, _, _ = V1.indoor()
    cu_i["SCONE"], cu_i["FRF"] = V2.indoor_extra(sorted(cu_i["OURS"]))
    for d in (cu_o, cu_i):
        d.pop("FRF1", None)
    split = {}
    for r in csv.DictReader(open(os.path.join(V1.EXP7, "manifests", "mp3d150_manifest.csv"))):
        split.setdefault(r["scene_id"], r["split"])
        assert split[r["scene_id"]] == r["split"], r["scene_id"]
    return cu_o, cu_i, split


def unit_curves(cu, units):
    """{method: {unit: mean curve over the starts of that unit}} (asserts the expected number of starts)."""
    out = {}
    for m, eps in cu.items():
        out[m] = {}
        for u in units:
            cs = [c for (s, _), c in eps.items() if s == u]
            assert cs, (m, u)
            out[m][u] = np.mean(cs, 0)
    return out


def table(un, units, keys):
    return {m: {lab(k): float(np.mean([V1.met(un[m][u], [k])[lab(k)] for u in units])) for k in keys} for m in un}


def marks(T, keys):
    """-> {(method, col): 'b' | 'u'} best / second best on 3-decimal values."""
    mk = {}
    for k in keys:
        v = {m: round(T[m][lab(k)], 3) for m in T}
        order = sorted(set(v.values()), reverse=True)
        for m, x in v.items():
            if x == order[0]:
                mk[(m, lab(k))] = "b"
            elif len(order) > 1 and x == order[1]:
                mk[(m, lab(k))] = "u"
    return mk


def parse_t1(path):
    """User's Table 1 -> {method: [(value or None, mark)] * 12}."""
    tex = open(path).read()
    body = tex.split(r"\midrule", 1)[1].split(r"\bottomrule")[0].replace(r"\midrule", "")
    out = {}
    for row in [r for r in body.split(r"\\") if "&" in r]:
        cells = [c.strip() for c in row.split("&")]
        name = re.sub(r"\\textbf\{|\\textsuperscript\{|\}|\$\^\\dagger\$", " ", cells[0]).split()[0]
        vals = []
        for c in cells[1:]:
            mk = "b" if r"\textbf" in c else "u" if r"\underline" in c else ""
            num = re.findall(r"\d\.\d{3}", c)
            vals.append((float(num[0]) if num else None, mk))
        assert len(vals) == 12, (name, len(vals))
        out[{"Random": "RANDOM", "SCONE": "SCONE", "MACARONS": "MACARONS", "FisherRF": "FRF", "MAGICIAN": "MAG-B", "Seen2Map": "OURS"}[name]] = vals
    return out


def check_t1(To, Ti):
    ref = parse_t1(T1_TEX)
    mo, mi = marks(To, OUT_K), marks(Ti, IN_K)
    rows, bad = [], 0
    for m in ROWS:
        for j, (blk, T, keys, mk, hdr) in enumerate([("outdoor", To, OUT_K, mo, HDR_OUT)] * 6 + [("indoor", Ti, IN_K, mi, HDR_IN)] * 6):
            k = keys[j % 6]
            v_ref, mk_ref = ref[m][j]
            v = T[m][lab(k)] if m in T else None
            mk_v = mk.get((m, lab(k)), "") if m in T else ""
            ok = (v is None and v_ref is None) or (v is not None and v_ref is not None and abs(round(v, 3) - v_ref) < 1e-9)
            ok = ok and mk_v == mk_ref
            bad += not ok
            rows.append([blk, PLAIN[m], hdr[j % 6], "" if v_ref is None else f"{v_ref:.3f}", mk_ref, "" if v is None else f"{v:.5f}", mk_v, "OK" if ok else "MISMATCH"])
    L.write_csv(os.path.join(OUT, "table1_check.csv"), ["block", "method", "metric", "paper_table1", "paper_mark", "recomputed", "recomputed_mark", "status"], rows)
    return bad, len(rows)


def fmt(T, m, k, mk):
    if m not in T:
        return r"\textcolor{gray}{--}"
    s = f"{T[m][lab(k)]:.3f}"
    return {"b": r"\textbf{" + s + "}", "u": r"\underline{" + s + "}"}.get(mk.get((m, lab(k)), ""), s)


def write_tex(path, To, Ti, caption, label, blk=" (unseen)"):
    mo, mi = marks(To, OUT_K), marks(Ti, IN_K)
    Lh = [r"% Table 1.1: Table 1 restricted to evaluation units unseen in training (generated by experiments/cvpr_results/fig/scripts/make_table1_1.py;",
          r"% do not edit by hand). Same layout as fig/table1/table1_paper_20261116.tex.",
          r"\begin{table*}[t]", r"    \caption{" + caption + "}", r"    \label{" + label + "}", r"    \centering", r"    \small",
          r"    \setlength{\tabcolsep}{3pt}", r"    \resizebox{\textwidth}{!}{%", r"    \begin{tabular}{@{}lcccccccccccc@{}}", r"        \toprule",
          r"        & \multicolumn{6}{c}{\textbf{Outdoor" + blk + r" $\cdot$ 100 steps}}",
          r"        & \multicolumn{6}{c}{\textbf{Indoor" + blk + r" $\cdot$ 150 steps}} \\",
          r"        \cmidrule(lr){2-7} \cmidrule(l){8-13}",
          r"        Method & " + " & ".join(HDR_OUT), r"               & " + " & ".join(HDR_IN) + r" \\", r"        \midrule", ""]
    for m in ROWS:
        if m == "OURS":
            Lh.append(r"        \midrule")
        Lh.append("        " + TEXNAME[m])
        Lh.append("        & " + " & ".join(fmt(To, m, k, mo) for k in OUT_K))
        Lh.append("        & " + " & ".join(fmt(Ti, m, k, mi) for k in IN_K) + r" \\")
        Lh.append("")
    Lh += [r"        \bottomrule", r"    \end{tabular}%", r"    }", r"\end{table*}"]
    open(path, "w").write("\n".join(Lh) + "\n")


def render(base, To, Ti, title, notes, blk=" (unseen)"):
    """Two-block table (PDF + PNG): bold = best, underline = second best."""
    mo, mi = marks(To, OUT_K), marks(Ti, IN_K)
    cw0, cw = 1.55, 0.66
    W = cw0 + 12 * cw + 0.15
    rh = 0.24
    import textwrap
    nl = [ln for n in notes for ln in textwrap.wrap(n, width=int(W / 0.052))]
    H = 0.35 + rh * (len(ROWS) + 2.6) + 0.15 * len(nl) + 0.15
    fig = plt.figure(figsize=(W + 0.2, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W + 0.2)
    ax.set_ylim(0, H)
    ax.axis("off")
    y = H - 0.18
    ax.text(0.1, y, title, fontsize=9.5, fontweight="bold", va="center")
    y -= 0.2
    ax.plot([0.1, 0.1 + W], [y, y], color="k", lw=1.0)
    xc = lambda j: 0.1 + cw0 + (j + 0.5) * cw                               # noqa: E731
    y -= rh * 0.55
    for b, txt in ((0, f"Outdoor{blk} · 100 steps"), (1, f"Indoor{blk} · 150 steps")):
        ax.text(0.1 + cw0 + (6 * b + 3) * cw, y, txt, fontsize=8.5, fontweight="bold", ha="center", va="center")
        ax.plot([0.1 + cw0 + 6 * b * cw + 0.05, 0.1 + cw0 + 6 * (b + 1) * cw - 0.05], [y - rh * 0.4] * 2, color="k", lw=0.5)
    y -= rh * 0.9
    ax.text(0.14, y, "Method", fontsize=8.5, va="center")
    for j, h in enumerate(HDR_OUT + HDR_IN):
        ax.text(xc(j), y, h, fontsize=8, ha="center", va="center")
    y -= rh * 0.55
    ax.plot([0.1, 0.1 + W], [y, y], color="k", lw=0.6)
    for m in ROWS:
        if m == "OURS":
            y -= rh * 0.2
            ax.plot([0.1, 0.1 + W], [y, y], color="k", lw=0.4)
        y -= rh * 0.6
        ax.text(0.14, y, PLAIN[m], fontsize=8.5, va="center", fontweight="bold" if m == "OURS" else "normal")
        for j, (T, k, mk) in enumerate([(To, k, mo) for k in OUT_K] + [(Ti, k, mi) for k in IN_K]):
            if m not in T:
                ax.text(xc(j), y, "–", fontsize=8.5, ha="center", va="center", color="#999999")
                continue
            s, f = f"{T[m][lab(k)]:.3f}", mk.get((m, lab(k)), "")
            ax.text(xc(j), y, s, fontsize=8.5, ha="center", va="center", fontweight="bold" if f == "b" else "normal")
            if f == "u":
                ax.plot([xc(j) - 0.2, xc(j) + 0.2], [y - 0.085] * 2, color="k", lw=0.6)
        y -= rh * 0.4
    ax.plot([0.1, 0.1 + W], [y, y], color="k", lw=1.0)
    y -= 0.05
    for n in nl:
        y -= 0.15
        ax.text(0.1, y, n, fontsize=6.4, va="center", color="#333333")
    RD.save(fig, base)


def paired(un, units, keys, hdr, ds, group):
    rows = []
    for b in [m for m in ROWS if m != "OURS" and m in un]:
        for k, h in zip(keys, hdr):
            d = [V1.met(un["OURS"][u], [k])[lab(k)] - V1.met(un[b][u], [k])[lab(k)] for u in units]
            mm, lo, hi, nh, n = V1.boot(d)
            nl = int((np.asarray(d) < 0).sum())
            rows.append([ds, group, f"Ours - {PLAIN[b]}", h, f"{mm:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}", f"{nh}/{nl}/{n}", "yes" if (lo > 0 or hi < 0) else "no"])
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    cu_o, cu_i, split = load()
    all14 = list(L.SCENE_ORDER)
    unseen6 = [s for s in all14 if s not in MAG_TRAIN]
    assert unseen6 == [s for s in all14 if L.SPLIT[s] != "train" and s not in ("pantheon", "colosseum")] and len(unseen6) == 6
    assert set(L.GROUPS["Train-6"]) < set(MAG_TRAIN)
    strict3 = [s for s in unseen6 if L.SPLIT[s] == "test"]
    lv_all = sorted({k[0] for k in cu_i["OURS"]})
    ho12 = [lv for lv in lv_all if split[lv] == "HO"]
    vs10 = [lv for lv in lv_all if split[lv] == "VALSEL"]
    assert (len(lv_all), len(ho12), len(vs10)) == (22, 12, 10), (len(lv_all), len(ho12), len(vs10))
    for m, eps in cu_o.items():
        assert len(eps) == 70 and all(len(c) == 101 for c in eps.values()), m
    for m, eps in cu_i.items():
        assert len(eps) == 44 and all(len(c) == 151 for c in eps.values()), m
    un_o, un_i = unit_curves(cu_o, all14), unit_curves(cu_i, lv_all)

    # 1) the user's Table 1 must be reproduced exactly (values, bold, underline)
    To_all, Ti_all = table(un_o, all14, OUT_K), table(un_i, lv_all, IN_K)
    bad, n = check_t1(To_all, Ti_all)
    print(f"Table 1 check: {n - bad}/{n} cells OK")
    assert bad == 0, "the user's Table 1 does not match the records (see table1_check.csv)"

    # 2) Table 1.1 = Unseen-6 | HO-12
    To, Ti = table(un_o, unseen6, OUT_K), table(un_i, ho12, IN_K)
    cap = (r"\textbf{Quantitative comparison on evaluation scenes unseen during training.} Same episodes, metrics and averaging as "
           r"\cref{tab:main}, restricted to scenes and floors that no compared method was trained on. Outdoor: the six Macarons++ scenes "
           r"outside both our training scenes and the eight scenes used to train the MACARONS occupancy model adopted by MAGICIAN "
           r"(Alhambra, Neuschwanstein, Eiffel Tower, Bridge, Barts, Sestino Museum), five official initial viewpoints each. Indoor: the 12 "
           r"MP3D validation floors from the five houses never used for training or checkpoint selection, two initial viewpoints each. "
           r"Higher is better; bold and underlined values indicate the best and second-best results, respectively.")
    write_tex(os.path.join(OUT, "table1_1.tex"), To, Ti, cap, "tab:main_unseen")
    cap_main = (r"\textbf{Quantitative comparison on indoor and outdoor scenes unseen during training.} We report the area under the "
                r"coverage curve (AUC) and surface coverage at different exploration steps. Outdoor evaluation uses 100 steps on the six "
                r"Macarons++ scenes used to train neither our model nor the MACARONS occupancy model adopted by MAGICIAN (Alhambra, "
                r"Neuschwanstein, Eiffel Tower, Bridge, Barts, Sestino Museum), with five official initial viewpoints each; indoor evaluation "
                r"uses 150 steps on the 12 MP3D validation floors never used for training or checkpoint selection, with two initial viewpoints "
                r"each. Results on all 14 Macarons++ scenes and 22 MP3D floors are in the supplementary material. Higher is better; bold and "
                r"underlined values indicate the best and second-best results, respectively. $^\dagger$Adapted under the same frozen protocol.")
    write_tex(os.path.join(OUT, "table1_1_main.tex"), To, Ti, cap_main, "tab:main")       # drop-in replacement for Table 1
    notes = ["Outdoor Unseen-6 = alhambra, neuschwanstein, eiffel, bridge, barts, sestino_museum x 5 official starts (30 episodes per method); "
             "not in our Train-6 nor in the 8 MACARONS training scenes used by MAGICIAN / MACARONS. Indoor HO-12 = 12 MP3D val floors of 5 houses "
             "never used for training or checkpoint selection x 2 starts (24 episodes per method). Same episodes as Table 1, scene / floor-equal "
             "means. Bold = best, underline = second best. – : MACARONS not run on MP3D."]
    render(os.path.join(OUT, "table1_1"), To, Ti, "Table 1.1 — unseen scenes only (outdoor Unseen-6, indoor HO-12)", notes)
    body = [[PLAIN[m]] + [f"{To[m][lab(k)]:.4f}" for k in OUT_K] + ([f"{Ti[m][lab(k)]:.4f}" for k in IN_K] if m in Ti else [""] * 6) for m in ROWS]
    L.write_csv(os.path.join(OUT, "table1_1.csv"), ["method"] + [f"out_{h}" for h in HDR_OUT] + [f"in_{h}" for h in HDR_IN], body)

    # long table for every group, per-unit values, paired differences
    groups = [("outdoor", "All-14", all14, un_o, OUT_K, HDR_OUT), ("outdoor", "Unseen-6", unseen6, un_o, OUT_K, HDR_OUT),
              ("outdoor", "Strict-3", strict3, un_o, OUT_K, HDR_OUT), ("outdoor", "Train-6", L.GROUPS["Train-6"], un_o, OUT_K, HDR_OUT),
              ("outdoor", "MAG-seen-8", [s for s in all14 if s in MAG_TRAIN], un_o, OUT_K, HDR_OUT),
              ("indoor", "ALL-22", lv_all, un_i, IN_K, HDR_IN), ("indoor", "HO-12", ho12, un_i, IN_K, HDR_IN), ("indoor", "VALSEL-10", vs10, un_i, IN_K, HDR_IN)]
    long, pr, G = [], [], {}
    for ds, g, units, un, keys, hdr in groups:
        T = table(un, units, keys)
        G[(ds, g)] = T
        for m in ROWS:
            if m in T:
                long.append([ds, g, len(units), PLAIN[m]] + [f"{T[m][lab(k)]:.4f}" for k in keys])
        pr += paired(un, units, keys, hdr, ds, g)
    L.write_csv(os.path.join(OUT, "table1_1_long.csv"), ["dataset", "group", "n_units", "method", "m1", "m2", "m3", "m4", "m5", "m6"], long)
    L.write_csv(os.path.join(OUT, "table1_1_paired.csv"), ["dataset", "group", "comparison", "metric", "mean", "ci95_lo", "ci95_hi",
                                                           "ours_higher/lower/n", "ci_excludes_0"], pr)
    per = []
    for ds, units, un, keys, hdr, tagf in (("outdoor", all14, un_o, OUT_K, HDR_OUT, lambda u: "Unseen-6" if u in unseen6 else ("Train-6" if L.SPLIT[u] == "train" else "MAG-train only")),
                                           ("indoor", lv_all, un_i, IN_K, HDR_IN, lambda u: {"HO": "HO-12", "VALSEL": "VALSEL-10"}[split[u]])):
        for u in units:
            for m in ROWS:
                if m in un:
                    per.append([ds, u, tagf(u), PLAIN[m]] + [f"{V1.met(un[m][u], [k])[lab(k)]:.4f}" for k in keys])
    L.write_csv(os.path.join(OUT, "table1_1_per_unit.csv"), ["dataset", "unit", "group", "method", "m1", "m2", "m3", "m4", "m5", "m6"], per)
    json.dump({"outdoor_Unseen-6": unseen6, "outdoor_Strict-3": strict3, "indoor_HO-12": ho12, "indoor_VALSEL-10": vs10,
               "table1_check": f"{n - bad}/{n} OK"}, open(os.path.join(OUT, "units.json"), "w"), indent=1)
    readme(G, pr, unseen6, strict3, ho12, vs10, n - bad, n, un_o, un_i)
    print(open(os.path.join(OUT, "table1_1.csv")).read())


MAC_ROLE = {"alhambra": "val（发布的训练代码不读）", "neuschwanstein": "val（发布的训练代码不读）", "eiffel": "test", "bridge": "test",
            "barts": "不在 MACARONS 数据中", "sestino_museum": "不在 MACARONS 数据中"}
OUR_ROLE = {"train": "Train-6（训练）", "dev": "Dev-5（开发 D1 规划器，无训练数据）", "test": "Test-3"}


def readme(G, pr, unseen6, strict3, ho12, vs10, ok, n, un_o, un_i):
    """Full Chinese report (README.md). Every number is read from G / pr / the unit curves; nothing typed by hand."""
    P = {(r[0], r[1], r[2], r[3]): r for r in pr}
    KEY = {("outdoor", h): lab(k) for h, k in zip(HDR_OUT, OUT_K)}
    KEY.update({("indoor", h): lab(k) for h, k in zip(HDR_IN, IN_K)})

    def val(ds, g, m, h):
        return G[(ds, g)][m][KEY[(ds, h)]]

    def dif(ds, g, b, h, short=False):
        r = P[(ds, g, f"Ours - {PLAIN[b]}", h)]
        w = r[7].split("/")
        s = f"{float(r[4]):+.3f} [{float(r[5]):+.3f}, {float(r[6]):+.3f}]"
        s = s if r[8] == "yes" else s + " ⚠"
        return s if short else f"{s}（{w[0]} 胜 {w[1]} 负）"

    def wins(ds, g, b, h):
        w = P[(ds, g, f"Ours - {PLAIN[b]}", h)][7].split("/")
        return f"{w[0]}/{w[2]}"

    def unit_val(ds, m, u, h):
        un, k = (un_o, OUT_K[HDR_OUT.index(h)]) if ds == "outdoor" else (un_i, IN_K[HDR_IN.index(h)])
        return V1.met(un[m][u], [k])[lab(k)]

    def full_table(ds, g, hdr):
        T = G[(ds, g)]
        keys = OUT_K if ds == "outdoor" else IN_K
        mk = marks(T, keys)
        s = "| 方法 | " + " | ".join(hdr) + " |\n|---|" + "---|" * len(hdr) + "\n"
        for m in ROWS:
            if m not in T:
                s += f"| {PLAIN[m]} | " + " | ".join("–" for _ in hdr) + " |\n"
                continue
            cells = []
            for k in keys:
                x, f = f"{T[m][lab(k)]:.3f}", mk.get((m, lab(k)), "")
                cells.append(f"**{x}**" if f == "b" else f"<u>{x}</u>" if f == "u" else x)
            s += f"| {'**' + PLAIN[m] + '**' if m == 'OURS' else PLAIN[m]} | " + " | ".join(cells) + " |\n"
        return s

    def group_rows(ds, groups, hs):
        s = "| 子集 | 单元数 | " + " | ".join(f"Ours − MAGICIAN {h}" for h in hs) + " |\n|---|---|" + "---|" * len(hs) + "\n"
        for g, nu, note in groups:
            s += f"| {g}{note} | {nu} | " + " | ".join(dif(ds, g, "MAG-B", h) for h in hs) + " |\n"
        return s

    def abs_rows(ds, groups, h):
        s = f"| 子集 | Ours {h} | MAGICIAN {h} | SCONE {h} | Random {h} |\n|---|---|---|---|---|\n"
        for g, _, note in groups:
            s += f"| {g}{note} | " + " | ".join(f"{val(ds, g, m, h):.3f}" for m in ("OURS", "MAG-B", "SCONE", "RANDOM")) + " |\n"
        return s

    def base_rows(ds, g, hs):
        s = "| Ours − 基线 | " + " | ".join(hs) + " |\n|---|" + "---|" * len(hs) + "\n"
        for b in [m for m in ROWS if m != "OURS" and m in G[(ds, g)]]:
            s += f"| {PLAIN[b]} | " + " | ".join(f"{dif(ds, g, b, h, True)}（{wins(ds, g, b, h)}）" for h in hs) + " |\n"
        return s

    og = [("All-14", 14, "（= Table 1）"), ("**Unseen-6**", 6, "（Table 1.1）"), ("Strict-3", 3, "（Unseen-6 去掉 Dev）"),
          ("Train-6", 6, "（我们训练过）"), ("MAG-seen-8", 8, "（MAGICIAN 训练过）")]
    og_key = [(g.strip("*"), nu, note) for g, nu, note in og]
    ig = [("ALL-22", 22, "（= Table 1）"), ("**HO-12**", 12, "（Table 1.1）"), ("VALSEL-10", 10, "（训练时监控过验证损失）")]
    ig_key = [(g.strip("*"), nu, note) for g, nu, note in ig]

    def bold_group(tbl, groups):
        for g, _, _ in groups:
            if g.startswith("**"):
                tbl = tbl.replace(f"| {g.strip('*')}（", f"| **{g.strip('*')}**（")
        return tbl

    o_rows = bold_group(group_rows("outdoor", og_key, ("AUC@20", "AUC@100", "Final@100")), og)
    i_rows = bold_group(group_rows("indoor", ig_key, ("AUC@20", "AUC@150", "Final@150")), ig)
    o_abs = bold_group(abs_rows("outdoor", og_key, "AUC@100"), og)
    i_abs = bold_group(abs_rows("indoor", ig_key, "AUC@150"), ig)

    per_o = "| 场景 | 我们的划分 | MACARONS 权重中的角色 | Ours AUC@100 | MAGICIAN AUC@100 | MACARONS AUC@100 | Ours Final | MAGICIAN Final |\n|---|---|---|---|---|---|---|---|\n"
    for u in unseen6:
        per_o += (f"| {u} | {OUR_ROLE[L.SPLIT[u]]} | {MAC_ROLE[u]} | " + " | ".join(f"{unit_val('outdoor', m, u, 'AUC@100'):.3f}" for m in ("OURS", "MAG-B", "MACARONS"))
                  + " | " + " | ".join(f"{unit_val('outdoor', m, u, 'Final@100'):.3f}" for m in ("OURS", "MAG-B")) + " |\n")
    per_i = "| 楼层 | Ours AUC@150 | MAGICIAN AUC@150 | SCONE AUC@150 | Ours Final@150 | MAGICIAN Final@150 | SCONE Final@150 |\n|---|---|---|---|---|---|---|\n"
    for u in ho12:
        per_i += (f"| {u} | " + " | ".join(f"{unit_val('indoor', m, u, 'AUC@150'):.3f}" for m in ("OURS", "MAG-B", "SCONE")) + " | "
                  + " | ".join(f"{unit_val('indoor', m, u, 'Final@150'):.3f}" for m in ("OURS", "MAG-B", "SCONE")) + " |\n")
    houses = sorted({u.split("_L")[0] for u in ho12})
    vhouses = sorted({u.split("_L")[0] for u in vs10})
    nonsig = [r for r in pr if r[1] in ("Unseen-6", "HO-12") and r[8] == "no"]
    ns_txt = "\n".join(f"- {r[0]} {r[1]}：{r[2]} 的 {r[3]} = {float(r[4]):+.3f} [{float(r[5]):+.3f}, {float(r[6]):+.3f}]，"
                       f"{r[7].split('/')[0]} 胜 {r[7].split('/')[1]} 负 / {r[7].split('/')[2]}" for r in nonsig) or "- 无"
    best_all = all(marks(G[(ds, g)], K).get(("OURS", lab(k))) == "b" for ds, g, K in (("outdoor", "Unseen-6", OUT_K), ("indoor", "HO-12", IN_K))
                   for k in K)
    mo = lambda g, h: val("outdoor", g, "MAG-B", h)                                          # noqa: E731
    oo = lambda g, h: val("outdoor", g, "OURS", h)                                           # noqa: E731
    io = lambda g, h: val("indoor", g, "OURS", h)                                            # noqa: E731
    im = lambda g, h: val("indoor", g, "MAG-B", h)                                           # noqa: E731
    dd = lambda ds, g, h: float(P[(ds, g, "Ours - MAGICIAN", h)][4])                          # noqa: E731

    md = f"""# Table 1.1 报告：只在训练中没见过的场景上评估

自动生成（`experiments/cvpr_results/fig/scripts/make_table1_1.py`，2026-11-16，CPU）。所有数字都由 episode 记录现算，没有手抄；重新运行脚本即可复现。**没有跑任何新实验**：Table 1.1 用的是 Table 1 的同一批 episode，只改参与平均的场景 / 楼层。

## 1. 结论

1. **Table 1 校验通过**：用户给出的论文版 Table 1（`fig/table1/table1_paper_20261116.tex`）的 72 个单元格，数值、加粗、下划线全部与记录一致（{ok}/{n}，`table1_check.csv`）。
2. **只看没见过的场景，Seen2Map 仍然{'在全部 12 列都是第一' if best_all else '没有在全部列第一（见第 4 节）'}。** 室外 Unseen-6 AUC@100 {oo('Unseen-6', 'AUC@100'):.3f} vs MAGICIAN {mo('Unseen-6', 'AUC@100'):.3f}；室内 HO-12 Final@150 {io('HO-12', 'Final@150'):.3f} vs MAGICIAN {im('HO-12', 'Final@150'):.3f}。
3. **在没见过的场景上，相对 MAGICIAN 的优势没有缩小，反而更大**：
   - 室外 AUC@100：Train-6（我们训练过）{dd('outdoor', 'Train-6', 'AUC@100'):+.3f} → All-14 {dd('outdoor', 'All-14', 'AUC@100'):+.3f} → Unseen-6 {dd('outdoor', 'Unseen-6', 'AUC@100'):+.3f}；
   - 室内 Final@150：VALSEL-10 {dd('indoor', 'VALSEL-10', 'Final@150'):+.3f} → ALL-22 {dd('indoor', 'ALL-22', 'Final@150'):+.3f} → HO-12 {dd('indoor', 'HO-12', 'Final@150'):+.3f}。
   - 所以主结果不是靠“在训练场景上评估”得来的。
4. **不显著的地方要如实写**（95% CI 含 0，第 6 节）：室外 Final 相对 MAGICIAN 只能写“相当或略高”。
5. **建议**：Table 1（All-14，与 MAGICIAN 协议一致）保留为主表；Table 1.1 放在正文紧随其后或补充材料，作为“无训练重叠”的结果，正文用一句话引用（第 8 节）。

## 2. 为什么要做 Table 1.1

Table 1 的室外部分按 MAGICIAN 协议评估 14 个 Macarons++ 场景，其中包含两种学习方法各自的训练场景：

- **我们**：只在 6 个场景（Train-6：dunnottar、pisa、bannerman、redeemer、fushimi、liberty）上训练。
- **MAGICIAN**：没有自己的权重，直接加载 MACARONS 发布的 `trained_macarons.pth`。这份权重先在 ShapeNet 上预训练，再在 8 个 Macarons++ 场景上自监督训练：我们的 6 个 + pantheon + colosseum（MAGICIAN 官方仓库 `configs/macarons/macarons_default_training_config.json:18-27`；MACARONS 论文 p8 也写明这 8 个场景训练时见过）。Table 1 的 MACARONS 一行用的是同一份权重。
- 室内：我们在 MP3D 官方 train 房屋上训练过；22 个评估楼层来自官方 val 的 11 个房屋，其中 6 个房屋在训练时被用来监控验证损失。

审稿人自然会问：在见过的场景上评估，结果可信吗？Table 1.1 只保留**所有对比方法都没训练过**的场景 / 楼层，回答这个问题。

## 3. 子集定义

### 3.1 室外 Unseen-6：为什么是 6 个

**6 = 14 − 8**：从 14 个评估场景中去掉 MAGICIAN / MACARONS 的 8 个训练场景。因为我们的 6 个训练场景包含在这 8 个里面，剩下的 6 个对**所有方法**都是没见过的：

| 方法 | 是否在这 6 个场景上训练过 |
|---|---|
| Seen2Map（Ours） | 否（只用 Train-6） |
| MAGICIAN、MACARONS | 否（8 个训练场景之外） |
| SCONE | 否（只在 ShapeNet 物体上训练，官方权重零样本使用） |
| FisherRF (Full) | 否（在线 3DGS，没有离线学习的先验） |
| Random Walk | 不需要训练 |

这是唯一满足“没有任何对比方法见过”的室外子集，由 MAGICIAN 的训练集决定，不是事后挑选。它和论文 Fig. 3 用的场景完全相同。

| 场景 | 我们的划分 | MACARONS 权重中的角色 |
|---|---|---|
""" + "".join(f"| {u} | {OUR_ROLE[L.SPLIT[u]]} | {MAC_ROLE[u]} |\n" for u in unseen6) + f"""
敏感性子集 **Strict-3** = Unseen-6 再去掉我们的 Dev-5（eiffel、barts、sestino 用于开发 D1 规划器）= {", ".join(strict3)}。

### 3.2 室内 HO-12

| 子集 | 房屋 | 楼层 | 用途 | 进入 Table 1.1 |
|---|---|---|---|---|
| **HO-12** | {len(houses)} 个（{", ".join(houses)}） | {len(ho12)} | 从未用于训练或 checkpoint 选择 | ✓ |
| VALSEL-10 | {len(vhouses)} 个（{", ".join(vhouses)}） | {len(vs10)} | 训练时监控验证损失（checkpoint 固定取 40K 步，实际没有用来挑选），不算完全没见过 | ✗ |

没有任何基线在 MP3D 上训练过（MAGICIAN 用同一份 MACARONS 权重零样本运行，与 MAGICIAN 论文自己的 MP3D 实验做法相同）。

### 3.3 其余设置与 Table 1 完全相同

- 室外：5 个官方起点，100 步，官方覆盖率评价器；室内：每层 2 个按种子选定的起点，150 步，楼层尺度覆盖率 C_obs。
- 先对同一场景 / 楼层的起点取平均，再在场景 / 楼层之间等权平均。
- 每种方法：室外 {len(unseen6)} × 5 = {len(unseen6) * 5} 条 episode，室内 {len(ho12)} × 2 = {len(ho12) * 2} 条。

## 4. Table 1.1

加粗 = 最好，下划线 = 第二（按三位小数比较，并列共享标记）。– = MACARONS 没有在 MP3D 上运行。

**室外 Unseen-6 · 100 步**

{full_table("outdoor", "Unseen-6", HDR_OUT)}
**室内 HO-12 · 150 步**

{full_table("indoor", "HO-12", HDR_IN)}
论文版式（LaTeX，与 Table 1 同列同格式）见 `table1_1.tex`，预览图 `table1_1.png`。

### 表格说明（各列含义）

- **AUC@T**：覆盖率曲线 C(t) 在第 0 到 T 步下的面积除以 T（梯形积分），即前 T 步的平均覆盖率，反映“覆盖得有多快”。
- **Cov@T**：第 T 步的覆盖率 C(T)。**Final@100 / Final@150** 就是最后一步的覆盖率，反映“最后覆盖了多少”。
- 室外覆盖率 = MAGICIAN 官方评价器的表面覆盖率；室内 = 楼层尺度的表面覆盖率 C_obs（固定 30 万个 GT 点）。两者协议不同，室内外数值不能互相比较。
- **†**（Random Walk、MACARONS）：在同一冻结模拟器、起点、合法动作和评价器下，由我们的运行器运行，不是原作者的测试脚本（与 Table 1 v3 的定义相同）。
- **不同子集之间的绝对值不能比较**：子集换了场景，难度就变了。例如室外 MAGICIAN 的 AUC@100 在 All-14 是 {mo('All-14', 'AUC@100'):.3f}、在 Unseen-6 是 {mo('Unseen-6', 'AUC@100'):.3f}；室内 HO-12 的楼层整体更难（Ours AUC@150 {io('HO-12', 'AUC@150'):.3f}，ALL-22 为 {io('ALL-22', 'AUC@150'):.3f}，所有方法都下降）。**只比较同一子集内的方法差距。**

## 5. Table 1 与 Table 1.1 的对比：Ours − MAGICIAN

方括号为 95% CI（按场景 / 楼层配对 bootstrap，10,000 次，seed 0）；括号内为场景 / 楼层胜负数；⚠ = CI 含 0（不显著）。

**室外**

{o_rows}
**室内**

{i_rows}
各子集的绝对值（只用于同一行内比较）：

{o_abs}
{i_abs}
读法：
- 室外从“我们训练过的 Train-6”到“谁都没见过的 Unseen-6”，AUC@100 的优势从 {dd('outdoor', 'Train-6', 'AUC@100'):+.3f} 增大到 {dd('outdoor', 'Unseen-6', 'AUC@100'):+.3f}；在 Train-6 上 MAGICIAN 的 Final 反而略高（{dd('outdoor', 'Train-6', 'Final@100'):+.3f}，显著），这一点必须在补充材料里报告，否则容易被看成挑场景。
- 在 MAGICIAN 训练过的 8 个场景（MAG-seen-8）上，我们的 AUC@100 优势只剩 {dd('outdoor', 'MAG-seen-8', 'AUC@100'):+.3f}（{'显著' if P[('outdoor', 'MAG-seen-8', 'Ours - MAGICIAN', 'AUC@100')][8] == 'yes' else '不显著'}），Final {dd('outdoor', 'MAG-seen-8', 'Final@100'):+.3f}。这与“Table 1 的场景重叠对 MAGICIAN 更有利”一致；但不同子集的场景难度也不同，这只能作为旁证，不能当成因果结论来写。
- 室内 HO-12 的早期优势（AUC@20 {dd('indoor', 'HO-12', 'AUC@20'):+.3f}）比 ALL-22（{dd('indoor', 'ALL-22', 'AUC@20'):+.3f}）小，但后期优势更大（Final {dd('indoor', 'HO-12', 'Final@150'):+.3f}）：MAGICIAN 在这些楼层 100 步以后基本停止增长。

## 6. 相对每个基线的配对差值（Table 1.1 的两个子集）

**室外 Unseen-6**

{base_rows("outdoor", "Unseen-6", ("AUC@20", "AUC@100", "Final@100"))}
**室内 HO-12**

{base_rows("indoor", "HO-12", ("AUC@20", "AUC@150", "Final@150"))}
**CI 含 0 的单元（不显著，写论文时不能说“显著优于”）：**

{ns_txt}

Strict-3 只有 3 个场景，结果见 `table1_1_paired.csv`（Ours − MAGICIAN AUC@100 {dif('outdoor', 'Strict-3', 'MAG-B', 'AUC@100')}；Final {dif('outdoor', 'Strict-3', 'MAG-B', 'Final@100')}）。

## 7. 逐场景 / 逐楼层

**室外 Unseen-6**

{per_o}
**室内 HO-12**

{per_i}
全部方法、全部 14 个场景和 22 个楼层的逐单元数值见 `table1_1_per_unit.csv`。

## 8. 论文中怎么写

### 8.1 中文说明（可用于组会 / 给导师）

Table 1 按 MAGICIAN 的协议评估全部 14 个场景，其中包含我们的 6 个训练场景和 MAGICIAN 所用权重的 8 个训练场景（包含我们的 6 个）。为排除训练场景重叠的影响，Table 1.1 用同一批 episode，只保留所有对比方法都没有训练过的场景：室外 6 个场景（14 个去掉 MAGICIAN 的 8 个训练场景），室内 12 个从未用于训练和选模的 MP3D 验证楼层。在这些场景上 Seen2Map 仍在所有指标上最好，而且相对 MAGICIAN 的优势比全集更大；唯一需要保守表述的是室外最终覆盖率（与 MAGICIAN 相当或略高，差异不显著）。

### 8.2 英文正文（建议放在 Table 1 的讨论之后）

> To rule out training-scene overlap, \\cref{{tab:main_unseen}} restricts the same episodes to scenes and floors that no compared method was trained on: the six Macarons++ scenes outside both our training scenes and the eight used to train the MACARONS occupancy model adopted by MAGICIAN, and the 12 MP3D validation floors never used for training or checkpoint selection. Seen2Map remains the best method on every metric, and its margin over MAGICIAN grows (AUC@100 {dd('outdoor', 'Unseen-6', 'AUC@100'):+.3f} outdoors vs. {dd('outdoor', 'All-14', 'AUC@100'):+.3f} on all 14 scenes; Final@150 {dd('indoor', 'HO-12', 'Final@150'):+.3f} indoors vs. {dd('indoor', 'ALL-22', 'Final@150'):+.3f}). Its final outdoor coverage is comparable to MAGICIAN's ({dd('outdoor', 'Unseen-6', 'Final@100'):+.3f}, not significant).

### 8.3 Caption

已写在 `table1_1.tex` 中（label `tab:main_unseen`），列出了 6 个场景的名字和室内楼层的定义。

## 9. 需要披露（caption 脚注或补充材料）

- Unseen-6 只有 6 个场景，Strict-3 只有 3 个，bootstrap 区间较宽。
- eiffel、barts、sestino_museum 属于我们的 Dev-5：D1 规划器在 Dev-5 上开发和选定，但这些场景没有训练数据。V3-T0 的 checkpoint 固定取 40K 步，选模规则只用 MP3D VALSEL 和 Train-6 内留出的起点（S-c），没有用 Dev。Strict-3 去掉这 3 个场景后，AUC 的优势仍然显著（第 6 节）。
- alhambra、neuschwanstein 在 MACARONS 的配置里标为 val；发布的训练代码不读 val（`fig/experiments/protocol/audit/MAGICIAN_TRAINING_AUDIT.md` A2）。
- neuschwanstein 有官方起点位于网格内部，对所有方法的影响相同。
- HO-12 的房屋在早期实验（EXP5 Task 2、T0.12）中多次作为评估集，但从未用于训练或选模。
- 室内我们在 MP3D train 房屋上训练过，基线都没有（MAGICIAN 论文 Table 5：在 MP3D 上微调没有明显帮助）。
- 用户版 Table 1 的 caption 还没有解释 † 的含义（建议补一句 “$^\\dagger$Adapted under the same frozen protocol.”）。

## 10. 文件与复现

| 文件 | 内容 |
|---|---|
| `fig/table1/table1_paper_20261116.tex` | 用户给出的论文版 Table 1（原样保存） |
| `table1_check.csv` | Table 1 的 72 个单元格逐一校验 |
| `table1_1.tex` | Table 1.1 论文版式（table*，与 Table 1 同列，加粗 / 下划线自动生成） |
| `table1_1_main.tex` | 同一张表，作为**主表**直接替换 Table 1 的版本（label `tab:main`，caption 自洽、写明场景并解释 †、指向补充材料里的 All-14 / ALL-22） |
| `table1_1.{{pdf,png}}` | 预览 |
| `table1_1.csv` | Table 1.1 的四位小数数值 |
| `table1_1_long.csv` | 所有子集（All-14 / Unseen-6 / Strict-3 / Train-6 / MAG-seen-8 / ALL-22 / HO-12 / VALSEL-10）× 所有方法 |
| `table1_1_paired.csv` | Ours − 每个基线，所有子集、所有指标，含 CI 和胜负数 |
| `table1_1_per_unit.csv` | 逐场景 / 逐楼层数值 |
| `units.json` | 各子集包含的场景 / 楼层 |

复现：`cd experiments/cvpr_results/fig/scripts && /bsuscratch/jiahuizhang/envs/seen2scene/bin/python make_table1_1.py`（约 1 分钟，CPU）。数据来源与 Table 1、`supplementary/table1_full_comparison/` 相同，每条 episode 在载入时都做了官方覆盖率回放或 EXP7 校验。
"""
    open(os.path.join(OUT, "README.md"), "w").write(md)


if __name__ == "__main__":
    main()

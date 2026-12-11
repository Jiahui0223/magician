"""Supplementary Fig. S6 -- more multi-hypothesis depth predictions of Seen2Map (V3-T0-D1) in the style of main-paper Fig. 4.
Selection rule frozen in ../SELECTION_RULE.md (typical = median flip share per unseen scene among v6-valid states; failure = largest
phantom-surface area; optional 2 HO-12 floors by the typical rule).  No inference: states are the existing fig4_scan.py /
fig4_indoor_replay.py files; every Fig. 4 module is imported unchanged (fig4_select, fig4_v6, fig4_v7, fig4_v5, fig4_v5_layouts,
fig4_v4_render).

Phases
  select  CPU, seen2scene env:  $S2E/bin/python -I -B fig_s6.py select   -> ../selection.csv, W/picks.json
  render  GPU, magician env:    CUDA_VISIBLE_DEVICES=2 $MAG/bin/python -I -B fig_s6.py render
          (fig4_v4_render.run_case unchanged; existing v4/v6/v7 renders of the same case are reused read-only)
  sheet   CPU, seen2scene env:  $S2E/bin/python -I -B fig_s6.py sheet    -> ../fig_s6a_typical.{pdf,png}, ../fig_s6b_failure.{pdf,png}
W = work_dirs/cvpr_results/supplementary/fig_s6/"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
F4 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/"
sys.path.insert(0, F4)
import fig4_v7 as V7  # noqa: E402  (patches FS.state_npz for eiffel / bridge / barts / sestino_museum)

FS, V6 = V7.FS, V7.V6
OUT = REPO + "experiments/cvpr_results/supplementary/fig_s6_hypotheses/"
W = REPO + "work_dirs/cvpr_results/supplementary/fig_s6/"
RENDER = W + "render/"
UNSEEN = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
FORBIDDEN_STARTS = {("neuschwanstein", 2), ("neuschwanstein", 4), ("alhambra", 2), ("bannerman", 1), ("sofia_church", 0)}
MAIN_FIG4 = {"outdoor_neuschwanstein_s3_t0", "indoor_QUCTc6BB5sX_L1_S34_t40", "outdoor_colosseum_s3_t0"}
OLD_RENDERS = [REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/" + p + "/render/" for p in ("fig4_v7", "fig4_v6", "fig4_v4")]
WIN_H, WIN_W = V6.WIN_H, V6.WIN_W


# ------------------------------------------------------------------------------------------------ metrics
def phantom(S):
    fin = np.isfinite(S["t_dec"])
    unk = S["cls"] == FS.CLS_UNKNOWN
    gt = np.asarray(S["real_valid"], bool)
    ph = fin & (unk & ~gt)[None]
    empty = unk & ~gt
    return {"phantom_area": float(ph.sum() / (FS.K * unk.size)),
            "phantom_rate_given_empty": float(ph.sum() / (FS.K * empty.sum())) if empty.any() else float("nan"),
            "gt_empty_unknown_share_of_view": float(empty.mean())}


def phantom_window(A, inb):
    ph = (A["hyp_valid"] & (A["unknown"] & ~A["gt_valid"])[None]).sum(0)
    bad = A["gt_valid"] & A["unknown"] & ~inb
    best = None
    for y in range(FS.GH - WIN_H + 1):
        for x in range(FS.GW - WIN_W + 1):
            sl = (slice(y, y + WIN_H), slice(x, x + WIN_W))
            if bad[sl].any():
                continue
            c = (int(ph[sl].sum()), y, x)
            if best is None or (-c[0], c[1], c[2]) < (-best[0], best[1], best[2]):
                best = c
    return best


def eligibility(d, S):
    d.update(FS.metrics(S))
    d["pick"] = S["pick"]
    assert d["flip_share_on_unknown"] == d["flip_share_on_unknown_jsonl"], d["case"]
    d.update(FS.inbox_metrics(d, S))
    why = []
    if d["exclusion"]:
        why.append("inside mesh")
    if not d["guards_ok"]:
        why.append("exactness guard failed")
    if d["unknown_share"] < FS.UNK_MIN:
        why.append("UNKNOWN share < 0.20")
    if not FS.inbox_ok(d):
        why.append("GT hits on UNKNOWN rays < 50 % inside the ROI box")
    d["eligible"], d["why"] = not why, "; ".join(why)


def hard_exclusion(d):
    w = []
    if (d["group"], d["start"]) in FORBIDDEN_STARTS:
        w.append("start inside the mesh (hard list)")
    if d["case"] in MAIN_FIG4:
        w.append("shown in main-paper Fig. 4")
    return "; ".join(w)


def annotate(d):
    S = FS.load_state(d)
    eligibility(d, S)
    d.update(phantom(S))
    d["hard_exclusion"] = hard_exclusion(d)
    if d["eligible"]:
        _, A, inb, code = V6.state_arrays(d)
        b6, nv = V6.best_window(A["unknown"], A["gt_valid"], inb, code, V6.GT_MIN)
        d.update(v6_score=b6[0] if b6 else -1, v6_valid_windows=nv)
        if b6:
            d.update({"v6_" + k: v for k, v in V6.win_stats(A, code, b6[1], b6[2]).items()})
        pw = phantom_window(A, inb)
        d.update(phw_score=pw[0], phw_row0=pw[1], phw_col0=pw[2])
    d["valid_typical"] = bool(d["eligible"] and not d["hard_exclusion"] and d.get("v6_score", -1) >= 0)
    d["role"] = ""


def nearest_rank_pick(el, target, other_than=None):
    """el sorted ascending; 1-based target rank; returns (rank, state) nearest to target with group != other_than (lower first)."""
    n = len(el)
    for dist in range(0, n):
        for r in ((target,) if dist == 0 else (target - dist, target + dist)):
            if 1 <= r <= n and (other_than is None or el[r - 1]["group"] != other_than):
                return r, el[r - 1]
    raise RuntimeError("no candidate")


# ------------------------------------------------------------------------------------------------ select
def select():
    os.makedirs(W, exist_ok=True)
    ctx = V7.context()
    v7 = {r["case"]: r for r in csv.DictReader(open(V7.OUT + "ranking_v7.csv"))}
    out = [d for d in V7.pool() if d["group"] in UNSEEN]
    assert len(out) == 180, len(out)
    for d in out:
        FS.annotate_outdoor(d, ctx)
        annotate(d)
        assert d["eligible"] == (d["case"] in v7), (d["case"], d["why"])          # = v7 eligibility (ranking_v7.csv lists eligible states)
        if d["eligible"]:
            e = v7[d["case"]]
            assert d["v6_score"] == int(e["v6_score"]), d["case"]
            if d["v6_score"] >= 0:
                assert (d["v6_win_row0"], d["v6_win_col0"]) == (int(e["win_row0"]), int(e["win_col0"])), d["case"]
    ind = FS.pool("indoor")
    man = {r["case"]: r for r in csv.DictReader(open(FS.MAN + "fig4_selection_indoor_maxp90_inbox.csv")) if r["row_type"] == "state"}
    for d in ind:
        FS.annotate_indoor(d)
        assert not d["missing"], d["case"]
        d["exclusion"] = ""
        annotate(d)
        assert d["eligible"] == (man[d["case"]]["eligible"] == "True"), (d["case"], d["why"], man[d["case"]]["ineligible_reason"])
    picks = []
    # (1) typical per unseen scene
    for s in UNSEEN:
        el = sorted([d for d in out if d["group"] == s and d["valid_typical"]], key=lambda d: (d["flip_share_on_unknown"], d["pool_order"]))
        for i, d in enumerate(el):
            d["typical_rank"], d["typical_n"] = i + 1, len(el)
        tgt = math.ceil(0.5 * len(el))
        r, d = nearest_rank_pick(el, tgt)
        d["role"] = f"typical: median flip share of {V7.NAME[s]} (rank {r}/{len(el)})"
        picks.append(dict(kind="typical", win=(d["v6_win_row0"], d["v6_win_col0"]), win_rule="v6", **d))
    # (2) failures
    taken = {p["case"] for p in picks}
    fp = sorted([d for d in out if d["eligible"] and not d["hard_exclusion"] and d["case"] not in taken],
                key=lambda d: (-d["phantom_area"], d["pool_order"]))
    for i, d in enumerate(fp):
        d["phantom_rank"], d["phantom_n"] = i + 1, len(fp)
    f1 = fp[0]
    f2 = next(d for d in fp if d["group"] != f1["group"])
    for lab, d in (("F1", f1), ("F2", f2)):
        d["role"] = f"failure {lab}: " + ("maximum phantom area" if lab == "F1" else "maximum phantom area of another scene") + \
                    f" (rank {d['phantom_rank']}/{len(fp)})"
        picks.append(dict(kind="failure", win=(d["phw_row0"], d["phw_col0"]), win_rule="phantom", **d))
    # (3) indoor typical
    el = sorted([d for d in ind if d["valid_typical"]], key=lambda d: (d["flip_share_on_unknown"], d["pool_order"]))
    for i, d in enumerate(el):
        d["typical_rank"], d["typical_n"] = i + 1, len(el)
    tgt = math.ceil(0.5 * len(el))
    r1, i1 = nearest_rank_pick(el, tgt)
    r2, i2 = nearest_rank_pick(el, tgt, other_than=i1["group"])
    i1["role"] = f"indoor I1: median flip share of HO-12 (rank {r1}/{len(el)})"
    i2["role"] = f"indoor I2: nearest rank to the median on another level (rank {r2}/{len(el)}, target {tgt})"
    for d in (i1, i2):
        picks.append(dict(kind="indoor", win=(d["v6_win_row0"], d["v6_win_col0"]), win_rule="v6", **d))
    # write
    keys = ["role", "domain", "case", "group", "split", "start", "t", "pool_order", "eligible", "why", "hard_exclusion", "valid_typical",
            "typical_rank", "typical_n", "flip_share_on_unknown", "unknown_share", "gt_hits_unknown_in_roi_share", "v6_score", "v6_valid_windows",
            "v6_win_row0", "v6_win_col0", "v6_win_gt_hit_share", "v6_win_unknown_share", "phantom_area", "phantom_rate_given_empty",
            "gt_empty_unknown_share_of_view", "phantom_rank", "phantom_n", "phw_score", "phw_row0", "phw_col0", "pick"]
    rows = sorted(out + ind, key=lambda d: (d["role"] == "", d["domain"], d["pool_order"]))
    with open(OUT + "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for d in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in d.items() if k in keys})
    keep = ["kind", "role", "domain", "case", "group", "start", "t", "pick", "win", "win_rule", "flip_share_on_unknown", "unknown_share",
            "v6_score", "phantom_area", "phantom_rate_given_empty", "phw_score"]
    json.dump([{k: p.get(k) for k in keep} for p in picks], open(W + "picks.json", "w"), indent=1, default=float)
    print("outdoor eligible", sum(d["eligible"] for d in out), "valid typical", sum(d["valid_typical"] for d in out),
          "| indoor eligible", sum(d["eligible"] for d in ind), "valid", sum(d["valid_typical"] for d in ind))
    for p in picks:
        print(f"{p['role']:70s} {p['case']:36s} flip {p['flip_share_on_unknown']:.3f} unk {p['unknown_share']:.2f} "
              f"phantom {p['phantom_area']:.3f} win {p['win']} ({p['win_rule']})")


# ------------------------------------------------------------------------------------------------ render
def render():
    # Fig. 2 loader moved to the 2026-11-18 cleanup archive; fig4_v2_scene's own sys.path entry no longer exists, so the same file is
    # resolved from the archive (read-only). Its m_magician_replay import needs the exp3b directory.
    sys.path.insert(0, REPO + "experiments/exp3b_macaronspp_transfer")
    sys.path.insert(0, REPO + "work_dirs/archive/cvpr_results_cleanup_20261118/files/fig/fig2/scripts")
    import fig4_v4_render as R4
    R4.W4 = RENDER
    dev = R4.torch.device("cuda", 0)
    total = R4.torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
    R4.torch.cuda.set_per_process_memory_fraction(min(1.0, R4.V2.CAP_GB / total), dev)
    picks = json.load(open(W + "picks.json"))
    src = json.load(open(W + "render_sources.json")) if os.path.exists(W + "render_sources.json") else {}
    scenes = {}
    for p in sorted(picks, key=lambda p: (p["group"], p["case"])):
        old = next((r + p["case"] + ".npz" for r in OLD_RENDERS if os.path.exists(r + p["case"] + ".npz")), None)
        if old:
            src[p["case"]] = old.replace(REPO, "")
            continue
        if not os.path.exists(RENDER + p["case"] + ".npz"):
            d = {k: p[k] for k in ("domain", "group", "start", "t", "case", "pick")}
            d["sets"] = ["fig_s6"]
            try:
                R4.run_case(d, dev, scenes)
            except SystemExit as ex:
                src[p["case"]] = "FAILED: " + str(ex)
                print("FAILED guard:", p["case"], str(ex)[:200], flush=True)
                continue
        src[p["case"]] = (RENDER + p["case"] + ".npz").replace(REPO, "")
    json.dump(src, open(W + "render_sources.json", "w"), indent=1)
    print(json.dumps(src, indent=1))


# ------------------------------------------------------------------------------------------------ sheet
def label(p):
    if p["domain"] == "outdoor":
        return V7.NAME[p["group"]], f"start {p['start']}, step {p['t']}"
    house, lv = p["group"].rsplit("_", 1)
    return f"MP3D {house}", f"{lv}, start {p['start']}, step {p['t']}"


def ticks_for(vmin, vmax):
    """Integer colour-bar ticks: the smallest interval of (1, 2, 5, 10, 20, 50) giving at most 6 ticks (main Fig. 4: fixed 20 / 2, which
    leaves a single tick on the short outdoor ranges of S6)."""
    for iv in (1, 2, 5, 10, 20, 50):
        t = np.arange(np.ceil(vmin / iv - 1e-9) * iv, vmax + 1e-9, iv)
        if len(t) <= 6:
            return t


def load_row(p, src):
    d = {k: p[k] for k in ("domain", "group", "start", "t", "case", "pick")}
    _, A, inb, code = V6.state_arrays(d)
    z = np.load(REPO + src[p["case"]])
    l1, l2 = label(p)
    return {"meta": {"domain": p["domain"], "depth_unit": A["unit"], "case": p["case"], "scene": p["group"]}, "cur_rgb": z["cur_rgb"],
            "cand_rgb": z["cand_rgb"], "unk": A["unknown"], "gt": A["gt_depth"], "gtv": A["gt_valid"], "hyp": A["hyp_depth"],
            "hypv": A["hyp_valid"], "vmin": A["vmin"], "vmax": A["vmax"], "code": code, "win": tuple(p["win"]), "label": (l1, l2), "pick": p}


def composite(rows, path_noext):
    """fig4_v5_layouts.composite (v5-3b) with a two-line row label (scene / start + step), adaptive colour-bar ticks and a larger gap
    between rows (end tick labels of neighbouring colour bars collided at 0.045 in); everything else drawn by the unchanged
    fig4_v5 / fig4_v5_layouts functions."""
    import fig4_v5 as F5
    import fig4_v5_layouts as LY
    plt = F5.plt
    LAB, RGAP = 0.27, 0.085
    FIG_W, GAP, GAP_P, CB_W, CB_GAP, HEAD, ZGAP = LY.FIG_W, LY.GAP, LY.GAP_P, LY.CB_W, LY.CB_GAP, LY.HEAD, LY.ZGAP
    CB_BAND = CB_W + 0.30
    pw = (FIG_W - LAB - 5 * GAP - 2 * GAP_P - CB_GAP - CB_BAND - 0.01) / 8
    ph = pw * FS.GH / FS.GW
    unit_h = 2 * ph + ZGAP
    LEG = LY.VERSIONS["v5-3b"]["leg_h"]
    fig_h = HEAD + len(rows) * unit_h + (len(rows) - 1) * RGAP + LEG
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fx, fy = (lambda v: v / FIG_W), (lambda v: v / fig_h)
    xs = [LAB, LAB + pw + GAP_P] + [LAB + 2 * pw + 2 * GAP_P + j * (pw + GAP) for j in range(5)]
    x_cb = xs[6] + pw + CB_GAP
    xs.append(x_cb + CB_BAND)
    for j, c in enumerate(LY.COLS):
        fig.text(fx(xs[j] + 0.5 * pw), fy(fig_h - HEAD + 0.03), c, ha="center", va="bottom", fontsize=6.6)
    s = pw / F5.COMP_PW
    rnd = fig.canvas.get_renderer()
    fs = {}                # row-label font per (domain, line): 7.0 / 6.0 pt unless a label would not fit its row (then the same smaller size
    for r in rows:         # for every row of that domain, so the two MP3D labels match)
        for ln, base in ((0, 7.0), (1, 6.0)):
            t = fig.text(0, 0, r["label"][ln], rotation=90, fontsize=base)
            hgt = t.get_window_extent(rnd).height / fig.dpi
            t.remove()
            need = base if hgt <= unit_h - 0.06 else np.floor(base * (unit_h - 0.06) / hgt * 4) / 4
            key = (r["meta"]["domain"], ln)
            fs[key] = min(fs.get(key, base), need)
    print("row-label fonts", fs)
    for i, r in enumerate(rows):
        y_top = fig_h - HEAD - i * (unit_h + RGAP)
        y0 = y_top - ph
        fns = F5.panel_fns(r)
        y, x = r["win"]
        dm = r["meta"]["domain"]
        labs = [fig.text(fx(LAB - 0.165), fy(y_top - 0.5 * unit_h), r["label"][0], rotation=90, ha="center", va="center", fontsize=fs[(dm, 0)]),
                fig.text(fx(LAB - 0.07), fy(y_top - 0.5 * unit_h), r["label"][1], rotation=90, ha="center", va="center", fontsize=fs[(dm, 1)],
                         color="#333333")]
        for t in labs:                                                    # the rotated label must stay inside its row (main + zoom)
            hgt = t.get_window_extent(rnd).height / fig.dpi
            assert hgt <= unit_h - 0.04, (t.get_text(), hgt, unit_h)
        for j, (name, (full, crop)) in enumerate(fns.items()):
            ax = fig.add_axes([fx(xs[j]), fy(y0), fx(pw), fy(ph)])
            o = full(ax, s)
            if name.startswith("3_"):
                im = o
            if crop is None:
                continue
            axz = fig.add_axes([fx(xs[j]), fy(y0 - ZGAP - ph), fx(pw), fy(ph)])
            crop(axz, s)
            LY.zoom_link(fig, ax, axz, y, x, s, "tube")
        cax = fig.add_axes([fx(x_cb), fy(y0 - ZGAP - ph), fx(CB_W), fy(unit_h)])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_linewidth(0.4)
        ticks = ticks_for(r["vmin"], r["vmax"])
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([str(int(round(t))) for t in ticks])
        cb.ax.tick_params(labelsize=6.0, length=1.5, width=0.4, pad=1)
        unit = "scene units" if r["meta"]["depth_unit"] == "scene units" else "m"
        cb.set_label(f"depth ({unit})", fontsize=6.0, labelpad=1.5)
    LY.one_line_legend(fig, fy(LEG - 0.095), 7.0)
    meta = {"pdf": {"CreationDate": None, "Creator": "fig_s6.py"}, "png": {"Software": "fig_s6.py"}}
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_noext}.{ext}", dpi=300, metadata=meta[ext])
    plt.close(fig)
    return fig_h


def sheet():
    picks = json.load(open(W + "picks.json"))
    src = json.load(open(W + "render_sources.json"))
    bad = [c for c, v in src.items() if v.startswith("FAILED")]
    assert not bad, f"render guard failed for {bad}: re-select per SELECTION_RULE.md section 4"
    rows = {k: [load_row(p, src) for p in picks if p["kind"] == k] for k in ("typical", "failure", "indoor")}
    ha = composite(rows["typical"] + rows["indoor"], OUT + "fig_s6a_typical")
    hb = composite(rows["failure"], OUT + "fig_s6b_failure")
    win = []
    for k, rr in rows.items():
        for r in rr:
            y, x = r["win"]
            sl = (slice(y, y + WIN_H), slice(x, x + WIN_W))
            ph = (r["hypv"] & (r["unk"] & ~r["gtv"])[None])[:, sl[0], sl[1]]
            win.append({"kind": k, "case": r["meta"]["case"], "win_rule": r["pick"]["win_rule"], "win_row0": y, "win_col0": x,
                        "win_disagree_rays": int((r["code"][sl] > 0).sum()), "win_gt_hit_share": f"{r['gtv'][sl].mean():.4f}",
                        "win_unknown_share": f"{r['unk'][sl].mean():.4f}", "win_phantom_ray_samples": int(ph.sum()),
                        **{f"win_gen{j + 1}_hit_share": f"{r['hypv'][j][sl].mean():.4f}" for j in range(FS.K)},
                        "vmin": r["vmin"], "vmax": r["vmax"], "render": src[r["meta"]["case"]]})
    with open(W + "zoom_windows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(win[0].keys()))
        w.writeheader()
        w.writerows(win)
    print(f"fig_s6a_typical 6.875 x {ha:.2f} in | fig_s6b_failure 6.875 x {hb:.2f} in")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["select", "render", "sheet"])
    {"select": select, "render": render, "sheet": sheet}[ap.parse_args().phase]()

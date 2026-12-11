"""EXP9 Fig. 4 -- more OUTDOOR options with larger hypothesis disagreement (user request 2026-11-12 00:15; rule pre-registered in the
deviation log "Fig. 4 final3 + outdoor candidates" BEFORE any panel was drawn). CPU only (seen2scene env; run with
CUDA_VISIBLE_DEVICES=""). No sample is changed or generated: the existing outdoor pool is only re-ranked.

Rule:
  pool      the 69 eligible states of manifests/fig4_selection_outdoor_maxp90_inbox.csv (unchanged eligibility)
  ranking   flip_share_all_rays descending (share of ALL 64 x 114 rays of the candidate view whose hit / no-hit differs among the 4
            samples), ties: flip_share_on_unknown descending, then pool order; values recomputed from the state npz (== CSV, asserted)
  exclude   the 3 outdoor states already shown (redeemer s3 t0, bannerman s3 t0, colosseum s3 t0)
  dedupe    at most one state per (scene, start): the best-ranked one
  take      the top 10
Output: experiments/cvpr_results/fig/fig4/fig4_v4_sources/outdoor_candidates/
  ranking.csv                  all 69 eligible states in rule order with status (+ pool medians as row_type=pool_stat)
  candidate_sheet.{pdf,png}    one row per candidate: Current view depth | Known / unknown | GT future depth | Hypothesis 1-4 |
                               Hypothesis disagreement (+ colour bar); no RGB (no GPU; rendered later for the chosen rows)
  data/<k>_<case>.npz          every array of a row
Current view depth = the state's own t<t>_cur_zbuf / cur_mask (asserted bitwise == svc record t zbuf / mask), 64 x 114 layout of the
GT panel, valid = mask & zbuf < 70, on the row's colour scale (v3 rule: GT + hypotheses; values outside take the end colours)."""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_select as FS  # noqa: E402
import fig4_panels as FP  # noqa: E402
import fig4_v4_sources as V4  # noqa: E402
import fig4_v4_final3 as F3F  # noqa: E402

plt = FP.plt
from matplotlib.patches import Patch  # noqa: E402

OUT = V4.OUT + "outdoor_candidates/"
SEL = FS.MAN + "fig4_selection_outdoor_maxp90_inbox.csv"
SHOWN = {"outdoor_redeemer_s3_t0", "outdoor_bannerman_s3_t0", "outdoor_colosseum_s3_t0"}
TOP = 10


def ranking():
    rows = [r for r in csv.DictReader(open(SEL)) if r["row_type"] == "state" and r["eligible"] == "True"]
    assert len(rows) == 69, len(rows)
    out = []
    for r in rows:
        d = {"domain": "outdoor", "group": r["scene"], "start": int(r["start"]), "t": int(r["t"]), "case": r["case"]}
        m = FS.metrics(FS.load_state(d))
        for k in ("flip_share_all_rays", "flip_share_on_unknown", "unknown_share"):
            assert abs(m[k] - float(r[k])) < 1e-6, (r["case"], k)
        out.append(dict(d, pool_order=int(r["pool_order"]), flip_all=m["flip_share_all_rays"], flip_unk=m["flip_share_on_unknown"],
                        unknown_share=m["unknown_share"], gt_in_roi=float(r["gt_hits_unknown_in_roi_share"]), eligible_rank_flip_unknown=int(r["rank"])))
    out.sort(key=lambda d: (-d["flip_all"], -d["flip_unk"], d["pool_order"]))
    seen, k = {}, 0
    for i, d in enumerate(out):
        d["rank_all_rays"] = i + 1
        g = (d["group"], d["start"])
        if d["case"] in SHOWN:
            d["status"] = "excluded: already shown"
        elif g in seen:
            d["status"] = f"excluded: (scene, start) already represented by {seen[g]}"
        elif k < TOP:
            k += 1
            seen[g] = d["case"]
            d["status"], d["candidate"] = f"candidate {k}", k
        else:
            seen.setdefault(g, d["case"])
            d["status"] = "below top 10"
    return out


def write_ranking(out):
    os.makedirs(OUT, exist_ok=True)
    med_all, med_unk = float(np.median([d["flip_all"] for d in out])), float(np.median([d["flip_unk"] for d in out]))
    hdr = ["row_type", "rank_all_rays", "candidate", "case", "scene", "start", "step", "flip_share_all_rays", "flip_share_on_unknown", "unknown_share",
           "known_share", "gt_hits_unknown_in_roi_share", "rank_flip_on_unknown_of_69", "status", "stat_name", "stat_value"]
    with open(OUT + "ranking.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for d in out:
            w.writerow(["state", d["rank_all_rays"], d.get("candidate", ""), d["case"], d["group"], d["start"], d["t"], f"{d['flip_all']:.6f}",
                        f"{d['flip_unk']:.6f}", f"{d['unknown_share']:.6f}", f"{1 - d['unknown_share']:.6f}", f"{d['gt_in_roi']:.6f}",
                        d["eligible_rank_flip_unknown"], d["status"], "", ""])
        for name, val in (("pool", "manifests/fig4_selection_outdoor_maxp90_inbox.csv eligible states"), ("n_states", len(out)),
                          ("median_flip_share_all_rays", f"{med_all:.6f}"), ("median_flip_share_on_unknown", f"{med_unk:.6f}"),
                          ("rule", "flip_share_all_rays desc (ties: flip_share_on_unknown desc, pool order); exclude 3 shown; <= 1 per (scene, start); top 10")):
            w.writerow(["pool_stat"] + [""] * 13 + [name, val])
    return med_all, med_unk


def row_arrays(d):
    S = FS.load_state(d)
    g = FP.guards(d, S)
    A = FP.depth_arrays(d, S)
    z = np.load(S["npz"])
    cz, cm = z[f"t{d['t']}_cur_zbuf"], z[f"t{d['t']}_cur_mask"]
    sv = np.load(FS.svc_path(d, d["t"]))
    gc = {"cur_zbuf_eq_svc_t_zbuf": bool(np.array_equal(cz, sv["zbuf"])), "cur_mask_eq_svc_t_mask": bool(np.array_equal(cm, sv["mask"]))}
    assert all(g.values()) and all(gc.values()), (d["case"], g, gc)
    cv = (cm & (cz < FS.RANGE))[2::4, 2::4][:, :FS.GW]
    cd = np.where(cv, cz.astype(np.float64)[2::4, 2::4][:, :FS.GW], np.nan)
    code, dshare = F3F.disagreement_codes(A["hyp_valid"], A["unknown"])
    m = FS.metrics(S)
    assert abs(dshare - m["flip_share_on_unknown"]) < 1e-9
    return S, A, cd, cv, code, dict(g, **gc)


def draw_mask(ax, unk):
    img = np.ones(unk.shape + (3,))
    img[unk] = (1 - V4.ALPHA) * 1.0 + V4.ALPHA * V4.hexrgb(V4.TINT)
    ax.imshow(img, interpolation="nearest", aspect="auto")
    V4.frame(ax)


def sheet(cands, med_all, med_unk):
    cols = ["Current view depth", "Known / unknown", "GT future depth", "Hypothesis 1", "Hypothesis 2", "Hypothesis 3", "Hypothesis 4", "Hypothesis\ndisagreement"]
    FIG_W, L_IN, GAP, pw = 8.6, 0.03, 0.04, 0.92
    ph = pw * FS.GH / FS.GW
    TOP_IN, HEAD_IN, ROW_GAP, LEG_IN = 0.45, 0.14, 0.05, 0.40
    n = len(cands)
    fig_h = TOP_IN + n * (HEAD_IN + ph) + (n - 1) * ROW_GAP + LEG_IN
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fx, fy = (lambda x: x / FIG_W), (lambda y: y / fig_h)
    xs = [L_IN + j * (pw + GAP) + (0.06 if j >= 2 else 0) + (0.42 if j >= 7 else 0) for j in range(8)]
    fig.text(fx(L_IN), fy(fig_h - 0.08), "Outdoor candidates ranked by hit/no-hit disagreement over ALL rays of the candidate view (pre-registered rule; "
             f"pool of 69: median {100 * med_all:.1f}% of all rays, {100 * med_unk:.1f}% of unknown rays)", fontsize=6.5, va="top")
    for j, c in enumerate(cols):
        fig.text(fx(xs[j] + 0.5 * pw), fy(fig_h - TOP_IN + 0.02), c, ha="center", va="bottom", fontsize=6.3, linespacing=1.0)
    for i, c in enumerate(cands):
        d, A = c["d"], c["A"]
        y_top = fig_h - TOP_IN - i * (HEAD_IN + ph + ROW_GAP)
        y0 = y_top - HEAD_IN - ph
        fig.text(fx(L_IN), fy(y_top - 0.5 * HEAD_IN), f"#{d['candidate']}  {FS.OUT_NAME[d['group']]} s{d['start']} step {d['t']}  |  known {100 * (1 - d['unknown_share']):.0f}%  |  "
                 f"disagreement: {100 * d['flip_all']:.1f}% of all rays, {100 * d['flip_unk']:.1f}% of unknown rays  (all-ray rank {d['rank_all_rays']}/69)",
                 ha="left", va="center", fontsize=6.0)
        vmin, vmax = A["vmin"], A["vmax"]
        ax = fig.add_axes([fx(xs[0]), fy(y0), fx(pw), fy(ph)])
        FP.draw_depth(ax, c["cd"], c["cv"], A["unknown"], vmin, vmax, outline=False)
        ax = fig.add_axes([fx(xs[1]), fy(y0), fx(pw), fy(ph)])
        draw_mask(ax, A["unknown"])
        ax = fig.add_axes([fx(xs[2]), fy(y0), fx(pw), fy(ph)])
        im = FP.draw_depth(ax, A["gt_depth"], A["gt_valid"], A["unknown"], vmin, vmax, outline=False)
        for k in range(FS.K):
            ax = fig.add_axes([fx(xs[3 + k]), fy(y0), fx(pw), fy(ph)])
            FP.draw_depth(ax, A["hyp_depth"][k], A["hyp_valid"][k], A["unknown"], vmin, vmax, outline=False)
        cax = fig.add_axes([fx(xs[6] + pw + 0.05), fy(y0), fx(0.055), fy(ph)])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_linewidth(0.4)
        ticks = np.round(np.linspace(vmin, vmax, 3))
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([f"{x:.0f}" for x in ticks])
        cb.ax.tick_params(labelsize=5.0, length=1.5, width=0.4, pad=1)
        ax = fig.add_axes([fx(xs[7]), fy(y0), fx(pw), fy(ph)])
        F3F.draw_disagreement(ax, c["code"])
    h2, l2 = F3F.dis_handles()
    hs = [Patch(fc=V4.TINT, alpha=V4.ALPHA, ec=V4.TINT, lw=0.7), Patch(fc="white", ec="#888888", lw=0.4), Patch(fc=FP.INVALID, ec="#888888", lw=0.4)] + h2[:3]
    labs = ["unknown ray", "known ray", "no surface / no hit", "disagreement: 1 of 4 hit", "2 of 4 hit", "3 of 4 hit"]
    fig.legend(hs + h2[3:4], labs + ["unknown, samples agree"], loc="lower center", ncol=7, frameon=False, fontsize=5.8, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.4, columnspacing=1.0, handletextpad=0.35, borderaxespad=0.15)
    fig.text(0.5, fy(0.27), "depth colour bar per row: Macarons++ scene units (GT + hypotheses range; current-view depth outside it takes the end colours)",
             ha="center", fontsize=5.6)
    for ext in ("pdf", "png"):
        fig.savefig(OUT + f"candidate_sheet.{ext}", dpi=300, metadata=V4.META[ext])
    plt.close(fig)
    return fig_h


def main():
    out = ranking()
    med_all, med_unk = write_ranking(out)
    cands = [d for d in out if "candidate" in d]
    print(f"pool 69: median flip all rays {med_all:.4f}, unknown rays {med_unk:.4f}")
    for d in cands:
        print(f"  #{d['candidate']:2d} {d['case']:28s} all {d['flip_all']:.4f} unk {d['flip_unk']:.4f} known {1 - d['unknown_share']:.3f} (all-ray rank {d['rank_all_rays']})")
    if "--rank-only" in sys.argv:
        return
    os.makedirs(OUT + "data", exist_ok=True)
    rows = []
    for d in cands:
        S, A, cd, cv, code, gd = row_arrays(d)
        name = f"{d['candidate']:02d}_{d['case']}"
        meta = {"candidate": d["candidate"], "case": d["case"], "scene": d["group"], "start": d["start"], "t": d["t"], "flip_share_all_rays": d["flip_all"],
                "flip_share_on_unknown": d["flip_unk"], "unknown_share": d["unknown_share"], "known_share": 1 - d["unknown_share"],
                "rank_all_rays": d["rank_all_rays"], "gt_hits_unknown_in_roi_share": d["gt_in_roi"], "vmin": A["vmin"], "vmax": A["vmax"],
                "depth_unit": A["unit"], "cpu_guards": gd, "state_npz": FS.rel(S["npz"]), "svc_current": FS.rel(FS.svc_path(d, d["t"])),
                "rgb": "not rendered (no GPU on 2026-11-12 00:15); fig4_v4_render.py renders a chosen row in seconds (< 2 GB)"}
        np.savez_compressed(OUT + f"data/{name}.npz", meta_json=json.dumps(meta, sort_keys=True), cur_depth=cd, cur_valid=cv, unknown=A["unknown"],
                            gt_depth=A["gt_depth"], gt_valid=A["gt_valid"], hyp_depth=A["hyp_depth"], hyp_valid=A["hyp_valid"], disagreement_code=code,
                            vmin=np.float64(A["vmin"]), vmax=np.float64(A["vmax"]), cand_R=S["R"], cand_T=S["T"])
        rows.append({"d": d, "A": A, "cd": cd, "cv": cv, "code": code})
    h = sheet(rows, med_all, med_unk)
    print(f"wrote {FS.rel(OUT)} (sheet 8.6 x {h:.2f} in)")


if __name__ == "__main__":
    main()

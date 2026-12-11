"""EXP9 Fig. 4 v4 -- SOURCE package for hand assembly (user request 2026-11-11 23:00, deviation log "Fig. 4 v4"). CPU only, seen2scene env.

Usage:  $PY -I -B fig4_v4_sources.py           (after fig4_select --rule max_p90_inbox[_mixed] and fig4_v4_render.py)
Output: experiments/cvpr_results/fig/fig4/fig4_v4_sources/{setA,setB}/ + README.md + SHA256SUMS (fig4_v3_sources is not touched)
  set A = manifests/fig4_selection_<domain>_maxp90_inbox.csv        (= the v3 rows)
  set B = manifests/fig4_selection_<domain>_maxp90_inbox_mixed.csv  (+ 0.20 <= UNKNOWN share <= 0.80)
Panels per case (342 x 192 px and hires 912 x 512 px; with and without outline):
  cur_rgb             real colour image of the CURRENT view (pose of svc t; sensor camera fov 60, 256 x 456; fig4_v4_render.py)
  cur_depth           real depth of the current view (svc t zbuf, pixels [2::4, 2::4] = the 64 x 114 layout of the GT panel; valid =
                      mask & zbuf < 70 runtime units, as the GT panel), on the row's colour scale (values outside it take the end
                      colours; share reported); cur_depth_ownscale = the same on its own scale (own colour bar)
  cand_rgb            real colour image of the CANDIDATE (executed next) view (pose of svc t + 1), pixel-aligned with GT future depth
  cand_known_unknown  cand_rgb with the UNKNOWN rays (64 x 114 cells, x 4 -> 256 x 456) tinted TINT at alpha ALPHA (+ thin outline in the
                      "with outline" version); KNOWN rays untinted
  gt, hyp1..hyp4      GT future depth and the 4 hypotheses (fig4_panels.depth_arrays / draw_depth; black UNKNOWN outline in the "with
                      outline" version)
Row colour scale (one per case): unchanged v3 rule = floor / ceil (1 unit outdoor, 0.1 m indoor) of the min / max of all valid
depths of GT and the 4 hypotheses (fig4_panels.depth_arrays), so GT / hypothesis panels keep the v3 contrast.
Also: binary UNKNOWN masks (64 x 114 and 256 x 456 PNG), colour bars, per-case npz with every array, one composite draft per set."""
import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_select as FS  # noqa: E402
import fig4_panels as FP  # noqa: E402
import fig4_v3_panels as F3  # noqa: E402

plt = FP.plt
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

REPO, rel = FS.REPO, FS.rel
W4 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v4/render/"
OUT = REPO + "experiments/cvpr_results/fig/fig4/fig4_v4_sources/"
SETS = {"setA": "_maxp90_inbox", "setB": "_maxp90_inbox_mixed"}
SET_RULE = {"setA": "max_p90_inbox", "setB": "max_p90_inbox_mixed"}
TINT, ALPHA = "#D55E00", 0.45
SIZES = {"": (342, 192), "_hires": (912, 512)}
DPI = 300
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_v4_sources.py"}, "png": {"Software": "EXP9 fig4_v4_sources.py"}}
COLS = ["Current view (RGB)", "Candidate view (RGB,\nunknown rays tinted)", "GT future depth", "Hypothesis 1", "Hypothesis 2", "Hypothesis 3", "Hypothesis 4"]


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float64) / 255.0


def tinted(rgb, unk):
    """cand RGB (uint8 256 x 456) with the UNKNOWN cells (64 x 114, nearest x 4) blended with TINT at ALPHA."""
    m = np.kron(unk.astype(np.uint8), np.ones((4, 4), np.uint8)).astype(bool)
    f = rgb.astype(np.float64) / 255.0
    f[m] = (1 - ALPHA) * f[m] + ALPHA * hexrgb(TINT)[None]
    return (f * 255).round().astype(np.uint8), m


def frame(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.4)
        s.set_color("#888888")


def draw_tinted(ax, rgb, unk, outline):
    img, _ = tinted(rgb, unk)
    ax.imshow(img, extent=(-0.5, FS.GW - 0.5, FS.GH - 0.5, -0.5), interpolation="antialiased", aspect="auto")
    if outline and unk.any() and not unk.all():
        ax.contour(unk.astype(float), levels=[0.5], colors=TINT, linewidths=0.7)
    ax.set_xlim(-0.5, FS.GW - 0.5)
    ax.set_ylim(FS.GH - 0.5, -0.5)
    frame(ax)


def save(path_noext, fn, size):
    fig = plt.figure(figsize=(size[0] / DPI, size[1] / DPI))
    ax = fig.add_axes([0, 0, 1, 1])
    fn(ax)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_noext}.{ext}", dpi=DPI, metadata=META[ext])
    plt.close(fig)


def colorbar(path_noext, vmin, vmax, unit):
    fig = plt.figure(figsize=(0.55, 1.6))
    ax = fig.add_axes([0.05, 0.05, 0.25, 0.9])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=FP.cmap(), norm=plt.Normalize(vmin, vmax)), cax=ax)
    cb.set_label(f"depth ({unit})", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_noext}.{ext}", dpi=DPI, bbox_inches="tight", metadata=META[ext])
    plt.close(fig)


def known_vs_map(S, A):
    """How the known rays relate to the real next observation (the samples equal t_known there by construction)."""
    cls, rv = S["cls"].reshape(FS.GH, FS.GW), A["gt_valid"]
    kd = S["known_dep"].reshape(FS.GH, FS.GW) * A["runtime_to_display"]
    ks = (cls == 1)
    both = ks & rv & np.isfinite(kd)
    dd = np.abs(kd[both] - A["gt_depth"][both])
    return {"known_surface_rays": int(ks.sum()), "known_empty_rays": int((cls == 2).sum()),
            "known_surface_median_abs_diff_to_gt": float(np.median(dd)) if dd.size else float("nan"),
            "known_surface_p90_abs_diff_to_gt": float(np.percentile(dd, 90)) if dd.size else float("nan"),
            "known_empty_rays_gt_no_surface_share": float((~rv[cls == 2]).mean()) if (cls == 2).any() else float("nan")}


def case_rows(sname):
    out = []
    for domain in ("outdoor", "indoor"):
        p = FS.MAN + f"fig4_selection_{domain}{SETS[sname]}.csv"
        rows = list(csv.DictReader(open(p)))
        sel = sorted([r for r in rows if r["row_type"] == "state" and r["selected_as"]], key=lambda r: r["selected_as"])
        assert len(sel) == 2, (p, sel)
        stats = {r["stat_name"]: r["stat_value"] for r in rows if r["row_type"] == "pool_stat"}
        for r in sel:
            out.append((r, stats, p))
    return out


def build_set(sname):
    D = OUT + sname + "/"
    for sub in ("panels_with_outline", "panels_no_outline", "panels_with_outline_hires", "panels_no_outline_hires", "masks", "colorbars", "data",
                "composite_draft"):
        os.makedirs(D + sub, exist_ok=True)
    cases = []
    for i, (r, stats, sel_csv) in enumerate(case_rows(sname)):
        tag = chr(97 + i)
        dom = r["domain"]
        d = {"domain": dom, "group": r["scene"], "split": r["split"], "start": int(r["start"]), "t": int(r["t"]), "case": r["case"]}
        S = FS.load_state(d)
        m = FS.metrics(S)
        assert abs(m["flip_share_on_unknown"] - float(r["flip_share_on_unknown"])) < 1e-6
        g = FP.guards(d, S)
        A = FP.depth_arrays(d, S)
        z = np.load(W4 + f"{d['case']}.npz")
        rm = json.loads(str(z["meta_json"]))
        G = rm["guards"]
        gr = {"render_cand_R_eq_state_R": bool(np.array_equal(z["cand_R"], S["R"])), "render_cand_T_eq_state_T": bool(np.array_equal(z["cand_T"], S["T"])),
              "render_pick_eq_state_pick": rm["pick"] == S["pick"], **{k: bool(v["ok"]) if "ok" in v else all(v.values()) for k, v in G.items()},
              "current_zbuf_eq_stored_bitwise": G["C1_current_full_image_vs_svc_t_zbuf"]["frac_bitwise_equal"] == 1.0,
              "candidate_gt_cells_bitwise": G["A3_candidate_gt_cells_vs_state_real_depth"]["frac_bitwise_equal"] == 1.0}
        assert all(gr.values()), (d["case"], gr)
        lab, fac, step = FP.UNIT[dom]
        zc = z["cur_zbuf_stored"].astype(np.float64)
        cv = (z["cur_mask_stored"] & (zc < FS.RANGE))[2::4, 2::4][:, :FS.GW]
        cd = np.where(cv, zc[2::4, 2::4][:, :FS.GW] * fac, np.nan)
        vmin, vmax = A["vmin"], A["vmax"]                                             # v3 row scale (GT + hypotheses)
        cmin, cmax = float(np.floor(cd[cv].min() / step) * step), float(np.ceil(cd[cv].max() / step) * step)
        cur_out = float(((cd[cv] < vmin) | (cd[cv] > vmax)).mean()) if cv.any() else 0.0
        unk = A["unknown"]
        known_share = float(1.0 - unk.mean())
        tint_img, unk_full = tinted(z["cand_rgb"], unk)
        name = f"{tag}_{d['case']}"
        kvm = known_vs_map(S, A)
        for suf, size in SIZES.items():
            for ol in (True, False):
                P = D + ("panels_with_outline" if ol else "panels_no_outline") + suf + "/" + name
                save(P + "__cur_rgb", lambda ax: F3.draw_rgb(ax, z["cur_rgb"], unk, outline=False), size)
                save(P + "__cur_depth", lambda ax: FP.draw_depth(ax, cd, cv, unk, vmin, vmax, outline=False), size)
                save(P + "__cur_depth_ownscale", lambda ax: FP.draw_depth(ax, cd, cv, unk, cmin, cmax, outline=False), size)
                save(P + "__cand_rgb", lambda ax: F3.draw_rgb(ax, z["cand_rgb"], unk, outline=ol), size)
                save(P + "__cand_known_unknown", lambda ax: draw_tinted(ax, z["cand_rgb"], unk, ol), size)
                save(P + "__gt", lambda ax: FP.draw_depth(ax, A["gt_depth"], A["gt_valid"], unk, vmin, vmax, outline=ol), size)
                for k in range(FS.K):
                    save(P + f"__hyp{k + 1}", lambda ax: FP.draw_depth(ax, A["hyp_depth"][k], A["hyp_valid"][k], unk, vmin, vmax, outline=ol), size)
        Image.fromarray(unk.astype(np.uint8) * 255, mode="L").save(D + f"masks/{name}__unknown_64x114.png")        # 255 = UNKNOWN ray
        Image.fromarray(unk_full.astype(np.uint8) * 255, mode="L").save(D + f"masks/{name}__unknown_256x456.png")
        colorbar(D + f"colorbars/{name}__colorbar", vmin, vmax, lab)
        colorbar(D + f"colorbars/{name}__colorbar_cur_depth_ownscale", cmin, cmax, lab)
        meta = {"set": sname, "row": tag, "case": d["case"], "domain": dom, "scene": d["group"], "start": d["start"], "t": d["t"], "pick": S["pick"],
                "selection_rule": SET_RULE[sname], "selection_csv": rel(sel_csv), "selected_as": r["selected_as"], "rank": int(r["rank"]),
                "n_eligible": int(r["n_eligible"]), "flip_share_on_unknown": m["flip_share_on_unknown"], "unknown_share": m["unknown_share"],
                "known_share": known_share, "gt_hits_unknown_in_roi_share": float(r["gt_hits_unknown_in_roi_share"]),
                "pool_median_flip": float(stats["metric_median_eligible"]), "known_rays_samples_identical_share_pool": float(stats["known_rays_samples_identical_share_eligible"]),
                "known_rays_vs_gt": kvm, "known_identical_share_case": m["known_identical_share"], "vmin": vmin, "vmax": vmax, "cur_depth_ownscale": [cmin, cmax],
                "cur_depth_share_outside_row_scale": cur_out, "depth_unit": lab, "colormap": FP.CMAP_NAME, "invalid_colour": FP.INVALID, "tint": TINT, "tint_alpha": ALPHA,
                "unknown_outline_depth": FP.UNK_LINE, "cpu_guards": dict(g, **gr), "render_meta": rm, "state_npz": rel(S["npz"]),
                "svc_current": rm["svc_current"], "svc_candidate": rm["svc_candidate"]}
        np.savez_compressed(D + f"data/{name}.npz", meta_json=json.dumps(meta, sort_keys=True), cur_rgb=z["cur_rgb"], cur_zbuf_stored=z["cur_zbuf_stored"],
                            cur_mask_stored=z["cur_mask_stored"], cur_depth=cd, cur_valid=cv, cand_rgb=z["cand_rgb"], cand_rgb_unknown_tinted=tint_img,
                            unknown=unk, unknown_256x456=unk_full, cls=S["cls"].reshape(FS.GH, FS.GW), gt_depth=A["gt_depth"], gt_valid=A["gt_valid"],
                            hyp_depth=A["hyp_depth"], hyp_valid=A["hyp_valid"], vmin=np.float64(vmin), vmax=np.float64(vmax), cur_R=z["cur_R"],
                            cur_T=z["cur_T"], cand_R=z["cand_R"], cand_T=z["cand_T"])
        json.dump(meta, open(D + f"data/{name}.json", "w"), indent=1, sort_keys=True, default=float)
        cases.append({"meta": meta, "cur_rgb": z["cur_rgb"], "cand_rgb": z["cand_rgb"], "unk": unk, "A": A, "vmin": vmin, "vmax": vmax})
        print(f"{sname} ({tag}) {d['case']:32s} known {known_share:.3f} flip {m['flip_share_on_unknown']:.4f} | scale {vmin:g}-{vmax:g} {lab}, current "
              f"{cmin:g}-{cmax:g} ({100 * cur_out:.1f}% outside) | known-surface |d-GT| med {kvm['known_surface_median_abs_diff_to_gt']:.3g} | guards {all(g.values()) and all(gr.values())}")
    composite(D, cases)
    with open(D + "cases.csv", "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["row", "case", "domain", "scene", "start", "step", "selection_rule", "selected_as", "rank", "n_eligible", "known_share", "unknown_share",
               "flip_share_on_unknown", "gt_hits_unknown_in_roi_share", "pool_median_flip", "vmin", "vmax", "depth_unit", "cur_depth_share_outside_row_scale"]
        w.writerow(hdr)
        for c in cases:
            m = c["meta"]
            w.writerow([m["row"], m["case"], m["domain"], m["scene"], m["start"], m["t"], m["selection_rule"], m["selected_as"], m["rank"], m["n_eligible"],
                        f"{m['known_share']:.4f}", f"{m['unknown_share']:.4f}", f"{m['flip_share_on_unknown']:.4f}", f"{m['gt_hits_unknown_in_roi_share']:.4f}",
                        f"{m['pool_median_flip']:.4f}", f"{m['vmin']:g}", f"{m['vmax']:g}", m["depth_unit"], f"{m['cur_depth_share_outside_row_scale']:.4f}"])
    return cases


def scene_name(m):
    if m["domain"] == "outdoor":
        return FS.OUT_NAME.get(m["scene"], m["scene"])
    scan, lv = m["scene"].rsplit("_L", 1)
    return f"MP3D {scan} L{lv}"


def composite(D, cases):
    FIG_W, L_IN, R_IN, GAP, GAP_P = 7.0, 0.02, 0.48, 0.03, 0.06
    TOP_IN, HEAD_IN, ROW_GAP, LEG_IN = 0.30, 0.15, 0.06, 0.22
    n, ncol = len(cases), len(COLS)
    pw = (FIG_W - L_IN - R_IN - (ncol - 3) * GAP - 2 * GAP_P) / ncol
    ph = pw * FS.GH / FS.GW
    fig_h = TOP_IN + n * (HEAD_IN + ph) + (n - 1) * ROW_GAP + LEG_IN
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fx, fy = (lambda x: x / FIG_W), (lambda y: y / fig_h)
    xs = [L_IN, L_IN + pw + GAP_P] + [L_IN + 2 * pw + 2 * GAP_P + j * (pw + GAP) for j in range(5)]
    for j, c in enumerate(COLS):
        fig.text(fx(xs[j] + 0.5 * pw), fy(fig_h - TOP_IN + 0.02), c, ha="center", va="bottom", fontsize=6.5, linespacing=1.0)
    for i, c in enumerate(cases):
        m, A = c["meta"], c["A"]
        y_top = fig_h - TOP_IN - i * (HEAD_IN + ph + ROW_GAP)
        y0 = y_top - HEAD_IN - ph
        fig.text(fx(L_IN), fy(y_top - 0.5 * HEAD_IN), f"({m['row']}) {scene_name(m)}, step {m['t']}   (known rays of the candidate view: "
                 f"{100 * m['known_share']:.0f}%)", ha="left", va="center", fontsize=6.5)
        ax = fig.add_axes([fx(xs[0]), fy(y0), fx(pw), fy(ph)])
        F3.draw_rgb(ax, c["cur_rgb"], c["unk"], outline=False)
        ax = fig.add_axes([fx(xs[1]), fy(y0), fx(pw), fy(ph)])
        draw_tinted(ax, c["cand_rgb"], c["unk"], True)
        ax = fig.add_axes([fx(xs[2]), fy(y0), fx(pw), fy(ph)])
        im = FP.draw_depth(ax, A["gt_depth"], A["gt_valid"], c["unk"], c["vmin"], c["vmax"], outline=False)
        for k in range(FS.K):
            ax = fig.add_axes([fx(xs[3 + k]), fy(y0), fx(pw), fy(ph)])
            FP.draw_depth(ax, A["hyp_depth"][k], A["hyp_valid"][k], c["unk"], c["vmin"], c["vmax"], outline=False)
        cax = fig.add_axes([fx(xs[6] + pw + 0.05), fy(y0), fx(0.06), fy(ph)])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_linewidth(0.4)
        step = FP.UNIT[m["domain"]][2]
        ticks = np.round(np.linspace(c["vmin"], c["vmax"], 4) / step) * step
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([f"{x:.0f}" if step >= 1 else f"{x:.1f}" for x in ticks])
        cb.ax.tick_params(labelsize=5.3, length=1.5, width=0.4, pad=1)
        cb.set_label("depth\n(scene units)" if m["depth_unit"] == "scene units" else "depth\n(m)", fontsize=5.3, labelpad=1.5, linespacing=0.95)
    hs = [Patch(fc=TINT, alpha=ALPHA, ec=TINT, lw=0.7), Patch(fc="white", ec="#888888", lw=0.4), Patch(fc=FP.INVALID, ec="#888888", lw=0.4)]
    labs = ["unknown rays (hypotheses are predicted here)", "known rays (all hypotheses = partial map)", "no surface within the sensor range / no predicted hit"]
    fig.legend(hs, labs, loc="lower center", ncol=3, frameon=False, fontsize=6.0, bbox_to_anchor=(0.5, 0.0), handlelength=1.5, columnspacing=1.4,
               handletextpad=0.4, borderaxespad=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(D + f"composite_draft/fig4_v4_composite.{ext}", dpi=300, metadata=META[ext])
    plt.close(fig)


def sha256sums():
    with open(OUT + "SHA256SUMS", "w") as f:
        for p in sorted(glob.glob(OUT + "**/*", recursive=True)):
            if os.path.isfile(p) and not p.endswith("SHA256SUMS"):
                f.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, OUT)}\n")


def main():
    for s in SETS:
        build_set(s)
    if "--no-sums" not in sys.argv:
        sha256sums()
    print("wrote", rel(OUT))


if __name__ == "__main__":
    main()

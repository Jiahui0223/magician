"""EXP9 -- export every source image / array used in the Fig. 4 v3 and Fig. 6 v3 drafts so that the user can assemble the final
figures by hand (user request 2026-11-11). CPU only (seen2scene env). Nothing is re-computed: Fig. 4 panels are re-drawn from the stored
per-case arrays (identical drawing code, only the optional UNKNOWN outline switched off for the extra set); Fig. 6 panels are copied.
Outputs:
  experiments/cvpr_results/fig/fig4/fig4_v3_sources/   (README.md lists every file)
  experiments/cvpr_results/fig/fig6/fig6_v3_sources/"""
import csv
import glob
import hashlib
import json
import os
import shutil
import sys

import numpy as np

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
E9 = R + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
sys.path.insert(0, E9 + "scripts/fig4")
import fig4_v3_panels as V3  # noqa: E402
import fig4_panels as FP  # noqa: E402

plt = FP.plt
W3 = R + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v3/"
F4 = R + "experiments/cvpr_results/fig/fig4/fig4_v3_sources/"
F6 = R + "experiments/cvpr_results/fig/fig6/fig6_v3_sources/"
D6 = E9 + "raw/fig6_v3_draft/"
ORDER = [("a", "outdoor_redeemer_s3_t0"), ("b", "outdoor_bannerman_s3_t0"), ("c", "indoor_TbHJrupSAjP_L2_S2_t10"), ("d", "indoor_oLBMNvg9in8_L2_S50_t10")]


def cp(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fig4():
    os.makedirs(F4, exist_ok=True)
    for f in ("fig4_future_observations.pdf", "fig4_future_observations.png", "source_manifest.csv"):
        cp(E9 + "raw/fig4_v3_draft/" + f, F4 + "composite_draft/" + f)
    for f in glob.glob(E9 + "raw/fig4_v3_draft/supp_scene_overview/*"):
        cp(f, F4 + "supp_scene_overview/" + os.path.basename(f))
    rows = []
    for tag, case in ORDER:
        z = np.load(W3 + case + ".npz", allow_pickle=True)
        meta = json.loads(str(z["meta_json"]))
        unit = meta["depth_unit"]
        for f in glob.glob(W3 + f"panels/{case}__*"):                              # panels exactly as in the composite (outline on)
            cp(f, F4 + "panels_with_unknown_outline/" + f"{tag}_" + os.path.basename(f))
        P = F4 + "panels_no_outline/" + f"{tag}_{case}"
        os.makedirs(os.path.dirname(P), exist_ok=True)
        V3.save_single(P + "__rgb", lambda ax: V3.draw_rgb(ax, z["cam_rgb"], z["unknown"], outline=False))
        V3.save_single(P + "__gt", lambda ax: FP.draw_depth(ax, z["gt_depth"], z["gt_valid"], z["unknown"], float(z["vmin"]), float(z["vmax"]), outline=False))
        for k in range(4):
            V3.save_single(P + f"__hyp{k + 1}", lambda ax: FP.draw_depth(ax, z["hyp_depth"][k], z["hyp_valid"][k], z["unknown"], float(z["vmin"]), float(z["vmax"]), outline=False))
        os.makedirs(F4 + "camera_rgb_fullres", exist_ok=True)                    # the raw 256 x 456 camera image itself
        plt.imsave(F4 + f"camera_rgb_fullres/{tag}_{case}__rgb_256x456.png", z["cam_rgb"])
        fig = plt.figure(figsize=(0.55, 1.6))                                      # one colour bar per row
        ax = fig.add_axes([0.05, 0.05, 0.25, 0.9])
        sm = plt.cm.ScalarMappable(cmap=FP.cmap(), norm=plt.Normalize(float(z["vmin"]), float(z["vmax"])))
        cb = fig.colorbar(sm, cax=ax)
        cb.set_label(f"depth ({unit})", fontsize=6)
        cb.ax.tick_params(labelsize=5.5)
        os.makedirs(F4 + "colorbars", exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(F4 + f"colorbars/{tag}_{case}__colorbar.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        cp(W3 + case + ".npz", F4 + f"data/{tag}_{case}.npz")
        for f in glob.glob(W3 + f"camview/{case}.*"):
            cp(f, F4 + "data/camview_" + os.path.basename(f))
        rows.append([tag, case, meta["domain"], meta["scene"], meta["start"], meta["t"], meta["selected_as"], f"{meta['flip_share_on_unknown']:.3f}",
                     f"{float(z['vmin']):g}", f"{float(z['vmax']):g}", unit, meta["colormap"], meta["invalid_colour"], f"{meta['pool_median_flip']:.3f}", meta["n_eligible"]])
    with open(F4 + "cases.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "case", "domain", "scene", "start", "step", "selected_as", "flip_share_on_unknown", "vmin", "vmax", "depth_unit", "colormap",
                    "invalid_colour", "pool_median_flip", "n_eligible"])
        w.writerows(rows)
    return rows


def fig6():
    os.makedirs(F6, exist_ok=True)
    for f in ("fig6_step20_surface_coverage.pdf", "fig6_step20_surface_coverage.png", "case_manifest.csv", "render_params.json"):
        cp(D6 + f, F6 + "composite_draft/" + f)
    for f in ("fig6_v3_candidates_sheet.pdf", "fig6_v3_candidates_sheet.png"):
        cp(D6 + "candidates/" + f, F6 + "column1_candidates/" + f)
    for f in glob.glob(D6 + "panels/*.png"):
        cp(f, F6 + "panels/" + os.path.basename(f))
    for f in glob.glob(D6 + "checks/*"):
        cp(f, F6 + "checks/" + os.path.basename(f))
    man = list(csv.DictReader(open(D6 + "case_manifest.csv")))
    return man


if __name__ == "__main__":
    rows = fig4()
    man = fig6()
    for d in (F4, F6):
        with open(d + "SHA256SUMS", "w") as f:
            for p in sorted(glob.glob(d + "**/*", recursive=True)):
                if os.path.isfile(p) and not p.endswith("SHA256SUMS"):
                    f.write(f"{sha(p)}  {os.path.relpath(p, d)}\n")
    print("fig4 cases:", [r[1] for r in rows])
    print("fig6 manifest columns:", list(man[0].keys()) if man else None)
    print("fig6 rows:", len(man))

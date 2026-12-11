"""EXP9 Fig. 6 v5 -- local view search for the three new columns (user 2026-11-16):
  eiffel s2  : "use s2 at 270/50, fine-tune the view a little"            -> az 250..290 x el 40..55
  bridge s3  : "use s3, fine-tune so that our high / their low coverage shows" -> az 60..120 x el 20..35 (v4 auto view 90/20)
  barts s0   : "the view looks like a flat plan, not 3-D"                   -> corner (diagonal) views, back faces culled as in
               fig6_v4/interior_cull (barts is an interior hall), el 30..40
For every view: the v3/v4 probe counts (layer-0 pixels observed by exactly one method / MAGICIAN only / Ours only; symmetric rule)
and a small GT | MAGICIAN | Ours render with the unchanged v4 renderer (f6v4_render imports f6v3 -> f6v2; same masks, same K, tiles).
Writes ONLY into work_dirs/.../fig6_v5/view_search/ (R2.OUT redirected: the v4 checks are not touched).
Usage: CUDA_VISIBLE_DEVICES=g $MAGPY -I -B f6v5_views.py --case outdoor_eiffel_s2"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
sys.path.insert(0, EXP9 + "scripts/fig6_v4")
import f6v4_render as V4R  # noqa: E402

R2, V3R = V4R.R2, V4R.V3R
plt = R2.plt
WD5 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v5/"
OUT = WD5 + "view_search/"
R2.OUT = OUT                                                     # render_column writes its checks here, never into fig6_v4/
GRIDS = {"outdoor_eiffel_s2": ([250, 260, 270, 280, 290], [40, 45, 50, 55], False),
         "outdoor_bridge_s3": ([60, 75, 90, 105, 120], [20, 25, 30, 35], False),
         "outdoor_barts_s0": ([105, 120, 135, 150, 165, 195, 210, 225, 240, 255, 45, 315], [30, 35, 40], True)}
THUMB_H = 220


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(GRIDS))
    a = ap.parse_args()
    os.makedirs(OUT + "checks", exist_ok=True)
    dev = torch.device("cuda")
    allc = {R2.case_name(r): r for r in csv.DictReader(open(V4R.V4 + "v4_cases.csv"))}
    r = allc[a.case]
    azs, els, cull = GRIDS[a.case]
    R2.CULL["outdoor"] = cull
    case = R2.Case(r, dev)
    P = case.fv.reshape(-1, 3)
    center = (0.5 * (P.min(0).values + P.max(0).values)).double().cpu().numpy()
    res, thumbs = [], {}
    for el in els:
        for az in azs:
            asp, asp_raw = R2.natural_aspect(P, center, az, el, dev)
            wp = int(round(np.sqrt(R2.PROBE_AREA / asp)))
            hp = int(round(wp * asp))
            cam, _ = R2.fit_camera(P, center, az, el, wp, hp, dev)
            sc = V3R.probe_counts(case, cam, wp, hp)
            view = {"center": center, "az": float(az), "el": float(el), "scores": {}, "aspect": asp, "aspect_unclamped": asp_raw}
            _, im, camp, st = R2.render_column(r, dev, int(round(THUMB_H / asp)), THUMB_H, view)
            thumbs[(az, el)] = im
            row = {"az": az, "el": el, **{k: v for k, v in sc.items()}, "aspect": round(asp, 3),
                   "px_share_mag": round(st["mag"]["pixel_share_of_gt_pixels"], 3), "px_share_ours": round(st["ours"]["pixel_share_of_gt_pixels"], 3)}
            res.append(row)
            print(json.dumps(row), flush=True)
    del case
    torch.cuda.empty_cache()
    with open(OUT + f"{a.case}_views.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    best = max(res, key=lambda x: (x["l0_exactly_one"], x["el"] == 35, -x["az"]))
    # contact sheet: one GT | MAG | Ours triplet per view, labelled az/el and the symmetric score
    n = len(res)
    nc = 4
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(nc * 4.2, nr * 1.75))
    for i, x in enumerate(res):
        ax = axs.flat[i]
        im = thumbs[(x["az"], x["el"])]
        sep = np.ones((im["gt"].shape[0], 6, 3))
        ax.imshow(np.concatenate([im["gt"], sep, im["mag"], sep, im["ours"]], 1), interpolation="lanczos")
        ax.set_axis_off()
        star = "  <- max symmetric" if x is best else ""
        ax.set_title(f"az {x['az']} / el {x['el']} | one-only {x['l0_exactly_one']} (O {x['l0_ours_only']}, M {x['l0_mag_only']}) | "
                     f"px M {x['px_share_mag']:.2f} O {x['px_share_ours']:.2f}{star}", fontsize=6.5, color="#B33" if star else "#222")
    for j in range(n, nr * nc):
        axs.flat[j].set_axis_off()
    fig.suptitle(f"{a.case}: GT | MAGICIAN | Ours at step 20 (local view grid{', back faces culled' if cull else ''})", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT + f"{a.case}_views.png", dpi=130)
    plt.close(fig)
    print("best symmetric", best, flush=True)


if __name__ == "__main__":
    main()

"""EXP9 Fig. 6 v5 -- final renders of the three new columns at the chosen views (magician env, ONE GPU).
Renderer, masks, panel height (1.508 in, 400 dpi) and checks = fig6_v4 unchanged (f6v4_render -> f6v3 -> f6v2); only the view differs.
Views (picked by the user's instructions from f6v5_views.py contact sheets, README of fig/fig6/fig6_v5):
  eiffel s2 : user "270/50, fine-tune slightly"
  bridge s3 : user "s3, fine-tune so the coverage gap shows"
  barts s0  : user "current view looks flat" -> corner view, back faces culled (as fig6_v4/interior_cull)
Outputs: fig/fig6/fig6_v5/panels/<case>__{gt,mag,ours}.png, views/<case>.json, checks/<case>__*.
Usage: CUDA_VISIBLE_DEVICES=g $MAGPY -I -B f6v5_render.py [--case ...]"""
import argparse
import csv
import json
import os
import sys

import torch

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
sys.path.insert(0, EXP9 + "scripts/fig6_v4")
import f6v4_render as V4R  # noqa: E402

R2, V3R = V4R.R2, V4R.V3R
OUT = REPO + "experiments/cvpr_results/fig/fig6/fig6_v5/"
R2.OUT = V4R.OUT = OUT                                           # render_cases saves via V4R.OUT: never into fig6_v4/
VIEWS = {"outdoor_eiffel_s2": (270.0, 45.0, False),
         "outdoor_bridge_s3": (90.0, 20.0, False),
         "outdoor_barts_s0": (135.0, 35.0, True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="*", default=list(VIEWS))
    a = ap.parse_args()
    for d in ("panels", "views", "checks"):
        os.makedirs(OUT + d, exist_ok=True)
    dev = torch.device("cuda")
    allc = {R2.case_name(r): r for r in csv.DictReader(open(V4R.V4 + "v4_cases.csv"))}
    for n in a.case:
        az, el, cull = VIEWS[n]
        R2.CULL["outdoor"] = cull
        r = allc[n]
        case = R2.Case(r, dev)
        P = case.fv.reshape(-1, 3)
        center = (0.5 * (P.min(0).values + P.max(0).values)).double().cpu().numpy()
        asp, asp_raw = R2.natural_aspect(P, center, az, el, dev)
        wp = int(round(R2.np.sqrt(R2.PROBE_AREA / asp)))
        hp = int(round(wp * asp))
        cam, _ = R2.fit_camera(P, center, az, el, wp, hp, dev)
        sc = V3R.probe_counts(case, cam, wp, hp)
        del case
        torch.cuda.empty_cache()
        view = {"center": center, "az": az, "el": el, "scores": {V4R.vkey(az, el): {**sc, "probe_px": [wp, hp]}}, "aspect": asp,
                "aspect_unclamped": asp_raw, "cull_backfaces": cull,
                "view_rule": "v5: user-directed local view (f6v5_views.py contact sheet); renderer and masks = fig6_v4"}
        imgs, _ = V4R.render_cases([n], allc, {n: view}, dev)        # writes panels/, views/, checks/ under OUT
        print(n, az, el, "cull" if cull else "", json.dumps(sc), flush=True)
    R2.CULL["outdoor"] = False


if __name__ == "__main__":
    main()

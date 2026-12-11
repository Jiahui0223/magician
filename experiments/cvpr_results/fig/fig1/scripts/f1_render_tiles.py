"""Fig. 1 (teaser), right panel: high-resolution real colour image of the CANDIDATE view of existing Fig. 4 cases (EXP9 fig4_v4
sources: the model's 4 depth hypotheses, GT depth and the candidate pose are read from their data.npz; no model inference here).
Same sensor camera (fov 60, znear 1, zfar 750, aspect 456:256) and renderer as fig4_v3_camview.rgb_pass, only at SCALE x the
sensor resolution. Guard: the render downsampled to 256 x 456 is compared with the stored 256 x 456 candidate RGB when the case has one.
magician env, light GPU rasterisation only, read-only on every input.
Output: work_dirs/cvpr_results/figs/fig1/tiles/<case>.npz (rgb_hi, hit_hi, + copies of hyp/gt arrays) and a log line per case."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "experiments", "ablation_qualitative", "scripts", "fig4"))
import fig4_v3_camview as C3  # noqa: E402
V2, np, torch = C3.V2, C3.np, C3.torch
from PIL import Image  # noqa: E402

SRC = os.path.join(REPO, "experiments", "cvpr_results", "fig", "fig4", "fig4_v4_sources")
OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1", "tiles")
SCALE = int(os.environ.get("F1_SCALE", "3"))
CASES = sys.argv[1:] or ["outdoor_colosseum_s1_t0", "outdoor_alhambra_s4_t0", "indoor_TbHJrupSAjP_L2_S2_t10", "indoor_oLBMNvg9in8_L2_S50_t10",
                         "outdoor_bannerman_s0_t10", "outdoor_alhambra_s0_t10", "outdoor_bannerman_s3_t0", "indoor_QUCTc6BB5sX_L1_S34_t40",
                         "outdoor_neuschwanstein_s1_t0", "outdoor_redeemer_s3_t0", "outdoor_colosseum_s3_t0"]


def find(case):
    fs = sorted(glob.glob(os.path.join(SRC, "set[AB]", "data", f"*_{case}.npz")) + glob.glob(os.path.join(SRC, "outdoor_candidates", "data", f"*_{case}.npz")))
    return fs[0]


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda")
    H0, W0 = V2.SIM_HW
    C3.H, C3.W = H0 * SCALE, W0 * SCALE
    scenes = {}
    for case in CASES:
        f = find(case)
        z = dict(np.load(f))
        dom = case.split("_", 1)[0]
        key = case.split("_", 1)[1].rsplit("_t", 1)[0].rsplit("_s", 1)[0] if dom == "outdoor" else case.split("_", 1)[1].rsplit("_S", 1)[0]
        if key not in scenes:
            scenes.clear()
            torch.cuda.empty_cache()
            scenes[key] = V2.Outdoor(key, dev) if dom == "outdoor" else V2.Indoor(key, dev)
        cam = V2.camera(z["cand_R"], z["cand_T"], dev, fov=V2.SENSOR_FOV, zfar=V2.SIM_ZFAR, znear=1.0)
        rgb, zb, _, info = C3.rgb_pass(scenes[key], cam, dom, dev)
        hit = zb > -1
        rgb8 = (rgb * 255).round().astype(np.uint8)
        chk = {}
        if "cand_rgb" in z:
            lo = np.asarray(Image.fromarray(rgb8).resize((W0, H0), Image.BOX)).astype(np.float64)
            chk["mean_abs_diff_vs_stored_256x456"] = float(np.abs(lo - z["cand_rgb"].astype(np.float64)).mean())
        np.savez_compressed(os.path.join(OUT, case + ".npz"), rgb_hi=rgb8, hit_hi=hit, src=os.path.relpath(f, REPO),
                            **{k: z[k] for k in ("hyp_depth", "hyp_valid", "gt_depth", "gt_valid", "unknown", "vmin", "vmax", "cand_R", "cand_T", "meta_json")})
        print(case, key, dom, rgb8.shape, "hit share", round(float(hit.mean()), 3), json.dumps(chk), flush=True)


if __name__ == "__main__":
    main()

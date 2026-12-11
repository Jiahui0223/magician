"""Fig. 1 v2, right panel data: real views of ONE decision step of the left-panel episode (magician env, light rasterisation, read-only).
Input: the exact planner replay work_dirs/cvpr_results/figs/fig2/model/<scene>_s<k>_t<t>_replay.npz (fig2/scripts/m3_planner_replay.py:
D1 scores bitwise equal to the closed-loop log, decoded first-hit depth of every legal candidate and noise sample).
For the current pose (svc record t) and every legal candidate: real RGB at SCALE x the sensor resolution and real z-depth at the sensor
resolution (256 x 456), same sensor camera / renderer as Fig. 4 (fig4_v3_camview.rgb_pass) with the display-only UV inset of
f1_render_left.pad_texture; plus the decoded depth of the K samples as 64 x 114 images and hit / depth agreement with the real depth.
Guard: the executed candidate's real depth equals the stored depth of record t + 1 (mask agreement, max rel |dz|).
Output: work_dirs/cvpr_results/figs/fig1/step/<scene>_s<k>_t<t>.npz"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "experiments", "ablation_qualitative", "scripts", "fig4"))
sys.path.insert(0, HERE)
import fig4_v3_camview as C3  # noqa: E402
import f1_render_left as FL  # noqa: E402
V2, np, torch = C3.V2, C3.np, C3.torch

RUN = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1", "step")
SCALE = 3


def render(sc, R, T, dev, H, W):
    C3.H, C3.W = H, W
    cam = V2.camera(R, T, dev, fov=V2.SENSOR_FOV, zfar=V2.SIM_ZFAR, znear=1.0)
    rgb, z, _, _ = C3.rgb_pass(sc, cam, "outdoor", dev)
    return (rgb * 255).round().astype(np.uint8), z.astype(np.float32)


def main():
    scene, k = sys.argv[1], int(sys.argv[2])
    steps = [int(x) for x in sys.argv[3:]]
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda")
    sc = V2.Outdoor(scene, dev)
    inset = FL.pad_texture(sc.mesh, 0.75)
    H0, W0 = V2.SIM_HW
    for t in steps:
        z = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model", f"{scene}_s{k}_t{t}_replay.npz"))
        cur = np.load(os.path.join(RUN, "svc", f"V2M_{scene}_s{k}_r0", f"svc_{scene}_s{k}_t{t}.npz"))
        pick = int(z["pick"])
        out = {"pick": pick, "scores": z["scores_logged"], "one_step": z["one_step"], "legal_idx": z["legal_idx"], "legal_center": z["legal_center"],
               "legal_R": z["legal_R"], "legal_T": z["legal_T"], "cur_R": cur["R"], "cur_T": cur["T"], "cur_center": cur["cam_center"], "uv_inset": inset}
        out["cur_rgb"], out["cur_z"] = render(sc, cur["R"], cur["T"], dev, H0 * SCALE, W0 * SCALE)
        dec = z["t_dec"] * float(z["k_M"]) * z["dz"][:, None]                          # [C, K, 7296] z-depth (scene units)
        out["hyp"] = dec.reshape(dec.shape[0], dec.shape[1], 64, 114).astype(np.float32)
        out["cls"] = z["cls"].reshape(-1, 64, 114)                                     # futureview.geometry: 0 UNKNOWN, 1 KNOWN, 2 EMPTY
        out["unknown"] = out["cls"] == 0
        stats = []
        for c in range(len(z["legal_R"])):
            rgb, _ = render(sc, z["legal_R"][c], z["legal_T"][c], dev, H0 * SCALE, W0 * SCALE)
            _, zz = render(sc, z["legal_R"][c], z["legal_T"][c], dev, H0, W0)
            out[f"rgb_{c}"], out[f"z_{c}"] = rgb, zz
            g = zz[1::4, 1::4]                                                          # 64 x 114 ray layout
            gh = (g > 0) & (g < 70)
            row = []
            for q in range(dec.shape[1]):
                h = out["hyp"][c, q]
                hh = np.isfinite(h) & (h < 70)
                both = gh & hh
                row.append({"hit_agree": float((gh == hh).mean()), "med_abs_dz": float(np.median(np.abs(h[both] - g[both]))) if both.any() else None,
                            "pred_hit": float(hh.mean()), "gt_hit": float(gh.mean())})
            stats.append(row)
            if c == pick:
                nz, nm = np.asarray(z["next_zbuf"]), np.asarray(z["next_mask"])
                hit = zz > -1
                both = hit & nm
                out["guard"] = json.dumps({"mask_agreement": float((hit == nm).mean()),
                                           "max_rel_dz": float((np.abs(zz[both] - nz[both]) / nz[both]).max()) if both.any() else None})
        out["stats"] = json.dumps(stats)
        np.savez_compressed(os.path.join(OUT, f"{scene}_s{k}_t{t}.npz"), **out)
        print(f"t {t} pick {pick} scores {np.round(z['scores_logged'], 0).tolist()} guard {out['guard']}", flush=True)
        for c, row in enumerate(stats):
            print(f"   c{c}{'*' if c == pick else ' '} score {z['scores_logged'][c]:7.1f} gt_hit {row[0]['gt_hit']:.2f} | hyp hit_agree "
                  + " ".join(f"{r['hit_agree']:.2f}" for r in row) + " | med|dz| " + " ".join("-" if r["med_abs_dz"] is None else f"{r['med_abs_dz']:.1f}" for r in row), flush=True)


if __name__ == "__main__":
    main()

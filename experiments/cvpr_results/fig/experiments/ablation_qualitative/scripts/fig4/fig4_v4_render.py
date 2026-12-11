"""EXP9 Fig. 4 v4 -- real colour images of the CURRENT view (pose of svc record t) and of the CANDIDATE view (= executed next view,
pose of svc record t + 1) for the cases of set A (manifests/fig4_selection_<domain>_maxp90_inbox.csv) and set B
(..._maxp90_inbox_mixed.csv). Same sensor camera / renderer / contrast as fig4_v3_camview (it reuses rgb_pass / compare).
Light GPU rasterisation only (no model inference), magician env, read-only on every input.

Usage (EXP9 v4 GPU rule: gpu114 physical GPU 0 only, < 8 GB, short):
  cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
      /bsuscratch/jiahuizhang/envs/magician/bin/python -I -B experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/fig4_v4_render.py
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v4/render/<case>.{npz,json}
Guards (asserted; STOP otherwise):
  C1 current view: RGB-pass depth vs the stored svc t zbuf / mask: mask agreement 1.0, max |dz| <= 1e-3 x z (A2-style; max abs diff
     and fraction bitwise equal reported)
  A1-A4 candidate view: exactly the fig4_v3_camview guards (pose == legal pose of the pick; full image vs svc t + 1; the 64 x 114 GT
     cells vs the state's real_depth; GT hit points CPU vs raster)
  For cases also rendered in v3 (set A), the candidate RGB is compared with fig4_v3/camview (reported, not asserted: the PyTorch3D
  binned rasteriser may order coplanar faces differently between runs)."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_v3_camview as C3  # noqa: E402

V2, np, torch, FS = C3.V2, C3.np, C3.torch, C3.FS
REPO, rel = V2.REPO, V2.rel
W4 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v4/render/"
SETS = {"A": "_maxp90_inbox", "B": "_maxp90_inbox_mixed"}


def render_view(sc, rec, domain, dev):
    cam = V2.camera(rec["R"], rec["T"], dev, fov=V2.SENSOR_FOV, zfar=V2.SIM_ZFAR, znear=1.0)       # = the sensor camera
    rgb, z, world, info = C3.rgb_pass(sc, cam, domain, dev)
    hit = z > -1
    chk = C3.compare(z, hit, np.asarray(rec["zbuf"], np.float32), np.asarray(rec["mask"], bool))
    chk["ok"] = bool(chk["mask_agreement"] == 1.0 and chk["max_rel_dz"] <= 1e-3)
    return (rgb * 255).round().astype(np.uint8), z.astype(np.float32), hit, world, info, chk


def run_case(d, dev, scenes):
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    key = d["group"]
    if key not in scenes:
        scenes.clear()
        torch.cuda.empty_cache()
        scenes[key] = V2.Outdoor(key, dev) if d["domain"] == "outdoor" else V2.Indoor(key, dev)
    sc = scenes[key]
    cur, nxt = np.load(FS.svc_path(d, d["t"])), np.load(FS.svc_path(d, d["t"] + 1))
    p = d["pick"]
    a1 = {"R_eq_legal_R_pick": bool(np.array_equal(nxt["R"], cur["legal_R"][p])), "T_eq_legal_T_pick": bool(np.array_equal(nxt["T"], cur["legal_T"][p])),
          "pose_idx_eq_legal_idx_pick": bool(np.array_equal(nxt["pose_idx"], cur["legal_idx"][p]))}
    if not all(a1.values()):
        raise SystemExit(f"STOP A1 {d['case']}: {a1}")
    cur_rgb, cur_z, cur_hit, _, cur_info, c1 = render_view(sc, cur, d["domain"], dev)
    if not c1["ok"]:
        raise SystemExit(f"STOP C1 {d['case']}: {c1}")
    cand_rgb, cand_z, cand_hit, world, cand_info, a2 = render_view(sc, nxt, d["domain"], dev)
    if not a2["ok"]:
        raise SystemExit(f"STOP A2 {d['case']}: {a2}")
    S = FS.load_state(d)
    zc, hc = cand_z[2::4, 2::4][:, :FS.GW].reshape(-1), cand_hit[2::4, 2::4][:, :FS.GW].reshape(-1)
    rv = np.asarray(S["real_valid"], bool)
    a3 = C3.compare(zc, hc & (zc < FS.RANGE), np.asarray(S["real_depth"], np.float32), rv)
    a3["ok"] = bool(a3["mask_agreement"] == 1.0 and a3["max_rel_dz"] <= 1e-3)
    dist = np.linalg.norm(FS.gt_hit_points(S)[rv] - world[2::4, 2::4][:, :FS.GW].reshape(-1, 3)[rv], axis=1)
    a4 = {"n": int(rv.sum()), "max_dist": float(dist.max()) if dist.size else 0.0,
          "max_rel_dist": float((dist / np.asarray(S["real_depth"], np.float64)[rv]).max()) if dist.size else 0.0}
    a4["ok"] = bool(a4["max_rel_dist"] <= 1e-3)
    for k, g in (("A3", a3), ("A4", a4)):
        if not g["ok"]:
            raise SystemExit(f"STOP {k} {d['case']}: {g}")
    v3p = REPO + f"work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v3/camview/{d['case']}.npz"
    v3 = None
    if os.path.exists(v3p):
        old = np.load(v3p)["rgb"]
        v3 = {"v3_camview": rel(v3p), "pixels_differing": int((np.abs(old.astype(int) - cand_rgb.astype(int)).max(-1) > 0).sum()), "n_pixels": int(old.shape[0] * old.shape[1])}
    meta = {"case": d["case"], "domain": d["domain"], "scene": key, "start": d["start"], "t": d["t"], "pick": p, "sets": d["sets"],
            "svc_current": rel(FS.svc_path(d, d["t"])), "svc_candidate": rel(FS.svc_path(d, d["t"] + 1)), "state_npz": rel(S["npz"]),
            "camera": "sensor FoVPerspectiveCameras(R, T of the svc record), fov 60, znear 1, zfar 750, 256 x 456",
            "render_current": cur_info, "render_candidate": cand_info, "scene_info": sc.info,
            "guards": {"C1_current_full_image_vs_svc_t_zbuf": c1, "A1_candidate_pose": a1, "A2_candidate_full_image_vs_svc_t1_zbuf": a2,
                       "A3_candidate_gt_cells_vs_state_real_depth": a3, "A4_gt_hit_points_cpu_vs_raster": a4},
            "candidate_rgb_vs_v3": v3, "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "wall_s": time.time() - t0,
            "host": os.uname()[1], "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "cuda_device": torch.cuda.get_device_name(dev)}
    os.makedirs(W4, exist_ok=True)
    np.savez_compressed(W4 + f"{d['case']}.npz", meta_json=json.dumps(meta, sort_keys=True), cur_rgb=cur_rgb, cur_zbuf=cur_z, cur_hit=cur_hit,
                        cur_mask_stored=np.asarray(cur["mask"], bool), cur_zbuf_stored=np.asarray(cur["zbuf"], np.float32), cur_R=np.asarray(cur["R"]),
                        cur_T=np.asarray(cur["T"]), cand_rgb=cand_rgb, cand_zbuf=cand_z, cand_hit=cand_hit, cand_R=np.asarray(nxt["R"]), cand_T=np.asarray(nxt["T"]))
    json.dump(meta, open(W4 + f"{d['case']}.json", "w"), indent=1, sort_keys=True)
    print(f"{d['case']:34s} sets {','.join(d['sets'])} | C1 cur mask {c1['mask_agreement']:.4f} max|dz| {c1['max_abs_dz']:.3g} bitwise {c1['frac_bitwise_equal']:.4f} | "
          f"A2 cand mask {a2['mask_agreement']:.4f} max|dz| {a2['max_abs_dz']:.3g} bitwise {a2['frac_bitwise_equal']:.4f} | A3 bitwise {a3['frac_bitwise_equal']:.4f} | "
          f"A4 {a4['max_dist']:.2g} | vs v3 {v3['pixels_differing'] if v3 else '-'} px | peak {meta['gpu_peak_allocated_gb']:.2f} GB | {meta['wall_s']:.0f}s", flush=True)


def main():
    dev = torch.device("cuda", 0)
    total = torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, V2.CAP_GB / total), dev)
    for domain in ("outdoor", "indoor"):
        cases = {}
        for sname, suf in SETS.items():
            for d in V2.cases_from_selection(domain, suf):
                cases.setdefault(d["case"], dict(d, sets=[]))["sets"].append(sname)
        scenes = {}
        for d in sorted(cases.values(), key=lambda d: (d["group"], d["case"])):      # one scene load per scene
            run_case(d, dev, scenes)
    print("wrote", rel(W4))


if __name__ == "__main__":
    main()

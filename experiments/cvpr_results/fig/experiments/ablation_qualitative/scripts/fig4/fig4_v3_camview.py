"""EXP9 Fig. 4 v3 -- first column "Camera view (RGB)": the real colour image of the candidate (= executed next) view, i.e. the
textured mesh rendered from the candidate pose with the SENSOR's camera (FoVPerspectiveCameras(R, T, zfar 750), fov 60, znear 1)
at the sensor resolution 256 x 456 -- the same intrinsics / resolution / field of view as the GT future depth panel, whose 64 x 114
cells are the sensor pixels (4r + 2, 4c + 2); so RGB block (4r..4r+3, 4c..4c+3) and GT depth cell (r, c) are pixel-aligned.
Also re-renders the v2 scene overview (fig4_v2_scene.run_case) of the same cases as a SUPPLEMENTARY output.
Light GPU rasterisation only (no model inference), magician env, read-only on every input.

Usage (gpu115 physical GPU 1 only, < 8 GB; jobs of seconds):
  ssh gpu115 'cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
      /bsuscratch/jiahuizhang/envs/magician/bin/python -I -B experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/fig4_v3_camview.py \
      --domain outdoor'                      (cases of manifests/fig4_selection_<domain>_maxp90_inbox.csv)
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v3/camview/<case>.{npz,json} and .../fig4_v3/supp_overview/<case>.*

Colour rendering = the simulator-side renderer of each domain:
  outdoor  MAGICIAN get_rgb_renderer (SoftPhong + AmbientLights params.ambient_light_intensity) on the Macarons++ OBJ x 10 with its
           texture + the scene's contrast factor (MAGICIAN's own RGB capture / Fig. 2); max_faces_per_bin = number of faces.
  indoor   fisherrf_sim_in.TexturedRGB settings (SoftPhong + AmbientLights 0.85, per-face TexturesAtlas from the OBJ's own UVs /
           material images) on the sensor mesh; the atlas is built only for the faces visible from the candidate pose (geometry
           pass of the full sensor mesh with the same raster settings) -- with faces_per_pixel 1 the result is identical, and this
           is checked: the textured pass's zbuf must equal the full-mesh zbuf bitwise.
No-hit pixels (sky / mesh holes) keep the renderer background (white).
Alignment guards (asserted; STOP otherwise) against the STORED next observation (svc t + 1 zbuf / mask = the GT future depth):
  A1 candidate pose: svc t + 1 R / T == svc t legal_R / legal_T[pick] (bitwise), pose_idx == legal_idx[pick]
  A2 full image: hit mask == stored mask (agreement 1.0 required); depth of the RGB pass vs stored zbuf on hit pixels: max |dz|
     <= 1e-3 x z (reported: max abs diff, fraction bitwise equal)
  A3 GT panel cells: RGB-pass depth at pixels (4r + 2, 4c + 2) vs the state's real_depth / real_valid (same report)
  A4 GT hit points of the max_p90_inbox validity condition: fig4_select.gt_hit_points (CPU unprojection) vs the rasterised surface
     points (barycentric) at the same pixels: max distance <= 1e-3 x z (reported)."""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_v2_scene as V2  # noqa: E402  (scene loaders, cameras, v2 overview = supplementary)

np, torch, FS = V2.np, V2.torch, V2.FS
from pytorch3d.renderer import AmbientLights, MeshRasterizer, MeshRendererWithFragments, RasterizationSettings, SoftPhongShader  # noqa: E402

REPO, rel = V2.REPO, V2.rel
W3 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v3/"
H, W = V2.SIM_HW
SUFFIX = "_maxp90_inbox"


def raster_settings(n_faces):
    return RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=max(200000, int(n_faces)))


def rgb_pass(sc, cam, domain, dev):
    """(rgb float [H, W, 3] in [0, 1], zbuf [H, W] (-1 = no hit), world point per pixel [H, W, 3], extra info)."""
    info = {}
    if domain == "outdoor":
        mesh = sc.mesh
        rnd = V2.get_rgb_renderer(H, W, sc.params.ambient_light_intensity, cam, dev, max_faces_per_bin=max(600000, int(mesh.faces_packed().shape[0])))
        with torch.no_grad():
            img, frag = rnd(mesh, cameras=cam)
            rgb = V2.transpose_channels(V2.adjust_contrast(V2.transpose_channels(img[..., :3], True), sc.contrast), False)[0].clamp(0, 1)
        info["renderer"] = "MAGICIAN get_rgb_renderer + adjust_contrast (scene contrast factor %.3f), ambient %.2f" % (sc.contrast, sc.params.ambient_light_intensity)
    else:
        with torch.no_grad():
            g = MeshRasterizer(cameras=cam, raster_settings=raster_settings(sc.geom_mesh.faces_packed().shape[0]))(sc.geom_mesh, cameras=cam)
        p2f_g, z_g = g.pix_to_face[0, ..., 0].cpu().numpy(), g.zbuf[0, ..., 0].cpu().numpy()
        del g
        vis = np.unique(p2f_g[p2f_g >= 0])
        mesh, tinfo = sc.textured_subset(vis)
        lights = AmbientLights(ambient_color=((V2.AMBIENT_IN,) * 3,), device=dev)
        rnd = MeshRendererWithFragments(rasterizer=MeshRasterizer(cameras=cam, raster_settings=raster_settings(len(vis))),
                                        shader=SoftPhongShader(device=dev, cameras=cam, lights=lights))
        with torch.no_grad():
            img, frag = rnd(mesh, cameras=cam, lights=lights)
            rgb = img[0, ..., :3].clamp(0, 1)
        z_t = frag.zbuf[0, ..., 0].cpu().numpy()
        info.update(renderer="TexturedRGB settings (SoftPhong + AmbientLights 0.85, TexturesAtlas R=%d) on the faces visible from the pose" % V2.ATLAS_R,
                    n_faces_visible=int(len(vis)), corner_maxabs_m=tinfo["corner_maxabs_m"],
                    textured_zbuf_eq_full_mesh_zbuf=bool(np.array_equal(z_t, z_g)))
        if not info["textured_zbuf_eq_full_mesh_zbuf"]:
            raise SystemExit(f"STOP: textured visible-face pass differs from the full-mesh pass ({info})")
    p2f = frag.pix_to_face[0, ..., 0]
    verts, faces = mesh.verts_packed(), mesh.faces_packed()
    world = (frag.bary_coords[0, ..., 0, :, None] * verts[faces[p2f.clamp(min=0)]]).sum(-2)
    out = rgb.cpu().numpy(), frag.zbuf[0, ..., 0].cpu().numpy(), world.double().cpu().numpy(), info
    del rnd, img, frag
    torch.cuda.empty_cache()
    return out


def compare(z_r, hit_r, z_s, hit_s):
    both = hit_r & hit_s
    d = np.abs(z_r[both].astype(np.float64) - z_s[both].astype(np.float64))
    return {"n": int(hit_s.size), "mask_agreement": float((hit_r == hit_s).mean()), "n_both_hit": int(both.sum()),
            "max_abs_dz": float(d.max()) if d.size else 0.0, "frac_bitwise_equal": float((z_r[both] == z_s[both]).mean()) if d.size else 1.0,
            "max_rel_dz": float((d / np.maximum(z_s[both], 1e-6)).max()) if d.size else 0.0}


def run_case(d, dev, scenes):
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    V2.run_case(d, W3 + "supp_overview/", dev, scenes)                  # v2 overview of the same case (supplementary) + loads the scene
    sc = scenes[d["group"]]
    cur, nxt = np.load(FS.svc_path(d, d["t"])), np.load(FS.svc_path(d, d["t"] + 1))
    p = d["pick"]
    a1 = {"R_eq_legal_R_pick": bool(np.array_equal(nxt["R"], cur["legal_R"][p])), "T_eq_legal_T_pick": bool(np.array_equal(nxt["T"], cur["legal_T"][p])),
          "pose_idx_eq_legal_idx_pick": bool(np.array_equal(nxt["pose_idx"], cur["legal_idx"][p]))}
    if not all(a1.values()):
        raise SystemExit(f"STOP A1 {d['case']}: {a1}")
    cam = V2.camera(nxt["R"], nxt["T"], dev, fov=V2.SENSOR_FOV, zfar=V2.SIM_ZFAR, znear=1.0)    # = the sensor camera
    rgb, z, world, info = rgb_pass(sc, cam, d["domain"], dev)
    hit = z > -1
    a2 = compare(z, hit, np.asarray(nxt["zbuf"], np.float32), np.asarray(nxt["mask"], bool))
    a2["ok"] = bool(a2["mask_agreement"] == 1.0 and a2["max_rel_dz"] <= 1e-3)
    S = FS.load_state(d)
    zc, hc = z[2::4, 2::4][:, :FS.GW].reshape(-1), hit[2::4, 2::4][:, :FS.GW].reshape(-1)
    rv = np.asarray(S["real_valid"], bool)
    a3 = compare(zc, hc & (zc < FS.RANGE), np.asarray(S["real_depth"], np.float32), rv)
    a3["ok"] = bool(a3["mask_agreement"] == 1.0 and a3["max_rel_dz"] <= 1e-3)
    Pc = FS.gt_hit_points(S)
    Pr = world[2::4, 2::4][:, :FS.GW].reshape(-1, 3)
    dist = np.linalg.norm(Pc[rv] - Pr[rv], axis=1)
    a4 = {"n": int(rv.sum()), "max_dist": float(dist.max()) if dist.size else 0.0,
          "max_rel_dist": float((dist / np.asarray(S["real_depth"], np.float64)[rv]).max()) if dist.size else 0.0}
    a4["ok"] = bool(a4["max_rel_dist"] <= 1e-3)
    for k, g in (("A2", a2), ("A3", a3), ("A4", a4)):
        if not g["ok"]:
            raise SystemExit(f"STOP {k} {d['case']}: {g}")
    rgb8 = (rgb * 255).round().astype(np.uint8)
    meta = {"case": d["case"], "domain": d["domain"], "scene": d["group"], "start": d["start"], "t": d["t"], "pick": p, "selected_as": d["selected_as"],
            "selection_csv": d["selection_csv"], "svc_record": rel(FS.svc_path(d, d["t"] + 1)), "state_npz": rel(S["npz"]),
            "camera": "sensor FoVPerspectiveCameras(R, T of svc t+1), fov 60, znear 1, zfar 750, 256 x 456", "render": info,
            "guards": {"A1_candidate_pose": a1, "A2_full_image_vs_svc_t1_zbuf": a2, "A3_gt_cells_vs_state_real_depth": a3,
                       "A4_gt_hit_points_cpu_vs_raster": a4},
            "scene_info": sc.info, "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "wall_s": time.time() - t0,
            "host": os.uname()[1], "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "cuda_device": torch.cuda.get_device_name(dev)}
    os.makedirs(W3 + "camview", exist_ok=True)
    np.savez_compressed(W3 + f"camview/{d['case']}.npz", meta_json=json.dumps(meta, sort_keys=True), rgb=rgb8, rgb_at_rays=rgb8[2::4, 2::4][:, :FS.GW],
                        zbuf=z.astype(np.float32), hit=hit, cand_R=np.asarray(nxt["R"]), cand_T=np.asarray(nxt["T"]))
    json.dump(meta, open(W3 + f"camview/{d['case']}.json", "w"), indent=1, sort_keys=True)
    print(f"{d['case']:34s} camview A2 mask {a2['mask_agreement']:.4f} max|dz| {a2['max_abs_dz']:.3g} bitwise {a2['frac_bitwise_equal']:.4f} | "
          f"A3 mask {a3['mask_agreement']:.4f} max|dz| {a3['max_abs_dz']:.3g} bitwise {a3['frac_bitwise_equal']:.4f} | A4 max {a4['max_dist']:.3g} | "
          f"peak {meta['gpu_peak_allocated_gb']:.2f} GB | {meta['wall_s']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["outdoor", "indoor"], default="outdoor")
    a = ap.parse_args()
    dev = torch.device("cuda", 0)
    total = torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, V2.CAP_GB / total), dev)
    scenes = {}
    for d in V2.cases_from_selection(a.domain, SUFFIX):
        run_case(d, dev, scenes)
    print("wrote", rel(W3))


if __name__ == "__main__":
    main()

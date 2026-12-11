"""Website '3D exploration' viewer -- RGB of every observation of an episode (magician env, 1 GPU, read-only, no model inference).

The closed-loop service records store depth only (zbuf / mask / pose). The colour of each observed point is taken from a render of the
textured scene mesh with the simulator's sensor camera at the executed pose of the step (256 x 456, FoV 60 on the short side,
znear 1, zfar 750; PyTorch3D, one face per pixel):
  outdoor  Macarons++ OBJ + its texture loaded with MAGICIAN load_scene (f1_render_left.load_scene, runtime frame = OBJ x 10),
           ambient light + contrast of the scene settings (= f1_render_left.render_full shading, MAGICIAN simulator RGB);
           pose of step t = pose table entry of the record's executed key (t = 0..100); records t = 0..99 must have the same pose.
  indoor   MP3D matterport_mesh with its texture atlas (fisherrf_sim_in.TexturedRGB, the renderer of the FisherRF reproduction)
           on the sensor's geometry (mp3d_sim.mesh_zup -> runtime y-up x 7); pose = stored record R, T (t = 0..150).
Alignment check per step: the rendered depth must equal the stored record depth (hit masks equal, max |dz| reported); this ties
every colour to the pixel the depth came from. Outdoor step 100 has no record (no planner call after the last move): its depth is
this sensor render at the executed pose (as f1_skin.py / Video 1 do), kept for the observed map.
Output (research only): work_dirs/cvpr_results/supplementary/website_assets/3d_exploration/render/<tag>.npz (+ .json checks)
Usage: python x3d_render.py outdoor eiffel 3 | python x3d_render.py indoor oLBMNvg9in8_L1 36"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "website_assets", "3d_exploration", "render")
RUN_OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
POSE_OUT = os.path.join(REPO, "work_dirs", "exp6_v3", "H", "pose_tables")
IN_RAW = os.path.join(REPO, "work_dirs", "cvpr_results", "exp7", "episodes", "mp3d150", "raw", "OURS", "V2M")
H, W = 256, 456


def compare(z_r, m_r, z_s, m_s):
    both = m_r & m_s
    return {"hit_mask_equal_share": float((m_r == m_s).mean()), "max_abs_dz": float(np.abs(z_r[both] - z_s[both]).max()) if both.any() else 0.0}


def outdoor(s, k):
    sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "fig1", "scripts"))
    import f1_render_left as FL
    torch = FL.torch
    from pytorch3d.renderer import (FoVPerspectiveCameras, RasterizationSettings, MeshRasterizer, MeshRendererWithFragments,
                                    SoftPhongShader, AmbientLights)
    from macarons.utility.macarons_utils import adjust_contrast, transpose_channels
    dev = torch.device("cuda")
    params, sj, mesh = FL.load_scene(s, dev)
    tag = f"V2M_{s}_s{k}_r0"
    ep = json.load(open(os.path.join(RUN_OUT, "episodes", f"ep_{tag}.json")))
    keys = [json.loads(x) if isinstance(x, str) else x for x in ep["executed_keys"]]
    pt = np.load(os.path.join(POSE_OUT, f"{s}.npz"))
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
    rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=int(mesh.faces_packed().shape[0]))
    amb, contrast = float(params.ambient_light_intensity), float(sj["camera"]["contrast_factor"])
    rgb_all, R_all, T_all, checks, extra = [], [], [], [], {}
    for t, key in enumerate(keys):
        j = lut[tuple(int(x) for x in key)]
        R, T = np.asarray(pt["R"][j], np.float64), np.asarray(pt["T"][j], np.float64)
        cam = FoVPerspectiveCameras(R=torch.as_tensor(R[None], dtype=torch.float32, device=dev), T=torch.as_tensor(T[None], dtype=torch.float32, device=dev),
                                    fov=60.0, znear=1.0, zfar=750.0, device=dev)
        rnd = MeshRendererWithFragments(rasterizer=MeshRasterizer(cameras=cam, raster_settings=rs),
                                        shader=SoftPhongShader(device=dev, cameras=cam, lights=AmbientLights(ambient_color=((amb,) * 3,), device=dev)))
        with torch.no_grad():
            img, frag = rnd(mesh, cameras=cam)
            rgb = transpose_channels(adjust_contrast(transpose_channels(img[..., :3], True), contrast), False)[0].clamp(0, 1)
        z = frag.zbuf[0, ..., 0].cpu().numpy().astype(np.float32)
        m = z > 0
        rgb_all.append((rgb.cpu().numpy() * 255.0).round().astype(np.uint8))
        R_all.append(R)
        T_all.append(T)
        f = os.path.join(RUN_OUT, "svc", tag, f"svc_{s}_s{k}_t{t}.npz")
        c = {"t": t, "record": os.path.exists(f)}
        if c["record"]:
            r = np.load(f)
            c.update(compare(z, m, np.asarray(r["zbuf"], np.float32), np.asarray(r["mask"], bool)))
            c["pose_equal_record"] = bool(np.array_equal(r["R"], R) and np.array_equal(r["T"], T) and list(r["pose_idx"]) == list(key))
        else:
            extra["final_zbuf"], extra["final_mask"], extra["final_t"] = z, m, np.asarray(t)
        checks.append(c)
    return {"rgb": np.stack(rgb_all), "R": np.stack(R_all), "T": np.stack(T_all), **extra}, checks, \
        {"mesh_faces": int(mesh.faces_packed().shape[0]), "ambient": amb, "contrast": contrast, "n_steps": len(keys)}


def indoor(level, start):
    sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fisherrf_reproduction", "scripts"))
    import fisherrf_sim_in as FRF
    import torch
    S = FRF.S
    dev = torch.device("cuda")
    scan = level.rsplit("_L", 1)[0]
    v, f = S.mesh_zup(scan)
    sen = S.Sensor(S.zup_m_to_rt(v), f, dev)
    tex = FRF.TexturedRGB(scan, dev, atlas_size=4)
    svc_dir = os.path.join(IN_RAW, f"{level}_S{start}", "svc")
    n = len([x for x in os.listdir(svc_dir) if x.endswith(".npz")])
    rgb_all, R_all, T_all, checks = [], [], [], []
    for t in range(n):
        r = np.load(os.path.join(svc_dir, f"svc_t{t}.npz"))
        R = torch.as_tensor(np.asarray(r["R"])[None], dtype=torch.float32, device=dev)
        T = torch.as_tensor(np.asarray(r["T"])[None], dtype=torch.float32, device=dev)
        fr = sen.render(R, T)
        rgb, zb = tex.render(fr["fov"], sen.rast.raster_settings)
        z_sen = fr["zbuf"][0, ..., 0].cpu().numpy().astype(np.float32)
        z_tex = zb.cpu().numpy().astype(np.float32)
        c = {"t": t, "record": True}
        c.update(compare(z_tex, z_tex > -1, np.asarray(r["zbuf"], np.float32), np.asarray(r["mask"], bool)))
        c["sensor_vs_record"] = compare(z_sen, z_sen > -1, np.asarray(r["zbuf"], np.float32), np.asarray(r["mask"], bool))
        checks.append(c)
        rgb_all.append((rgb.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8))
        R_all.append(np.asarray(r["R"], np.float64))
        T_all.append(np.asarray(r["T"], np.float64))
    return {"rgb": np.stack(rgb_all), "R": np.stack(R_all), "T": np.stack(T_all)}, checks, \
        {"texture": "TexturedRGB atlas 4 x 4, ambient 0.85", "geom": tex.geom, "n_steps": n}


if __name__ == "__main__":
    dom, scene, start = sys.argv[1], sys.argv[2], int(sys.argv[3])
    wall = time.time()
    arr, checks, info = (outdoor if dom == "outdoor" else indoor)(scene, start)
    tag = f"{dom}_{scene}_s{start}" if dom == "outdoor" else f"{dom}_{scene}_S{start}"
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{tag}.npz"), **arr)
    rec = [c for c in checks if c["record"]]
    summ = {"tag": tag, "n_steps": len(checks), "n_with_record": len(rec), "min_hit_mask_equal_share": min(c["hit_mask_equal_share"] for c in rec),
            "max_abs_dz": max(c["max_abs_dz"] for c in rec), "poses_equal_record": all(c.get("pose_equal_record", True) for c in rec),
            "info": info, "wall_s": time.time() - wall}
    json.dump({"summary": summ, "per_step": checks}, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1, default=float)
    print(json.dumps(summ, default=float), flush=True)

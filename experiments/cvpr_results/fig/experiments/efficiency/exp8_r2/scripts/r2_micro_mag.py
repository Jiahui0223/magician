"""EXP8-R2 Task C1 / C2 -- MAGICIAN single-candidate micro-benchmarks on REAL planner states (magician env; imported by
r2_micro_mag_{out,in}.py). The official core (adapters/magician_core.py = official e697009 loop body) is not edited: install()
wraps MagicianCore.plan and, at steps in MICRO_STEPS (env), AFTER the real plan of the step has returned, re-runs official calls on
the same state:
  shared_occupancy     compute_scene_occupancy_probability_field (MACARONS/SCONE occupancy forward on the proxy points) + Imagined
                       Gaussian parameters (occ > 0.5, scale, rotation, opacity)                       -- once per step, shared
  shared_history_nov   novelty of every Gaussian from all past cameras (one render + visibility test per past camera) -- shared
  render_only          one candidate: camera R/T + FoV camera + gs-camera conversion + render_gaussian_depth (depth + novelty image)
  gain_only_prebuilt   one candidate, gs camera PRE-BUILT outside the timer: render_gaussian_depth + official gain reduction
                       (gray x min(1, (d / (scene_scale / 2))^2) over valid pixels, .item())   <- closest to the paper's
                       "coverage gain computation of a single candidate"
  gain_only            one candidate: camera construction + render + gain reduction
  candidate_full       one candidate exactly as one beam expansion at layer 0: camera + render + gain + Gaussian visibility test
                       (check_point_visibility_from_depth) + novelty update                                -- per-candidate cost
Candidates = the layer-0 (environment-legal) list of the step, cycled j = rep % n. CUDA synchronize around every timed call,
MICRO_WARM untimed warm-up calls, MICRO_N timed calls (shared items: MICRO_NSHARED). One JSON line per state -> MICRO_OUT.
The step's decision is already made when this runs; the next step re-seeds torch / numpy (official per-step seeding in step())."""
import json
import os
import time

import numpy as np
import torch

STEPS = {int(x) for x in os.environ.get("MICRO_STEPS", "").split(",") if x.strip()}
N = int(os.environ.get("MICRO_N", "100"))
WARM = int(os.environ.get("MICRO_WARM", "10"))
NS = int(os.environ.get("MICRO_NSHARED", "10"))
OUT = os.environ.get("MICRO_OUT")


def _t():
    torch.cuda.synchronize()
    return time.perf_counter()


def _stats(x):
    a = np.asarray(x, float)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "min": float(a.min()), "std": float(a.std())}


def _bench(fn, n, warm):
    for i in range(warm):
        fn(i)
    out = []
    for i in range(n):
        t0 = _t()
        fn(i)
        out.append(_t() - t0)
    return out


def run(core, current_key, neighbours, CORE):
    MP, cam, dev = CORE.MP, core.camera, core.dev
    st = {}

    def occ(i):
        with torch.no_grad():
            X_world, _, o = MP.compute_scene_occupancy_probability_field(core.params, core.macarons.scone, cam, core.surface_scene, core.proxy_scene, dev)
        keep = o.squeeze() > 0.5
        n = int(keep.sum())
        st.update(Xg=X_world[keep], opac=o[keep], scales=torch.ones(n, 3, device=dev) * CORE.GAUSSIAN_SCALE,
                  rots=torch.tensor([[1, 0, 0, 0]], device=dev, dtype=torch.float32).repeat(n, 1))
    rec = {"t": int(core.pose_i), "gpu": torch.cuda.get_device_name(0), "N": N, "warm": WARM,
           "image": [int(cam.image_height), int(cam.image_width)], "n_history": int(len(cam.X_cam_history))}
    rec["shared_occupancy"] = _stats(_bench(occ, NS, 1))
    Xg, opac, scales, rots = st["Xg"], st["opac"], st["scales"], st["rots"]
    rec["n_gaussians"] = int(Xg.shape[0])

    def hist(i):
        nov = torch.zeros(Xg.shape[0], device=dev)
        c0 = MP.update_gaussian_colors_from_novelty(torch.zeros(Xg.shape[0], device=dev))
        for h in range(len(cam.X_cam_history)):
            R, T = MP.get_camera_RT(cam.X_cam_history[h].view(1, 3), cam.V_cam_history[h].view(1, 2))
            fov = MP.FoVPerspectiveCameras(R=R, T=T, zfar=cam.zfar, device=dev)
            with torch.no_grad():
                dm, _ = core._render(Xg, opac, scales, rots, c0, fov)
                nov[cam.check_point_visibility_from_depth(Xg, fov, dm, depth_tolerance=CORE.VIS_TOL)] = 1.0
        st["nov"] = nov
    rec["shared_history_nov"] = _stats(_bench(hist, max(2, NS // 2), 1))
    nov = st["nov"]
    colors = MP.update_gaussian_colors_from_novelty(nov)
    cands = list(neighbours(current_key, 0))
    rec["n_candidates"] = len(cands)
    if not cands:
        rec["skipped"] = "no legal candidate"
        return rec
    thr = core.scene_scale / 2.0
    fovs, gss = [], []
    for key, Xn, Vn in cands:
        R, T = MP.get_camera_RT(Xn, Vn)
        f = MP.FoVPerspectiveCameras(R=R, T=T, zfar=cam.zfar, device=dev)
        fovs.append(f)
        gss.append(core._gs(f))

    def cam_of(j):
        _, Xn, Vn = cands[j]
        R, T = MP.get_camera_RT(Xn, Vn)
        return MP.FoVPerspectiveCameras(R=R, T=T, zfar=cam.zfar, device=dev)

    def gain(dm, img):
        valid = dm > 0
        gray = img.mean(dim=0)
        return float((gray * ((dm / thr) ** 2).clamp_max(1.0) * valid.float()).sum().item()) if valid.any() else 0.0

    def render_only(i):
        with torch.no_grad():
            core._render(Xg, opac, scales, rots, colors, cam_of(i % len(cands)))

    def gain_prebuilt(i):
        with torch.no_grad():
            d, img = MP.render_gaussian_depth(gaussian_means=Xg, gaussian_opacities=opac, gaussian_scales=scales, gaussian_rotations=rots,
                                              gaussian_colors=colors, gs_camera=gss[i % len(cands)], device=dev,
                                              bg_color=torch.tensor([1.0, 1.0, 1.0], device=dev), kernel_size=0.01)
            gain(d[0], img)

    def gain_only(i):
        with torch.no_grad():
            dm, img = core._render(Xg, opac, scales, rots, colors, cam_of(i % len(cands)))
            gain(dm, img)

    def full(i):
        f = cam_of(i % len(cands))
        with torch.no_grad():
            dm, img = core._render(Xg, opac, scales, rots, colors, f)
            vis = cam.check_point_visibility_from_depth(Xg, f, dm, depth_tolerance=CORE.VIS_TOL)
            gain(dm, img)
        nv = nov.clone()
        nv[vis] = 1.0
    for name, fn in (("render_only", render_only), ("gain_only_prebuilt", gain_prebuilt), ("gain_only", gain_only), ("candidate_full", full)):
        rec[name] = _stats(_bench(fn, N, WARM))
    rec["peak_mem_gb"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    return rec


def install(CORE):
    orig = CORE.MagicianCore.plan

    def plan(self, current_key, neighbours):
        res = orig(self, current_key, neighbours)
        if int(self.pose_i) in STEPS:
            r = run(self, current_key, neighbours, CORE)
            if OUT:
                with open(OUT, "a") as f:
                    f.write(json.dumps(r) + "\n")
        return res
    CORE.MagicianCore.plan = plan

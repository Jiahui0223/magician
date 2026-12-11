"""Supplementary Fig. 3 v6 / failure figure renders (magician env, GPU; read-only). User 2026-11-23: success cases with views that make
the difference visible. Contrast view search (OUTCOME-AWARE by design, unlike the method-agnostic fill x vis rule of fig3_render.py):
over az 0..330 (step 30) x el {25, 35, 45, 55}, the figure camera of fig3_render.camera (union focus, margin 0.8) renders the ROI-only object
at 240 px; for each method the share of visible ROI pixels first observed by step 20 (f1_skin.seen against the stored depth of t = 0..20)
is computed; score = share_Seen2Map - share_MAGICIAN (success) or the reverse (failure), among the views whose fill (ROI pixels / crop box
of ROI + both smoothed paths) is >= 0.6 x the best fill of the grid. The chosen az / el is then rendered by fig3_render.py unchanged
(--az --el, name f3v6_<scene>_s<k>). Search table -> renders/fig3/search/<scene>_s<k>_contrast.csv.
Usage: fig3_render_v6.py --scene S --start K --mode success|failure [--cull]"""
import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig3_render as F3  # noqa: E402

RC, FL, SK, np, torch = F3.RC, F3.FL, F3.SK, F3.np, F3.torch
from pytorch3d.renderer import FoVPerspectiveCameras  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--mode", required=True, choices=("success", "failure"))
    ap.add_argument("--cull", action="store_true")
    ap.add_argument("--horizon", type=int, default=20, help="contrast at this step (v7 failure: 100 = final coverage)")
    ap.add_argument("--with_dv2", action="store_true", help="final render with a third method V3-T0-DV2 (fig3_render_3m.py)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    params, sj, mesh = FL.load_scene(a.scene, dev)
    FL.pad_texture(mesh, 0.75)
    amb, contrast = params.ambient_light_intensity, float(sj["camera"]["contrast_factor"])
    lo_t, hi_t = (torch.as_tensor(10.0 * np.asarray(sj["scene"][b]), dtype=torch.float32, device=dev) for b in ("x_min", "x_max"))
    mesh_roi, _ = F3.roi_mesh(mesh, lo_t, hi_t)
    pt = F3.pose_table(a.scene)
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
    recs = [RC.load_record(F3.record_dir(a.scene, src), a.scene, a.start) for _, src in F3.METHODS]
    Cs = [np.array([pt["C"][lut[tuple(int(x) for x in key)]] for key in rec["keys"]], np.float64) for rec in recs]
    curves = [F3.smooth(C)[0] for C in Cs]
    obs = [RC.observations(rec, a.scene, a.start, mesh, pt, lut, dev)[0][:a.horizon + 1] for rec in recs]
    hs, ws = 240, int(round(240 / F3.ASPECT))
    rows = []
    for el in (25.0, 35.0, 45.0, 55.0):
        for az in range(0, 360, 30):
            eye, tgt, dist, rad, R, T = F3.camera(sj, Cs, float(az), el, 0.8, "union", [0.0, 0.0, 0.0], 35.0, dev)
            cam = FoVPerspectiveCameras(R=R, T=T, fov=80.0, znear=0.5, zfar=4 * dist + 2000.0, device=dev)
            rgb, hit, world, zb, _ = RC.render_view(mesh_roi, amb, contrast, cam, hs, ws, dev, a.cull)
            roi = hit & ((world >= lo_t) & (world <= hi_t)).all(-1)
            if not bool(roi.any()):
                continue
            p = world[roi]
            share = []
            for o in obs:
                s = torch.zeros(p.shape[0], dtype=torch.bool, device=dev)
                for zbv, mk, Rt, Tt in o:
                    s |= SK.seen(p, zbv, mk, Rt, Tt, dev)
                share.append(float(s.float().mean()))
            cx, zmin = [], np.inf
            for cp in curves:
                xy, zz = F3.project(cam, cp, hs, ws, dev)
                zmin = min(zmin, float(zz.min()))
                cx.append(xy)
            if zmin <= 0.15 * dist:
                continue
            box = F3.crop_box(roi.cpu().numpy(), cx, F3.ASPECT)
            fill = float(roi.sum().item() / ((box[2] - box[0]) * (box[3] - box[1])))
            d = share[0] - share[1]
            rows.append({"az": az, "el": el, "fill": round(fill, 4), "seen20_ours": round(share[0], 4), "seen20_mag": round(share[1], 4),
                         "score": round(d if a.mode == "success" else -d, 4)})
    fmax = max(r["fill"] for r in rows)
    ok = [r for r in rows if r["fill"] >= 0.6 * fmax]
    best = max(ok, key=lambda r: (r["score"], r["fill"]))
    sd = os.path.join(F3.OUT, "search")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, f"{a.scene}_s{a.start}_contrast_t{a.horizon}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(sorted(rows, key=lambda r: -r["score"]))
    print("contrast best", json.dumps(best), flush=True)
    del mesh, mesh_roi
    torch.cuda.empty_cache()
    cmd = [sys.executable, os.path.join(HERE, "fig3_render_3m.py" if a.with_dv2 else "fig3_render.py"), "--scene", a.scene, "--start", str(a.start), "--az", str(best["az"]),
           "--el", str(best["el"]), "--view_note", f"v6/v7 contrast search ({a.mode}, step {a.horizon}): {json.dumps(best)}", "--name", f"f3v6_{a.scene}_s{a.start}"]
    if a.cull:
        cmd.append("--cull")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

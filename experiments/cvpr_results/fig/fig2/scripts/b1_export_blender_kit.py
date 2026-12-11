"""Fig. 2, Blender kit of a Stage 1 state (magician env; one light render for the camera's RGB; no model inference, read-only).

Everything is written in BLENDER coordinates: (X, Y, Z) = (x, -z, y) of the y-up runtime world (runtime = scene OBJ x 10), which is
exactly what Blender's OBJ importer produces for the scene mesh with Forward = -Z, Up = Y, Scale = 10. So all objects line up.
Output: blender_kit/<scene>_s<k>_t<t>/  (see the README.md written next to this script's output)."""
import argparse, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_scene_thumbs as S1  # noqa: E402
import s2_stage1_map as S2  # noqa: E402
np, torch, REPO = S1.np, S1.torch, S1.REPO
from PIL import Image  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def B(p):
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def write_ply(path, v, f):
    v, f = np.asarray(v, "<f4"), np.asarray(f, "<i4")
    with open(path, "wb") as h:
        h.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
                 f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        h.write(v.tobytes())
        rec = np.zeros(len(f), dtype=[("n", "u1"), ("i", "<i4", (f.shape[1],))])
        rec["n"], rec["i"] = f.shape[1], f
        h.write(rec.tobytes())


def write_quad_obj(path, corners, image):
    """textured quad: corners = top-left, top-right, bottom-right, bottom-left (Blender coordinates)."""
    n = os.path.splitext(os.path.basename(path))[0]
    with open(path, "w") as h:
        h.write(f"mtllib {n}.mtl\no {n}\n" + "".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in corners))
        h.write("vt 0 1\nvt 1 1\nvt 1 0\nvt 0 0\nusemtl " + n + "\nf 1/1 2/2 3/3 4/4\n")
    with open(path[:-4] + ".mtl", "w") as h:
        h.write(f"newmtl {n}\nKd 1 1 1\nmap_Kd {image}\n")


def shell(occ):
    """bool grid [I, J, K] -> quads of the faces between occupied and non-occupied cells, in corner-index coordinates."""
    P = np.pad(occ, 1)
    quads = []
    for ax in range(3):
        for sgn in (1, -1):
            nb = np.roll(P, -sgn, axis=ax)
            idx = np.argwhere(P & ~nb) - 1                      # cells with an exposed face on this side
            a, b = [x for x in range(3) if x != ax]
            base = idx.copy()
            base[:, ax] += 1 if sgn > 0 else 0
            q = np.repeat(base[:, None], 4, 1)
            for n, (da, db) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)) if sgn > 0 else ((0, 0), (0, 1), (1, 1), (1, 0))):
                q[:, n, a] += da
                q[:, n, b] += db
            quads.append(q)
    q = np.concatenate(quads)
    uv, inv = np.unique(q.reshape(-1, 3), axis=0, return_inverse=True)
    return uv, inv.reshape(-1, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=3); ap.add_argument("--t", type=int, default=0)
    ap.add_argument("--full", type=int, default=1, help="also build the download package with the scene mesh")
    ap.add_argument("--cam_size", type=float, default=4.0, help="frustum depth of the camera objects (runtime units; scale them in Blender)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = os.path.join(os.path.dirname(HERE), "blender_kit", f"{a.scene}_s{a.start}_t{a.t}")
    os.makedirs(out, exist_ok=True)
    g = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "tsdf", f"{a.scene}_s{a.start}_t{a.t}.npz"))
    rec = S2.svc(a.scene, a.start, a.t)
    nxt = S2.svc(a.scene, a.start, a.t + 1)["pose_idx"]
    c = float(g["cell_runtime"])
    org = np.array([g["bmin_y"][0], -g["bmax_y"][2], g["bmin_y"][1]])          # Blender position of grid corner (0, 0, 0); i -> +X, j -> +Y, k -> +Z
    band, free = g["band"] > 0, (g["free"] > 127) & (g["band"] == 0)
    for name, occ in (("tsdf_band", band), ("tsdf_free", free)):
        v, f = shell(occ)
        write_ply(os.path.join(out, name + ".ply"), org[None] + v * c, f)
        print(name, "cells", int(occ.sum()), "verts", len(v), "quads", len(f))
    # vertical slice through the camera (constant j): x-y plane of the y-up world = X-Z plane in Blender
    cc = np.asarray(rec["cam_center"], np.float64)
    j0 = int(np.clip(np.floor((g["bmax_y"][2] - cc[2]) / c), 0, band.shape[1] - 1))
    sdf, bd, fr_ = g["sdf"][:, j0, :].T[::-1] / 127.0, band[:, j0, :].T[::-1], free[:, j0, :].T[::-1]
    sl = np.zeros(sdf.shape + (4,), np.float32)
    sl[..., :3], sl[..., 3] = (0.60, 0.62, 0.66), 0.60            # unknown: grey
    sl[fr_] = (0.50, 0.86, 0.61, 0.90)                            # free space: green
    sl[bd] = (0.55, 0.36, 0.80, 1.0)                              # observed surface band: purple (same as the cubes)
    Image.fromarray((sl * 255).astype(np.uint8)).resize((sl.shape[1] * 16, sl.shape[0] * 16), Image.NEAREST).save(os.path.join(out, "tsdf_slice.png"))
    I, K = band.shape[0], band.shape[2]
    Y = org[1] + (j0 + 0.5) * c
    write_quad_obj(os.path.join(out, "tsdf_slice.obj"), [(org[0], Y, org[2] + K * c), (org[0] + I * c, Y, org[2] + K * c), (org[0] + I * c, Y, org[2]), (org[0], Y, org[2])], "tsdf_slice.png")
    # cameras
    cams = {"current": {"center": B(cc).tolist(), "pose_idx": np.asarray(rec["pose_idx"]).tolist()}, "candidates": []}
    fr = lambda R, T, s: B(S2.frustum_world(R, T, s))  # noqa: E731
    FACES = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [1, 4, 3], [1, 3, 2]]
    write_ply(os.path.join(out, "cam_current.ply"), fr(rec["R"], rec["T"], a.cam_size), np.asarray(FACES))
    cur = np.asarray(rec["pose_idx"])
    for j in range(len(rec["legal_idx"])):
        li = np.asarray(rec["legal_idx"][j])
        kind = "move" if (li[:3] != cur[:3]).any() else "rot"
        pick = bool((li == nxt).all())
        n = f"cand_{j + 1:02d}_{kind}" + ("_pick" if pick else "")
        write_ply(os.path.join(out, n + ".ply"), fr(rec["legal_R"][j], rec["legal_T"][j], a.cam_size), np.asarray(FACES))
        cams["candidates"].append({"name": n, "kind": kind, "executed_next": pick, "pose_idx": li.tolist(), "center": B(rec["legal_center"][j]).tolist()})
    json.dump(cams, open(os.path.join(out, "cameras.json"), "w"), indent=1)
    # the camera's own observation: stored depth (colour-mapped) and an RGB render from the stored pose, on the image plane of a large frustum
    zb, mk = np.asarray(rec["zbuf"], np.float32), np.asarray(rec["mask"], bool)
    v0, v1 = np.percentile(zb[mk], [1, 99])
    dm = plt.get_cmap("turbo_r")(np.clip((zb - v0) / (v1 - v0), 0, 1))
    dm[..., 3] = mk
    Image.fromarray((dm * 255).astype(np.uint8)).resize((zb.shape[1] * 4, zb.shape[0] * 4), Image.NEAREST).save(os.path.join(out, "obs_depth.png"))
    params, sj, mesh, lo, hi = S1.load(a.scene, dev)
    rgb, _, hit, _ = S1.render(mesh, params, float(sj["camera"]["contrast_factor"]), torch.as_tensor(rec["R"][None], dtype=torch.float32, device=dev),
                               torch.as_tensor(rec["T"][None], dtype=torch.float32, device=dev), 1024, 1824, dev)
    Image.fromarray(np.dstack([rgb, (hit * 255).astype(np.uint8)])).save(os.path.join(out, "obs_rgb.png"))
    # rays to the real surface, for every executed view 0..t (what the map is built from): exact hit points = surface points of a render
    # from the stored pose (equal to the stored depth, checked in s2). Only depth within the sensor range (z < 70) is a measurement.
    RANGE, PV, PC, FN, FF, tv, tf = 70.0, [], [], [], [], [], []
    up = 2 if a.t == 0 else 1                                                                    # patch resolution relative to the sensor
    st, rad, nv = (20 if a.t == 0 else 44) * up, 0.07, 0
    for i in range(a.t + 1):
        r = S2.svc(a.scene, a.start, i)
        ci = np.asarray(r["cam_center"], np.float64)
        hh, ww = r["zbuf"].shape[0] * up, r["zbuf"].shape[1] * up
        _, wd, hd, camd = S1.render(mesh, params, 1.0, torch.as_tensor(r["R"][None], dtype=torch.float32, device=dev),
                                    torch.as_tensor(r["T"][None], dtype=torch.float32, device=dev), hh, ww, dev)
        zd = np.zeros(hd.shape, np.float32)
        zd[hd] = camd.get_world_to_view_transform().transform_points(torch.as_tensor(wd[hd], device=dev))[:, 2].cpu().numpy()
        vid = -np.ones(hd.shape, np.int64); vid[hd] = nv + np.arange(int(hd.sum()))
        dirs = wd[hd] - ci[None].astype(np.float32)
        dn = np.linalg.norm(dirs, axis=1, keepdims=True)
        PV.append(wd[hd] - (0.25 + 0.03 * i) * dirs / dn)                                          # lifted towards the camera (no z-fighting)
        PC.append(dn[:, 0])
        q = np.stack([vid[:-1, :-1], vid[:-1, 1:], vid[1:, 1:], vid[1:, :-1]], -1).reshape(-1, 4)
        zq = np.stack([zd[:-1, :-1], zd[:-1, 1:], zd[1:, 1:], zd[1:, :-1]], -1).reshape(-1, 4)
        ok = (q >= 0).all(1) & ((zq.max(1) - zq.min(1)) < np.maximum(0.6, 0.03 * zq.min(1)))     # no faces across depth discontinuities
        FN.append(q[ok & (zq.max(1) < RANGE)]); FF.append(q[ok & (zq.max(1) >= RANGE)])
        nv += int(hd.sum())
        cb = B(ci)
        for v in range(st // 2, hh, st):
            for u in range(st // 2, ww, st):
                if not hd[v, u] or zd[v, u] >= RANGE:
                    continue
                pb = B(wd[v, u])
                d = (pb - cb) / np.linalg.norm(pb - cb)
                e1 = np.cross(d, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
                ring = [np.cos(t_) * e1 + np.sin(t_) * e2 for t_ in (0.0, 2.0944, 4.1888)]
                n0 = len(tv)
                tv += [cb + rad * g_ for g_ in ring] + [pb + rad * g_ for g_ in ring]
                tf += [[n0 + k, n0 + (k + 1) % 3, n0 + 3 + (k + 1) % 3, n0 + 3 + k] for k in range(3)]
    pts, dist, fn, ff = np.concatenate(PV), np.concatenate(PC), np.concatenate(FN), np.concatenate(FF)
    used = np.unique(fn)
    d0, d1 = float(dist[used].min()), float(np.percentile(dist[used], 99.5))
    col = plt.get_cmap("turbo_r")(np.clip((dist - d0) / (d1 - d0), 0, 1)).astype(np.float32)
    np.savez_compressed(os.path.join(out, "obs_surface.npz"), v=B(pts).astype(np.float32), f=fn.astype(np.int32), c=col)
    np.savez_compressed(os.path.join(out, "obs_far.npz"), v=B(pts).astype(np.float32), f=ff.astype(np.int32))
    np.savez_compressed(os.path.join(out, "obs_rays.npz"), v=np.asarray(tv, np.float32), f=np.asarray(tf, np.int32))
    print("obs_surface verts", len(pts), "quads in range", len(fn), "beyond range", len(ff), "| rays", len(tf) // 3, "| views", a.t + 1)
    big = 0.16 * float(np.linalg.norm(hi - lo))
    p = fr(rec["R"], rec["T"], big)
    write_ply(os.path.join(out, "cam_current_large.ply"), p, np.asarray(FACES[:4]))
    write_quad_obj(os.path.join(out, "obs_plane.obj"), p[1:5], "obs_depth.png")
    for f in ("import_fig2_stage1.py", "README.md"):
        shutil.copy(os.path.join(os.path.dirname(HERE), "blender_kit", f), os.path.join(out, f))
    sdir = S1.P.scene_dir(a.scene)
    json.dump({"scene": a.scene, "start": a.start, "t": a.t, "scene_dir_on_cluster": sdir, "scene_files": sorted(f for f in os.listdir(sdir) if f.endswith((".obj", ".mtl", ".jpg", ".png"))),
               "obj_import": {"forward": "-Z", "up": "Y", "scale": 10.0}, "cell_size": c, "roi_box_blender": [B(lo).tolist(), B(hi).tolist()],
               "executed_next_pose_idx": np.asarray(nxt).tolist()}, open(os.path.join(out, "kit.json"), "w"), indent=1)
    print("kit ->", out, "| slice j", j0, "| candidates", len(rec["legal_idx"]))


if __name__ == "__main__":
    main()

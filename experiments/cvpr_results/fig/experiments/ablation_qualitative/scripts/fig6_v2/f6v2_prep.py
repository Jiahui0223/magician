"""EXP9 Fig. 6 v2 (coloured) -- CPU mesh preparation + face transfer of the validated per-GT-point masks (magician env, CPU only,
read-only on all inputs).  Usage:  $PY -I -B f6v2_prep.py [case ...]      (default: the 5 cases of manifests/fig6_v2_selection.csv)

Per case, from the frozen masks work_dirs/.../fig6_v2/<case>.npz (f6v2_masks.py):
 1. GT surface domain D (the textured faces the evaluator's GT points are sampled from), in the runtime y-up frame of the masks:
      outdoor  Macarons++ OBJ (PyTorch3D load_obj, the loader of MAGICIAN load_scene) x 10 (float32, as load_scene);
               D = faces with ALL 3 vertices inside the ROI box (MAGICIAN get_scene_gt_surface, >= / <=);
               |D| asserted == a1_gt_target.json faces.n_all3_inside.
      indoor   matterport_mesh geometry of the sensor (mp3d_sim.mesh_zup cache) -> runtime by mp3d_sim.zup_m_to_rt;
               D = faces whose centroid is inside the level box (mp3d_sim.Coverage rule).
 2. Alignment check of GT points vs mesh:
      outdoor  exact point-to-triangle distance of every GT point to its 32 nearest D faces (by centroid) -> max / p99 reported
               (an upper bound of the true distance); asserted < 1e-3 runtime units.
      indoor   the 300k GT points are re-sampled with the frozen mp3d_sim.Coverage code path (seeded) from D and asserted
               BITWISE equal to the stored points (so every GT point lies exactly on its source face of D).
 3. Mask transfer rule (applied per rendered surface point in f6v2_render.py; summarised here on the mesh): a surface point x of
    D is 'observed by method m' iff mask_m[g(x)] and |x - g(x)| <= TAU, g(x) = nearest GT point (cKDTree), TAU = TAU_FRAC x eps
    (eps = evaluator tolerance: outdoor 1.0 runtime unit, indoor eps_rt).  The mesh itself is NOT modified (no subdivision; a
    1 -> 4 split was tried and dropped: in a large frame PyTorch3D's barycentrics (edge / (area + 1e-8) in NDC) sum to < 1 for
    faces that are small in NDC, which biases their depth towards the camera and their UVs, so tiny sub-faces showed wrong
    texels / won the depth test; f6v2_render.py instead rasterises the original faces in small tiles (diagnosed in v3)).
    Statistics written here: (a) kept surface-area share of D from AREA_SAMPLES area-weighted points (seed 0), (b) the same rule
    evaluated at face centroids (kept-face share), (c) share of D area farther than TAU from every GT point (never drawn in rows
    2-3).  TAU = 2 eps because the per-cell cap (1000 points / coarse cell) makes the outdoor GT spacing exceed eps in dense
    cells (pisa: 2.5 % of D farther than eps from any GT point -> artificial holes with TAU = eps).
 4. Indoor display cut (ceiling removal, the same for all rows): faces with centroid height >= floor + CUT, CUT =
    min(2.0 m, 0.8 x level height) (rule of v1 / t11_viz.py), are not drawn in any row.
 5. Texture: outdoor = per-corner UV of the OBJ + its single texture image (TexturesUV at render time, as the simulator);
    indoor = per-face texture atlas (R x R) built from the OBJ's per-corner UVs and its material images with PyTorch3D
    make_material_atlas (the load_obj(create_texture_atlas) routine, as fisherrf_sim_in.TexturedRGB); OBJ faces are matched to the
    sensor faces by centroid and every triangle corner is verified (<= 1e-5 m).
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v2/mesh/<case>.npz + <case>_prep.json
"""
import csv
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
SEL = EXP9 + "manifests/fig6_v2_selection.csv"
MASKS = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v2/"
OUT = MASKS + "mesh/"
A1J = REPO + "experiments/cvpr_results/fig/experiments/protocol/audit/geometry_roi/results/a1_gt_target.json"
MACARONS = "/bsuscratch/jiahuizhang/projects/occupancy/MAGICIAN/data/Macarons++/"
sys.path.insert(0, REPO + "experiments/exp5_future_view/task0/scripts")
import mp3d_sim as S  # noqa: E402

TAU_FRAC = 2.0            # TAU = TAU_FRAC x eps
AREA_SAMPLES = 2_000_000
CUT_M, CUT_FRAC = 2.0, 0.8
ATLAS_R = 6
THREADS = 8
rel = lambda p: p.replace(REPO, "")  # noqa: E731


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def case_name(r):
    return f"outdoor_{r['scene']}_s{r['start']}" if r["domain"] == "outdoor" else f"indoor_{r['scene']}_S{r['start']}"


# ------------------------------------------------------------------------------------------------ geometry helpers
def point_triangle_dist(p, a, b, c):
    """Exact Euclidean distance point -> triangle (Ericson, Real-Time Collision Detection 5.1.5); arrays broadcast (..., 3)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = np.where(np.abs(va + vb + vc) > 0, va + vb + vc, 1.0)
    v, w = vb / denom, vc / denom
    q = a + ab * v[..., None] + ac * w[..., None]                   # interior
    with np.errstate(divide="ignore", invalid="ignore"):
        cases = [
            ((d1 <= 0) & (d2 <= 0), a),
            ((d3 >= 0) & (d4 <= d3), b),
            ((d6 >= 0) & (d5 <= d6), c),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / np.where(d1 - d3 != 0, d1 - d3, 1))[..., None]),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / np.where(d2 - d6 != 0, d2 - d6, 1))[..., None]),
            ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
             b + (c - b) * ((d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), 1))[..., None]),
        ]
    done = np.zeros(d1.shape, bool)
    for m, val in cases:                                             # first matching region wins (Ericson order)
        sel = m & ~done
        q = np.where(sel[..., None], val, q)
        done |= sel
    return np.linalg.norm(p - q, axis=-1)


def keep_stats(pts, G, masks, tau):
    """The transfer rule at given surface points: nearest GT point g, distance d, keep_m = mask_m[g] & (d <= tau)."""
    d, g = cKDTree(G).query(pts, k=1, workers=THREADS)
    within = d <= tau
    return d, g, {m: (mk[g] & within) for m, mk in masks.items()}, within


def area_samples(tri, n, seed=0):
    """n area-weighted uniform surface points on the triangles (seeded, deterministic)."""
    t = tri.astype(np.float64)
    ar = area(t)
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(t), n, p=ar / ar.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    return (1 - s)[:, None] * t[fi, 0] + (s * (1 - r2))[:, None] * t[fi, 1] + (s * r2)[:, None] * t[fi, 2]


def area(tri):
    t = tri.astype(np.float64)
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


# ------------------------------------------------------------------------------------------------ outdoor
def prep_outdoor(name, z, a1):
    import torch
    from pytorch3d.io import load_obj
    torch.set_num_threads(THREADS)
    scene = str(z["scene"])
    objs = sorted(glob.glob(MACARONS + scene + "/*.obj"))
    assert len(objs) == 1, objs
    obj = objs[0]
    t0 = time.time()
    verts, faces, aux = load_obj(obj, load_textures=False)
    tex = sorted(aux.texture_images) if aux.texture_images else []
    mtl = [l.split(None, 1)[1].strip() for l in open(glob.glob(MACARONS + scene + "/*.mtl")[0]) if l.startswith("map_Kd")]
    assert len(mtl) == 1, mtl                                        # single texture -> MAGICIAN load_scene uses TexturesUV
    V = (verts * 10.0).numpy()                                       # float32 x 10, as load_scene (verts *= scene_scale_factor)
    F = faces.verts_idx.numpy().astype(np.int64)
    lo, hi = np.asarray(z["box_lo"], np.float64), np.asarray(z["box_hi"], np.float64)
    inside = ((V.astype(np.float64) >= lo) & (V.astype(np.float64) <= hi)).all(-1)
    D = np.flatnonzero(inside[F].all(-1))
    n_ref = int(a1[scene]["faces"]["n_all3_inside"])
    if len(D) != n_ref:
        raise SystemExit(f"STOP: {name}: |D| {len(D)} != a1 n_all3_inside {n_ref}")
    tri = V[F[D]]                                                    # (|D|, 3, 3) float32
    mesh = {"verts": V, "faces": F[D], "verts_uvs": aux.verts_uvs.numpy().astype(np.float32),
            "faces_uvs": faces.textures_idx.numpy().astype(np.int64)[D]}    # TexturesUV inputs of load_objs_as_meshes, restricted to D
    G = z["gt_points"].astype(np.float64)
    # alignment: GT point -> nearest D triangle (32 nearest centroids)
    _, cand = cKDTree(tri.astype(np.float64).mean(1)).query(G, k=32, workers=THREADS)
    T64 = tri.astype(np.float64)
    dist = np.min(point_triangle_dist(G[:, None], T64[cand, 0], T64[cand, 1], T64[cand, 2]), axis=1)
    far = np.flatnonzero(dist > 1e-4)                                # large faces: centroid k-NN can miss the source face
    for i in far:                                                    # -> brute force over all D faces
        dist[i] = point_triangle_dist(G[i][None], T64[:, 0], T64[:, 1], T64[:, 2]).min()
    align = {"rule": "exact point-to-triangle distance GT point -> nearest D face (32 nearest centroids; brute force over all of D "
                     "when > 1e-4)", "n_brute_force": int(len(far)),
             "max": float(dist.max()), "p99": float(np.percentile(dist, 99)), "median": float(np.median(dist))}
    if align["max"] > 1e-3:
        raise SystemExit(f"STOP: {name}: GT points not on the D surface (max dist {align['max']})")
    info = {"mesh_obj": obj, "mesh_sha256": sha256(obj), "texture": os.path.join(os.path.dirname(obj), mtl[0]),
            "texture_sha256": sha256(os.path.join(os.path.dirname(obj), mtl[0])), "n_faces_mesh": int(len(F)), "n_faces_D": int(len(D)),
            "D_rule": "all 3 vertices inside the ROI box (MAGICIAN get_scene_gt_surface); == a1 n_all3_inside", "load_s": time.time() - t0,
            "frame": "runtime y-up = OBJ x 10 (float32)", "alignment": align}
    return tri, mesh, D, G, info


# ------------------------------------------------------------------------------------------------ indoor
def prep_indoor(name, z):
    import torch
    from PIL import Image
    from pytorch3d.io import load_obj
    from pytorch3d.io.mtl_io import make_material_atlas
    torch.set_num_threads(THREADS)
    level_key = str(z["scene"])
    scan = level_key.rsplit("_L", 1)[0]
    box_m = np.asarray(z["box_m"], np.float64)
    t0 = time.time()
    v, f = S.mesh_zup(scan)                                          # sensor geometry (z-up metres)
    cen = v[f].mean(1)
    inb = np.all((cen >= box_m[0]) & (cen <= box_m[1]), axis=1)      # mp3d_sim.Coverage
    D = np.flatnonzero(inb)
    trim = v[f[D]]
    # alignment: re-sample the GT points with the frozen Coverage code path and compare bitwise
    ar = 0.5 * np.linalg.norm(np.cross(trim[:, 1] - trim[:, 0], trim[:, 2] - trim[:, 0]), axis=1)
    n = S.N_GT_POINTS
    rng = np.random.default_rng(S.derived_seed(level_key, -1, -1, "gt") % (2 ** 63))
    fi = rng.choice(len(trim), n, p=ar / ar.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    p = (1 - s)[:, None] * trim[fi, 0] + (s * (1 - r2))[:, None] * trim[fi, 1] + (s * r2)[:, None] * trim[fi, 2]
    G = z["gt_points"].astype(np.float64)
    resampled = S.zup_m_to_rt(p)
    bitwise = bool(np.array_equal(resampled, G))
    align = {"rule": "GT points re-sampled from D with the frozen mp3d_sim.Coverage path (seeded) == stored points",
             "bitwise_equal": bitwise, "max_abs_diff": float(np.abs(resampled - G).max()), "stored_dtype": str(z["gt_points"].dtype)}
    if align["max_abs_diff"] > 1e-9:
        raise SystemExit(f"STOP: {name}: GT re-sampling differs from the stored points ({align})")
    # texture: OBJ faces matched to the sensor faces of D by centroid, every corner verified (fisherrf_sim_in.TexturedRGB)
    obj = glob.glob(os.path.join(S.MP, scan, "matterport_mesh", "*", "*.obj"))
    assert len(obj) == 1, obj
    obj = obj[0]
    verts, faces, aux = load_obj(obj, load_textures=False)
    names = []
    with open(obj) as fh:
        for line in fh:
            if line.startswith("usemtl"):
                nm = line.split()[1]
                if nm not in names:
                    names.append(nm)
    fo = faces.verts_idx.numpy()
    tri_o = verts.numpy().astype(np.float64)[fo]
    tree = cKDTree(tri_o.mean(1))
    _, m = tree.query(trim.mean(1), workers=THREADS)
    bad = np.flatnonzero(np.abs(trim - tri_o[m]).max((1, 2)) > 1e-5)
    if len(bad):
        _, cand = tree.query(trim[bad].mean(1), k=32, workers=THREADS)
        err = np.abs(trim[bad][:, None] - tri_o[cand]).max((2, 3))
        m[bad] = cand[np.arange(len(bad)), err.argmin(1)]
    corner_err = float(np.abs(trim - tri_o[m]).max())
    if corner_err > 1e-5:
        raise SystemExit(f"STOP: {name}: OBJ faces do not match the sensor faces (corner err {corner_err} m)")
    fuv = aux.verts_uvs[faces.textures_idx[torch.as_tensor(m)]]
    wrapped = bool((fuv > 1).any() or (fuv < 0).any())
    if wrapped:                                                      # load_obj default texture_wrap = "repeat"
        fuv = fuv % 1
    mat = faces.materials_idx[torch.as_tensor(m)].numpy()
    tri = S.zup_m_to_rt(trim).astype(np.float32)                     # runtime frame of the GT points
    info = {"mesh_obj": obj, "mesh_sha256": sha256(obj), "n_faces_mesh": int(len(f)), "n_faces_D": int(len(D)),
            "D_rule": "face centroid inside the level box (mp3d_sim.Coverage)", "frame": "runtime y-up = mp3d_sim.zup_m_to_rt(z-up m)",
            "alignment": align, "obj_match": {"corner_maxabs_m": corner_err, "n_resolved_by_knn": int(len(bad)),
                                               "uv_wrapped_repeat": wrapped, "n_materials": len(names),
                                               "n_faces_no_material": int((mat < 0).sum())}}
    return tri, (fuv.numpy().astype(np.float32), mat), D, G, info, (obj, names, make_material_atlas, Image, torch), t0


def build_atlas(uv, mat, obj, names, make_material_atlas, Image, torch):
    """Per-face R x R atlas (uint8) from per-corner UVs and the material images, one material at a time (PyTorch3D routine)."""
    R = ATLAS_R
    atlas = np.full((len(uv), R, R, 3), 255, np.uint8)               # faces without material -> white (fisherrf convention)
    d = os.path.dirname(obj)
    uvt = torch.as_tensor(uv, dtype=torch.float32)
    for k, nm in enumerate(names):
        sel = np.flatnonzero(mat == k)
        if not len(sel):
            continue
        img = torch.from_numpy(np.asarray(Image.open(os.path.join(d, nm)).convert("RGB"))).float() / 255.0
        for c0 in range(0, len(sel), 200000):
            cs = sel[c0:c0 + 200000]
            a = make_material_atlas(torch.flip(img, [0]), uvt[cs], R)
            atlas[cs] = (a.clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()
    return atlas


# ------------------------------------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    sel = list(csv.DictReader(open(SEL)))
    want = sys.argv[1:] or [case_name(r) for r in sel]
    a1 = json.load(open(A1J))
    for r in sel:
        name = case_name(r)
        if name not in want:
            continue
        z = np.load(MASKS + name + ".npz")
        eps = float(z["eps"])
        tau = TAU_FRAC * eps
        masks = {"mag": z["mask_mag"].astype(bool), "ours": z["mask_ours"].astype(bool)}
        t0 = time.time()
        if r["domain"] == "outdoor":
            tri, mesh, D, G, info = prep_outdoor(name, z, a1)
            display = np.ones(len(tri), bool)
            cut = None
            out = {k: v for k, v in mesh.items()}
        else:
            tri, (fuv, mat), D, G, info, tex, t0 = prep_indoor(name, z)
            cut = min(CUT_M, CUT_FRAC * float(z["height_m"]))
            h_m = S.rt_to_zup_m(tri.astype(np.float64).mean(1))[:, 2] - float(z["floor_m"])   # centroid height above the floor
            display = h_m < cut
            out = {"tri": tri[display], "atlas": build_atlas(fuv[display], mat[display], *tex)}
        td = tri[display].astype(np.float64)
        A = area(td)
        # (a) the rule on AREA_SAMPLES area-weighted surface points of the drawn part of D, (b) at face centroids
        ps = area_samples(td, AREA_SAMPLES, seed=0)
        dp, _, kp, wp = keep_stats(ps, G, masks, tau)
        dc, _, kc, wc = keep_stats(td.mean(1), G, masks, tau)
        st = {"tau": tau, "eps": eps, "tau_rule": f"TAU = {TAU_FRAC} x eps", "n_faces_D": int(len(D)), "n_faces_display": int(display.sum()),
              "d_surface_gt": {"median": float(np.median(dp)), "p95": float(np.percentile(dp, 95)), "p99": float(np.percentile(dp, 99)),
                               "max": float(dp.max()), "area_share_beyond_eps": float((dp > eps).mean()),
                               "area_share_beyond_tau": float((~wp).mean())},
              "gt_point_nn_spacing_median": float(np.median(cKDTree(G).query(G[::7], k=2, workers=THREADS)[0][:, 1])),
              "face_area_median": float(np.median(A)), "face_area_p99": float(np.percentile(A, 99))}
        for mth in ("mag", "ours"):
            st[f"kept_{mth}"] = {"area_share_of_display": float(kp[mth].mean()), "face_share_of_display_centroid_rule": float(kc[mth].mean()),
                                 "face_area_share_of_display_centroid_rule": float(A[kc[mth]].sum() / A.sum()),
                                 "gt_point_share_observed": float(masks[mth].mean())}
        if cut is not None:
            st["display_cut_m"] = cut
            st["display_rule"] = "face centroid height above the level floor < min(2.0 m, 0.8 x level height)"
        np.savez_compressed(OUT + name + ".npz", D=D, display=display, **out)
        info.update(st)
        info.update({"case": name, "masks_npz": rel(MASKS + name + ".npz"), "out": rel(OUT + name + ".npz"), "wall_s": time.time() - t0,
                     "transfer_rule": "surface point x of D drawn for method m iff mask_m[g(x)] and |x - g(x)| <= tau, g = nearest GT "
                                      "point (cKDTree); evaluated per rendered surface point (all depth layers); same rule for both methods"})
        json.dump(info, open(OUT + name + "_prep.json", "w"), indent=1, default=float)
        print(f"{name:30s} D {len(D)} (display {int(display.sum())}) | align {info['alignment']} | d_surf_gt p99 "
              f"{st['d_surface_gt']['p99']:.3f} beyond eps {st['d_surface_gt']['area_share_beyond_eps']:.4f} beyond tau "
              f"{st['d_surface_gt']['area_share_beyond_tau']:.4f} | kept area MAG {st['kept_mag']['area_share_of_display']:.3f} "
              f"Ours {st['kept_ours']['area_share_of_display']:.3f} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

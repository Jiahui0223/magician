"""EXP9 Fig. 4 v2 -- left column "Scene + camera": a COLOURED render of the REAL scene (textured mesh) from a fixed-rule oblique
viewpoint, plus the camera-pose overlay geometry (camera path 0..t, camera at step t, frustum of the candidate = executed next
view t + 1), for the cases of manifests/fig4_selection_<domain>_maxp90.csv.  Light GPU rasterisation only (no model inference),
magician env, read-only on every input.

Usage (GPU rule of EXP9 v2: gpu115 physical GPU 1 only, < 8 GB; the allocator is capped at CAP_GB):
  ssh gpu115 'cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
      /bsuscratch/jiahuizhang/envs/magician/bin/python -I -B experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/fig4_v2_scene.py \
      --domain outdoor'
  --domain indoor   after fig4_indoor_replay.sh + `fig4_select.py --domain indoor --rule max_p90` (reads the same svc records)
  --state <group> <start> <t> --out <dir>    one arbitrary pool state (dry run / QA), e.g. --domain indoor --state QUCTc6BB5sX_L0 31 20
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v2/scene/<case>.npz (+ _qa.png, .json); fig4_v2_panels.py draws it.

Scene (the simulator's own geometry, frame = runtime y-up of the service records):
  outdoor  Macarons++ OBJ x 10 with its texture (Fig. 2 s1_scene_thumbs.load = MAGICIAN load_scene), MAGICIAN get_rgb_renderer
           (SoftPhong + ambient params.ambient_light_intensity) + the scene's contrast factor (as Fig. 2 / the simulator).
  indoor   the sensor mesh of mp3d_sim (mesh_zup -> zup_m_to_rt) with the OBJ's own textures as a per-face TexturesAtlas
           (logic copied from fisherrf_sim_in.TexturedRGB: faces matched to the OBJ by centroid, every corner verified),
           ambient 0.85; display cut = faces of the level (centroid inside the level xy box) below floor + min(2.0 m, 0.8 x
           level height) (ceiling removal, the rule of Fig. 4 v1 / Fig. 6).
Viewpoint rule (fixed, no per-case tuning): eye direction = horizontal opposite of the candidate camera's forward rotated by
  +45 deg about the vertical (azimuth convention of fig6_render.oblique_basis), elevation ELEV[domain]; perspective camera,
  vertical fov FOV_DEG; target and distance fitted so that the FRAMING set fills the panel (margin FIT):
    outdoor  framing = bbox of the mesh vertices inside the scene's ROI box (settings.json x 10) + camera at t + candidate
             frustum (the path 0..t is drawn, clipped at the panel border, but does not enlarge the framing: early cameras fly
             far outside the scene)
    indoor   framing = the candidate's observed points on displayed faces (svc t + 1) + camera path of the last PATH_LOCAL steps
             + candidate frustum, at least MIN_EXTENT_M wide (whole levels are up to 46 m: the camera would be unreadable)
  frustum depth = FRUSTUM_FRAC x the larger horizontal extent of the framing set (box / points + path) -- a pose glyph, not a range.
Guards (asserted; STOP otherwise):
  G1 svc t + 1 R / T == svc t legal_R / legal_T[pick] (bitwise) and svc t + 1 pose_idx == svc t legal_idx[pick]
  G2 pose / frame convention: depth re-rendered from the candidate pose (sim camera FoVPerspectiveCameras(R, T, zfar 750),
     256 x 456, full sensor mesh) vs the stored svc t + 1 zbuf: mask agreement >= 0.99, median |dz| <= 0.01 x median z
  G3 overlay alignment: observed sample_points of svc t and t + 1 projected with the overview camera land ON the rendered
     surface (within a 7 x 7 supersampled-pixel window) or behind it (occluded); share in front of the surface or on background
     <= 0.05; points on faces seen edge-on by the overview (|cos(normal, ray)| < 0.1) are skipped (count reported).  Only
     points whose source face (re-rendered pix_to_face at sample_pixel_flat) is displayed are tested (indoor: ceiling cut).
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
sys.path.insert(0, REPO + "experiments/cvpr_results/fig/fig2/scripts")
import s1_scene_thumbs as S1  # noqa: E402  (Fig. 2: MAGICIAN loader + renderer settings; read-only reuse)

np, torch = S1.np, S1.torch
sys.path.insert(0, REPO + "experiments/exp5_future_view/task0/scripts")
import mp3d_sim as MS  # noqa: E402
from macarons.utility.macarons_utils import get_rgb_renderer, adjust_contrast, transpose_channels  # noqa: E402
from pytorch3d.renderer import FoVPerspectiveCameras, MeshRasterizer, RasterizationSettings, look_at_view_transform  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, HERE)
import fig4_select as FS  # noqa: E402  (pool / svc paths / selection CSV conventions)

OUT = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v2/scene/"
CARD = REPO + "work_dirs/exp5_future_view/task0/preprocessing/scenes/{key}.json"
CAP_GB = 6.5                      # torch allocator cap (+ CUDA context ~0.6 GB < 8 GB on the shared GPU)
FOV_DEG = 35.0
ELEV = {"outdoor": 35.0, "indoor": 60.0}
AZ_OFFSET = 45.0
FIT = 0.92                        # framing set fills 92 % of the half-height / half-width
FRUSTUM_FRAC = {"outdoor": 0.16, "indoor": 0.16}
PATH_LOCAL = 10
MIN_EXTENT_M = 8.0
CUT_M, CUT_FRAC = 2.0, 0.8
ASPECT = 114 / 64                 # panel aspect = the depth panels' (64 x 114 ray grid)
OUT_W, SS = 1140, 2               # stored image width (px) and supersampling of the render
SIM_HW, SIM_ZFAR = (256, 456), 750.0
SENSOR_FOV = 60.0
ATLAS_R, AMBIENT_IN = 4, 0.85
G3_WIN = 3                        # G3 window radius (supersampled px)
EDGE_COS = 0.1                    # G3 skips points on faces seen edge-on by the overview (> 84 deg)
C_PATH, C_CAND, C_OBS = (0, 114, 178), (213, 94, 0), (230, 20, 20)
rel = lambda p: p.replace(REPO, "")  # noqa: E731


# ------------------------------------------------------------------------------------------------ geometry helpers
def frustum_world(R, T, size, aspect=456 / 256, fov=SENSOR_FOV):
    """= Fig. 2 s2_stage1_map.frustum_world: camera centre + 4 image corners at depth `size` (PyTorch3D view = world @ R + T)."""
    h = size * np.tan(np.deg2rad(fov) / 2)
    w = h * aspect
    v = np.array([[0, 0, 0], [w, h, size], [-w, h, size], [-w, -h, size], [w, -h, size]], np.float64)
    return (v - np.asarray(T)[None]) @ np.asarray(R).T


def eye_dir(R, domain):
    f = np.asarray(R, np.float64)[:, 2]                                # candidate forward (PyTorch3D +z)
    az = np.degrees(np.arctan2(-f[0], -f[2])) + AZ_OFFSET
    a, b = np.radians(az), np.radians(ELEV[domain])
    return np.array([np.cos(b) * np.sin(a), np.sin(b), np.cos(b) * np.cos(a)]), float(az % 360.0)


def look_at(eye, target):
    R, T = look_at_view_transform(eye=(tuple(map(float, eye)),), at=(tuple(map(float, target)),), up=((0.0, 1.0, 0.0),))
    return R[0].double().numpy(), T[0].double().numpy()


def fit_view(F, e):
    """Target / distance such that the framing points F fill the panel: |x_v / z_v| <= FIT A tan, |y_v / z_v| <= FIT tan."""
    tn = np.tan(np.radians(FOV_DEG) / 2)
    target = 0.5 * (F.min(0) + F.max(0))
    ext = float(np.linalg.norm(F.max(0) - F.min(0)))
    for _ in range(6):
        R, _ = look_at(target + e, target)                           # view axes only depend on e
        X = (F - target) @ R                                         # view coordinates relative to the target (z towards scene)
        def ok(d):  # noqa: E306
            z = X[:, 2] + d
            return bool((z > 0).all() and (np.abs(X[:, 0] / z) <= FIT * ASPECT * tn).all() and (np.abs(X[:, 1] / z) <= FIT * tn).all())
        lo, hi = 0.0, 50.0 * ext
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if ok(mid) else (mid, hi)
        d = hi
        z = X[:, 2] + d
        u, v = X[:, 0] / z, X[:, 1] / z
        cu, cv = 0.5 * (u.min() + u.max()), 0.5 * (v.min() + v.max())
        if abs(cu) < 1e-4 * ASPECT * tn and abs(cv) < 1e-4 * tn:
            break
        target = target + R[:, 0] * cu * d + R[:, 1] * cv * d        # re-centre in the image plane
    return target, d


def camera(R, T, dev, fov=FOV_DEG, zfar=SIM_ZFAR, znear=1.0):
    return FoVPerspectiveCameras(R=torch.as_tensor(np.asarray(R)[None], dtype=torch.float32, device=dev),
                                 T=torch.as_tensor(np.asarray(T)[None], dtype=torch.float32, device=dev), fov=fov, zfar=zfar,
                                 znear=znear, device=dev)


def screen(cam, P, H, W):
    """pixel coords (x right, y down; PyTorch3D screen convention) + view depth z of world points P."""
    p = torch.as_tensor(np.asarray(P, np.float64), dtype=torch.float32, device=cam.device)
    s = cam.transform_points_screen(p, image_size=((H, W),))[:, :2].double().cpu().numpy()
    z = cam.get_world_to_view_transform().transform_points(p)[:, 2].double().cpu().numpy()
    return s, z


# ------------------------------------------------------------------------------------------------ scenes
class Outdoor:
    def __init__(self, scene, dev):
        self.params, sj, self.mesh, self.lo, self.hi = S1.load(scene, dev)  # OBJ x 10, TexturesUV (single texture)
        self.contrast = float(sj["camera"]["contrast_factor"])
        self.geom_mesh, self.dev = self.mesh, dev
        self.info = {"mesh": sorted(glob.glob(os.path.join(S1.P.scene_dir(scene), "*.obj")))[0],
                     "n_faces": int(self.mesh.faces_packed().shape[0]), "roi_lo": self.lo.tolist(), "roi_hi": self.hi.tolist(),
                     "contrast_factor": self.contrast, "ambient": float(self.params.ambient_light_intensity)}
        self.displayed = None                                            # every sensor face is displayed
        V = self.mesh.verts_packed().double().cpu().numpy()
        inb = V[((V >= self.lo) & (V <= self.hi)).all(1)]
        self.content_lo, self.content_hi = inb.min(0), inb.max(0)          # mesh content inside the ROI box (tighter than the box)
        self.info.update(content_lo=self.content_lo.tolist(), content_hi=self.content_hi.tolist())

    def framing(self, P, path):
        lo, hi = self.content_lo, self.content_hi
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    def render(self, cam, H, W):
        rnd = get_rgb_renderer(H, W, self.params.ambient_light_intensity, cam, self.dev, max_faces_per_bin=600000)
        with torch.no_grad():
            img, frag = rnd(self.mesh, cameras=cam)
            rgb = transpose_channels(adjust_contrast(transpose_channels(img[..., :3], True), self.contrast), False)[0].clamp(0, 1)
        out = rgb.cpu().numpy(), frag.zbuf[0, ..., 0].cpu().numpy(), (frag.pix_to_face[0, ..., 0] >= 0).cpu().numpy()
        del rnd, img, frag
        torch.cuda.empty_cache()
        return out


class Indoor:
    """Textured MP3D level; texture logic copied from fisherrf_sim_in.TexturedRGB (not imported: that module pulls in the
    closed-loop simulator), restricted to the displayed faces of the level."""

    def __init__(self, level_key, dev):
        from pytorch3d.io import load_obj
        from pytorch3d.io.mtl_io import make_material_atlas
        from pytorch3d.renderer import TexturesAtlas
        from pytorch3d.structures import Meshes
        from scipy.spatial import cKDTree
        self.dev = dev
        scan = level_key.rsplit("_L", 1)[0]
        card = json.load(open(CARD.format(key=level_key)))
        self.floor, self.height = float(card["floor_m"]), float(card["height_m"])
        self.box_m = np.asarray(card["box_m"], np.float64)
        self.cut = min(CUT_M, CUT_FRAC * self.height)
        v, f = MS.mesh_zup(scan)                                          # sensor geometry (z-up metres)
        self.geom_mesh = Meshes(verts=[torch.as_tensor(MS.zup_m_to_rt(v), dtype=torch.float32, device=dev)],
                                faces=[torch.as_tensor(f, dtype=torch.int64, device=dev)])   # full sensor mesh (guard G2)
        cen = v[f].mean(1)
        disp = np.flatnonzero((cen[:, 0] >= self.box_m[0, 0]) & (cen[:, 0] <= self.box_m[1, 0]) & (cen[:, 1] >= self.box_m[0, 1])
                              & (cen[:, 1] <= self.box_m[1, 1]) & (cen[:, 2] < self.floor + self.cut) & (cen[:, 2] > self.floor - 0.5))
        obj = glob.glob(os.path.join(MS.MP, scan, "matterport_mesh", "*", "*.obj"))
        assert len(obj) == 1, obj
        verts, faces, aux = load_obj(obj[0], load_textures=False)
        names = []                                                        # usemtl names in first-appearance order
        with open(obj[0]) as fh:
            for line in fh:
                if line.startswith("usemtl"):
                    nm = line.split()[1]
                    if nm not in names:
                        names.append(nm)
        tri_o = verts.numpy().astype(np.float64)[faces.verts_idx.numpy()]
        self._tex = {"obj": obj[0], "faces": faces, "aux": aux, "names": names, "tri_o": tri_o, "tree": cKDTree(tri_o.mean(1)),
                     "v": v, "f": f, "make_material_atlas": make_material_atlas, "TexturesAtlas": TexturesAtlas, "Meshes": Meshes}
        self.displayed = np.zeros(len(f), bool)
        self.displayed[disp] = True
        self.mesh, tinfo = self.textured_subset(disp)
        self.info = {"mesh": obj[0], "n_faces_sensor": int(len(f)), "n_faces_display": int(len(disp)), "corner_maxabs_m": tinfo["corner_maxabs_m"],
                     "n_faces_resolved_by_knn": tinfo["n_faces_resolved_by_knn"], "ceiling_cut_m": self.cut, "floor_m": self.floor, "height_m": self.height,
                     "display_rule": "face centroid inside the level xy box, floor - 0.5 m < height < floor + min(2.0 m, 0.8 x level height)",
                     "atlas_R": ATLAS_R, "ambient": AMBIENT_IN}

    def textured_subset(self, idx):
        """Textured Meshes of the sensor faces idx (sorted indices into the sensor face array; vertices re-indexed, same float32
        runtime coordinates as the sensor), per-face R x R atlas from the OBJ's own UVs / material images."""
        X = self._tex
        v, f, faces, aux = X["v"], X["f"], X["faces"], X["aux"]
        tri_s = v[f[idx]]
        _, m = X["tree"].query(tri_s.mean(1))
        bad = np.flatnonzero(np.abs(tri_s - X["tri_o"][m]).max((1, 2)) > 1e-5)  # duplicate centroids in the OBJ
        if len(bad):
            _, cand = X["tree"].query(tri_s[bad].mean(1), k=32)
            err = np.abs(tri_s[bad][:, None] - X["tri_o"][cand]).max((2, 3))
            m[bad] = cand[np.arange(len(bad)), err.argmin(1)]
        corner = float(np.abs(tri_s - X["tri_o"][m]).max()) if len(idx) else 0.0
        if corner > 1e-5:
            raise SystemExit(f"STOP: textured OBJ faces do not match the sensor faces ({corner} m)")
        mt = torch.as_tensor(m, dtype=torch.int64)
        fuv = aux.verts_uvs[faces.textures_idx[mt]]
        if (fuv > 1).any() or (fuv < 0).any():                             # load_obj default texture_wrap = "repeat"
            fuv = fuv % 1
        # atlas on the CPU in chunks (as f6v2_prep.build_atlas): grid_sample on the GPU expands the texture per face (OOM)
        mi = faces.materials_idx[mt]
        atlas = torch.ones((len(idx), ATLAS_R, ATLAS_R, 3), dtype=torch.float32)     # faces without material -> white
        d = os.path.dirname(X["obj"])
        for k, nm in enumerate(X["names"]):
            sel = torch.nonzero(mi == k)[:, 0]
            if not len(sel):
                continue
            img = torch.from_numpy(np.asarray(Image.open(os.path.join(d, nm)).convert("RGB"))).float() / 255.0
            for c0 in range(0, len(sel), 200000):
                cs = sel[c0:c0 + 200000]
                atlas[cs] = X["make_material_atlas"](torch.flip(img, [0]), fuv[cs], ATLAS_R)
            del img
        atlas = atlas.to(self.dev)
        used, inv = np.unique(f[idx], return_inverse=True)
        mesh = X["Meshes"](verts=[torch.as_tensor(MS.zup_m_to_rt(v[used]), dtype=torch.float32, device=self.dev)],
                           faces=[torch.as_tensor(inv.reshape(-1, 3), dtype=torch.int64, device=self.dev)],
                           textures=X["TexturesAtlas"](atlas=[atlas]))
        return mesh, {"corner_maxabs_m": corner, "n_faces_resolved_by_knn": int(len(bad)), "n_faces": int(len(idx))}

    def framing(self, P, path):
        """P = candidate observed points on displayed faces (run_case)."""
        F = np.concatenate([P, path[-PATH_LOCAL:]])
        lo, hi = F.min(0), F.max(0)
        c, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        half[[0, 2]] = np.maximum(half[[0, 2]], 0.5 * MIN_EXTENT_M * MS.S_RT)
        return np.array([[c[0] + sx * half[0], c[1] + sy * half[1], c[2] + sz * half[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])

    def render(self, cam, H, W):
        from pytorch3d.renderer import AmbientLights, MeshRendererWithFragments, SoftPhongShader
        rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=max(200000, int(self.mesh.faces_packed().shape[0])))
        lights = AmbientLights(ambient_color=((AMBIENT_IN,) * 3,), device=self.dev)
        rnd = MeshRendererWithFragments(rasterizer=MeshRasterizer(cameras=cam, raster_settings=rs),
                                        shader=SoftPhongShader(device=self.dev, cameras=cam, lights=lights))
        with torch.no_grad():
            img, frag = rnd(self.mesh, cameras=cam, lights=lights)
        out = img[0, ..., :3].clamp(0, 1).cpu().numpy(), frag.zbuf[0, ..., 0].cpu().numpy(), (frag.pix_to_face[0, ..., 0] >= 0).cpu().numpy()
        del rnd, img, frag
        torch.cuda.empty_cache()
        return out


# ------------------------------------------------------------------------------------------------ guards
def g2_rerender(sc, rec, dev):
    cam = camera(rec["R"], rec["T"], dev, fov=SENSOR_FOV, zfar=SIM_ZFAR)
    rs = RasterizationSettings(image_size=SIM_HW, blur_radius=0.0, faces_per_pixel=1,
                               max_faces_per_bin=max(200000, int(sc.geom_mesh.faces_packed().shape[0])))
    with torch.no_grad():
        fr = MeshRasterizer(cameras=cam, raster_settings=rs)(sc.geom_mesh, cameras=cam)
        z, p2f = fr.zbuf[0, ..., 0].cpu().numpy(), fr.pix_to_face[0, ..., 0].cpu().numpy()
    del fr
    torch.cuda.empty_cache()
    m = z > -1
    ms = np.asarray(rec["mask"], bool)
    both = m & ms
    dz = np.abs(z[both] - np.asarray(rec["zbuf"])[both])
    g = {"mask_agreement": float((m == ms).mean()), "median_abs_dz": float(np.median(dz)) if both.any() else float("nan"),
         "p99_abs_dz": float(np.percentile(dz, 99)) if both.any() else float("nan"),
         "median_z": float(np.median(np.asarray(rec["zbuf"])[ms])) if ms.any() else float("nan")}
    g["ok"] = bool(g["mask_agreement"] >= 0.99 and g["median_abs_dz"] <= 0.01 * g["median_z"])
    return g, p2f


def displayed_points(sc, rec, p2f):
    """sample_points of a record whose source face (re-rendered pix_to_face at sample_pixel_flat; the simulator draws points and
    pixel indices with the same seeded randperm, so they correspond 1:1) is drawn in the panel (indoor: the ceiling cut)."""
    P = np.asarray(rec["sample_points"], np.float64)
    f = p2f.reshape(-1)[np.asarray(rec["sample_pixel_flat"])]
    keep = f >= 0
    if sc.displayed is not None:
        keep &= sc.displayed[np.clip(f, 0, None)]
    return P[keep], f[keep]


def g3_overlay(cam, zb, hit, P, H, W, r=G3_WIN):
    """Point on the rendered surface if some hit pixel of the (2r + 1)^2 window around its projection has |z_render - z_point| <= tol
    (the window absorbs surfaces seen edge-on, e.g. a wall the candidate faces seen from the side); otherwise occluded (render
    nearer), in front (render farther: would mean misalignment) or on background (no surface: would mean misalignment)."""
    s, z = screen(cam, P, H, W)
    x, y = np.floor(s[:, 0]).astype(int), np.floor(s[:, 1]).astype(int)
    inim = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z > 0)
    x, y, z = x[inim], y[inim], z[inim]
    pix = z * 2 * np.tan(np.radians(FOV_DEG) / 2) / H                 # world size of one pixel at the point's depth
    tol = 3.0 * pix + 0.002 * z
    on = np.zeros(len(z), bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yy, xx = np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)
            on |= hit[yy, xx] & (np.abs(zb[yy, xx] - z) <= tol)
    zr, hr = zb[y, x], hit[y, x]
    behind = ~on & hr & (z - zr > tol)
    front = ~on & hr & (zr - z > tol)
    bg = ~on & ~hr
    n = max(int(inim.sum()), 1)
    g = {"n_points": int(len(P)), "n_in_image": int(inim.sum()), "window_px_supersampled": 2 * r + 1, "on_surface": float(on.sum() / n),
         "occluded": float(behind.sum() / n), "in_front": float(front.sum() / n), "on_background": float(bg.sum() / n)}
    g["ok"] = bool(g["n_in_image"] > 0 and g["in_front"] + g["on_background"] <= 0.05)
    return g


# ------------------------------------------------------------------------------------------------ main
def cases_from_selection(domain, suffix="_maxp90"):
    p = FS.MAN + f"fig4_selection_{domain}{suffix}.csv"
    rows = [r for r in csv.DictReader(open(p)) if r["row_type"] == "state" and r["selected_as"]]
    rows.sort(key=lambda r: r["selected_as"])
    assert len(rows) == 2, rows
    return [{"domain": domain, "group": r["scene"], "start": int(r["start"]), "t": int(r["t"]), "case": r["case"], "pick": int(r["pick"]),
             "selected_as": r["selected_as"], "selection_csv": rel(p)} for r in rows]


def run_case(d, out, dev, scenes):
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    recs = [np.load(FS.svc_path(d, i)) for i in range(d["t"] + 2)]
    cur, nxt = recs[d["t"]], recs[d["t"] + 1]
    pick = d.get("pick")
    if pick is None:                                                  # --state: recover the pick from the executed pose
        pick = int(np.flatnonzero((cur["legal_idx"] == nxt["pose_idx"][None]).all(1))[0])
    g1 = {"R_eq_legal_R_pick": bool(np.array_equal(nxt["R"], cur["legal_R"][pick])), "T_eq_legal_T_pick": bool(np.array_equal(nxt["T"], cur["legal_T"][pick])),
          "pose_idx_eq_legal_idx_pick": bool(np.array_equal(nxt["pose_idx"], cur["legal_idx"][pick]))}
    if not all(g1.values()):
        raise SystemExit(f"STOP G1 {d['case']}: {g1}")
    key = d["group"]
    if key not in scenes:
        scenes.clear()
        torch.cuda.empty_cache()
        scenes[key] = Outdoor(key, dev) if d["domain"] == "outdoor" else Indoor(key, dev)
    sc = scenes[key]
    g2, p2f_n = g2_rerender(sc, nxt, dev)
    if not g2["ok"]:
        raise SystemExit(f"STOP G2 {d['case']}: {g2}")
    g2c, p2f_c = g2_rerender(sc, cur, dev)                             # current view t (only for its source faces; reported)
    obs_n, f_n = displayed_points(sc, nxt, p2f_n)
    obs_c, f_c = displayed_points(sc, cur, p2f_c)
    path = np.stack([np.asarray(r["cam_center"], np.float64) for r in recs[:d["t"] + 1]])
    c_next = np.asarray(nxt["cam_center"], np.float64)
    e, az = eye_dir(nxt["R"], d["domain"])
    F0 = np.concatenate([sc.framing(obs_n, path), path[-1:] if d["domain"] == "outdoor" else path[-PATH_LOCAL:], c_next[None]])
    hext = float(max(np.ptp(F0[:, 0]), np.ptp(F0[:, 2])))
    fsize = FRUSTUM_FRAC[d["domain"]] * hext
    Fr = frustum_world(nxt["R"], nxt["T"], fsize)
    target, dist = fit_view(np.concatenate([F0, Fr]), e)
    eye = target + dist * e
    Rv, Tv = look_at(eye, target)
    H = int(round(OUT_W / ASPECT))
    HS, WS = SS * H, SS * OUT_W
    cam = camera(Rv, Tv, dev, zfar=dist + 4.0 * float(np.linalg.norm(np.ptp(F0, 0))), znear=max(0.05 * dist, 0.5))
    rgb, zb, hit = sc.render(cam, HS, WS)
    # G3 on the points whose source face is not seen edge-on by the overview (|cos(normal, ray)| >= EDGE_COS): sliver faces of
    # edge-on walls are not rasterised where their points project, which is not a misalignment
    Pg, Fg = np.concatenate([obs_c, obs_n]), np.concatenate([f_c, f_n])
    nrm = sc.geom_mesh.faces_normals_packed()[torch.as_tensor(Fg, device=dev)].double().cpu().numpy()
    ray = Pg - eye[None]
    cosv = np.abs((nrm * ray).sum(1)) / (np.linalg.norm(nrm, axis=1) * np.linalg.norm(ray, axis=1) + 1e-12)
    g3 = g3_overlay(cam, zb, hit, Pg[cosv >= EDGE_COS], HS, WS)
    g3.update(n_points_displayed_t=int(len(obs_c)), n_points_displayed_t1=int(len(obs_n)), n_points_t=int(len(cur["sample_points"])),
              n_points_t1=int(len(nxt["sample_points"])), n_excluded_edge_on=int((cosv < EDGE_COS).sum()), edge_cos=EDGE_COS)
    if not g3["ok"]:
        raise SystemExit(f"STOP G3 {d['case']}: {g3}")
    # downsample the supersampled render (box filter of SS x SS) -> stored image; overlay coordinates in stored pixels
    img = rgb.reshape(H, SS, OUT_W, SS, 3).mean((1, 3))
    cov = hit.reshape(H, SS, OUT_W, SS).mean((1, 3))
    img = img * cov[..., None] + (1.0 - cov[..., None])                # background white
    img8 = (img * 255).round().astype(np.uint8)
    sp, zp = screen(cam, path, HS, WS)
    sc_, _ = screen(cam, c_next[None], HS, WS)
    sf, zf = screen(cam, Fr, HS, WS)
    so, _ = screen(cam, obs_n, HS, WS)
    to = lambda s: s / SS  # noqa: E731   PyTorch3D screen = pixel-corner convention (pixel j spans [j, j + 1)), box filter
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    meta = {"case": d["case"], "domain": d["domain"], "scene": key, "start": d["start"], "t": d["t"], "pick": pick,
            "selected_as": d.get("selected_as", ""), "selection_csv": d.get("selection_csv", ""),
            "svc_dir": rel(os.path.dirname(FS.svc_path(d, 0))), "svc_records": f"t0..t{d['t'] + 1} (path 0..t, candidate = t{d['t'] + 1})",
            "view": {"rule": f"eye behind the candidate (azimuth of -forward + {AZ_OFFSET:.0f} deg), elevation {ELEV[d['domain']]:.0f} deg, "
                             f"perspective fov {FOV_DEG:.0f} deg, framing fit {FIT}", "azimuth_deg": az, "elevation_deg": ELEV[d["domain"]],
                     "fov_deg": FOV_DEG, "eye": eye.tolist(), "target": target.tolist(), "distance": dist, "R": Rv.tolist(), "T": Tv.tolist(),
                     "framing": "mesh content inside the ROI box + camera at t + frustum" if d["domain"] == "outdoor" else
                                f"candidate observed points + last {PATH_LOCAL} path positions + frustum (>= {MIN_EXTENT_M} m)"},
            "image_hw": [H, OUT_W], "render_hw": [HS, WS], "supersampling": SS, "frustum_size_world": fsize,
            "frustum_size_rule": f"{FRUSTUM_FRAC[d['domain']]} x larger horizontal extent of the framing set", "scene_info": sc.info,
            "guards": {"G1_candidate_pose": g1, "G2_rerender_vs_svc_t1_zbuf": g2, "G2_rerender_vs_svc_t_zbuf_reported": g2c,
                       "G3_observed_points_on_render": g3},
            "gpu_peak_allocated_gb": peak, "wall_s": time.time() - t0, "cuda_device": torch.cuda.get_device_name(dev),
            "host": os.uname()[1], "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(out + f"{d['case']}.npz", meta_json=json.dumps(meta, sort_keys=True), rgb=img8, coverage=cov.astype(np.float32),
                        path_world=path, path_uv=to(sp), path_z=zp, cand_center_world=c_next, cand_center_uv=to(sc_[0]),
                        frustum_world=Fr, frustum_uv=to(sf), frustum_z=zf, cand_R=np.asarray(nxt["R"]), cand_T=np.asarray(nxt["T"]),
                        view_R=Rv, view_T=Tv)
    json.dump(meta, open(out + f"{d['case']}.json", "w"), indent=1, sort_keys=True)
    # QA image (not used by the figure): observed points of the candidate (red), frustum (orange), path (blue)
    qa = Image.fromarray(img8).convert("RGB")
    dr = ImageDraw.Draw(qa)
    for u, v in to(so)[::7]:
        dr.point((float(u), float(v)), fill=C_OBS)
    pu = to(sp)
    dr.line([tuple(p) for p in pu], fill=C_PATH, width=2)
    fu = to(sf)
    for j in range(1, 5):
        dr.line([tuple(fu[0]), tuple(fu[j])], fill=C_CAND, width=2)
        dr.line([tuple(fu[j]), tuple(fu[j % 4 + 1])], fill=C_CAND, width=2)
    qa.save(out + f"{d['case']}_qa.png")
    print(f"{d['case']:34s} G1 ok | G2 mask {g2['mask_agreement']:.4f} med|dz| {g2['median_abs_dz']:.4f} (z {g2['median_z']:.1f}) | "
          f"G3 on {g3['on_surface']:.3f} occl {g3['occluded']:.3f} front {g3['in_front']:.3f} bg {g3['on_background']:.3f} | "
          f"az {az:.1f} dist {dist:.1f} frustum {fsize:.1f} | peak {peak:.2f} GB | {time.time() - t0:.0f}s", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["outdoor", "indoor"], default="outdoor")
    ap.add_argument("--state", nargs=3, default=None, metavar=("GROUP", "START", "T"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    out = a.out.rstrip("/") + "/"
    dev = torch.device("cuda", 0)
    total = torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, CAP_GB / total), dev)
    if a.state:
        g, k, t = a.state[0], int(a.state[1]), int(a.state[2])
        tag = f"outdoor_{g}_s{k}_t{t}" if a.domain == "outdoor" else f"indoor_{g}_S{k}_t{t}"
        cases = [{"domain": a.domain, "group": g, "start": k, "t": t, "case": tag}]
    else:
        cases = cases_from_selection(a.domain)
    scenes = {}
    for d in cases:
        run_case(d, out, dev, scenes)
    print("wrote", rel(out))


if __name__ == "__main__":
    main()

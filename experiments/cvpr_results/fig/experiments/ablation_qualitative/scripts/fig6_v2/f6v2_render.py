"""EXP9 Fig. 6 v2 (coloured) -- textured renders + figure assembly (magician env, PyTorch3D; ONE GPU: gpu115 physical GPU 1).
Usage:  CUDA_VISIBLE_DEVICES=1 $PY -I -B f6v2_render.py [--only CASE ...] [--no-figure]

Inputs: work_dirs/.../fig6_v2/mesh/<case>.npz + <case>_prep.json (f6v2_prep.py: GT surface domain D of the real textured mesh,
alignment checks), work_dirs/.../fig6_v2/<case>.npz (validated per-GT-point masks after step 20, f6v2_masks.py).
Mesh drawn = the real textured mesh restricted to D, unmodified:
  outdoor  Macarons++ OBJ x 10 with its single texture (TexturesUV; the inputs of MAGICIAN load_scene / load_objs_as_meshes)
  indoor   matterport_mesh faces of D below the ceiling cut, per-face texture atlas (PyTorch3D make_material_atlas)
Rows (one column per case, frozen order of manifests/fig6_v2_selection.csv), one camera per column:
  GT                  nearest surface of D at every pixel (layer 0)
  MAGICIAN @ step 20  per pixel, the nearest surface point x of D (over K_LAYERS depth layers) that MAGICIAN observed:
                      x is observed iff mask_mag[g(x)] and |x - g(x)| <= tau, g(x) = nearest GT point (cKDTree), tau = 2 eps;
                      unobserved surface is removed (it neither shows nor occludes); white if no layer qualifies
  Ours @ step 20      the same rule with mask_ours
  (= the per-face transfer 'face kept iff its nearest GT point is observed' in the limit of infinitely small faces; no geometry
  is changed, no prediction / reconstruction network is involved anywhere.)
Colour = the texel of the real mesh (PyTorch3D sample_textures on the selected layer); no lighting, no contrast step (the
simulator's torchvision adjust_contrast blends with the image mean and would differ between rows); background white.
Per column ONE orthographic camera (FoVOrthographicCameras), crop, image size and colour rule for its three rows:
  view   elevation fixed per domain (outdoor ELEV_OUT, indoor ELEV_IN with back-face culling = 'dollhouse' view, walls facing
         away from the camera are not drawn; same for all rows); azimuth = argmax over {0, 45, ..., 315} deg (about the runtime
         y axis) of the GT-render pixels whose surface point is observed by MAGICIAN OR Ours (method-symmetric, rule of v1),
         each candidate probed at its natural aspect with the same pixel budget PROBE_AREA; ties -> smallest azimuth.
  crop   projected bounding box of all drawn faces of D (the GT row content) + MARGIN; the column's panel aspect is the natural
         aspect of that box (clamped to [ASPECT_MIN, ASPECT_MAX]); all panels share one height, column widths follow the aspects
         and fill the 7.0 in figure width (so each scene fills its panels).
Rendering at SS x the output resolution in TILE x TILE tiles (exact orthographic sub-windows of the column camera),
box-downsampled to DPI (anti-aliasing).  The PDF embeds every panel at DPI (>= 300)
with interpolation 'none'; text is vector (Type 42).
Outputs (DRAFT): raw/fig6_v2_draft/fig6_step20_surface_coverage.{pdf,png}, panels/<case>__<row>.png, checks/, case_manifest.csv,
render_params.json
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pytorch3d.renderer import (FoVOrthographicCameras, MeshRasterizer, RasterizationSettings, TexturesAtlas,  # noqa: E402
                                TexturesUV, look_at_view_transform)
from pytorch3d.renderer.mesh.rasterizer import Fragments  # noqa: E402
from pytorch3d.structures import Meshes  # noqa: E402

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
SEL = EXP9 + "manifests/fig6_v2_selection.csv"
WD = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v2/"
OUT = EXP9 + "raw/fig6_v2_draft/"
rel = lambda p: p.replace(REPO, "")  # noqa: E731

# ------------------------------------------------------------------------------------------------ fixed style / rule
DPI, SS = 400, 3                         # embedded panel resolution (dpi) and render supersampling factor
K_LAYERS = 48                            # depth layers per pixel searched for the nearest observed surface
FIG_W = 7.0                              # CVPR figure* width (in)
L_IN, R_IN, T_IN, B_IN = 0.16, 0.005, 0.17, 0.01
WGAP, HGAP, GROUP_GAP = 0.03, 0.03, 0.06
ASPECT_MIN, ASPECT_MAX = 0.50, 1.40      # clamp of a column's panel aspect (height / width)
PROBE_AREA = 160 * 128                   # azimuth probe: same pixel budget for every candidate view
MARGIN = 0.02                            # crop margin (fraction of the projected extent)
ELEV_OUT, ELEV_IN = 35.0, 60.0
AZ_CANDS = tuple(range(0, 360, 45))
AZ_SCORE = "union_observed_px"           # azimuth criterion (see docstring)
CULL = {"outdoor": False, "indoor": True}
FS = 7.0                                 # font size (pt) of titles and row labels
ROWS = (("gt", "GT"), ("mag", "MAGICIAN @ step 20"), ("ours", "Ours @ step 20"))
NAMES = {"pisa": "Pisa Cathedral", "colosseum": "Colosseum", "redeemer": "Christ the Redeemer"}
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 f6v2_render.py"}, "png": {"Software": "EXP9 f6v2_render.py"}}
MAX_GPU_GB = 10.0
TILE = 128                               # rasterise in TILE x TILE render-pixel tiles (exact orthographic sub-windows): in a large
                                         # frame PyTorch3D's barycentrics (edge / (area + 1e-8) in NDC) sum to < 1 for faces small in
                                         # NDC, biasing their depth towards the camera -> wrong winner on ~2 % of colosseum pixels
                                         # (tile hits exact to 1e-4 px, full-frame hits off by 0.05-0.17 px); small tiles enlarge NDC
                                         # (checked: TILE vs TILE/2) and bound GPU memory
KD_WORKERS = 8

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": FS, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "axes.linewidth": 0.0})


def case_name(r):
    return f"outdoor_{r['scene']}_s{r['start']}" if r["domain"] == "outdoor" else f"indoor_{r['scene']}_S{r['start']}"


def title_of(r):
    if r["domain"] == "outdoor":
        return NAMES[r["scene"]]
    scan, lv = r["scene"].rsplit("_L", 1)
    return f"MP3D {scan} (L{lv})"


# ------------------------------------------------------------------------------------------------ case data
class Case:
    def __init__(self, r, dev):
        self.r, self.name, self.domain, self.dev = r, case_name(r), r["domain"], dev
        m = np.load(WD + "mesh/" + self.name + ".npz")
        self.prep = json.load(open(WD + "mesh/" + self.name + "_prep.json"))
        self.z = np.load(WD + self.name + ".npz")
        self.tau = float(self.prep["tau"])
        self.G = self.z["gt_points"].astype(np.float64)
        self.tree = cKDTree(self.G)
        self.masks = {"mag": self.z["mask_mag"].astype(bool), "ours": self.z["mask_ours"].astype(bool)}
        if self.domain == "outdoor":
            V = torch.as_tensor(m["verts"], device=dev)
            Fd = torch.as_tensor(m["faces"], device=dev)
            img = np.array(Image.open(self.prep["texture"]).convert("RGB"))             # = PyTorch3D load_obj _read_image
            tex = TexturesUV(maps=[torch.from_numpy(img).to(dev).float().div_(255.0)], faces_uvs=[torch.as_tensor(m["faces_uvs"], device=dev)],
                             verts_uvs=[torch.as_tensor(m["verts_uvs"], device=dev)])
            self.mesh = Meshes(verts=[V], faces=[Fd], textures=tex)
        else:
            tri = torch.as_tensor(m["tri"], device=dev)
            n = len(tri)
            self.mesh = Meshes(verts=[tri.reshape(-1, 3)], faces=[torch.arange(3 * n, device=dev).reshape(n, 3)],
                               textures=TexturesAtlas(atlas=[torch.as_tensor(m["atlas"], device=dev).float().div_(255.0)]))
        self.fv = self.mesh.verts_packed()[self.mesh.faces_packed()]                    # (F, 3, 3) world corners of the drawn faces


def view_RT(center, az, el, dist, dev):
    a, b = np.radians(az), np.radians(el)
    e = np.array([np.cos(b) * np.sin(a), np.sin(b), np.cos(b) * np.cos(a)])        # scene -> viewer (v1 oblique_basis)
    R, T = look_at_view_transform(eye=(tuple(center + dist * e),), at=(tuple(center),), up=((0.0, 1.0, 0.0),), device=dev)
    return R, T


def fit_camera(P, center, az, el, w_px, h_px, dev):
    """Orthographic camera; crop = projected bbox of the points P (+ MARGIN), centred, square pixels."""
    diag = float((P.max(0).values - P.min(0).values).norm())
    dist = 2.0 * diag + 1.0
    R, T = view_RT(center, az, el, dist, dev)
    Xv = P @ R[0] + T[0]                                                          # PyTorch3D world -> view (row vectors)
    lo, hi = Xv.min(0).values.double().cpu().numpy(), Xv.max(0).values.double().cpu().numpy()
    ext = hi - lo
    s = max(ext[0] / w_px, ext[1] / h_px) * (1.0 + 2.0 * MARGIN)                  # world units per output pixel
    mid = 0.5 * (lo + hi)
    half = 0.5 * s * min(w_px, h_px)                                              # NDC [-1, 1] spans the shorter side
    cam = FoVOrthographicCameras(R=R, T=T, znear=max(1e-3, float(lo[2]) - 1.0), zfar=float(hi[2]) + 1.0,
                                 min_x=float(mid[0] - half), max_x=float(mid[0] + half),
                                 min_y=float(mid[1] - half), max_y=float(mid[1] + half), device=dev)
    cam.win = {"R": R, "T": T, "mid": mid, "s": s, "znear": max(1e-3, float(lo[2]) - 1.0), "zfar": float(hi[2]) + 1.0}
    return cam, {"azimuth_deg": float(az), "elevation_deg": float(el), "eye_distance": dist, "look_at": [float(c) for c in center],
                 "world_units_per_output_px": float(s), "ortho_min_x": float(mid[0] - half), "ortho_max_x": float(mid[0] + half),
                 "ortho_min_y": float(mid[1] - half), "ortho_max_y": float(mid[1] + half), "znear": max(1e-3, float(lo[2]) - 1.0),
                 "zfar": float(hi[2]) + 1.0, "R": R[0].cpu().numpy().tolist(), "T": T[0].cpu().numpy().tolist()}


def tile_camera(cam, W, H, x0, y0, tw, th, dev):
    """Orthographic camera of the pixel window [x0, x0 + tw) x [y0, y0 + th) of the W x H frame of cam (same R, T and scale)."""
    w = cam.win
    cx = w["mid"][0] + w["s"] * (0.5 * W - (x0 + 0.5 * tw))                   # PyTorch3D: column 0 = max view x (+X left)
    cy = w["mid"][1] + w["s"] * (0.5 * H - (y0 + 0.5 * th))                   # row 0 = max view y (+Y up)
    half = 0.5 * w["s"] * min(tw, th)                                           # NDC [-1, 1] spans the shorter side
    return FoVOrthographicCameras(R=w["R"], T=w["T"], znear=w["znear"], zfar=w["zfar"], min_x=float(cx - half), max_x=float(cx + half),
                                  min_y=float(cy - half), max_y=float(cy + half), device=dev)


def tiles(W, H, t):
    return [(x0, y0, min(t, W - x0), min(t, H - y0)) for y0 in range(0, H, t) for x0 in range(0, W, t)]


def tiled_plain(mesh, cam, W, H, cull, t, dev):
    """1-layer render stitched from t x t tiles: pix_to_face, zbuf (full frame)."""
    p2f = torch.full((H, W), -1, dtype=torch.int64, device=dev)
    zb = torch.full((H, W), -1.0, device=dev)
    for x0, y0, tw, th in tiles(W, H, t):
        f = rasterize(mesh, tile_camera(cam, W, H, x0, y0, tw, th, dev), th, tw, cull, 1)
        p2f[y0:y0 + th, x0:x0 + tw] = f.pix_to_face[0, ..., 0]
        zb[y0:y0 + th, x0:x0 + tw] = f.zbuf[0, ..., 0]
    return p2f, zb


def rasterize(mesh, cam, H, W, cull, K):
    F = int(mesh.num_faces_per_mesh()[0])
    rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=K, bin_size=128,
                               max_faces_per_bin=max(10000, min(F, 2_000_000)), cull_backfaces=cull, perspective_correct=False)
    with torch.no_grad():
        return MeshRasterizer(cameras=cam, raster_settings=rs)(mesh)


def layer_keep(case, frag):
    """Per pixel and layer: is the layer's surface point observed by each method (rule in the module docstring)?"""
    p2f = frag.pix_to_face[0]                                                     # (H, W, K)
    valid = p2f >= 0
    fi, bc = p2f[valid], frag.bary_coords[0][valid]
    xs = []
    for c0 in range(0, len(fi), 4_000_000):                                       # chunked: bounded GPU memory
        b = bc[c0:c0 + 4_000_000].clamp(min=0)
        b = b / b.sum(-1, keepdim=True).clamp(min=1e-12)
        xs.append((b[..., None] * case.fv[fi[c0:c0 + 4_000_000]]).sum(-2).double().cpu().numpy())
    x = np.concatenate(xs) if xs else np.zeros((0, 3))                            # surface points (world, runtime units)
    del fi, bc
    d, g = case.tree.query(x, k=1, workers=KD_WORKERS)
    within = d <= case.tau
    keep = {}
    for m, mk in case.masks.items():
        km = torch.zeros(valid.shape, dtype=torch.bool, device=valid.device)
        km[valid] = torch.as_tensor(mk[g] & within, device=valid.device)
        keep[m] = km
    keep["gt"] = valid.clone()
    return keep, valid, {"n_layer_points": int(len(x)), "n_beyond_tau": int((~within).sum())}


def select_layer(frag, keep):
    """First (nearest) layer whose surface point is kept; -1 if none.  Returns a single-layer Fragments + hit mask."""
    K = keep.shape[-1]
    idx = torch.arange(K, device=keep.device).expand_as(keep)
    first = torch.where(keep, idx, torch.full_like(idx, K)).min(-1).values         # (H, W)
    hit = first < K
    f = first.clamp(max=K - 1)[None, ..., None]
    p2f = torch.where(hit[None, ..., None], frag.pix_to_face.gather(-1, f), torch.full_like(f, -1))
    bary = frag.bary_coords.gather(-2, f[..., None].expand(-1, -1, -1, -1, 3))
    zb = frag.zbuf.gather(-1, f)
    return Fragments(pix_to_face=p2f, zbuf=zb, bary_coords=bary, dists=zb.clone()), hit, first


def colour(mesh, frag1, hit):
    with torch.no_grad():
        tex = mesh.sample_textures(frag1)[0, ..., 0, :3].clamp(0, 1)              # PyTorch3D texel sampling, one layer
    return torch.where(hit[..., None], tex, torch.ones_like(tex))


def downsample(img, ss):
    H, W = img.shape[0] // ss, img.shape[1] // ss
    return img[:H * ss, :W * ss].reshape(H, ss, W, ss, 3).mean((1, 3))


# ------------------------------------------------------------------------------------------------ per column
def natural_aspect(P, center, az, el, dev):
    """Height / width of the projected bbox of P for this view (clamped)."""
    R, T = view_RT(center, az, el, 1.0, dev)
    Xv = P @ R[0] + T[0]
    ext = (Xv.max(0).values - Xv.min(0).values).double().cpu().numpy()
    return float(np.clip(ext[1] / ext[0], ASPECT_MIN, ASPECT_MAX)), float(ext[1] / ext[0])


def choose_view(case, P, center):
    """Azimuth (method-symmetric rule of v1): most GT-render pixels whose surface point is observed by MAGICIAN or Ours; every
    candidate rendered at its natural aspect with the same pixel budget."""
    el = ELEV_OUT if case.domain == "outdoor" else ELEV_IN
    scores = {}
    for az in AZ_CANDS:
        asp, _ = natural_aspect(P, center, az, el, case.dev)
        wp = int(round(np.sqrt(PROBE_AREA / asp)))
        hp = int(round(wp * asp))
        cam, _ = fit_camera(P, center, az, el, wp, hp, case.dev)
        frag = rasterize(case.mesh, cam, hp, wp, CULL[case.domain], 1)
        keep, valid, _ = layer_keep(case, frag)
        scores[az] = {"union_observed_px": int((keep["mag"] | keep["ours"])[..., 0].sum()), "gt_fill_px": int(valid[..., 0].sum()),
                      "probe_px": [wp, hp]}
    best = max(AZ_CANDS, key=lambda a: (scores[a][AZ_SCORE], -a))
    asp, asp_raw = natural_aspect(P, center, best, el, case.dev)
    return {"center": center, "az": best, "el": el, "scores": scores, "aspect": asp, "aspect_unclamped": asp_raw}


def overlay_check(case, cam, zbuf, img_gt, H, W):
    """Alignment check: ~2000 GT points (every k-th) projected; 'visible' if the view depth matches the GT z-buffer (layer 0)
    within eps; visible points drawn as red dots on the GT render (checks/<case>__gt_points_overlay.png)."""
    G = case.G[::max(1, len(case.G) // 2000)]
    if case.domain == "indoor":                                                   # only points of the drawn (below-cut) part
        s_rt = float(case.z["s_rt"])
        G = G[(G[:, 1] / s_rt - float(case.z["floor_m"])) < case.prep["display_cut_m"]]
    p = torch.as_tensor(G, dtype=torch.float32, device=case.dev)
    zv = cam.get_world_to_view_transform().transform_points(p)[:, 2]
    sc = cam.transform_points_screen(p, image_size=((H, W),))
    u, v = sc[:, 0].floor().long(), sc[:, 1].floor().long()
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zb = zbuf[v.clamp(0, H - 1), u.clamp(0, W - 1)]
    vis = inside & (zb > -1) & ((zv - zb).abs() < float(case.z["eps"]))
    rgb = (img_gt.clamp(0, 1) * 255).round().byte().cpu().numpy().copy()
    for uu, vv in zip(u[vis].cpu().numpy(), v[vis].cpu().numpy()):
        rgb[max(0, vv - 3):vv + 4, max(0, uu - 3):uu + 4] = (230, 20, 20)
    os.makedirs(OUT + "checks", exist_ok=True)
    Image.fromarray(rgb).resize((W // 2, H // 2), Image.BILINEAR).save(OUT + f"checks/{case.name}__gt_points_overlay.png")
    return {"n_points_tested": int(len(p)), "n_projected_inside": int(inside.sum()), "n_depth_match_eps": int(vis.sum()),
            "depth_match_share_of_inside": float(vis.sum() / max(1, int(inside.sum())))}


def plan_column(r, dev):
    """Pass 1: view (azimuth rule) and natural panel aspect of a column."""
    case = Case(r, dev)
    P = case.fv.reshape(-1, 3)
    center = (0.5 * (P.min(0).values + P.max(0).values)).double().cpu().numpy()
    view = choose_view(case, P, center)
    del case
    torch.cuda.empty_cache()
    return view


def render_column(r, dev, w_px, h_px, view):
    """Pass 2: the three rows of a column at the final panel size, one camera."""
    t0 = time.time()
    case = Case(r, dev)
    P = case.fv.reshape(-1, 3)
    center, az, el, scores = view["center"], view["az"], view["el"], view["scores"]
    H, W = h_px * SS, w_px * SS
    cam, camp = fit_camera(P, center, az, el, W, H, dev)
    sc = cam.transform_points_screen(P, image_size=((H, W),))[:, :2]
    bb = [float(sc[:, 0].min()), float(sc[:, 0].max()), float(sc[:, 1].min()), float(sc[:, 1].max())]
    assert bb[0] >= -1 and bb[1] <= W + 1 and bb[2] >= -1 and bb[3] <= H + 1, ("crop", bb, W, H)
    # tile sanity: every tile camera reproduces the full-frame projection shifted by (x0, y0)
    smp = P[::max(1, len(P) // 2000)]
    sf = cam.transform_points_screen(smp, image_size=((H, W),))[:, :2]
    tile_err = 0.0
    for x0, y0, tw, th in tiles(W, H, TILE)[::7]:
        st = tile_camera(cam, W, H, x0, y0, tw, th, dev).transform_points_screen(smp, image_size=((th, tw),))[:, :2]
        tile_err = max(tile_err, float((st + torch.tensor([float(x0), float(y0)], device=dev) - sf).abs().max()))
    assert tile_err < 0.05, ("tile camera offset", tile_err)
    # reference 1-layer renders stitched from TILE and TILE/2 tiles (convergence of the tiling)
    ref_p2f, ref_zb = tiled_plain(case.mesh, cam, W, H, CULL[case.domain], TILE, dev)
    half_p2f, _ = tiled_plain(case.mesh, cam, W, H, CULL[case.domain], TILE // 2, dev)
    camp["tiling_check"] = {"tile_px": TILE, "max_tile_projection_offset_px": tile_err,
                            "share_px_other_face_tile_vs_half_tile": float((half_p2f != ref_p2f).float().mean())}
    del half_p2f
    acc = {row: torch.ones((H, W, 3), dtype=torch.float32) for row, _ in ROWS}
    cnt = {row: {"hit": 0, "behind": 0, "sat_nokeep": 0} for row, _ in ROWS}
    gt_hit_n, sat_n, n_pts, n_beyond, p2f_diff = 0, 0, 0, 0, 0
    for x0, y0, tw, th in tiles(W, H, TILE):                                      # K-layer rasterisation per tile
        ct = tile_camera(cam, W, H, x0, y0, tw, th, dev)
        frag = rasterize(case.mesh, ct, th, tw, CULL[case.domain], K_LAYERS)
        keep, valid, kst = layer_keep(case, frag)
        n_pts += kst["n_layer_points"]
        n_beyond += kst["n_beyond_tau"]
        gt_hit = valid[..., 0]
        saturated = valid.all(-1)                                                 # all K layers filled: deeper surface unseen
        gt_hit_n += int(gt_hit.sum())
        sat_n += int(saturated.sum())
        p2f_diff += int((frag.pix_to_face[0, ..., 0] != ref_p2f[y0:y0 + th, x0:x0 + tw]).sum())
        for row, _ in ROWS:
            f1, hit, first = select_layer(frag, keep[row])
            acc[row][y0:y0 + th, x0:x0 + tw] = colour(case.mesh, f1, hit).cpu()
            cnt[row]["hit"] += int(hit.sum())
            cnt[row]["behind"] += int((hit & (first > 0)).sum())
            cnt[row]["sat_nokeep"] += int((saturated & ~hit).sum())
            del f1
        del frag, keep, valid
    camp["layer0_vs_plain_render"] = {"rule": "layer 0 of the K-layer tiles vs the 1-layer tiled render (same tiles)",
                                      "share_px_other_face": p2f_diff / (H * W)}
    camp["overlay_check"] = overlay_check(case, cam, ref_zb, acc["gt"].to(dev), H, W)
    torch.cuda.empty_cache()
    kst = {"n_layer_points": n_pts, "share_beyond_tau": n_beyond / max(1, n_pts)}
    imgs, stats = {}, {}
    for row, _ in ROWS:
        imgs[row] = downsample(acc[row].numpy().astype(np.float64), SS)
        stats[row] = {"pixel_share_of_gt_pixels": cnt[row]["hit"] / max(1, gt_hit_n), "pixel_share_of_panel": cnt[row]["hit"] / (H * W),
                      "share_hit_pixels_behind_removed_surface": cnt[row]["behind"] / max(1, cnt[row]["hit"]),
                      "share_gt_pixels_saturated_without_kept_layer": cnt[row]["sat_nokeep"] / max(1, gt_hit_n)}
    del acc, ref_p2f, ref_zb
    camp.update({"azimuth_scores": scores, "azimuth_rule_score": AZ_SCORE, "natural_aspect": view["aspect_unclamped"],
                 "panel_aspect": view["aspect"], "panel_px": [w_px, h_px], "render_px": [W, H], "supersampling": SS,
                 "k_layers": K_LAYERS, "bbox_screen_px": bb, "cull_backfaces": CULL[case.domain],
                 "projection": "orthographic (FoVOrthographicCameras)", "layer_points": kst,
                 "share_gt_pixels_all_k_layers_filled": sat_n / max(1, gt_hit_n)})
    torch.cuda.empty_cache()
    camp["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    camp["wall_s"] = time.time() - t0
    if camp["gpu_peak_gb"] > MAX_GPU_GB:
        raise SystemExit(f"STOP: GPU peak {camp['gpu_peak_gb']:.1f} GB > {MAX_GPU_GB} GB")
    os.makedirs(OUT + "checks", exist_ok=True)
    json.dump({"camera": camp, "rows": stats}, open(OUT + f"checks/{case.name}__render_stats.json", "w"), indent=1, default=float)
    prep = case.prep
    del case
    torch.cuda.empty_cache()
    return prep, imgs, camp, stats


# ------------------------------------------------------------------------------------------------ figure
def save_panel(img, path):
    Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).save(path, dpi=(DPI, DPI))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT + "panels", exist_ok=True)
    dev = torch.device("cuda")
    sel = list(csv.DictReader(open(SEL)))
    assert len(sel) == 5 and [x["domain"] for x in sel] == ["outdoor"] * 3 + ["indoor"] * 2
    todo = [r for r in sel if not a.only or case_name(r) in a.only]
    views = {case_name(r): plan_column(r, dev) for r in todo}                     # pass 1: views + natural aspects
    avail = FIG_W - L_IN - R_IN - 4 * WGAP - GROUP_GAP
    if len(todo) == 5:                                                            # common panel height, widths from aspects
        ph = avail / sum(1.0 / views[case_name(r)]["aspect"] for r in sel)
    else:                                                                         # preview of single columns
        ph = 1.15
    pws = {n: ph / v["aspect"] for n, v in views.items()}
    fig_h = T_IN + 3 * ph + 2 * HGAP + B_IN
    h_px = int(round(ph * DPI))
    print("layout: panel height", round(ph, 3), "in; widths", {n: round(w, 3) for n, w in pws.items()}, "; figure", FIG_W, "x", round(fig_h, 3), "in",
          flush=True)
    cols = {}
    for r in todo:
        name = case_name(r)
        torch.cuda.reset_peak_memory_stats()
        w_px = int(round(pws[name] * DPI))
        prep, imgs, camp, stats = render_column(r, dev, w_px, h_px, views[name])
        for row, img in imgs.items():
            save_panel(img, OUT + f"panels/{name}__{row}.png")
        cols[name] = (r, prep, imgs, camp, stats)
        print(f"{name:30s} az {camp['azimuth_deg']:.0f} el {camp['elevation_deg']:.0f} | px share of GT: MAG "
              f"{stats['mag']['pixel_share_of_gt_pixels']:.3f} Ours {stats['ours']['pixel_share_of_gt_pixels']:.3f} | K-saturated "
              f"{camp['share_gt_pixels_all_k_layers_filled']:.4f} | layer0==plain {camp['layer0_vs_plain_render']} | overlay "
              f"{camp['overlay_check']['depth_match_share_of_inside']:.3f} | GPU peak {camp['gpu_peak_gb']:.2f} GB | {camp['wall_s']:.0f}s",
              flush=True)
    if a.no_figure or len(cols) != 5:
        return
    fig = plt.figure(figsize=(FIG_W, fig_h))
    man = []
    params = {"dpi_embedded": DPI, "supersampling": SS, "k_layers": K_LAYERS, "panel_height_in": ph, "panel_width_in": pws,
              "figure_in": [FIG_W, fig_h], "colour": "raw texture colour (PyTorch3D texel), no lighting, no contrast step, white background",
              "rule": "pixel shows the nearest surface point x of D (over K layers) with mask_m[g(x)] and |x - g(x)| <= tau (rows 2-3); "
                      "GT row = layer 0",
              "elevation_deg": {"outdoor": ELEV_OUT, "indoor": ELEV_IN}, "azimuth_candidates_deg": list(AZ_CANDS),
              "azimuth_rule": "argmax #GT-render pixels whose surface point is observed by MAGICIAN or Ours; ties -> smallest azimuth",
              "crop_rule": f"projected bbox of all drawn faces of D + {MARGIN:.0%} margin, centred; panel aspect = natural aspect clamped to "
                           f"[{ASPECT_MIN}, {ASPECT_MAX}]; common panel height, column widths from the aspects",
              "cull_backfaces": CULL, "columns": {}}
    mrows = list(csv.DictReader(open(WD + "f6v2_masks_manifest.csv")))
    x0 = L_IN
    for c, r in enumerate(sel):
        name = case_name(r)
        _, prep, imgs, camp, stats = cols[name]
        pw = pws[name]
        if c > 0:
            x0 += WGAP + (GROUP_GAP if r["domain"] == "indoor" and sel[c - 1]["domain"] == "outdoor" else 0.0)
        for j, (row, rlab) in enumerate(ROWS):
            y0 = fig_h - T_IN - (j + 1) * ph - j * HGAP
            ax = fig.add_axes([x0 / FIG_W, y0 / fig_h, pw / FIG_W, ph / fig_h])
            ax.imshow(imgs[row], interpolation="none", aspect="auto")
            ax.set_axis_off()
            if j == 0:
                ax.set_title(title_of(r), fontsize=FS, pad=2.0)
            if c == 0:
                fig.text((L_IN - 0.055) / FIG_W, (y0 + 0.5 * ph) / fig_h, rlab, rotation=90, ha="center", va="center", fontsize=FS)
        x0 += pw
        params["columns"][name] = {"camera": camp, "rows": stats, "prep": prep, "panel_in": [pw, ph]}
        mm = {x["method"]: x for x in mrows if x["case"] == name}
        cam_s = json.dumps({k: camp[k] for k in ("azimuth_deg", "elevation_deg", "look_at", "world_units_per_output_px", "ortho_min_x",
                                                  "ortho_max_x", "ortho_min_y", "ortho_max_y", "panel_px", "render_px", "cull_backfaces",
                                                  "projection", "k_layers")})
        for row, rlab in ROWS:
            mr = {"gt": None, "mag": mm["MAGICIAN (MAG-B)"], "ours": mm["Ours (V3-T0 + D1)"]}[row]
            kept = prep.get(f"kept_{row}", {})
            man.append({
                "case": name, "scene": r["scene"], "start": r["start"], "domain": r["domain"], "split": r["split"], "row": rlab,
                "method": {"gt": "GT (all drawn faces of D)", "mag": "MAGICIAN (MAG-B)", "ours": "Ours (V3-T0 + D1)"}[row],
                "mask_source": "-" if mr is None else f"{mr['npz']} (record {mr['record']})",
                "mask_equality_check": "-" if mr is None else (
                    f"{mr['check_metric']}: recomputed {mr['recomputed_cov20']} == stored {mr['stored_check_cov20']}; curve C[0..20] "
                    f"max|d| {mr['curve_0_20_max_abs_diff']}, bitwise={mr['curve_0_20_bitwise_equal']}; v1 npz identical: "
                    f"{mr['v1_npz_bitwise_identical']}"),
                "cov20_not_shown_in_figure": "-" if mr is None else mr["official_cov20"],
                "transfer_rule": "-" if mr is None else prep["transfer_rule"] + f"; tau = {prep['tau']:.4g} runtime units (2 x eps)",
                "kept_area_share_of_drawn_D": "1" if row == "gt" else f"{kept['area_share_of_display']:.4f}",
                "kept_face_share_centroid_rule": "1" if row == "gt" else f"{kept['face_share_of_display_centroid_rule']:.4f}",
                "pixel_share_of_gt_pixels": f"{stats[row]['pixel_share_of_gt_pixels']:.4f}",
                "D_rule": prep["D_rule"] + (f"; drawn: {prep['display_rule']} (cut {prep['display_cut_m']:.2f} m)" if "display_rule" in prep else ""),
                "n_faces_D": prep["n_faces_D"], "n_faces_drawn": prep["n_faces_display"],
                "camera": cam_s, "mesh_obj": prep["mesh_obj"], "mesh_sha256": prep["mesh_sha256"],
                "texture": prep.get("texture", "matterport_mesh material images -> per-face atlas"),
                "mesh_npz": rel(WD + "mesh/" + name + ".npz"), "panel_png": rel(OUT + f"panels/{name}__{row}.png")})
    for ext in ("pdf", "png"):
        fig.savefig(OUT + f"fig6_step20_surface_coverage.{ext}", dpi=DPI, metadata=META[ext])
    plt.close(fig)
    with open(OUT + "case_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)
    json.dump(params, open(OUT + "render_params.json", "w"), indent=1, default=float)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

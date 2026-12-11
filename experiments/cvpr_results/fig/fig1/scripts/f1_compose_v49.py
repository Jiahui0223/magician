"""Fig. 1 teaser V4.9 (user, 2026-11-15) = V4.8 variant "ad" (A Alhambra v48a az 60 / el 25 / margin 0.9, B Dunnottar v48d) with
layout tweaks only: every scene name at the top-right corner of its own tile (same rule for all five: right edge 0.07 in left of
the tile's right seam at the label height, baseline 0.17 in below the tile's top edge), legend text "Surface first seen at step"
-> "Newly Covered Surfaces (Steps)", legend moved to the top-left of tile A (the top-right now holds the name). Renders, skins,
overlays and camera layers (tag v48) are the V4.8 ones.
V4.8 description:
Fig. 1 teaser V4.8 (user, 2026-11-15) = V4.7 with tiles A Alhambra and B Dunnottar re-framed so blue (surface first seen in
steps 0-20) is a smaller share of the view (user: Pantheon-like mix is fine; zoom Dunnottar towards the castle buildings). Views from
f1_view_search.py (exact first-seen shares on a grid of figure cameras), full renders v48_round3.sh / v48_dun.sh; cameras tag v48.
V4.7 description:
Fig. 1 teaser V4.7 (user, 2026-11-15) = V4.6 with tile B Dunnottar more top-down (el 28 still too flat): same azimuth 205,
distance and crop, higher elevation with the target moved towards the viewer so the low path along the cliff foot stays in frame
(v47_dun.sh: a el 36 / b el 42 / c el 48); cameras re-picked with the V4.5 rule, tag v47.
V4.6 description:
Fig. 1 teaser V4.6 (user, 2026-11-15) = V4.5 with tile B Dunnottar seen from a higher elevation (V4.5 view too flat; same azimuth
205, crop and distance as v43e, see v46_dun.sh); cameras of every tile re-picked with the V4.5 rule and rendered with tag v46.
--pick writes work_dirs/cvpr_results/figs/fig1/<tag>_cams.json (preview candidates do not overwrite each other).
V4.5 description:
Fig. 1 teaser V4.5 (user, 2026-11-15) = V4.4 with the camera steps re-picked by lens direction. The user asked about the green
cameras of Christ the Redeemer (step 49) and the Eiffel Tower (steps 35 / 39) that point their lens at the reader. Check: the camera
models are oriented correctly. Each model's +z (lens) = column 2 of the executed PyTorch3D R, and 100 % of that step's observed surface
points (svc sample_points) lie in front of the lens. Those cameras stand on the far side of the object and look back at it, i.e.
towards the reader, which reads as wrong on the page. V4.5 only changes WHICH executed steps get a camera model; it never rotates or
moves a model.
  face = lens direction . unit vector from the camera to the figure camera (+1 = lens at the reader, 0 = side-on, -1 = away);
  round 1 (one camera per first-seen colour bin, the bin with the fewest side-on candidates first): the candidate with the least
    excess max(face - max_face, 0), then the closest to the bin centre (as before);
  round 2 (second camera per bin): only candidates with face <= --max_face (default 0.3); a bin without such a candidate keeps one camera.
Everything else (renders, overlays, skins, occlusion, transparent page) = V4.4; cameras rendered with tag v45 (v45_cams.sh).
V4.4 description:
Fig. 1 teaser V4.4 (user, 2026-11-15) = V4.3t (transparent background) with two fixes:
  * camera snap on the step's OWN part of the curve (f1_render_left.sweep_path local snap; V4.3 snapped Alhambra step 33 onto the
    step-95 band where the path revisits the place);
  * occlusion: the path is 3D; curve samples behind the scene surface (zbuf test of f1_render_left, smooth_vis; flicker shorter than
    --occ_min_px removed) are drawn faded without halo, camera pixels behind the surface faded the same way (f1_render_cams --occlude).
V4.3 description:
Fig. 1 teaser V4.3 = V4.2 layout (f1_v42_layout) with
  * B Dunnottar re-framed: closer (--focus scene, margin 0.5), sea and distant land cropped (display only: f1_render_left --crop), so the
    castle headland stands against the page sky instead of the dark sea; its dark grass texture is lifted (gamma) before the skin tint;
  * E Redeemer re-framed on the statue itself (target shifted from the box centre to the statue), the whole statue with both arms in view;
  * every path drawn with the 'sweep' display curve (f1_render_left.sweep_path: wide arcs at corners, staircases -> smooth waves);
    A / C / D keep the V4.2 mesh renders (overlays recomputed with --reuse, tag v43), cameras re-picked on the new curves.
V4.2 description:
compact mosaic like V4b (the page is filled, no floating islands), five scenes in blue-dominant
views (most of the visible surface first seen within the first 20 steps), straight seams with a common slight slant (f1_v42_layout).
Each tile = real render of a Table 1 V3-T0-D1 episode at the tile's own aspect, 4-colour first-seen skin (v3.5 colours), path band in the
matched gradient (f1_palette), DSLR cameras at on-curve steps (round-robin per colour), light page-level sky gradient behind the meshes.
  --pick : choose the camera steps per tile -> work_dirs/cvpr_results/figs/fig1/v45_cams.json (then f1_render_cams --palette pal4 --const_screen --snap --occlude 0.32 --tag v45)
  default: compose. CPU only. Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<tag>.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_compose_v21 as C
import f1_palette as FP
import f1_v42_layout as L
from f1_compose_v34 import skin4
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgb
import matplotlib.patheffects as pe

C.TRAJ = FP.traj_cmap()
plt = C.plt
PAL4 = FP.pal4_rgb()
# slot: (left npz = camera + overlays, skin npz, label, gamma applied to the texture before the skin tint (1 = none))
TILES = {"A": ("alhambra_s1_v48a_az060", "alhambra_s1_V3-T0-D1_v48a", "Alhambra", 1.0),   # V4.9 = V4.8 "ad": az 60, el 25, margin 0.9
         "B": ("dunnottar_s2_v48d_az180", "dunnottar_s2_V3-T0-D1_v48d", "Dunnottar", 0.6),   # V4.8: az 180, el 25, margin 0.34, target castle / west cliff
         "C": ("pantheon_s1_v44_az315", "pantheon_s1_V3-T0-D1_v42", "Pantheon", 1.0),
         "D": ("eiffel_s2_v44_az045", "eiffel_s2_V3-T0-D1_v42", "Eiffel Tower", 1.0),
         "E": ("redeemer_s0_v44_az075", "redeemer_s0_V3-T0-D1_v43c", "Christ the Redeemer", 1.0)}


def set_tile(spec):
    """--tile B=dunnottar_s2_v43b_az225:dunnottar_s2_V3-T0-D1_v43b:0.7 (override one slot for variants)."""
    for item in spec or []:
        slot, rest = item.split("=")
        left, skin, gam = rest.split(":")
        TILES[slot] = (left, skin, TILES[slot][2], float(gam))
LT = dict(path_effects=[pe.withStroke(linewidth=0.8, foreground=(1, 1, 1, 0.85))])
EDGES, PURE = FP.EDGES, (10, 35.5, 60.5, 85.5)
CAM_TAG = "v48"
RUN = os.path.join(C.REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
EPI = os.path.join(C.REPO, "work_dirs", "cvpr_results", "table1", "episodes", "V3-T0-D1")


def lens(scene, k):
    """lens direction (column 2 of the PyTorch3D R = view +z) and centre of the executed poses t = 0..100, read from the same svc
    records as f1_render_left.trajectory (t = 100 from the legal set stored at t = 99)."""
    ep = json.load(open(os.path.join(EPI, f"{scene}_s{k}.json")))
    keys = [json.loads(x) if isinstance(x, str) else x for x in ep["executed_keys"]]
    F, Cs = [], []
    for t in range(100):
        z = np.load(os.path.join(RUN, "svc", f"V2M_{scene}_s{k}_r0", f"svc_{scene}_s{k}_t{t}.npz"))
        assert list(z["pose_idx"]) == list(keys[t]), (t, z["pose_idx"], keys[t])
        F.append(z["R"][:, 2]); Cs.append(z["cam_center"])
    j = [i for i, li in enumerate(z["legal_idx"]) if list(li) == list(keys[100])]
    assert len(j) == 1
    F.append(z["legal_R"][j[0]][:, 2]); Cs.append(z["legal_center"][j[0]])
    return np.array(F, np.float64), np.array(Cs, np.float64)


def clean_vis(xy, vis, min_px):
    """flip visibility runs shorter than min_px (screen arc length, render pixels), shortest first: no flicker where the band grazes a
    silhouette or thin structure."""
    v = np.asarray(vis, bool).copy()
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    while True:
        b = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1, len(v)]
        if len(b) <= 2:
            return v
        Lr = np.array([d[i1 - 1] - d[i0] for i0, i1 in zip(b[:-1], b[1:])])
        k = int(np.argmin(Lr))
        if Lr[k] >= min_px:
            return v
        v[b[k]:b[k + 1]] = ~v[b[k]]


def draw_band_occ(ax, xy, tt, vis, lw, occ_alpha, min_px):
    """V4.4: visible runs = the V4.2 band (shadow + white halo + colour); runs behind the scene surface = colour only, faded, no halo."""
    from matplotlib.collections import LineCollection
    v = clean_vis(xy, vis, min_px)
    sv = v[:-1] & v[1:]
    segs = np.stack([xy[:-1], xy[1:]], 1)
    cols = C.TRAJ(C.tc(0.5 * (tt[:-1] + tt[1:])))
    cols[:, 3] = occ_alpha
    if (~sv).any():
        ax.add_collection(LineCollection(segs[~sv], colors=cols[~sv], linewidths=lw * 0.9, capstyle="butt", joinstyle="round", zorder=3.2))
    b = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1, len(v)]
    for i0, i1 in zip(b[:-1], b[1:]):
        if v[i0] and i1 - i0 >= 2:
            C.draw_band(ax, xy[i0:i1], tt[i0:i1], lw=lw)
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return round(float(d[~sv].sum() / max(d.sum(), 1e-9)), 3)


def legend_box(a):
    return a.legend_x - 0.05, a.legend_y - 0.02, a.legend_w + 0.10, 0.52


def pick(a):
    out = {}
    lx, ly, lw, lh = legend_box(a)
    for s, (left, _, _, _) in TILES.items():
        z = np.load(os.path.join(C.W1, "left", left + ".npz"))
        m = json.loads(str(z["meta"]))
        H, W = m["size"]
        x0, y0, w, h = L.bbox(s)
        p = z["traj_xy"] / np.array([W, H]) * np.array([w, h]) + np.array([x0, y0])
        on = (z["curve_dev_steps"] <= a.max_dev) if "curve_dev_steps" in z else z["on_curve"]   # V4.3: near the curve (snapped at render)
        ok = on & z["traj_vis"] & L.inside(s, p, a.margin_seam)
        ok &= ~((p[:, 0] > lx) & (p[:, 0] < lx + lw) & (p[:, 1] > ly) & (p[:, 1] < ly + lh))
        ok &= z["traj_z"] >= a.min_depth * m["dist"]                     # V4.3: no camera close to the figure camera (oversized blocks)
        F, Cs = lens(m["scene"], m["start"])
        to = np.asarray(z["eye"])[None] - Cs
        face = (F * to / np.linalg.norm(to, axis=1, keepdims=True)).sum(1)   # V4.5: +1 = lens pointing at the reader
        ex = np.maximum(face - a.max_face, 0.0)
        cands = [sorted([t for t in range(e0, min(e1, 101)) if ok[t]], key=lambda t: (round(float(ex[t]), 6), abs(t - pc)))
                 for e0, e1, pc in zip(EDGES[:-1], EDGES[1:], PURE)]
        order = sorted(range(len(cands)), key=lambda i: sum(face[t] <= a.max_face for t in cands[i]))   # V4.5: scarcest bin first (stable)
        md = dict(x.split("=") for x in a.min_d_tile).get(s)
        md = float(md) if md is not None else a.min_d
        sel = []
        for rnd in range(2):
            for i in order:
                for t in cands[i]:
                    if rnd == 1 and face[t] > a.max_face:                  # V4.5: the second camera of a bin only if it does not face the reader
                        continue
                    if t not in sel and all(np.linalg.norm(p[t] - p[q]) >= md for q in sel):
                        sel.append(t)
                        break
        size = a.cam_ref * m["margin"] * m["rad"] / min(w, h)
        sel = sorted(sel)
        out[s] = {"left": left, "steps": sel, "size": round(size, 2), "face": [round(float(face[t]), 2) for t in sel], "min_d": md}
        print(s, left, "steps", sel, "face", out[s]["face"], "size", round(size, 2))
    json.dump(out, open(os.path.join(C.W1, f"{a.tag}_cams.json"), "w"), indent=1)


def tile(fig, s, a):
    left, skin, label, gam = TILES[s]
    z = np.load(os.path.join(C.W1, "left", left + ".npz"))
    sk = np.load(os.path.join(C.W1, "skin", skin + ".npz"))
    assert str(sk["left"]).split("_v4")[0] == left.split("_v4")[0], (left, str(sk["left"]))
    zl = json.loads(str(z["meta"]))
    if zl.get("reuse"):                                                  # overlays recomputed on an earlier render: skin of that render
        assert str(sk["left"]) == zl["reuse"], (str(sk["left"]), zl["reuse"])
    else:
        assert str(sk["left"]) == left, (str(sk["left"]), left)
    H, W = z["rgb"].shape[:2]
    x0, y0, w, h = L.bbox(s)
    ax = fig.add_axes([x0 / L.FIG_W, 1 - (y0 + h) / L.FIG_H, w / L.FIG_W, h / L.FIG_H])
    edges = np.array(EDGES)
    ss = int(sk["ss"])
    rgb = sk["rgb_ss"] if gam == 1.0 else (255 * (sk["rgb_ss"].astype(np.float32) / 255) ** gam).round().astype(np.uint8)
    img = C.down(skin4(rgb, sk["hit_ss"], sk["tfirst_ss"], sk["roi_ss"], edges), ss)
    al = sk["hit_ss"].astype(np.float32).reshape(img.shape[0], ss, img.shape[1], ss).mean((1, 3))[..., None]
    if a.bg == "transparent":                                          # user 2026-11-15: no sky tint, background = transparent (white page)
        rgb_ = np.clip((img - (1 - al)) / np.maximum(al, 1e-3), 0, 1)       # skin4 composites on white: un-premultiply the edge pixels
        img = np.concatenate([np.where(al > 1e-3, rgb_, 1.0), al], -1)
    else:
        top, bot = np.array(to_rgb(a.sky_top)), np.array(to_rgb(a.sky_bottom))
        fy = ((np.arange(img.shape[0]) / img.shape[0]) * h + y0) / L.FIG_H
        bg = (top[None] * (1 - fy[:, None]) + bot[None] * fy[:, None])[:, None, :]
        img = np.clip(img - (1 - al) * (1 - bg), 0, 1)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    occ = draw_band_occ(ax, z["smooth_xy"], z["smooth_t"], z["smooth_vis"], a.band_lw, a.occ_alpha, a.occ_min_px)
    cp = os.path.join(C.W1, "cams", f"{left}_main_{CAM_TAG}.npz")
    assert os.path.exists(cp), cp
    if os.path.exists(cp):
        ax.imshow(np.clip(np.load(cp)["rgba"], 0, 1), extent=(0, W, H, 0), interpolation="lanczos", zorder=6)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    clip = Polygon((L.region(s) - np.array([x0, y0])) / np.array([w, h]) * np.array([W, H]), closed=True, transform=ax.transData)
    for art in ax.get_children():
        if hasattr(art, "set_clip_path") and art is not ax.patch:
            art.set_clip_path(clip)
    curve = np.asarray(sk["curve"], np.float64)
    return {"left": left, "skin": skin, "gamma": gam, "path_hidden_share": occ, "bin_area_share": [round(float(curve[e0:e1].sum()), 3) for e0, e1 in zip(edges[:-1], edges[1:])],
            "curve_dev_grid_steps": {k: round(float(f(z["curve_dev_steps"])), 3) for k, f in (("median", np.median), ("p90", lambda x: np.percentile(x, 90)), ("max", np.max))} if "curve_dev_steps" in z else None}


def legend(fig, a):
    bx, by, bw = a.legend_x, a.legend_y, a.legend_w
    pb = C.ax_in(fig, bx, by + 0.10, bw, 0.032)
    pb.imshow(C.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto"); pb.axis("off")
    C.txt(fig, bx, by + 0.085, "Path, step 0", fontsize=4.8, color=C.INK, ha="left", va="bottom", zorder=20, **LT)
    C.txt(fig, bx + bw, by + 0.085, "100", fontsize=4.8, color=C.INK, ha="right", va="bottom", zorder=20, **LT)
    nb = len(EDGES) - 1
    yb = by + 0.29
    for i in range(nb):
        r_ = C.ax_in(fig, bx + i * bw / nb, yb, bw / nb, 0.05)
        r_.imshow(np.array(PAL4[i])[None, None], aspect="auto"); r_.set_xticks([]); r_.set_yticks([])
        for sp in r_.spines.values():
            sp.set_color("white"); sp.set_linewidth(0.5)
        C.txt(fig, bx + (i + 0.5) * bw / nb, yb + 0.068, f"{EDGES[i]}–{min(EDGES[i + 1] - 1, 100)}", fontsize=4.8, color=C.INK, ha="center", va="top", zorder=20, **LT)
    C.txt(fig, bx, yb - 0.02, "Newly Covered Surfaces (Steps)", fontsize=4.8, color=C.INK, ha="left", va="bottom", zorder=20, **LT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--min_d", type=float, default=0.22)
    ap.add_argument("--margin_seam", type=float, default=0.10)
    ap.add_argument("--min_depth", type=float, default=0.45, help="pick: camera view depth >= this x figure camera distance")
    ap.add_argument("--max_dev", type=float, default=0.3, help="pick: position-to-curve distance <= this (grid steps); cameras are snapped")
    ap.add_argument("--max_face", type=float, default=0.3, help="pick (V4.5): lens . direction to the reader above this = facing the reader")
    ap.add_argument("--min_d_tile", nargs="*", default=["E=0.20"],
                    help="pick (V4.5): per-tile camera spacing; Redeemer steps 0-40 share one small loop on the page, blue 14 + green 37 "
                         "(both side-on) are 0.209 in apart")
    ap.add_argument("--cam_ref", type=float, default=4.8 * 2.62 / (0.85 * 62.9) * 0.75)
    ap.add_argument("--band_lw", type=float, default=1.25)
    ap.add_argument("--bg", default="transparent", choices=("sky", "transparent"), help="tile background (V4.4 default transparent)")
    ap.add_argument("--occ_alpha", type=float, default=0.32, help="opacity of path parts behind the scene surface")
    ap.add_argument("--occ_min_px", type=float, default=10.0, help="visibility runs shorter than this (render px) are flipped")
    ap.add_argument("--sky_top", default="#E3EAF3")
    ap.add_argument("--sky_bottom", default="#F3F5F8")
    ap.add_argument("--legend_x", type=float, default=0.10)
    ap.add_argument("--legend_y", type=float, default=0.03)
    ap.add_argument("--legend_w", type=float, default=1.04)
    ap.add_argument("--labels", type=int, default=1)
    ap.add_argument("--tile", nargs="*", default=None, help="slot=left:skin:gamma overrides")
    ap.add_argument("--label_dx", type=float, default=0.07, help="V4.9: name inset from the tile's right seam (in)")
    ap.add_argument("--label_dy", type=float, default=0.17, help="V4.9: name baseline below the tile's top edge (in)")
    ap.add_argument("--label_xy", nargs="*", default=[], help="V4.7: tile label anchor overrides slot=x,y (inches)")
    ap.add_argument("--tag", default="v49")
    a = ap.parse_args()
    set_tile(a.tile)
    if a.pick:
        return pick(a)
    fig = plt.figure(figsize=(L.FIG_W, L.FIG_H), dpi=600)
    fig.patch.set_facecolor("white")
    if a.bg == "transparent":
        fig.patch.set_alpha(0.0)
    info = {s: tile(fig, s, a) for s in "ABCDE"}
    ov = fig.add_axes([0, 0, 1, 1], zorder=10)
    ov.set_xlim(0, L.FIG_W); ov.set_ylim(L.FIG_H, 0); ov.axis("off"); ov.patch.set_alpha(0)
    for sm in L.seams():
        ov.plot(sm[:, 0], sm[:, 1], color="white", lw=L.GAP * 72, solid_capstyle="projecting")
    legend(fig, a)
    if a.labels:
        H = L.FIG_H
        tops = {s: float(L.region(s)[:, 1].min()) for s in "ABCDE"}           # V4.9: top-right corner of every tile
        tops["C"] = float(max(L.region("C")[:2, 1]))                         # C: below the (slanted) middle seam at its right end
        right = {"A": lambda y: L.vx(0, y), "B": lambda y: L.vx(1, y), "C": lambda y: L.vx(1, y), "D": lambda y: L.vx(2, y), "E": lambda y: L.FIG_W}
        pos = {}
        for s_ in "ABCDE":
            y_ = tops[s_] + a.label_dy
            pos[s_] = (float(right[s_](y_)) - a.label_dx, y_, "right")
        for item in a.label_xy:                                          # V4.7: label moved off the path (B: the green line crossed it)
            s_, xy = item.split("=")
            x_, y_ = map(float, xy.split(","))
            pos[s_] = (x_, y_, pos[s_][2])
        for s, (x, y, ha) in pos.items():
            C.txt(fig, x, y, TILES[s][2], fontsize=5.0, color=C.INK, fontstyle="italic", ha=ha, va="bottom", zorder=20, **LT)
    base = os.path.join(C.OUT, f"fig1_teaser_{a.tag}")
    tr = a.bg == "transparent"
    fig.savefig(base + ".pdf", dpi=600, transparent=tr)
    fig.savefig(base + ".png", dpi=600, transparent=tr)
    plt.close(fig)
    json.dump({"variant": a.tag, "inputs": vars(a), "tiles": info}, open(base + ".json", "w"), indent=1)
    print(base, json.dumps(info))


if __name__ == "__main__":
    main()

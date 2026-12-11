"""Supplementary Figs. S4 (trajectories), S5 (surface over time), S7 a / c (failure cases) -- compositing only (seen2scene env, CPU,
matplotlib, style of fig/scripts/render.py: STIXGeneral, pdf + png at 300 dpi). Inputs = the renders of render_compare.py in
work_dirs/cvpr_results/supplementary/renders/<name>.npz (one figure camera per scene; first-seen step per pixel and method; projected
camera paths). Nothing is recomputed here except colours and crops.

Colours: first-seen skin = Fig. 1 skin4 (f1_compose_v34.skin4, PAL4 bins 0-20 | 21-50 | 51-70 | 71-100; never-observed evaluation-ROI
surface light grey; surface outside the ROI faded texture); camera path = f1_palette.traj_cmap (the same PAL4 colours along the
step axis), drawn through the projected executed camera centres, segments behind the scene surface faded without halo;
start = white circle, step 100 = filled circle. S5 panels: surface observed by step t in its true texture, not yet observed ROI
surface light grey, outside the ROI not drawn (Fig. 6 / Fig. 1 v6-1 castle convention).
Crop: bounding box of the visible ROI surface (+ every path sample for S4 / S7 a) with 2.5 % padding, grown to the panel aspect.
AUC@100 = trapz(C[0..100]) / 100 and Final = C[100] of the official coverage of the canonical records (same values as the tables).
Usage: make_figs.py [s4 | s5 | s7 | all]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 4))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "fig1", "scripts"))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "scripts"))
import f1_compose_v34 as V34  # noqa: E402  (skin4)
import f1_compose_v21 as C  # noqa: E402  (font registration only; down())
import f1_palette as FP  # noqa: E402
import render as RS  # noqa: E402  (imported last: its STIX rcParams win)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt = RS.plt
REN = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "renders")
SUP = os.path.join(REPO, "experiments", "cvpr_results", "supplementary")
TRAJ = FP.traj_cmap()
EDGES = np.array(FP.EDGES)
PAL4 = FP.pal4_rgb()
INK, MUTED = "#1F2328", "#555B66"
NAMES = {"alhambra": "Alhambra Palace", "neuschwanstein": "Neuschwanstein Castle", "eiffel": "Eiffel Tower", "bridge": "Manhattan Bridge",
         "barts": "Barts", "sestino_museum": "Sestino Museum", "colosseum": "Colosseum"}
PDPI = 400                                                       # pixel density of the embedded panel images (pdf size)
S4_ROWS = [("alhambra", 0), ("neuschwanstein", 3), ("eiffel", 4), ("bridge", 3), ("barts", 3), ("sestino_museum", 1)]


def save(fig, base):
    os.makedirs(os.path.dirname(base), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=300, metadata=({"CreationDate": None} if ext == "pdf" else None))
    plt.close(fig)
    print("wrote", os.path.relpath(base, REPO), flush=True)


class Page:
    """figure in inches, origin top-left."""
    def __init__(self, w, h):
        self.W, self.H = w, h
        self.fig = plt.figure(figsize=(w, h))

    def ax(self, x, y, w, h):
        a = self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H])
        a.axis("off")
        return a

    def text(self, x, y, s, **kw):
        return self.fig.text(x / self.W, 1 - y / self.H, s, **kw)


def load(name):
    z = np.load(os.path.join(REN, name + ".npz"))
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(z["meta"]))
    return d


def roi_disp(z):
    ss = int(z["ss"])
    r = z["roi_ss"]
    return r.reshape(r.shape[0] // ss, ss, r.shape[1] // ss, ss).any((1, 3))


def crop_box(z, aspect, paths=True, pad=0.025):
    """[x0, y0, x1, y1] display px: ROI (+ paths) bounding box, padded, grown to height / width = aspect."""
    yy, xx = np.nonzero(roi_disp(z))
    pts = [np.stack([xx, yy + 0.0], 1), np.stack([xx + 1.0, yy + 1.0], 1)]
    if paths:
        for i in range(int(z["n_methods"])):
            s = z[f"seg_xy_{i}"].reshape(-1, 2)
            pts.append(s)
    p = np.concatenate(pts)
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    d = pad * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = x0 - d, y0 - d, x1 + d, y1 + d
    w, h = x1 - x0, y1 - y0
    if h / w < aspect:
        c = 0.5 * (y0 + y1); h = w * aspect; y0, y1 = c - h / 2, c + h / 2
    else:
        c = 0.5 * (x0 + x1); w = h / aspect; x0, x1 = c - w / 2, c + w / 2
    Hd, Wd = z["hit_ss"].shape[0] // int(z["ss"]), z["hit_ss"].shape[1] // int(z["ss"])
    for lo_, hi_, n_ in ((0, 2, Wd), (1, 3, Hd)):                     # grown box: shift back inside the render (rendered context, not
        b = [x0, y0, x1, y1]                                            # white), as long as it fits; else keep it centred
        if b[hi_] - b[lo_] <= n_:
            sh = max(0.0, -b[lo_]) - max(0.0, b[hi_] - n_)
            b[lo_] += sh; b[hi_] += sh
        x0, y0, x1, y1 = b
    return np.array([x0, y0, x1, y1])


def cut(img, box, out_w_px):
    """crop (white outside the image) and resample to out_w_px wide (Lanczos)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    canvas = np.ones((y1 - y0, x1 - x0, 3), np.float32)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    out_h = max(1, int(round(out_w_px * canvas.shape[0] / canvas.shape[1])))
    im = Image.fromarray((np.clip(canvas, 0, 1) * 255).round().astype(np.uint8)).resize((out_w_px, out_h), Image.LANCZOS)
    return np.asarray(im), (x0, y0, x1 - x0, y1 - y0)


def skin_img(z, i):
    return C.down(V34.skin4(z["rgb_ss"], z["hit_ss"], z[f"tf_{i}"], z["roi_ss"], EDGES), int(z["ss"]))


def time_img(z, i, t):
    f = z["rgb_ss"].astype(np.float32) / 255
    lum = (f @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    tf, roi = z[f"tf_{i}"], z["roi_ss"]
    seen = (tf >= 0) & (tf <= t) & roi
    ghost = 0.80 + 0.15 * lum * np.ones(3, np.float32)
    out = np.where(seen[..., None], f, np.where(roi[..., None], ghost, 1.0))
    return C.down(np.where(z["hit_ss"][..., None], out, 1.0), int(z["ss"]))


def draw_path(ax, z, i, off, lw):
    """executed path: densely sampled segments between consecutive camera centres, coloured by step; samples behind the scene
    surface (render_compare visibility test) faded, no halo."""
    xy = z[f"seg_xy_{i}"] - np.asarray(off[:2])[None, None]
    vis = z[f"seg_vis_{i}"]
    n, S = vis.shape
    a, b = xy[:, :-1].reshape(-1, 2), xy[:, 1:].reshape(-1, 2)
    t = (np.arange(n)[:, None] + (np.arange(S - 1)[None] + 0.5) / (S - 1)).reshape(-1)
    v = (vis[:, :-1] & vis[:, 1:]).reshape(-1)
    keep = np.linalg.norm(b - a, axis=1) > 1e-6
    segs = np.stack([a, b], 1)
    cols = TRAJ(t / 100.0)
    occ = keep & ~v
    if occ.any():
        c2 = cols[occ].copy(); c2[:, 3] = 0.35
        ax.add_collection(LineCollection(segs[occ], colors=c2, linewidths=lw * 0.8, capstyle="round", zorder=3))
    vv = keep & v
    ax.add_collection(LineCollection(segs[vv], colors="white", linewidths=lw + 1.1, capstyle="round", joinstyle="round", zorder=4))
    ax.add_collection(LineCollection(segs[vv], colors=cols[vv], linewidths=lw, capstyle="round", joinstyle="round", zorder=5))
    p = z[f"path_xy_{i}"] - np.asarray(off[:2])[None]
    ms = 2.4 + 1.6 * lw
    ax.plot(p[100, 0], p[100, 1], "o", ms=ms * 0.85, mfc=PAL4[3], mec=INK, mew=0.5, zorder=7)
    ax.plot(p[0, 0], p[0, 1], "o", ms=ms, mfc="white", mec=INK, mew=0.7, zorder=8)
    return float(1 - v[keep].mean()) if keep.any() else 0.0


def image_panel(pg, x, y, w, h, img, frame):
    ax = pg.ax(x, y, w, h)
    ax.imshow(img, extent=(0, frame[2], frame[3], 0), interpolation="lanczos")
    ax.set_xlim(0, frame[2]); ax.set_ylim(frame[3], 0)
    return ax


def text_w(pg, s, fs):
    t = pg.fig.text(0, 0, s, fontsize=fs)
    w = t.get_window_extent(renderer=pg.fig.canvas.get_renderer()).width / pg.fig.dpi
    t.remove()
    return w


def legend_paths(pg, y, fs=6.5, x_centre=None):
    """one-line legend, centred: path colour bar, start / step-100 markers, first-seen bins, never-observed ROI grey."""
    labs = [f"{e0}\u2013{min(e1 - 1, 100)}" for e0, e1 in zip(EDGES[:-1], EDGES[1:])]
    items = [("t", "Camera path, step"), ("t", "0"), ("bar", None), ("t", "100"), ("gap", None), ("start", None), ("t", "start"), ("gap", None),
             ("end", None), ("t", "step 100"), ("gap", None), ("gap", None), ("t", "Surface first observed at step")]
    for k in range(4):
        items += [("sw", PAL4[k]), ("t", labs[k]), ("gap2", None)]
    items += [("sw", (0.86, 0.86, 0.86)), ("t", "never (evaluation region)")]
    W = {"bar": 0.55, "gap": 0.12, "gap2": 0.04, "start": 0.11, "end": 0.11, "sw": 0.11}
    ws = [text_w(pg, v, fs) + 0.04 if k == "t" else W[k] for k, v in items]
    x = (x_centre if x_centre is not None else pg.W / 2) - sum(ws) / 2
    for (k, v), w in zip(items, ws):
        if k == "t":
            pg.text(x + 0.015, y + 0.035, v, fontsize=fs, ha="left", va="center", color=INK)
        elif k == "bar":
            cb = pg.ax(x, y, w, 0.07)
            cb.imshow(TRAJ(np.linspace(0, 1, 256))[None], aspect="auto", extent=(0, 1, 0, 1))
        elif k in ("start", "end"):
            a = pg.ax(x, y - 0.02, w, 0.11); a.set_xlim(0, 1); a.set_ylim(0, 1)
            if k == "start":
                a.plot(0.5, 0.5, "o", ms=4.0, mfc="white", mec=INK, mew=0.7, clip_on=False)
            else:
                a.plot(0.5, 0.5, "o", ms=3.4, mfc=PAL4[3], mec=INK, mew=0.5, clip_on=False)
        elif k == "sw":
            r = pg.ax(x + 0.01, y, 0.09, 0.07); r.set_xlim(0, 1); r.set_ylim(0, 1)
            r.add_patch(Rectangle((0, 0), 1, 1, fc=v, ec="#B8B8B8" if v == (0.86, 0.86, 0.86) else "none", lw=0.3))
        x += w
    return x


def fmt_pair(vals, i, nd=3):
    best = max(vals)
    return (r"$\bf{%.3f}$" % vals[i]) if (vals[i] == best and sum(v == best for v in vals) == 1) else f"{vals[i]:.{nd}f}"


def ann(pg, x, y, w, aucs, fins, i, fs=6.5):
    s = f"AUC@100 {fmt_pair(aucs, i)}    Final {fmt_pair(fins, i)}"
    pg.text(x + w / 2, y, s, fontsize=fs, ha="center", va="top", color=INK)


def metrics(z):
    """AUC@100 and Final from the full-precision official coverage stored in the render (= canonical record), no double rounding."""
    c = [np.asarray(z[f"cov_{i}"], np.float64) for i in range(int(z["n_methods"]))]
    return [float(np.trapz(x[:101], dx=1.0) / 100) for x in c], [float(x[100]) for x in c]


# ----------------------------------------------------------------------------------------------------------------- S4
def s4_scene(scene, k):
    z = load(f"s4_{scene}_s{k}")
    m = z["meta"]
    labels = m["labels"]
    aucs, fins = metrics(z)
    return z, m, labels, aucs, fins


def s4_title(scene, k, aucs):
    d = aucs[0] - aucs[1]
    return f"{NAMES[scene]}, start {k}   ($\\Delta$AUC@100 = {d:+.3f})".replace("-", "\u2212")


def make_s4():
    out = os.path.join(SUP, "fig_s4_trajectories")
    ASP = 0.75
    LBL = {"Seen2Map": "Seen2Map (Ours)", "MAGICIAN": "MAGICIAN"}
    stats = {}
    # combined 3 x 4 grid
    FW, L, R, G1, G2 = 6.875, 0.02, 0.02, 0.03, 0.14
    pw = (FW - L - R - 2 * G1 - G2) / 4
    ph = pw * ASP
    TH, HH, AH, RG, LG = 0.17, 0.13, 0.15, 0.05, 0.22
    rowh = TH + HH + ph + AH + RG
    FH = 0.03 + 3 * rowh + LG
    pg = Page(FW, FH)
    for n, (scene, k) in enumerate(S4_ROWS):
        z, m, labels, aucs, fins = s4_scene(scene, k)
        r, c = divmod(n, 2)
        x0 = L + c * (2 * pw + G1 + G2)
        y0 = 0.03 + r * rowh
        pg.text(x0 + pw + G1 / 2, y0 + 0.10, s4_title(scene, k, aucs), fontsize=7.5, ha="center", va="baseline", color=INK)
        box = crop_box(z, ASP, paths=True)
        st = {}
        for i in range(2):
            x = x0 + i * (pw + G1)
            img, fr = cut(skin_img(z, i), box, int(round(pw * PDPI)))
            pg.text(x + 0.02, y0 + TH + 0.09, LBL.get(labels[i], labels[i]), fontsize=7, ha="left", va="baseline", color=INK)
            ax = image_panel(pg, x, y0 + TH + HH, pw, ph, img, fr)
            st[labels[i]] = {"path_hidden_share": round(draw_path(ax, z, i, fr, 0.75), 3)}
            ann(pg, x, y0 + TH + HH + ph + 0.025, pw, aucs, fins, i)
        stats[f"{scene}_s{k}"] = {"labels": labels, "auc100": aucs, "final": fins, "crop_box_px": [round(float(v), 1) for v in box],
                                  "eye": m["eye"], "tgt": m["tgt"], "fov_nominal": m["fov"], "fov_render": m["fov_render_used"],
                                  "az": m["az"], "el": m["el"], "margin": m["margin"], "focus": m["focus"], "shift": m["shift"], "cull": m["cull"],
                                  "view_seen_share_by": {r_["label"]: r_["view_seen_share_by"] for r_ in m["summary"]},
                                  "guards": {r_["label"]: r_["guard"] for r_ in m["summary"]}, **st}
    legend_paths(pg, FH - LG + 0.07)
    save(pg.fig, os.path.join(out, "fig_s4_trajectories"))
    # per-scene panels (two columns at full width)
    for scene, k in S4_ROWS:
        z, m, labels, aucs, fins = s4_scene(scene, k)
        G = 0.06
        pw2 = (FW - L - R - G) / 2
        ph2 = pw2 * ASP
        FH2 = 0.22 + 0.15 + ph2 + 0.17 + 0.24
        pg = Page(FW, FH2)
        pg.text(FW / 2, 0.15, s4_title(scene, k, aucs), fontsize=8.5, ha="center", va="baseline", color=INK)
        box = crop_box(z, ASP, paths=True)
        for i in range(2):
            x = L + i * (pw2 + G)
            img, fr = cut(skin_img(z, i), box, int(round(pw2 * PDPI)))
            pg.text(x + 0.02, 0.22 + 0.11, LBL.get(labels[i], labels[i]), fontsize=8, ha="left", va="baseline", color=INK)
            ax = image_panel(pg, x, 0.22 + 0.15, pw2, ph2, img, fr)
            draw_path(ax, z, i, fr, 1.0)
            ann(pg, x, 0.22 + 0.15 + ph2 + 0.03, pw2, aucs, fins, i, fs=7.5)
        legend_paths(pg, FH2 - 0.17)
        save(pg.fig, os.path.join(out, "panels", f"s4_{scene}_s{k}"))
    json.dump(stats, open(os.path.join(out, "fig_s4_stats.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------------- S5
def make_s5():
    out = os.path.join(SUP, "fig_s5_time")
    TS = (5, 10, 20, 50, 100)
    blocks = []
    for scene, k in (("eiffel", 2), ("bridge", 3)):                     # panel aspect = aspect of the scene's ROI bounding box
        yy_, xx_ = np.nonzero(roi_disp(load(f"s5_{scene}_s{k}")))
        blocks.append((scene, k, float(np.clip((np.ptp(yy_) + 1) / (np.ptp(xx_) + 1), 0.6, 1.15))))
    LBL = {"Seen2Map": "Seen2Map (Ours)", "MAGICIAN": "MAGICIAN"}
    FW, L, LC, G = 6.875, 0.02, 0.17, 0.03
    pw = (FW - L - LC - 0.02 - 4 * G) / 5
    TH, HH, AH, BG = 0.19, 0.13, 0.15, 0.08
    FH = 0.02 + sum(TH + HH + 2 * (pw * a + AH) + BG for _, _, a in blocks) + 0.20
    pg = Page(FW, FH)
    y = 0.02
    stats = {}
    for scene, k, asp in blocks:
        z = load(f"s5_{scene}_s{k}")
        m = z["meta"]
        labels = m["labels"]
        ph = pw * asp
        box = crop_box(z, asp, paths=False)
        covs = [np.asarray(z[f"cov_{i}"]) for i in range(2)]
        pg.text(L + LC, y + 0.12, f"{NAMES[scene]}, start {k}", fontsize=8, ha="left", va="baseline", color=INK)
        for j, t in enumerate(TS):
            pg.text(L + LC + j * (pw + G) + pw / 2, y + TH + 0.09, f"step {t}", fontsize=7, ha="center", va="baseline", color=INK)
        yy = y + TH + HH
        st = {}
        for i in range(2):
            pg.text(L + 0.09, yy + ph / 2, LBL.get(labels[i], labels[i]), fontsize=7, ha="center", va="center", rotation=90, color=INK)
            for j, t in enumerate(TS):
                x = L + LC + j * (pw + G)
                img, fr = cut(time_img(z, i, t), box, int(round(pw * PDPI)))
                image_panel(pg, x, yy, pw, ph, img, fr)
                cv = [float(c[t]) for c in covs]
                pg.text(x + pw / 2, yy + ph + 0.025, f"Cov@{t} {fmt_pair(cv, i)}", fontsize=6.5, ha="center", va="top", color=INK)
            yy += ph + AH
            st[labels[i]] = {"cov_official": {t: round(float(covs[i][t]), 4) for t in TS}, "view_seen_share_by": m["summary"][i]["view_seen_share_by"],
                             "guard": m["summary"][i]["guard"]}
        stats[f"{scene}_s{k}"] = {"az": m["az"], "el": m["el"], "margin": m["margin"], "focus": m["focus"], "eye": m["eye"], "tgt": m["tgt"],
                                  "fov_render": m["fov_render_used"], "crop_box_px": [round(float(v), 1) for v in box], **st}
        y = yy + BG
    # legend
    ly = FH - 0.13
    for k_, (fc, lab) in enumerate((("tex", "observed by this step (true texture)"), ((0.86, 0.86, 0.86), "not yet observed (evaluation region)"))):
        x = L + LC + k_ * 2.2
        r = pg.ax(x, ly, 0.12, 0.08); r.set_xlim(0, 1); r.set_ylim(0, 1)
        if fc == "tex":
            zt = load("s5_eiffel_s2")                                 # texture swatch: the all-ROI 24 x 36 px window of the render
            ssz = int(zt["ss"])                                         # whose mean luminance is closest to 0.45
            rg, ro = zt["rgb_ss"][::ssz, ::ssz], roi_disp(zt)
            best, f = 9.0, None
            for cy in range(12, ro.shape[0] - 12, 8):
                for cx in range(18, ro.shape[1] - 18, 8):
                    if ro[cy - 12:cy + 12, cx - 18:cx + 18].all():
                        w_ = rg[cy - 12:cy + 12, cx - 18:cx + 18]
                        d_ = abs(float((w_.astype(np.float32) / 255 @ np.array([0.299, 0.587, 0.114])).mean()) - 0.45)
                        if d_ < best:
                            best, f = d_, w_
            r.imshow(f, extent=(0, 1, 0, 1), aspect="auto")
        else:
            r.add_patch(Rectangle((0, 0), 1, 1, fc=fc, ec="#B8B8B8", lw=0.3))
        pg.text(x + 0.16, ly + 0.04, lab, fontsize=6.5, ha="left", va="center", color=INK)
    pg.text(L + LC + 4.4, ly + 0.04, "Cov@t: official coverage of the whole scene", fontsize=6.5, ha="left", va="center", color=MUTED)
    save(pg.fig, os.path.join(out, "fig_s5_time"))
    json.dump(stats, open(os.path.join(out, "fig_s5_stats.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------------- S7
def make_s7():
    out = os.path.join(SUP, "fig_s7_failures")
    FW, L, G = 6.875, 0.02, 0.05
    # (a) colosseum s4, three methods
    z = load("s7a_colosseum_s4")
    m = z["meta"]
    labels = m["labels"]
    LBL = {"Seen2Map": "Seen2Map (D1)", "Seen2Map+D-v2": "Seen2Map + D-v2", "MAGICIAN": "MAGICIAN"}
    aucs, fins = metrics(z)
    ASP = 0.62                                                        # S7 a: wide content (three paths around the arena)
    pw = (FW - 2 * L - 2 * G) / 3
    ph = pw * ASP
    FH = 0.22 + 0.15 + ph + 0.17 + 0.24
    pg = Page(FW, FH)
    pg.text(FW / 2, 0.15, "Colosseum, start 4: plateau episode of Seen2Map (D1)", fontsize=8.5, ha="center", va="baseline", color=INK)
    box = crop_box(z, ASP, paths=True)
    st = {}
    for i in range(3):
        x = L + i * (pw + G)
        img, fr = cut(skin_img(z, i), box, int(round(pw * PDPI)))
        pg.text(x + 0.02, 0.22 + 0.11, LBL.get(labels[i], labels[i]), fontsize=8, ha="left", va="baseline", color=INK)
        ax = image_panel(pg, x, 0.22 + 0.15, pw, ph, img, fr)
        st[labels[i]] = {"path_hidden_share": round(draw_path(ax, z, i, fr, 0.9), 3), "auc100": aucs[i], "final": fins[i],
                         "view_seen_share_by": m["summary"][i]["view_seen_share_by"], "guard": m["summary"][i]["guard"], "record": m["summary"][i]["record"]}
        s = f"Final {fmt_pair(fins, i)}    AUC@100 {fmt_pair(aucs, i)}"
        pg.text(x + pw / 2, 0.22 + 0.15 + ph + 0.03, s, fontsize=7.5, ha="center", va="top", color=INK)
    legend_paths(pg, FH - 0.17)
    save(pg.fig, os.path.join(out, "fig_s7a_colosseum_paths"))
    stats = {"s7a_colosseum_s4": {"az": m["az"], "el": m["el"], "margin": m["margin"], "focus": m["focus"], "eye": m["eye"], "tgt": m["tgt"],
                                  "fov_render": m["fov_render_used"], "crop_box_px": [round(float(v), 1) for v in box], **st}}
    # (c) start inside the mesh
    zs = {n: load(n) for n in ("s7c_neuschwanstein_s3_t0", "s7c_neuschwanstein_s2_t0")}
    SKY = np.array([0.95, 0.96, 0.97], np.float32)

    def cam_img(zz, red):
        f = zz["rgb"].astype(np.float32) / 255
        f = np.where(zz["hit"][..., None], f, SKY)
        if red:
            f = np.where(zz["back"][..., None], np.array([1.0, 0.0, 0.0], np.float32), f)
        return f
    panels = [("s7c_neuschwanstein_s3_t0", True, "Normal start (start 3, t = 0)"),
              ("s7c_neuschwanstein_s2_t0", False, "Start 2, t = 0: camera image"),
              ("s7c_neuschwanstein_s2_t0", True, "Start 2, t = 0: back faces in red")]
    asp = zs["s7c_neuschwanstein_s2_t0"]["rgb"].shape[0] / zs["s7c_neuschwanstein_s2_t0"]["rgb"].shape[1]
    ph = pw * asp
    FH = 0.22 + 0.15 + ph + 0.32 + 0.03
    pg = Page(FW, FH)
    pg.text(FW / 2, 0.15, "Neuschwanstein Castle: first camera image of an official start inside the mesh", fontsize=8.5, ha="center", va="baseline", color=INK)
    stc = {}
    for i, (n, red, title) in enumerate(panels):
        zz = zs[n]
        mm = zz["meta"]
        x = L + i * (pw + G)
        f = cam_img(zz, red)
        im = np.asarray(Image.fromarray((f * 255).round().astype(np.uint8)).resize((int(round(pw * PDPI)), int(round(ph * PDPI))), Image.LANCZOS))
        pg.text(x + 0.02, 0.22 + 0.11, title, fontsize=7.5, ha="left", va="baseline", color=INK)
        ax = pg.ax(x, 0.22 + 0.15, pw, ph)
        ax.imshow(im, extent=(0, 1, 1, 0), aspect="auto", interpolation="lanczos")
        for sp in ("left", "right", "top", "bottom"):
            ax.spines[sp].set_visible(True); ax.spines[sp].set_linewidth(0.4); ax.spines[sp].set_color("#9AA0A6")
        ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
        bs = 100 * mm["back_share_of_image"]
        k_ = int(mm["start"])
        fin = {lab: float(json.load(open(os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes", src, f"neuschwanstein_s{k_}.json")))["coverage_official"][100])
               for lab, src in (("Seen2Map", "V3-T0-D1"), ("MAGICIAN", "MAG-B"))}
        s = (f"back faces {bs:.2f} % of pixels" if red else "") + ("\n" if red and i == 0 else "") + \
            (f"Final: Seen2Map {fin['Seen2Map']:.3f}, MAGICIAN {fin['MAGICIAN']:.3f}" if i < 2 else "")
        pg.text(x + pw / 2, 0.22 + 0.15 + ph + 0.03, s, fontsize=7.5, ha="center", va="top", color=INK, linespacing=1.3)
        mm = {**mm, "final_by_method": fin}
        stc[f"panel_{i}"] = {"npz": n, "red_back_faces": red, "back_share_of_image": mm["back_share_of_image"], "sky_share": mm["sky_share"],
                             "guard_vs_stored_svc_depth": mm["guard"], "record": mm["record"], "final_by_method": mm["final_by_method"]}
    save(pg.fig, os.path.join(out, "fig_s7c_inside_mesh"))
    stats["s7c"] = stc
    json.dump(stats, open(os.path.join(out, "fig_s7ac_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("s4", "all"):
        make_s4()
    if what in ("s5", "all"):
        make_s5()
    if what in ("s7", "all"):
        make_s7()

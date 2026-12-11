"""Supplementary Video 1 v6 = website teaser (user 2026-12-05): an opening title animation, then v5 unchanged
(barts s2 -> bridge s3 -> eiffel s4, video1_compose_v3.draw).

Intro (white, STIX like the rest of the video):
  1. title "Seen2Map" + paper subtitle; below, the three scenes of the video seen from their Fig. 3 overview direction
     (renders/fig3/f3_<scene>_s<k>.npz, Seen2Map = method 0). The ROI object starts as a light grey silhouette and every surface
     takes its first-seen colour (Fig. 1 skin4, PAL4 bins) at the step Seen2Map first observes it; the trajectory (Fig. 3 band) is
     drawn up to the current step, with the agent as a dot. Per panel: scene name + official coverage (= timeline cov, Table 1).
     A 4-segment bar fills with the step (it is the colour legend at the same time).
  2. fade to white, a short "Seen2Map (Ours) vs. MAGICIAN" card, then the v5 comparison (first segment fades in from white).
Output: video1_v6.mp4 (1920 x 1080, 30 fps, H.264 crf 18) + video1_v6_sheet.jpg + video1_v6_poster.jpg (last intro hold frame,
for <video poster=...>). --intro_only writes video1_v6_intro.mp4 (intro + the first 2 s of the comparison) for a quick look.
Env: seen2scene (CPU). Reads only renders and timelines; no model, no simulation."""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "fig3"))
import video1_compose_v3 as V3  # noqa: E402  (load_segment, draw, fade; VC = video1_compose)
import fig3_compose_v5 as F3  # noqa: E402  (load, resample, skin4 via MF.V34, EDGES)

VC = V3.VC
plt, Image, Rectangle = VC.plt, VC.Image, VC.Rectangle
WF, HF, INK = VC.WF, VC.HF, VC.INK
MUTED = "#5A5F6B"
OURS = VC.METHODS[0][2]
SEGMENTS = ["barts:2", "bridge:3", "eiffel:4"]                          # = v5
TITLE = "Seen2Map"
SUBTITLE = "Generative 3D Scene Priors for Active Mapping"
# intro layout (px)
PW, PH, GAP, PY = 600, 560, 36, 262
PX = [(WF - 3 * PW - 2 * GAP) / 2 + j * (PW + GAP) for j in range(3)]
BAR_W, BAR_Y, BAR_H = 780, 952, 16
# intro timing (frames @ 30 fps)
T_HOLD0, T_GROW, T_HOLD1, T_OUT, T_CARD, CARD_FADE = 18, 126, 66, 12, 54, 9


def smooth01(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


class Scene:
    """step images (s = 0..100) of one Fig. 3 overview, cut to the panel aspect and pre-composited on white."""

    def __init__(self, scene, start):
        self.scene, self.start = scene, start
        z = F3.load(f"f3_{scene}_s{start}")
        self.z = z
        ss = int(z["ss"])
        tl = json.load(open(os.path.join(VC.SRC, f"{scene}_s{start}", "v1_rt", VC.METHODS[0][0], "timeline.json")))
        assert np.allclose(tl["cov"], z["cov_0"]), "f3 render and video timeline disagree on coverage"
        self.cov = np.asarray(tl["cov"])
        # crop: ROI + Seen2Map path, panel aspect
        yy, xx = np.nonzero(F3.roi_disp(z))
        p = np.concatenate([np.stack([xx, yy], 1).astype(np.float64), np.stack([xx + 1.0, yy + 1.0], 1), z["smooth_xy_0"]])
        x0, y0 = p.min(0); x1, y1 = p.max(0)
        d = 0.035 * max(x1 - x0, y1 - y0)
        x0, y0, x1, y1 = x0 - d, y0 - d, x1 + d, y1 + d
        asp = PH / PW
        if (y1 - y0) / (x1 - x0) < asp:
            c = 0.5 * (y0 + y1); h = (x1 - x0) * asp; y0, y1 = c - h / 2, c + h / 2
        else:
            c = 0.5 * (x0 + x1); w = (y1 - y0) / asp; x0, x1 = c - w / 2, c + w / 2
        self.box = (x0, y0, x1, y1)
        self.scale = PW / (x1 - x0)
        # crop the supersampled buffers
        X0, Y0, X1, Y1 = [int(round(v * ss)) for v in self.box]
        Hs, Ws = z["roi_ss"].shape

        def cut(a, fill):
            out = np.full((Y1 - Y0, X1 - X0) + a.shape[2:], fill, a.dtype)
            sx0, sy0, sx1, sy1 = max(X0, 0), max(Y0, 0), min(X1, Ws), min(Y1, Hs)
            out[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = a[sy0:sy1, sx0:sx1]
            return out
        rgb, hit, tf, roi = cut(z["rgb_ss"], 255), cut(z["hit_ss"], False), cut(z["tf_0"], -2), cut(z["roi_ss"], False)
        col = F3.MF.V34.skin4(rgb, hit, tf, roi, F3.EDGES).astype(np.float32)
        lum = (rgb.astype(np.float32) / 255 @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
        ghost = np.broadcast_to(0.885 + 0.095 * lum, col.shape)
        al = roi.astype(np.float32)
        self.img = np.empty((101, PH, PW, 3), np.uint8)
        for s in range(101):
            on = (roi & (tf >= 0) & (tf <= s))[..., None]
            rgba = F3.resample(np.where(on, col, ghost), al, (PW, PH))
            a = rgba[..., 3:]
            self.img[s] = np.round(255 * (rgba[..., :3] * a + (1 - a))).astype(np.uint8)
        self.t, self.xy, self.vis = z["smooth_t_0"], z["smooth_xy_0"], z["smooth_vis_0"].astype(bool)

    def frame(self, s):
        k = int(np.floor(s)); w = s - k
        if w < 1e-6 or k >= 100:
            return self.img[min(k, 100)]
        return np.round((1 - w) * self.img[k].astype(np.float32) + w * self.img[k + 1]).astype(np.uint8)

    def path(self, s):
        """display-px path (panel coords) up to step s, its step values, visibility, and the agent point."""
        t, xy, vis = self.t, self.xy, self.vis
        k = int(np.searchsorted(t, s, side="right"))
        if 0 < k < len(t):
            u = (s - t[k - 1]) / max(t[k] - t[k - 1], 1e-9)
            e = xy[k - 1] + u * (xy[k] - xy[k - 1])
            pts, tt, vv = np.concatenate([xy[:k], e[None]]), np.r_[t[:k], s], np.r_[vis[:k], vis[k - 1]]
        else:
            pts, tt, vv = xy[:max(k, 1)], t[:max(k, 1)], vis[:max(k, 1)]
        pts = (pts - np.array(self.box[:2])[None]) * self.scale
        return pts, tt, vv


def draw_intro(fig, scenes, s, alpha_maps=1.0):
    fig.clf()
    bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, WF); bg.set_ylim(HF, 0)
    bg.text(WF / 2, 138, TITLE, fontsize=70, ha="center", va="center", color=INK, fontweight="bold")
    bg.text(WF / 2, 218, SUBTITLE, fontsize=27, ha="center", va="center", color=MUTED)
    step = int(np.clip(np.floor(s + 1e-6), 0, 100))
    for j, sc in enumerate(scenes):
        x0 = PX[j]
        ax = fig.add_axes([x0 / WF, 1 - (PY + PH) / HF, PW / WF, PH / HF])
        ax.imshow(sc.frame(s), extent=(0, PW, PH, 0), interpolation="none")
        pts, tt, vv = sc.path(s)
        if len(pts) >= 2:
            VC.band(ax, pts, tt, vv, np.ones(len(pts), bool), PW, PH, lw=2.2)
        p0 = pts[0]
        ax.plot(p0[0], p0[1], "o", ms=7, mfc="white", mec=INK, mew=1.2, zorder=6)
        pe = pts[-1]
        ax.plot(pe[0], pe[1], "o", ms=11, mfc=VC.step_colour(step), mec="white", mew=2.2, zorder=7, alpha=1.0 if vv[-1] else 0.55)
        ax.set_xlim(0, PW); ax.set_ylim(PH, 0); ax.axis("off")
        bg.text(x0 + PW / 2, PY + PH + 30, V3.NAMES.get(sc.scene, sc.scene), fontsize=21, ha="center", va="center", color=INK,
                fontweight="bold")
        bg.text(x0 + PW / 2, PY + PH + 62, f"Coverage {100 * sc.cov[step]:.1f} %", fontsize=17, ha="center", va="center", color=OURS)
    # step bar = colour legend
    bx = WF / 2 - BAR_W / 2
    bg.text(WF / 2, BAR_Y - 26, f"Step {step} / 100", fontsize=19, ha="center", va="center", color=INK)
    edges = np.asarray(F3.EDGES, np.float64)
    for b, (c, lab) in enumerate(zip(VC.PAL4, ["0–20", "21–50", "51–70", "71–100"])):
        e0, e1 = edges[b] / 101 * BAR_W, edges[b + 1] / 101 * BAR_W
        bg.add_patch(Rectangle((bx + e0 + 2, BAR_Y), e1 - e0 - 4, BAR_H, fc="#E7E8EB", ec="none"))
        fill = np.clip((s + 1 - edges[b]) / (edges[b + 1] - edges[b]), 0, 1) * (e1 - e0 - 4)
        if fill > 0:
            bg.add_patch(Rectangle((bx + e0 + 2, BAR_Y), fill, BAR_H, fc=c, ec="none"))
        bg.text(bx + 0.5 * (e0 + e1), BAR_Y + BAR_H + 22, lab, fontsize=15, ha="center", va="center", color=MUTED)
    bg.text(WF / 2, BAR_Y + BAR_H + 58, "Surfaces are coloured by the step at which Seen2Map first observes them", fontsize=15,
            ha="center", va="center", color=MUTED)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def draw_card(fig, a):
    """'Seen2Map (Ours) vs. MAGICIAN' on white, text opacity a."""
    fig.clf()
    bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, WF); bg.set_ylim(HF, 0)
    y = HF / 2 - 26
    parts = [bg.text(0, y, "Seen2Map (Ours)", fontsize=46, ha="left", va="center", color=OURS, fontweight="bold", alpha=a),
             bg.text(0, y, "vs.", fontsize=40, ha="left", va="center", color=INK, alpha=a, style="italic"),
             bg.text(0, y, "MAGICIAN", fontsize=46, ha="left", va="center", color=INK, alpha=a)]
    r = fig.canvas.get_renderer()
    ws = [p.get_window_extent(r).width for p in parts]                  # px (dpi 100, data units = px)
    gap = 34
    x = WF / 2 - (sum(ws) + 2 * gap) / 2                                 # centre the whole line
    for p, w in zip(parts, ws):
        p.set_x(x); x += w + gap
    bg.text(WF / 2, y + 78, "Same start   ·   100 views   ·   scenes not used to train either method", fontsize=22, ha="center",
            va="center", color=MUTED, alpha=a)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def intro_frames(fig, scenes):
    """yields (frame, is_poster)"""
    for _ in range(T_HOLD0):
        yield draw_intro(fig, scenes, 0.0), False
    for n in range(T_GROW):
        yield draw_intro(fig, scenes, 100.0 * smooth01((n + 1) / T_GROW) ** 1.0), False
    last = draw_intro(fig, scenes, 100.0)
    for n in range(T_HOLD1):
        yield last, n == T_HOLD1 - 1
    for q in range(T_OUT):
        yield V3.fade(last, (q + 1) / T_OUT), False
    for n in range(T_CARD):
        a = min(1.0, (n + 1) / CARD_FADE, (T_CARD - n) / CARD_FADE)
        yield draw_card(fig, smooth01(a)), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", default=SEGMENTS)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--tag", default="video1_v6")
    ap.add_argument("--intro_only", action="store_true", help="intro + first 2 s of the comparison -> <tag>_intro.mp4")
    ap.add_argument("--dump", type=int, nargs="*", default=[], help="also save these frame indices as PNG (scratch check)")
    ap.add_argument("--dump_dir", default=None)
    a = ap.parse_args()
    segs = [V3.load_segment(s.split(":")[0], int(s.split(":")[1])) for s in a.segments]
    scenes = [Scene(s.split(":")[0], int(s.split(":")[1])) for s in SEGMENTS]
    print("step images ready", flush=True)
    fig = plt.figure(figsize=(WF / 100, HF / 100), dpi=100)
    name = a.tag + ("_intro" if a.intro_only else "")
    out = os.path.join(HERE, f"{name}.mp4")
    enc = subprocess.Popen(
        [VC.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{WF}x{HF}", "-r", "30", "-i", "-", "-c:v", "libx264",
         "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    n_intro = T_HOLD0 + T_GROW + T_HOLD1 + T_OUT + T_CARD
    total = n_intro + sum(s["n"] for s in segs) + 2 * V3.FADE * (len(segs) - 1)
    want = set(np.linspace(0, total - 1, 12).round().astype(int).tolist()) | {T_HOLD0 + T_GROW // 4, T_HOLD0 + T_GROW // 2}
    dump = set(a.dump)
    if dump:
        os.makedirs(a.dump_dir, exist_ok=True)
    sheet, g = [], 0

    def emit(buf):
        nonlocal g
        enc.stdin.write(buf.tobytes())
        if g in want:
            sheet.append(buf[..., :3].copy())
        if g in dump:
            Image.fromarray(buf[..., :3]).save(os.path.join(a.dump_dir, f"{name}_{g:05d}.png"))
        g += 1

    for buf, poster in intro_frames(fig, scenes):
        emit(buf)
        if poster:
            Image.fromarray(buf[..., :3]).save(os.path.join(HERE, f"{a.tag}_poster.jpg"), quality=92)
    print("intro", n_intro, "frames", flush=True)
    for si, seg in enumerate(segs):
        n_seg = 60 if a.intro_only else seg["n"]
        last = None
        for i in range(n_seg):
            buf = V3.draw(fig, seg, i)
            if i < V3.FADE:                                             # every segment fades in from white (the intro ends on white)
                buf = V3.fade(buf, 1.0 - (i + 1) / (V3.FADE + 1))
            emit(buf)
            last = buf
        if a.intro_only:
            break
        if si < len(segs) - 1:
            for q in range(V3.FADE):
                emit(V3.fade(last, (q + 1) / V3.FADE))
        print("segment", seg["scene"], seg["start"], seg["n"], "frames", flush=True)
    enc.stdin.close(); enc.wait()
    print("wrote", out, g, "frames", round(os.path.getsize(out) / 1e6, 1), "MB", flush=True)
    th = [Image.fromarray(s).resize((640, 360), Image.LANCZOS) for s in sheet[:15]]
    cs = Image.new("RGB", (640 * 3, 360 * max(1, -(-len(th) // 3))), "white")
    for q, im in enumerate(th):
        cs.paste(im, ((q % 3) * 640, (q // 3) * 360))
    cs.save(os.path.join(HERE, f"{name}_sheet.jpg"), quality=88)


if __name__ == "__main__":
    main()

"""Video 2 compose (seen2scene env, CPU): one video per column of the website 'Exploration' section (user 2026-12-05):
indoor = Matterport3D (left), outdoor = Macarons++ (right). Seen2Map only; the episodes of selection.csv, played one after another.

Per episode (fixed overview from video2_render.py): the evaluated surface starts as a light grey silhouette; every surface takes its
first-seen colour (Fig. 1 skin4, 4 bins) at the step Seen2Map first observes it; the smoothed path (Fig. 3 band) is drawn up to the
current step and the agent's camera frustum moves along it (quarter-step samples). Bins: outdoor 0-20 / 21-50 / 51-70 / 71-100 (paper);
indoor (150 steps) the same fractions of the episode: 0-30 / 31-75 / 76-105 / 106-150. Coverage = official (outdoor) / C_obs (indoor),
the Table 1 numbers. Episodes are separated by a fade through white; the video starts and ends on white, so it loops cleanly.
Output (fig/video2/<domain>/): video2_<domain>_v1.mp4 (1440 x 1080, 30 fps, H.264 crf 18), _web.mp4 (960 x 720, crf 25, +faststart),
_poster.jpg (last frame of the first episode, 960 x 720), _sheet.jpg.
Usage: python video2_compose.py indoor|outdoor [--preview]   (--preview: every 4th growth frame, no web version)"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "video1"))
sys.path.insert(0, os.path.join(HERE, "..", "fig3"))
import video1_compose as VC  # noqa: E402  (band, frustum, PAL4, INK, ffmpeg, STIX style)
import fig3_compose_v5 as F3  # noqa: E402  (resample, skin4 via MF.V34, roi_disp)

plt, Image, Rectangle = VC.plt, VC.Image, VC.Rectangle
INK, MUTED, OURS = VC.INK, "#5A5F6B", VC.METHODS[0][2]
WORK = os.path.join(VC.REPO, "work_dirs", "cvpr_results", "supplementary", "video2")
WF, HF = 1440, 1080
PX, PY, PW, PH = 20, 138, 1400, 830                                    # panel (aspect = video2_render.ASPECT)
BAR_W, BAR_Y, BAR_H = 860, 1006, 18
HOLD0, HOLD1, FADE = 20, 48, 12
HOLD1_SINGLE = 75                                                       # v2: 2.5 s on the final map
GROW = {"outdoor": 240, "indoor": 300}                                  # frames for steps 0 -> T (12.5 / 15 steps per second)
NAMES = {"neuschwanstein": "Neuschwanstein Castle", "eiffel": "Eiffel Tower", "alhambra": "Alhambra", "bridge": "Manhattan Bridge"}


def edges_for(T):
    return np.array([0, 21, 51, 71, 101]) if T == 100 else np.round(np.array([0, 0.2, 0.5, 0.7, 1.0]) * T).astype(int) + np.array([0, 1, 1, 1, 1])


def bin_labels(e):
    return [f"{e[b]}–{e[b + 1] - 1}" for b in range(4)]


class Episode:
    def __init__(self, domain, case, render=None):
        self.domain = domain
        name = render or (f"v2out_{case.replace(':', '_s')}" if domain == "outdoor" else f"v2in_{case}")
        z = np.load(os.path.join(WORK, name + ".npz"))
        self.meta = json.loads(str(z["meta"]))
        self.T = int(self.meta["T"])
        self.E = edges_for(self.T)
        if domain == "outdoor":
            self.title = NAMES[self.meta["scene"]]
        else:
            scan, lev = self.meta["level"].rsplit("_L", 1)
            self.title = f"Matterport3D  ·  {scan[:5]} L{int(lev)}"
        self.cov = np.asarray(z["cov_0"], np.float64)
        assert len(self.cov) == self.T + 1
        ss = int(z["ss"])
        roi_d = z["roi_ss"].reshape(z["roi_ss"].shape[0] // ss, ss, z["roi_ss"].shape[1] // ss, ss).any((1, 3))
        yy, xx = np.nonzero(roi_d)
        p = np.concatenate([np.stack([xx, yy], 1).astype(np.float64), np.stack([xx + 1.0, yy + 1.0], 1), z["smooth_xy_0"],
                            z["fr_xy"].reshape(-1, 2)[np.isfinite(z["fr_xy"].reshape(-1, 2)).all(1) & (z["fr_z"].reshape(-1) > 0)]])
        x0, y0 = p.min(0); x1, y1 = p.max(0)
        d = 0.03 * max(x1 - x0, y1 - y0)
        x0, y0, x1, y1 = x0 - d, y0 - d, x1 + d, y1 + d
        asp = PH / PW
        if (y1 - y0) / (x1 - x0) < asp:
            c = 0.5 * (y0 + y1); h = (x1 - x0) * asp; y0, y1 = c - h / 2, c + h / 2
        else:
            c = 0.5 * (x0 + x1); w = (y1 - y0) / asp; x0, x1 = c - w / 2, c + w / 2
        self.box, self.scale = (x0, y0), PW / (x1 - x0)
        X0, Y0, X1, Y1 = [int(round(v * ss)) for v in (x0, y0, x1, y1)]
        Hs, Ws = z["roi_ss"].shape

        def cut(a, fill):
            out = np.full((Y1 - Y0, X1 - X0) + a.shape[2:], fill, a.dtype)
            sx0, sy0, sx1, sy1 = max(X0, 0), max(Y0, 0), min(X1, Ws), min(Y1, Hs)
            out[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = a[sy0:sy1, sx0:sx1]
            return out
        rgb, hit, tf, roi = cut(z["rgb_ss"], 255), cut(z["hit_ss"], False), cut(z["tf_0"], -2), cut(z["roi_ss"], False)
        col = F3.MF.V34.skin4(rgb, hit, tf, roi, self.E).astype(np.float32)
        lum = (rgb.astype(np.float32) / 255 @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
        ghost = np.broadcast_to(0.885 + 0.095 * lum, col.shape)
        # indoor: rendered surface outside the evaluated set (mostly floor) as a paler context layer, so rooms read as closed;
        # outdoor: nothing outside the evaluation box (as Fig. 3)
        ctx = (hit & ~roi) if domain == "indoor" else np.zeros_like(roi)
        base = np.where(ctx[..., None], np.broadcast_to(0.935 + 0.055 * lum, col.shape), ghost)
        al = (roi | ctx).astype(np.float32)
        self.img = np.empty((self.T + 1, PH, PW, 3), np.uint8)
        for s in range(self.T + 1):
            on = (roi & (tf >= 0) & (tf <= s))[..., None]
            rgba = F3.resample(np.where(on, col, base), al, (PW, PH))
            a = rgba[..., 3:]
            self.img[s] = np.round(255 * (rgba[..., :3] * a + (1 - a))).astype(np.uint8)
        self.t, self.xy, self.vis = z["smooth_t_0"].astype(np.float64), z["smooth_xy_0"], z["smooth_vis_0"].astype(bool)
        self.fr_s, self.fr_xy, self.fr_vis, self.fr_z = z["fr_s"], z["fr_xy"], z["fr_vis"], z["fr_z"]

    def to_panel(self, q):
        return (q - np.array(self.box)) * self.scale

    def frame(self, s):
        k = int(np.floor(s)); w = s - k
        if w < 1e-6 or k >= self.T:
            return self.img[min(k, self.T)]
        return np.round((1 - w) * self.img[k].astype(np.float32) + w * self.img[k + 1]).astype(np.uint8)

    def path(self, s):
        t, xy, vis = self.t, self.xy, self.vis
        k = int(np.searchsorted(t, s, side="right"))
        if 0 < k < len(t):
            u = (s - t[k - 1]) / max(t[k] - t[k - 1], 1e-9)
            e = xy[k - 1] + u * (xy[k] - xy[k - 1])
            pts, tt, vv = np.concatenate([xy[:k], e[None]]), np.r_[t[:k], s], np.r_[vis[:k], vis[k - 1]]
        else:
            pts, tt, vv = xy[:max(k, 1)], t[:max(k, 1)], vis[:max(k, 1)]
        return self.to_panel(pts), tt, vv

    def step_colour(self, step):
        return VC.PAL4[int(np.clip(np.searchsorted(self.E, step, side="right") - 1, 0, 3))]


def draw(fig, ep, s):
    fig.clf()
    bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, WF); bg.set_ylim(HF, 0)
    step = int(np.clip(np.floor(s + 1e-6), 0, ep.T))
    bg.text(26, 40, "Seen2Map", fontsize=20, ha="left", va="center", color=OURS, fontweight="bold")
    bg.text(WF / 2, 48, ep.title, fontsize=30, ha="center", va="center", color=INK, fontweight="bold")
    bg.text(WF / 2, 102, f"Step {step} / {ep.T}      Coverage {100 * ep.cov[step]:.1f} %", fontsize=22, ha="center", va="center", color=INK)
    ax = fig.add_axes([PX / WF, 1 - (PY + PH) / HF, PW / WF, PH / HF])
    ax.imshow(ep.frame(s), extent=(0, PW, PH, 0), interpolation="none")
    pts, tt, vv = ep.path(s)
    if len(pts) >= 2:
        VC.band(ax, pts, tt * 100.0 / ep.T, vv, np.ones(len(pts), bool), PW, PH, lw=3.0)
    p0 = pts[0]
    ax.plot(p0[0], p0[1], "o", ms=9, mfc="white", mec=INK, mew=1.6, zorder=6)
    i = int(np.clip(np.round(s * (len(ep.fr_s) - 1) / ep.T), 0, len(ep.fr_s) - 1))
    VC.frustum(ax, ep.to_panel(ep.fr_xy[i]), ep.fr_vis[i], ep.fr_z[i], ep.step_colour(step), k=1.0, fill=False)
    pe = pts[-1]
    ax.plot(pe[0], pe[1], "o", ms=10, mfc=ep.step_colour(step), mec="white", mew=2.0, zorder=7, alpha=1.0 if vv[-1] else 0.6)
    ax.set_xlim(0, PW); ax.set_ylim(PH, 0); ax.axis("off")
    bx = WF / 2 - BAR_W / 2
    bg.text(WF / 2, BAR_Y - 22, "Surfaces are coloured by the step at which Seen2Map first observes them", fontsize=18, ha="center", va="center", color=MUTED)
    n = ep.T + 1
    for b, (c, lab) in enumerate(zip(VC.PAL4, bin_labels(ep.E))):
        e0, e1 = ep.E[b] / n * BAR_W, ep.E[b + 1] / n * BAR_W
        bg.add_patch(Rectangle((bx + e0 + 2, BAR_Y), e1 - e0 - 4, BAR_H, fc="#E7E8EB", ec="none"))
        fill = np.clip((s + 1 - ep.E[b]) / (ep.E[b + 1] - ep.E[b]), 0, 1) * (e1 - e0 - 4)
        if fill > 0:
            bg.add_patch(Rectangle((bx + e0 + 2, BAR_Y), fill, BAR_H, fc=c, ec="none"))
        bg.text(bx + 0.5 * (e0 + e1), BAR_Y + BAR_H + 24, lab, fontsize=18, ha="center", va="center", color=MUTED)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def fade(buf, a):
    f = buf.astype(np.float32)
    f[..., :3] = f[..., :3] * (1 - a) + 255.0 * a
    return f.round().astype(np.uint8)


def single(domain):
    """v2 (user 2026-12-05): one video per episode of selection_v2.csv (the website switches between them); fades in from white and
    out to white (loops), longer final hold. -> <domain>/video2_v2_<domain><i>_<short>{.mp4,_web.mp4,_poster.jpg}"""
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "selection_v2.csv"))) if r["domain"] == domain]
    odir = os.path.join(HERE, domain)
    fig = plt.figure(figsize=(WF / 100, HF / 100), dpi=100)
    info = []
    for r in rows:
        ep = Episode(domain, r["case"], r["render"])
        short = (r["case"].split(":")[0] if domain == "outdoor" else r["case"].split("_L")[0][:5] + "_L" + r["case"].split("_L")[1].split("_S")[0])
        name = f"video2_v2_{domain}{r['index']}_{short}"
        out = os.path.join(odir, name + ".mp4")
        enc = subprocess.Popen([VC.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{WF}x{HF}", "-r", "30", "-i",
                                "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart",
                                out], stdin=subprocess.PIPE)
        G = GROW[domain]
        sched = [0.0] * HOLD0 + [ep.T * (n + 1) / G for n in range(G)] + [float(ep.T)] * HOLD1_SINGLE
        last, n_fr = None, 0
        for j, s in enumerate(sched):
            buf = draw(fig, ep, s) if (last is None or s != sched[j - 1]) else last
            enc.stdin.write((fade(buf, 1.0 - (j + 1) / (FADE + 1)) if j < FADE else buf).tobytes()); n_fr += 1
            last = buf
        for q in range(FADE):
            enc.stdin.write(fade(last, (q + 1) / FADE).tobytes()); n_fr += 1
        enc.stdin.close(); enc.wait()
        Image.fromarray(last[..., :3]).resize((960, 720), Image.LANCZOS).save(os.path.join(odir, name + "_poster.jpg"), quality=88, optimize=True,
                                                                            progressive=True)
        web = os.path.join(odir, name + "_web.mp4")
        subprocess.run([VC.FFMPEG, "-y", "-loglevel", "error", "-i", out, "-an", "-vf", "scale=960:720:flags=lanczos", "-c:v", "libx264", "-preset",
                        "slow", "-tune", "animation", "-crf", "25", "-maxrate", "2M", "-bufsize", "4M", "-pix_fmt", "yuv420p", "-profile:v", "high",
                        "-threads", "2", "-movflags", "+faststart", web], check=True)
        info.append({**r, "title": ep.title, "frames": n_fr, "seconds": round(n_fr / 30, 2), "final_shown": round(float(ep.cov[-1]), 4),
                     "mb": round(os.path.getsize(out) / 1e6, 2), "web_mb": round(os.path.getsize(web) / 1e6, 2)})
        print("wrote", name, json.dumps(info[-1]), flush=True)
        del ep
    json.dump(info, open(os.path.join(odir, f"video2_v2_{domain}_episodes.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=("indoor", "outdoor"))
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--v2", action="store_true", help="one video per episode of selection_v2.csv")
    a = ap.parse_args()
    if a.v2:
        return single(a.domain)
    cases = [r["case"] for r in csv.DictReader(open(os.path.join(HERE, "selection.csv"))) if r["domain"] == a.domain]
    odir = os.path.join(HERE, a.domain)
    os.makedirs(odir, exist_ok=True)
    name = f"video2_{a.domain}_{a.tag}" + ("_preview" if a.preview else "")
    out = os.path.join(odir, name + ".mp4")
    fig = plt.figure(figsize=(WF / 100, HF / 100), dpi=100)
    enc = subprocess.Popen([VC.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{WF}x{HF}", "-r", "30", "-i", "-",
                            "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", out],
                           stdin=subprocess.PIPE)
    sheet, n_fr, info = [], 0, []
    for ei, case in enumerate(cases):
        ep = Episode(a.domain, case)
        G = GROW[a.domain]
        sched = [0.0] * HOLD0 + [ep.T * (n + 1) / G for n in range(G)] + [float(ep.T)] * HOLD1
        if a.preview:
            sched = [0.0] * 4 + sched[HOLD0:HOLD0 + G:4] + [float(ep.T)] * 8
        last = None
        for j, s in enumerate(sched):
            buf = draw(fig, ep, s) if (last is None or s != sched[j - 1]) else last
            if j < FADE:
                buf_out = fade(buf, 1.0 - (j + 1) / (FADE + 1))
            else:
                buf_out = buf
            enc.stdin.write(buf_out.tobytes()); n_fr += 1
            if j in (HOLD0 + G // 8, HOLD0 + G // 2) or j == len(sched) - 1:
                sheet.append(buf[..., :3].copy())
            last = buf
        if ei == 0 and not a.preview:
            Image.fromarray(last[..., :3]).resize((960, 720), Image.LANCZOS).save(os.path.join(odir, f"video2_{a.domain}_{a.tag}_poster.jpg"),
                                                                              quality=88, optimize=True, progressive=True)
        for q in range(FADE):
            enc.stdin.write(fade(last, (q + 1) / FADE).tobytes()); n_fr += 1
        info.append({"case": case, "title": ep.title, "T": ep.T, "final": round(float(ep.cov[-1]), 4), "view": ep.meta.get("view")})
        print("episode", case, ep.title, "final", round(float(ep.cov[-1]), 4), flush=True)
        del ep
    enc.stdin.close(); enc.wait()
    print("wrote", out, n_fr, "frames", round(n_fr / 30, 1), "s", round(os.path.getsize(out) / 1e6, 1), "MB", flush=True)
    th = [Image.fromarray(s).resize((480, 360), Image.LANCZOS) for s in sheet]
    cs = Image.new("RGB", (480 * 3, 360 * max(1, -(-len(th) // 3))), "white")
    for q, im in enumerate(th):
        cs.paste(im, ((q % 3) * 480, (q // 3) * 360))
    cs.save(os.path.join(odir, name + "_sheet.jpg"), quality=88)
    if not a.preview:
        web = os.path.join(odir, f"video2_{a.domain}_{a.tag}_web.mp4")
        subprocess.run([VC.FFMPEG, "-y", "-loglevel", "error", "-i", out, "-an", "-vf", "scale=960:720:flags=lanczos", "-c:v", "libx264", "-preset", "slow",
                        "-tune", "animation", "-crf", "25", "-maxrate", "2M", "-bufsize", "4M", "-pix_fmt", "yuv420p", "-profile:v", "high", "-threads", "2",
                        "-movflags", "+faststart", web], check=True)
        print("wrote", web, round(os.path.getsize(web) / 1e6, 1), "MB", flush=True)
        json.dump(info, open(os.path.join(odir, f"video2_{a.domain}_{a.tag}_episodes.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

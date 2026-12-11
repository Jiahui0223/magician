"""Supplementary Video 1 v3 (user 2026-11-22): several scenes in ONE video, played one after the other (each scene runs until both methods
have finished and the faster one has orbited its map while waiting, exactly as v1.1), with a short fade through white between scenes.
Text (user): scene name only, centred at the top (no start index, no global planning clock, no top-right subtitle); per side: method,
"Step n / 100 · Time t s · Coverage c %" -> "Finished 100 steps in T s · Coverage c %"; bottom: the first-seen colour legend and one short
note in three parts (time definition · playback speed · camera motion), no protocol names.
Frames: the v1.1 panel renders (video1_render.py --version v1, real planning-time clock) of every segment; drawing helpers imported
from video1_compose.py. Output: video1_v3.mp4 (1920 x 1080, 30 fps, H.264 crf 18) + video1_v3_sheet.jpg.
Usage: video1_compose_v3.py [--segments barts:2 bridge:3 neuschwanstein:0] [--every N --sheet_only]"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import video1_compose as VC  # noqa: E402  (band, frustum, step_colour, palette, paths, ffmpeg)

plt, Image, Rectangle = VC.plt, VC.Image, VC.Rectangle
WF, HF, PX, PW, PH = VC.WF, VC.HF, VC.PX, VC.PW, VC.PH
PY = 118
NAMES = dict(VC.NAMES, neuschwanstein="Neuschwanstein Castle", alhambra="Alhambra", eiffel="Eiffel Tower")
FADE = 10                                                              # frames out + frames in between two scenes


def load_segment(scene, start):
    tag = f"{scene}_s{start}"
    dirs = [os.path.join(VC.SRC, tag, "v1_rt", m) for m, _, _ in VC.METHODS]
    tls = [json.load(open(os.path.join(d, "timeline.json"))) for d in dirs]
    n = len(tls[0]["frames"])
    assert all(len(t["frames"]) == n for t in tls) and all(t["clock"]["mode"] == "rt" for t in tls), tag
    return {"scene": scene, "start": start, "dirs": dirs, "tls": tls, "n": n, "speed": tls[0]["clock"]["speed"]}


def draw(fig, seg, i):
    fig.clf()
    bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, WF); bg.set_ylim(HF, 0)
    bg.text(WF / 2, 30, NAMES.get(seg["scene"], seg["scene"]), fontsize=24, ha="center", va="center", color=VC.INK, fontweight="bold")
    for j, ((m, lab, col), d, tl) in enumerate(zip(VC.METHODS, seg["dirs"], seg["tls"])):
        fr = tl["frames"][i]
        cam_s = fr["cam_s"]
        step = int(np.clip(np.floor(cam_s + 1e-6), 0, 100))
        x0 = PX[j]
        cov = tl["cov"][step]
        bg.text(x0 + PW / 2, 70, lab, fontsize=23, ha="center", va="center", color=col, fontweight="bold" if j == 0 else "normal")
        if fr["phase"] in ("hold", "fly", "orbit", "end"):
            tot = tl["clock"]["T_steps"][m][100]
            bg.text(x0 + PW / 2, 101, f"Finished 100 steps in {tot:.0f} s   ·   Coverage {100 * cov:.1f} %", fontsize=17, ha="center",
                    va="center", color=col, fontweight="bold")
        else:
            tm = min(fr["clock"], tl["clock"]["T_steps"][m][100])
            bg.text(x0 + PW / 2, 101, f"Step {step} / 100   ·   Time {tm:.0f} s   ·   Coverage {100 * cov:.1f} %", fontsize=17,
                    ha="center", va="center", color=VC.INK)
        ax = fig.add_axes([x0 / WF, 1 - (PY + PH) / HF, PW / WF, PH / HF])
        ax.imshow(np.asarray(Image.open(os.path.join(d, f"f_{i:05d}.png"))), extent=(0, PW, PH, 0), interpolation="bilinear")
        z = np.load(os.path.join(d, f"f_{i:05d}.npz"))
        t = z["path_t"]
        k = int(np.searchsorted(t, cam_s, side="right"))
        k0 = int(np.searchsorted(t, cam_s - 8.0)) if fr["phase"] in ("intro", "steps") else 0
        if k - k0 >= 2:
            VC.band(ax, z["path_xy"][k0:k], t[k0:k], z["path_vis"][k0:k], z["path_z"][k0:k] > 0.6 * tl["unit"], PW, PH)
        VC.frustum(ax, z["fr_xy"], z["fr_vis"], z["fr_z"], VC.step_colour(step), k=1.0, fill=False)
        ax.set_xlim(0, PW); ax.set_ylim(PH, 0); ax.axis("off")
        ax.add_patch(Rectangle((0.5, 0.5), PW - 1, PH - 1, fc="none", ec="#D0D0D0", lw=1.0, zorder=10))
    labels = ["0–20", "21–50", "51–70", "71–100"]
    xs = WF / 2 - (250 + 150 * 4) / 2
    bg.text(xs, 1026, "First observed at step:", fontsize=17, va="center", ha="left", color=VC.INK)
    x = xs + 250
    for c, l in zip(VC.PAL4, labels):
        bg.add_patch(Rectangle((x, 1015), 30, 22, fc=c, ec="none"))
        bg.text(x + 38, 1026, l, fontsize=17, va="center", ha="left", color=VC.INK)
        x += 150
    notes = ["Time: planning time per step, measured on one NVIDIA L40S GPU", f"Playback: {seg['speed']:.0f}× real time",
             "The camera moves to the next view while the step is being planned"]
    for xc, s in zip((WF * 0.22, WF * 0.50, WF * 0.77), notes):
        bg.text(xc, 1062, s, fontsize=13.5, va="center", ha="center", color="#555555")
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def fade(buf, a):
    """blend towards white by a in [0, 1]"""
    f = buf.astype(np.float32)
    f[..., :3] = f[..., :3] * (1 - a) + 255.0 * a
    return f.round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", default=["barts:2", "bridge:3", "neuschwanstein:0"])
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--sheet_only", action="store_true")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--tag", default="video1_v3")
    a = ap.parse_args()
    segs = [load_segment(s.split(":")[0], int(s.split(":")[1])) for s in a.segments]
    fig = plt.figure(figsize=(WF / 100, HF / 100), dpi=100)
    out = os.path.join(HERE, f"{a.tag}.mp4")
    enc = None if a.sheet_only else subprocess.Popen(
        [VC.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{WF}x{HF}", "-r", "30", "-i", "-", "-c:v", "libx264",
         "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    total = sum(s["n"] for s in segs)
    want = set(np.linspace(0, total - 1, 12).round().astype(int).tolist())
    sheet, off = [], 0
    for si, seg in enumerate(segs):
        idx = list(range(seg["n"]))[::a.every]
        last = None
        for n, i in enumerate(idx):
            buf = draw(fig, seg, i)
            if si > 0 and n < FADE:                                     # fade in from white
                buf = fade(buf, 1.0 - (n + 1) / (FADE + 1))
            if enc is not None:
                enc.stdin.write(buf.tobytes())
            if (off + i) in want or (a.every > 1 and n % max(1, len(idx) // 4) == 0):
                sheet.append(buf[..., :3].copy())
            last = buf
        if si < len(segs) - 1 and enc is not None:                       # fade out to white
            for q in range(FADE):
                enc.stdin.write(fade(last, (q + 1) / FADE).tobytes())
        off += seg["n"]
        print("segment", seg["scene"], seg["start"], seg["n"], "frames", flush=True)
    if enc is not None:
        enc.stdin.close(); enc.wait()
        print("wrote", out, round(os.path.getsize(out) / 1e6, 1), "MB", flush=True)
    th = [Image.fromarray(s).resize((640, 360), Image.LANCZOS) for s in sheet[:12]]
    cs = Image.new("RGB", (640 * 3, 360 * max(1, -(-len(th) // 3))), "white")
    for q, im in enumerate(th):
        cs.paste(im, ((q % 3) * 640, (q // 3) * 360))
    cs.save(os.path.join(HERE, f"{a.tag}_sheet.jpg"), quality=88)


if __name__ == "__main__":
    main()

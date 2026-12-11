"""Supplementary Video 1: side-by-side composition + H.264 encoding (seen2scene env, CPU, ffmpeg from the same env).
Left = Seen2Map (Ours), right = MAGICIAN, same scene / start / timeline (rendered by video1_render.py). Per frame:
  header   method name, "Step n / 100", official coverage of that step (record coverage_official, the number of Table 1);
  panel    base render + smoothed camera path up to the current step (v1 while exploring: the last 8 steps only) (Fig. 3 band: dark shadow, white halo, step colour; parts behind
           the drawn surface faded) + the agent's camera frustum (dark lines; hidden parts dashed);
  footer   first-seen colour legend (+ "not observed yet" grey in v2).
Output: experiments/cvpr_results/supplementary/fig/video1/video1_<version>_<scene>_s<k>.mp4 (1920 x 1080, 30 fps, H.264 crf 18,
yuv420p) + a contact sheet _sheet.jpg. Usage: video1_compose.py --scene bridge --start 3 --version v1 [--frames 0 100] [--every 1]"""
import argparse, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "fig1", "scripts"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
import f1_palette as FP  # noqa: E402

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
SRC = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "video1")
FFMPEG = os.path.join(os.path.dirname(sys.executable), "ffmpeg")
TRAJ = FP.traj_cmap()
PAL4 = FP.PAL4_HEX
METHODS = (("V3-T0-D1", "Seen2Map (Ours)", "#D55E00"), ("MAG-B", "MAGICIAN", "#333333"))
NAMES = {"bridge": "Manhattan Bridge", "barts": "Barts", "sestino_museum": "Sestino Museum", "sofia_church": "St. Sofia",
         "dunnottar": "Dunnottar Castle", "bannerman": "Bannerman Castle", "redeemer": "Christ the Redeemer", "liberty": "Statue of Liberty",
         "pisa": "Leaning Tower of Pisa", "fushimi": "Fushimi Inari"}
VTITLE = {"v1": "Map built from the agent's observations (follow camera)", "v2": "Fixed overview: surfaces painted when first observed"}
WF, HF = 1920, 1080
PX, PY, PW, PH = (14, 966), 118, 940, 880                            # panel origins / size (px)
INK = "#1F2430"


def band(ax, xy, tt, vis, front, W, H, lw=2.6):
    ok = front & np.isfinite(xy).all(1) & (np.abs(xy[:, 0] - W / 2) < 3 * W) & (np.abs(xy[:, 1] - H / 2) < 3 * H)
    seg = np.stack([xy[:-1], xy[1:]], 1)
    s_ok = ok[:-1] & ok[1:]
    s_vis = s_ok & vis[:-1] & vis[1:]
    cols = TRAJ(np.clip(0.5 * (tt[:-1] + tt[1:]) / 100.0, 0, 1))
    hid = s_ok & ~s_vis
    if hid.any():
        c = cols[hid].copy()
        c[:, 3] = 0.35
        ax.add_collection(LineCollection(seg[hid], colors=c, linewidths=lw * 0.8, capstyle="round", zorder=3))
    if s_vis.any():
        ax.add_collection(LineCollection(seg[s_vis], colors=(0, 0, 0, 0.35), linewidths=lw + 2.6, capstyle="round", zorder=4))
        ax.add_collection(LineCollection(seg[s_vis], colors="white", linewidths=lw + 1.6, capstyle="round", zorder=4.1))
        ax.add_collection(LineCollection(seg[s_vis], colors=cols[s_vis], linewidths=lw, capstyle="round", zorder=4.2))


def frustum(ax, fxy, fvis, fz, colour, k=1.0, fill=True):
    """agent camera frustum glyph. k < 1 shrinks it towards the apex: the corners are the projected points at fraction k of the
    apex -> corner edges (exact: stored samples, linear interpolation between neighbours), the base is the straight 2D polygon through
    them (perspective maps 3D lines to 2D lines)."""
    n = fxy.shape[1]
    q = k * (n - 1)
    i0, w = int(np.floor(q)), q - np.floor(q)
    i1 = min(i0 + 1, n - 1)
    m = int(round(q)) + 1
    if not (fz[:4, :m] > 0).all():
        return
    corners = (1 - w) * fxy[:4, i0] + w * fxy[:4, i1]
    cvis = fvis[:4, min(int(round(q)), n - 1)]
    segs, vis = [], []
    for e in range(4):                                                  # apex -> corner
        xy = np.concatenate([fxy[e, :i0 + 1], corners[e][None]])
        v = np.concatenate([fvis[e, :i0 + 1], [cvis[e]]])
        segs += list(np.stack([xy[:-1], xy[1:]], 1)); vis += list(v[:-1] & v[1:])
    for e in range(4):                                                  # base
        segs.append(np.stack([corners[e], corners[(e + 1) % 4]])); vis.append(bool(cvis[e] & cvis[(e + 1) % 4]))
    segs, vis = np.array(segs), np.array(vis)
    if (~vis).any():
        ax.add_collection(LineCollection(segs[~vis], colors=(0.12, 0.14, 0.19, 0.45), linewidths=1.0, linestyles=(0, (2, 2)), zorder=5))
    if vis.any():
        ax.add_collection(LineCollection(segs[vis], colors="white", linewidths=3.4, zorder=5.1, capstyle="round"))
        ax.add_collection(LineCollection(segs[vis], colors=INK, linewidths=1.7, zorder=5.2, capstyle="round"))
    if fill:
        ax.fill(corners[:, 0], corners[:, 1], color=colour, alpha=0.28, zorder=4.9, lw=0)


def step_colour(s):
    return PAL4[int(np.clip(np.searchsorted(FP.EDGES, s, side="right") - 1, 0, 3))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--version", required=True, choices=("v1", "v2"))
    ap.add_argument("--frames", type=int, nargs=2, default=None)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--sheet_only", action="store_true")
    ap.add_argument("--clock", default="rt", choices=("rt", "step"), help="v1: rt = real planning-time clock (v1.1), step = pilot")
    a = ap.parse_args()
    rt = a.version == "v1" and a.clock == "rt"
    tag = f"{a.scene}_s{a.start}"
    dirs = [os.path.join(SRC, tag, a.version + ("_rt" if rt else ""), m) for m, _, _ in METHODS]
    tls = [json.load(open(os.path.join(d, "timeline.json"))) for d in dirs]
    n_fr = len(tls[0]["frames"])
    assert all(len(t["frames"]) == n_fr for t in tls), "timelines differ in length"
    if not rt:
        assert all(t["frames"] == tls[0]["frames"] for t in tls), "step timelines differ"
    rng = list(range(n_fr) if a.frames is None else range(a.frames[0], min(a.frames[1], n_fr)))[::a.every]
    fig = plt.figure(figsize=(WF / 100, HF / 100), dpi=100)
    vname = "v1.1" if rt else a.version
    out = os.path.join(HERE, f"video1_{vname}_{tag}.mp4")
    enc = None
    if not a.sheet_only:
        enc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{WF}x{HF}", "-r", "30",
                                "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-threads", "2",
                                "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    sheet_ids = set(np.linspace(0, len(rng) - 1, 12).round().astype(int).tolist())
    sheet = []
    for n, i in enumerate(rng):
        fig.clf()
        bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, WF); bg.set_ylim(HF, 0)
        bg.text(18, 26, f"{NAMES.get(a.scene, a.scene)} (start {a.start})", fontsize=19, va="center", ha="left", color=INK)
        bg.text(WF - 18, 26, VTITLE[a.version], fontsize=15, va="center", ha="right", color="#555555")
        if rt:
            clock = min(tls[0]["frames"][i]["clock"], max(T[100] for T in tls[0]["clock"]["T_steps"].values()))   # stops when both are done
            bg.text(WF / 2, 26, f"Planning time {clock:5.0f} s", fontsize=21, va="center", ha="center", color=INK, fontweight="bold")
        for j, ((m, lab, col), d, tl) in enumerate(zip(METHODS, dirs, tls)):
            fr = tl["frames"][i]
            cam_s = fr["cam_s"]
            step = int(np.clip(np.floor(cam_s + 1e-6), 0, 100))
            x0 = PX[j]
            cov = tl["cov"][step]
            bg.text(x0 + PW / 2, 62, lab, fontsize=25, ha="center", va="center", color=col, fontweight="bold" if j == 0 else "normal")
            if rt and fr["phase"] in ("hold", "fly", "orbit", "end"):
                tot = tl["clock"]["T_steps"][m][100]
                bg.text(x0 + PW / 2, 97, f"Finished 100 steps in {tot:.0f} s      Coverage {100 * cov:5.1f} %", fontsize=17, ha="center",
                        va="center", color=col, fontweight="bold")
            elif rt:
                tm = min(fr["clock"], tl["clock"]["T_steps"][m][100])
                bg.text(x0 + PW / 2, 97, f"Step {step:3d} / 100      Time {tm:4.0f} s      Coverage {100 * cov:5.1f} %", fontsize=17,
                        ha="center", va="center", color=INK)
            else:
                bg.text(x0 + PW / 2, 97, f"Step {step:3d} / 100      Coverage {100 * cov:5.1f} %", fontsize=17, ha="center", va="center", color=INK)
            ax = fig.add_axes([x0 / WF, 1 - (PY + PH) / HF, PW / WF, PH / HF])
            img = np.asarray(Image.open(os.path.join(d, f"f_{i:05d}.png")))
            ax.imshow(img, extent=(0, PW, PH, 0), interpolation="bilinear")
            z = np.load(os.path.join(d, f"f_{i:05d}.npz"))
            t = z["path_t"]
            k = int(np.searchsorted(t, cam_s, side="right"))
            k0 = int(np.searchsorted(t, cam_s - 8.0)) if (a.version == "v1" and fr["phase"] in ("intro", "steps")) else 0   # v1: 8-step tail
            zmin = 0.6 * tl["unit"] if a.version == "v1" else 0.0            # v1: no path points right in front of the follow camera
            if k - k0 >= 2:
                band(ax, z["path_xy"][k0:k], t[k0:k], z["path_vis"][k0:k], z["path_z"][k0:k] > zmin, PW, PH)
            frustum(ax, z["fr_xy"], z["fr_vis"], z["fr_z"], step_colour(step), k=1.0, fill=a.version == "v2")
            ax.set_xlim(0, PW); ax.set_ylim(PH, 0); ax.axis("off")
            ax.add_patch(Rectangle((0.5, 0.5), PW - 1, PH - 1, fc="none", ec="#D0D0D0", lw=1.0, zorder=10))
        # legend
        labels = ["0–20", "21–50", "51–70", "71–100"]
        items = list(zip(PAL4, labels)) + ([("#DCDCDC", "not observed yet")] if a.version == "v2" else [])
        xs = WF / 2 - (270 + 150 * len(items) + (80 if a.version == "v2" else 0)) / 2
        bg.text(xs, 1026, "First observed at step:", fontsize=17, va="center", ha="left", color=INK)
        x = xs + 250
        for c, l in items:
            bg.add_patch(Rectangle((x, 1015), 30, 22, fc=c, ec="none"))
            bg.text(x + 38, 1026, l, fontsize=17, va="center", ha="left", color=INK)
            x += 150 if l != "not observed yet" else 230
        if rt:
            bg.text(WF / 2, 1060, f"Time = measured planning time of each step (one NVIDIA L40S per planner, Table 2 protocol); the video plays at "
                    f"{tls[0]['clock']['speed']:.0f}\u00d7 real time; the camera moves to the next pose while the step is planned.",
                    fontsize=12.5, va="center", ha="center", color="#555555")
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        if enc is not None:
            enc.stdin.write(buf.tobytes())
        if n in sheet_ids:
            sheet.append(buf[..., :3].copy())
        if n % 100 == 0:
            print("frame", i, "of", n_fr, flush=True)
    if enc is not None:
        enc.stdin.close()
        enc.wait()
        print("wrote", out, round(os.path.getsize(out) / 1e6, 1), "MB", flush=True)
    th = [Image.fromarray(s).resize((640, 360), Image.LANCZOS) for s in sheet]
    cs = Image.new("RGB", (640 * 3, 360 * (-(-len(th) // 3))), "white")
    for q, im in enumerate(th):
        cs.paste(im, ((q % 3) * 640, (q // 3) * 360))
    cs.save(os.path.join(HERE, f"video1_{vname}_{tag}_sheet.jpg"), quality=88)


if __name__ == "__main__":
    main()

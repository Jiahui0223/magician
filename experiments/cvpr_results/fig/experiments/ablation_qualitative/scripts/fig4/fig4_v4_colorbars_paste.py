"""Fig. 4 v4: depth colour bars for copy-paste at a fixed final size (user 2026-11-15: the image is pasted and set to height 1.3 x
width 0.46, the size of the old stand-alone colorbar_depth.png in the layout).

Design = the old stand-alone colour bar (fig4_v4_sources.colorbar): vertical bar, one rotated label "depth (scene units)" / "depth (m)",
ticks every 10 scene units (outdoor) / 1 m (indoor) inside the row scale; the label is set on two lines ("depth" / "(unit)") because one
line limits the font to 5.25 pt (its length, not the width, was the binding constraint). Same colormap (fig4_panels.cmap, viridis_r), same row scale
(vmin / vmax from each row's extras/data.npz), same font (STIX). The canvas has EXACTLY the aspect width : height = 0.46 : 1.3, so the
pasted image is not distorted when set to that size; the bar spans 90 % of the height (top / bottom margins hold the end tick labels).
Font size: the largest of 8 ... 4.5 pt (relative to a 0.46 x 1.3 in canvas) at which every row's text fits inside the canvas, the same
for the three rows. 2000 dpi PNG (920 x 2600 px) + vector PDF / SVG. Nothing existing is overwritten.
Output: final3_by_row/<row>/colorbar_depth_paste_1.3x0.46.{png,pdf,svg} + final3_by_row/colorbars_paste_preview.png. seen2scene env, CPU."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_panels as FP  # noqa: E402

plt = FP.plt
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 7))
ROOT = os.path.join(REPO, "experiments", "cvpr_results", "fig", "fig4", "fig4_v4_sources", "final3_by_row")
ROWS = ("row1_bannerman", "row2_colosseum", "row3_QUCTc6BB5sX_L1")
W, H = 0.46, 1.3                                                            # canvas (aspect = the pasted size)
X0, BW, M = 0.035, 0.085, 0.065                                             # bar left, bar width, top / bottom margin
DPI = 2000
NAME = "colorbar_depth_paste_1.3x0.46"
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_v4_colorbars_paste.py"}, "png": {"Software": "EXP9 fig4_v4_colorbars_paste.py"},
        "svg": {"Creator": "EXP9 fig4_v4_colorbars_paste.py", "Date": None}}


def load(row):
    z = np.load(os.path.join(ROOT, row, "extras", "data.npz"))
    meta = json.loads(str(z["meta_json"]))
    return float(z["vmin"]), float(z["vmax"]), meta["domain"], meta["depth_unit"]


def draw(vmin, vmax, domain, unit, fs, two_line=True):
    fig = plt.figure(figsize=(W, H))
    cax = fig.add_axes([X0 / W, M / H, BW / W, (H - 2 * M) / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=FP.cmap(), norm=plt.Normalize(vmin, vmax)), cax=cax)
    cb.outline.set_linewidth(0.5)
    step = 10.0 if domain == "outdoor" else 1.0                             # = old stand-alone colour bars
    ticks = [0.0 if abs(t) < 1e-9 else float(t) for t in np.arange(np.ceil(vmin / step - 1e-9) * step, vmax + 1e-9, step)]   # no "-0"
    cb.set_ticks(ticks)
    cb.ax.set_yticklabels([f"{t:.0f}" for t in ticks])
    cb.ax.tick_params(labelsize=fs, length=2.0, width=0.5, pad=1.2)
    cb.set_label(f"depth\n({unit})" if two_line else f"depth ({unit})", fontsize=fs, labelpad=2.0, linespacing=0.95)
    return fig, ticks


def fits(fig, tol=0.0):
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())                      # inches
    return bb.x0 >= tol and bb.y0 >= tol and bb.x1 <= W - tol and bb.y1 <= H - tol, (round(bb.x1, 3), round(bb.y0, 3), round(bb.y1, 3))


def main():
    rows = {r: load(r) for r in ROWS}
    fs = None
    for cand in np.arange(8.0, 4.49, -0.25):
        ok = True
        for r, (vmin, vmax, dom, unit) in rows.items():
            fig, _ = draw(vmin, vmax, dom, unit, cand)
            ok &= fits(fig)[0]
            plt.close(fig)
        if ok:
            fs = float(cand)
            break
    assert fs is not None, "text does not fit at 4.5 pt"
    out = []
    for r, (vmin, vmax, dom, unit) in rows.items():
        fig, ticks = draw(vmin, vmax, dom, unit, fs)
        ok, ext = fits(fig)
        base = os.path.join(ROOT, r, NAME)
        for ext_ in ("png", "pdf", "svg"):
            fig.savefig(f"{base}.{ext_}", dpi=DPI, facecolor="white", metadata=META[ext_])
        plt.close(fig)
        out.append(base + ".png")
        print(r, f"scale {vmin:g}-{vmax:g} {unit}", "ticks", ticks, f"font {fs} pt", "text extent (x1, y0, y1 in)", ext, "fits", ok)
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in out]
    gap = 120
    P = Image.new("RGB", (sum(i.size[0] for i in ims) + gap * (len(ims) - 1), ims[0].size[1]), "white")
    x = 0
    for im in ims:
        P.paste(im, (x, 0))
        x += im.size[0] + gap
    P.save(os.path.join(ROOT, "colorbars_paste_preview.png"))
    for p in out:
        im = Image.open(p)
        print(os.path.relpath(p, REPO), im.size, "aspect w/h", round(im.size[0] / im.size[1], 4), "target", round(W / H, 4))


if __name__ == "__main__":
    main()

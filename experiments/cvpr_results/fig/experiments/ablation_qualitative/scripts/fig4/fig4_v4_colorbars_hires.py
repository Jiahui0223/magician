"""Fig. 4 v4: sharp depth colour bars for the three final rows (user 2026-11-15: the colour bars right of the composite were blurry).

Why blurry: fig4_v4_sources.py writes the composite and the stand-alone colour bars as 300-dpi rasters (stand-alone ~194 x 500 px,
5.3-6 pt text), so they soften as soon as they are enlarged. Here the SAME colour bars are re-drawn (same colormap fig4_panels.cmap()
= viridis_r, same row scale vmin / vmax read from each row's extras/data.npz, same font STIX) at 1200 dpi plus vector PDF / SVG.
No data is recomputed; nothing existing is overwritten.

Two variants per row, both with the composite's geometry (bar 0.06 in wide x one panel height 0.502 in, 5.3 pt text, two-line label).
Fixed canvas 0.45 x 0.622 in (540 x 746 px at 1200 dpi) for every file; the bar spans x 0.06-0.12 in, y 0.06-0.562 in from the
bottom-left corner, so it lines up with a panel of the same height when placed at the same scale:
  colorbar_depth_hires        : ticks exactly as in fig4_v4_composite (4 evenly spaced values rounded to the unit step)
  colorbar_depth_hires_round  : round tick values inside the scale (matplotlib MaxNLocator), easier to read
Output: experiments/cvpr_results/fig/fig4/fig4_v4_sources/final3_by_row/<row>/colorbar_depth_hires{,_round}.{png,pdf,svg}
        + final3_by_row/colorbars_hires_preview.png. seen2scene env, CPU."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_panels as FP  # noqa: E402

plt = FP.plt
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, *[".."] * 7))
ROOT = os.path.join(REPO, "experiments", "cvpr_results", "fig", "fig4", "fig4_v4_sources", "final3_by_row")
ROWS = ("row1_bannerman", "row2_colosseum", "row3_QUCTc6BB5sX_L1")
DPI = 1200
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_v4_colorbars_hires.py"}, "png": {"Software": "EXP9 fig4_v4_colorbars_hires.py"},
        "svg": {"Creator": "EXP9 fig4_v4_colorbars_hires.py", "Date": None}}
BAR_W, BAR_H = 0.06, 0.502                                                  # inches, = composite (pw * GH / GW with pw = 0.894)


def draw(vmin, vmax, domain, unit, round_ticks):
    fig = plt.figure(figsize=(0.45, BAR_H + 0.12))
    cax = fig.add_axes([0.06 / 0.45, 0.06 / (BAR_H + 0.12), BAR_W / 0.45, BAR_H / (BAR_H + 0.12)])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=FP.cmap(), norm=plt.Normalize(vmin, vmax)), cax=cax)
    cb.outline.set_linewidth(0.4)
    step = FP.UNIT[domain][2]
    if round_ticks:
        ticks = [t for t in MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(vmin, vmax) if vmin - 1e-9 <= t <= vmax + 1e-9]
    else:                                                                   # = fig4_v4_sources.composite
        ticks = list(np.round(np.linspace(vmin, vmax, 4) / step) * step)
    cb.set_ticks(ticks)
    whole = all(abs(t - round(t)) < 1e-9 for t in ticks)
    cb.ax.set_yticklabels([f"{t:.0f}" if (step >= 1 or (round_ticks and whole)) else f"{t:.1f}" for t in ticks])
    cb.ax.tick_params(labelsize=5.3, length=1.5, width=0.4, pad=1)
    cb.set_label("depth\n(scene units)" if unit == "scene units" else "depth\n(m)", fontsize=5.3, labelpad=1.5, linespacing=0.95)
    return fig, ticks


def main():
    out = []
    for row in ROWS:
        z = np.load(os.path.join(ROOT, row, "extras", "data.npz"))
        meta = json.loads(str(z["meta_json"]))
        vmin, vmax = float(z["vmin"]), float(z["vmax"])
        domain, unit = meta["domain"], meta["depth_unit"]
        for suffix, rt in (("", False), ("_round", True)):
            fig, ticks = draw(vmin, vmax, domain, unit, rt)
            base = os.path.join(ROOT, row, f"colorbar_depth_hires{suffix}")
            for ext in ("png", "pdf", "svg"):
                fig.savefig(f"{base}.{ext}", dpi=DPI, facecolor="white", metadata=META[ext])   # fixed canvas: bar at the same pixels in every file
            plt.close(fig)
            out.append(base + ".png")
            print(row, suffix or "(composite ticks)", f"scale {vmin:g}-{vmax:g} {unit}", "ticks", [round(t, 3) for t in ticks])
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in out]
    W = sum(i.size[0] for i in ims) + 40 * (len(ims) - 1)
    M = Image.new("RGB", (W, max(i.size[1] for i in ims)), "white")
    x = 0
    for im in ims:
        M.paste(im, (x, 0))
        x += im.size[0] + 40
    M.save(os.path.join(ROOT, "colorbars_hires_preview.png"))
    for p in out:
        print(os.path.relpath(p, REPO), Image.open(p).size)


if __name__ == "__main__":
    main()

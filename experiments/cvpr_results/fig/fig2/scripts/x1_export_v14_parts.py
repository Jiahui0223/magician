"""Fig. 2 v14: export the Stage 3 / closed-loop pieces as stand-alone files, exactly as used in layout/fig2_layout_v14.py (CPU).
  c1..c4        predicted new coverage tiles, same common crop as in the figure (transparent background; frame / label are drawn by the layout)
  lookahead     two-step lookahead tile (c* + its best next view c'), same crop
  value         value per candidate bar chart (vector PDF + 600-dpi PNG, transparent), c* first in magenta, others grey
  execute / depth   the real view after executing c* (RGB) and its real depth (copies with explicit names)
Output: assets/v14_parts/ + README.txt (which planner candidate each file is)."""
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(FIG, *[".."] * 4))
STATE = "neuschwanstein_s1_t4"
A3 = os.path.join(FIG, "assets", "stage3", STATE + "_")
OUT = os.path.join(FIG, "assets", "v14_parts")
os.makedirs(OUT, exist_ok=True)
z = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model", STATE + "_replay.npz"))
SC, PICK = z["scores_logged"], int(z["pick"])
o = list(np.argsort(-SC))
SHOW = [PICK, o[2], o[4], o[-1]]                                  # same rule as fig2_layout_v14.py
tiles = [A3 + f"simple_c{m}.png" for m in SHOW] + [A3 + "simple_twostep.png"]
bb = None
for p in tiles:
    ys, xs = np.where(np.asarray(Image.open(p).convert("RGBA"))[..., 3] > 0)
    b = (xs.min(), ys.min(), xs.max(), ys.max())
    bb = b if bb is None else (min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3]))
CR = (bb[0] - 20, bb[1] - 20, bb[2] + 20, bb[3] + 20)
lines = [f"Fig. 2 v14 parts. Decision step: {STATE} (neuschwanstein, start 1, step 4), exact planner replay (scores = closed-loop log).",
         f"common crop of the Stage 3 tiles (pixels of the 2344 x 1875 renders): {CR}", ""]
for n, (m, p) in enumerate(zip(SHOW, tiles)):
    name = f"c{n + 1}{'_cstar' if m == PICK else ''}_predicted_new_coverage.png"
    Image.open(p).convert("RGBA").crop(CR).save(os.path.join(OUT, name))
    lines.append(f"{name:42s} <- {os.path.basename(p)}   planner candidate {m}, value V = {SC[m]:.1f}, rank {o.index(m) + 1} of {len(SC)}")
Image.open(tiles[-1]).convert("RGBA").crop(CR).save(os.path.join(OUT, "lookahead_from_cstar.png"))
lines.append(f"{'lookahead_from_cstar.png':42s} <- {os.path.basename(tiles[-1])}   c* (magenta) + its best next view c' (orange)")
# value per candidate (same geometry and colours as in the figure: 0.72 x 0.40 in bars)
for f in ("Regular", "Bold", "Italic", "BoldItalic"):
    fp = f"/usr/share/fonts/liberation/LiberationSans-{f}.ttf"
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.bf": "Liberation Sans:bold", "pdf.fonttype": 42})
sc = np.sort(SC)[::-1]; nb = len(sc)
wbar, hbar = 0.72, 0.4
fig = plt.figure(figsize=(wbar + 0.06, hbar + 0.16)); fig.patch.set_alpha(0)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-0.03, wbar + 0.03); ax.set_ylim(-0.02, hbar + 0.14); ax.axis("off")
for i, v in enumerate(sc):
    ax.add_patch(plt.Rectangle((i * wbar / nb + 0.008, 0), wbar / nb - 0.016, hbar * v / sc[0], fc="#D81B60" if i == 0 else "#C3C8CF", ec="none"))
ax.plot([-0.02, wbar + 0.02], [0, 0], color="#3B4048", lw=0.5)
ax.text(wbar / nb / 2, hbar + 0.07, "$c^\\star$", fontsize=6.2, fontweight="bold", color="#D81B60", ha="center", va="center")
for e in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"value_per_candidate.{e}"), dpi=600, transparent=True)
lines.append(f"{'value_per_candidate.pdf / .png':42s} <- drawn from scores_logged (sorted, c* first): {np.round(sc, 1).tolist()}")
for src, dst, what in (("rgb", "execute_cstar_rgb.png", "RGB of the real view after executing c* (record t = 5)"),
                       ("depth", "acquire_real_depth.png", "REAL sensor depth of that view (record t = 5, turbo_r, 0..70 units, >= 70 / no hit transparent)")):
    s = os.path.join(FIG, "assets", "stage3", f"neuschwanstein_s1_t5_view_{src}.png")
    shutil.copy(s, os.path.join(OUT, dst))
    lines.append(f"{dst:42s} <- {os.path.basename(s)}   {what}")
open(os.path.join(OUT, "README.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

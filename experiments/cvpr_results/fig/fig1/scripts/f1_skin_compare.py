"""Fig. 1 v3 reference (not a paper panel): first-observation skin of OUR episode vs MAGICIAN's episode from the same official start
(redeemer s3), same camera, same log time colouring as fig1_teaser_v3, plus the share of the visible ROI surface first seen by each step.
CPU only; inputs work_dirs/cvpr_results/figs/fig1/skin/redeemer_s3_{V3-T0-D1,MAG-B}_v3.npz (f1_skin.py).
Output: experiments/cvpr_results/fig/fig1/layout/fig1_v3_skin_compare.{png,pdf}"""
import os
import numpy as np
import f1_compose_v21 as C

plt = C.plt
C.TMAP["mode"] = "log"
S = {m: np.load(os.path.join(C.W1, "skin", f"redeemer_s3_{m}_v3.npz")) for m in ("V3-T0-D1", "MAG-B")}
fig = plt.figure(figsize=(6.875, 2.0))
fig.patch.set_facecolor("white")
for i, (m, lab) in enumerate((("V3-T0-D1", "Ours"), ("MAG-B", "MAGICIAN"))):
    z = S[m]
    img = C.down(C.skin_image(z["rgb_ss"], z["hit_ss"], z["tfirst_ss"], z["roi_ss"]), int(z["ss"]))
    ax = fig.add_axes([0.005 + i * 0.335, 0.02, 0.33, 0.96])
    ax.imshow(img, interpolation="lanczos"); ax.axis("off")
    cs = np.cumsum(z["curve"])
    ax.text(0.02, 0.97, f"{lab}: 50% of the surface seen by step {int(np.argmax(cs >= 0.5))}, 90% by step {int(np.argmax(cs >= 0.9))}",
            transform=ax.transAxes, fontsize=6, color=C.INK, va="top", ha="left")
a = fig.add_axes([0.72, 0.22, 0.26, 0.66])
for m, lab, col in (("V3-T0-D1", "Ours", "#3D4BD8"), ("MAG-B", "MAGICIAN", "#9AA0A6")):
    cs = np.cumsum(S[m]["curve"])
    a.plot(np.arange(len(cs)), cs, color=col, lw=1.2, label=lab)
a.set_xlabel("step", fontsize=6); a.set_ylabel("visible ROI surface seen", fontsize=6)
a.tick_params(labelsize=5.5); a.set_xlim(0, 100); a.set_ylim(0, 1.02)
a.legend(fontsize=5.5, frameon=False, loc="lower right")
for sp in ("top", "right"):
    a.spines[sp].set_visible(False)
base = os.path.join(C.OUT, "fig1_v3_skin_compare")
fig.savefig(base + ".png", dpi=400); fig.savefig(base + ".pdf", dpi=400)
print(base)

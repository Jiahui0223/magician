"""Fig. 2, Stage 1.2 data (seen2scene env, no model inference, read-only): the REAL partial TSDF of a Table 1 episode state.

Replays the stored observation records 0..t of a V3-T0-D1 episode with the frozen D100 fusion the planner uses
(p1_full.P1FusionFull on the scene grid of t5_diagnostic.scene_geometry) and stores the 4x aggregate that is the 3D VAE input
(seen2scene.v3.partial_tsdf.aggregate_fusion: sdf / band / free / dom) plus the frame needed to place it in the y-up runtime world.
Output: work_dirs/cvpr_results/figs/fig2/tsdf/<scene>_s<k>_t<t>.npz"""
import argparse, os, sys
import numpy as np
import torch
from seen2scene import PROJECT_ROOT
from seen2scene.v3 import partial_tsdf as PT

REPO = str(PROJECT_ROOT)
EXP5 = os.path.join(REPO, "experiments", "exp5_future_view")
for p in (os.path.join(EXP5, "task3_full_depth_p1", "scripts"), os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer")):
    sys.path.insert(0, p)
import p1_full as PF  # noqa: E402
import m_common as MC  # noqa: E402
import t5_diagnostic as TD  # noqa: E402

RUN = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein")
ap.add_argument("--start", type=int, default=3)
ap.add_argument("--t", type=int, default=0)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
fr, dims, dom, win = TD.scene_geometry(a.scene)
fu = PF.P1FusionFull(fr, dims, dom, device=a.device)
for t in range(a.t + 1):
    fu.integrate_record(MC.load_service_record(os.path.join(RUN, "svc", f"V2M_{a.scene}_s{a.start}_r0", f"svc_{a.scene}_s{a.start}_t{t}.npz")))
g = {k: v.cpu().numpy() for k, v in PT.aggregate_fusion(fu).items()}
out = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "tsdf")
os.makedirs(out, exist_ok=True)
cell = PT.FACTOR * PT.VS                                   # model units
np.savez_compressed(os.path.join(out, f"{a.scene}_s{a.start}_t{a.t}.npz"), **g, dims_fine=np.asarray(dims), k_M=fr.k_M, origin_z=fr.origin_z,
                    cell_model=cell, cell_runtime=cell * fr.k_M, bmin_y=fr.bmin_y, bmax_y=fr.bmax_y)
c0 = fr.model_to_runtime(np.array([[0.5 * cell] * 3, [1.5 * cell, 0.5 * cell, 0.5 * cell], [0.5 * cell, 1.5 * cell, 0.5 * cell], [0.5 * cell, 0.5 * cell, 1.5 * cell]]))
print("fine dims", dims, "4x shape", g["sdf"].shape, "k_M", fr.k_M, "cell (runtime units)", cell * fr.k_M)
print("band cells", int((g["band"] > 0).sum()), "free cells", int((g["free"] > 0).sum()), "domain cells", int((g["dom"] > 0).sum()))
print("runtime of cell (0,0,0) and its +i/+j/+k neighbours:\n", np.round(c0, 3), "\nscene box", fr.bmin_y, fr.bmax_y)

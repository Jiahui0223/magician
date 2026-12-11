"""B3 / protocol v1.1 item 2 -- E-M2 planner window entry for sofia_church (CPU, any env with numpy-free stdlib).
Same rule and code as the frozen table writer experiments/exp3b_macaronspp_transfer/t1_protocol_audit.py:136-143
(k_M = y extent x10 / 2.816, window edge = H, 256^2 windows tiling x, z with overlap 0.2). First recomputes all 14 frozen
entries of work_dirs/exp3b_macaronspp_transfer/task1_protocol/em2_windows.json from the scene settings and requires exact
equality (float ==), then writes ONLY the sofia_church entry to work_dirs/cvpr_results/supplementary/b3_sofia/protocol_v1_1/
em2_windows_v1_1.json. The frozen table is read, never written."""
import hashlib
import json
import math
import os
import sys

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer"))
import exp3b_paths as P  # noqa: E402

EM2 = os.path.join(REPO, "work_dirs", "exp3b_macaronspp_transfer", "task1_protocol", "em2_windows.json")
OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "b3_sofia", "protocol_v1_1", "em2_windows_v1_1.json")
PATCH_MODEL_EXTENT, OVERLAP = 2.816, 0.2          # t1_protocol_audit.py:26-27
SCALE = 10.0   # MACARONS training config _data.scene_scale_factor (t1_protocol_audit.py:77; SCENE_REGISTRY global_protocol)


def n_windows(length, window):                    # t1_protocol_audit.py:47-50
    if length <= window:
        return 1
    return math.ceil((length - window) / ((1.0 - OVERLAP) * window)) + 1


def entry(scene):
    st = json.load(open(os.path.join(P.MACARONS_PLUSPLUS_ROOT, scene, "settings.json")))
    sc, scale = st["scene"], SCALE
    ext = [scale * (sc["x_max"][i] - sc["x_min"][i]) for i in range(3)]
    H = ext[1]
    k_m = H / PATCH_MODEL_EXTENT
    w = PATCH_MODEL_EXTENT * k_m
    nx, nz = n_windows(ext[0], w), n_windows(ext[2], w)
    return {"height_H": H, "k_M": k_m, "window_edge_runtime_units": w, "voxel_runtime_units": 0.011 * k_m,
            "horizontal_extent_x_z": [ext[0], ext[2]], "n_windows_x": nx, "n_windows_z": nz, "n_windows": nx * nz,
            "window_bottom": "scene bbox floor (y_min)"}


def main():
    frozen = json.load(open(EM2))
    bad = [s for s, v in frozen["scenes"].items() if entry(s) != v]
    print("frozen em2 sha256", hashlib.sha256(open(EM2, "rb").read()).hexdigest(), "| entries", len(frozen["scenes"]),
          "| recomputed != frozen:", bad)
    assert not bad, bad
    assert "sofia_church" not in frozen["scenes"]
    e = entry("sofia_church")
    print("sofia_church", json.dumps(e))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"protocol": "M-protocol v1.1 (2026-11-19, user-approved): frozen em2_windows.json + this one entry",
               "rule": frozen["rule"], "source_code": "t1_protocol_audit.py:136-143 (re-implemented, checked == on the 14 frozen entries)",
               "frozen_table_sha256": hashlib.sha256(open(EM2, "rb").read()).hexdigest(), "scenes": {"sofia_church": e}},
              open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

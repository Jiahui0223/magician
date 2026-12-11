"""B3 regression (magician env, CPU): load every Macarons++ mesh exactly as the frozen simulator does
(m_magician_replay.load_scene(<scene>.obj, x10, mirror False)) and hash verts / faces / texture tensors.
Run once directly and once through b3_launch.py; the 14 M-protocol scenes must give identical hashes; sofia_church must fail
directly (TypeError of the stray torch.tensor()) and load through the launcher. Usage: python b3_load_hash.py OUT.json"""
import glob
import hashlib
import json
import os
import sys
import traceback

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer"))
import exp3b_paths as P  # noqa: E402
import m_magician_replay as RP  # noqa: E402


def h(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    out = {"launcher": os.environ.get("B3_PROTOCOL", "none"), "load_scene": getattr(RP.load_scene, "__qualname__", "?"), "scenes": {}}
    root = P.MACARONS_PLUSPLUS_ROOT
    for s in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        objs = sorted(glob.glob(os.path.join(root, s, "*.obj")))
        try:
            m = RP.load_scene(objs[0], 10.0, "cpu", False, None)
            tx = m.textures
            tex = tx.atlas_padded() if hasattr(tx, "atlas_padded") else tx.maps_padded()
            out["scenes"][s] = {"ok": True, "obj": os.path.basename(objs[0]), "texture": type(tx).__name__,
                                "verts": h(m.verts_list()[0]), "faces": h(m.faces_list()[0]), "tex": h(tex),
                                "n_faces": int(m.faces_list()[0].shape[0])}
        except Exception as e:  # noqa: BLE001
            out["scenes"][s] = {"ok": False, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-400:]}
        print(s, out["scenes"][s].get("ok"), out["scenes"][s].get("n_faces", out["scenes"][s].get("error")), flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()

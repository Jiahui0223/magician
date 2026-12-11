"""B3 / Macarons++ protocol v1.1 (user-approved 2026-11-19) -- process launcher that adds sofia_church WITHOUT editing any frozen file.
Usage: <python of any env> b3_launch.py SCRIPT.py [script args ...]   (runs SCRIPT as __main__ after installing the hooks below)

Hooks (installed in this process before SCRIPT runs; stdlib only at import time, so it works in the magician / seen2scene /
fisherrf envs alike):
  1. post-import hook on `macarons.utility.macarons_utils`: `load_scene` is replaced by a wrapper that calls the ORIGINAL function
     unchanged whenever the mesh has <= 1 map_Kd (all 14 M-protocol scenes), and otherwise runs the original multi-texture branch
     (MAGICIAN_clean_9521d69 macarons_utils.py:481-500) line for line without the stray `torch.tensor()` (:494) that raises
     TypeError. Only sofia_church has > 1 map_Kd (t1_protocol_audit check `sofia_is_only_multi_texture`).
  2. post-import hook on `t5_diagnostic`: `frame_of(scene)` returns the frozen implementation for every scene in the frozen
     em2_windows.json and, for sofia_church only, builds the same SceneFrame from the v1.1 entry
     (work_dirs/cvpr_results/supplementary/b3_sofia/protocol_v1_1/em2_windows_v1_1.json, written by b3_em2_v1_1.py).
  3. subprocess.Popen: argument lists of the form [<python>, <script.py>, ...] are rewritten to [<python>, b3_launch.py,
     <script.py>, ...] so that planner / coverage children get the same hooks. Every child launch is logged to stderr.
  4. (item 5, added 2026-11-19 20:00) post-import hook on `d_policy`: see _patch_d_policy (St. Sofia pose-grid table).
Z0 (item 3) needs no hook: the outdoor planner child derives it at start-up with the frozen rule. Item 4 (MAG-B re-run in the
same simulator) is a run, not a hook. Every hook event is printed to stderr with the prefix B3_.
"""
import importlib.abc
import importlib.util
import json
import os
import runpy
import subprocess
import sys

LAUNCHER = os.path.abspath(__file__)
REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
EM2_V11 = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "b3_sofia", "protocol_v1_1", "em2_windows_v1_1.json")


def _log(msg):
    print(f"B3_{msg}", file=sys.stderr, flush=True)


def _patch_macarons_utils(mod):
    orig = mod.load_scene

    def load_scene(mesh_path, scene_scale_factor, device, mirror=False, mirrored_axis=None,
                   texture_wrap="repeat", texture_atlas_size=32):
        if mod.count_map_kd(mesh_path) <= 1:
            return orig(mesh_path, scene_scale_factor, device, mirror, mirrored_axis, texture_wrap, texture_atlas_size)
        _log(f"LOAD_SCENE multi-texture branch without the stray torch.tensor(): {mesh_path}")
        verts, faces, aux = mod.load_obj(mesh_path, device=device, load_textures=True, create_texture_atlas=True,
                                         texture_atlas_size=texture_atlas_size, texture_wrap=texture_wrap)
        verts = verts * scene_scale_factor
        if mirror:
            for axis in mirrored_axis:
                verts[..., axis] = -verts[..., axis]
        return mod.Meshes(verts=[verts], faces=[faces.verts_idx], textures=mod.TexturesAtlas(atlas=[aux.texture_atlas]))

    load_scene.__wrapped__ = orig
    mod.load_scene = load_scene
    _log(f"HOOK macarons_utils.load_scene patched ({mod.__file__})")


def _patch_t5(mod):
    orig = mod.frame_of
    v11 = json.load(open(EM2_V11))["scenes"]

    def frame_of(scene):
        if scene in v11:
            _log(f"FRAME_OF {scene} from protocol v1.1 em2 entry")
            settings = mod.MC.load_json(os.path.join(mod.P.scene_dir(scene), "settings.json"))
            return mod.MC.SceneFrame(scene, settings, v11[scene])
        return orig(scene)

    frame_of.__wrapped__ = orig
    mod.frame_of = frame_of
    _log(f"HOOK t5_diagnostic.frame_of patched ({mod.__file__}; v1.1 scenes {sorted(v11)})")


POSE_V11 = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "b3_sofia", "protocol_v1_1", "pose_tables")


def _patch_d_policy(mod):
    """item 5 (added 2026-11-19 20:00): the H / D planners read work_dirs/exp6_v3/H/pose_tables/<scene>.npz (settings pose grid).
    For a scene whose table is NOT in that frozen directory but in the v1.1 directory (only sofia_church), load_cfg() returns the
    same frozen config with pose_tables pointing to the v1.1 directory; config_sha256 stays the sha of the unchanged frozen file."""
    orig = mod.load_cfg

    def load_cfg():
        cfg, sha = orig()
        scene = sys.argv[sys.argv.index("--scene") + 1] if "--scene" in sys.argv else None
        if scene and not os.path.exists(os.path.join(cfg["pose_tables"], f"{scene}.npz")) \
                and os.path.exists(os.path.join(POSE_V11, f"{scene}.npz")):
            _log(f"POSE_TABLE {scene} from protocol v1.1 ({POSE_V11})")
            cfg = dict(cfg, pose_tables=POSE_V11)
        return cfg, sha

    load_cfg.__wrapped__ = orig
    mod.load_cfg = load_cfg
    _log(f"HOOK d_policy.load_cfg patched ({mod.__file__})")


HOOKS = {"macarons.utility.macarons_utils": _patch_macarons_utils, "t5_diagnostic": _patch_t5, "d_policy": _patch_d_policy}


class _PostImport(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.busy = set()

    def find_spec(self, name, path=None, target=None):
        if name not in HOOKS or name in self.busy:
            return None
        self.busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy.discard(name)
        if spec is None or spec.loader is None:
            return spec
        loader_exec, hook = spec.loader.exec_module, HOOKS[name]

        def exec_module(module):
            loader_exec(module)
            hook(module)

        spec.loader.exec_module = exec_module
        return spec


_popen_init = subprocess.Popen.__init__


def _script_index(args):
    """index of the script in [python, <interpreter flags without arguments>..., script.py, ...], else None"""
    if not (isinstance(args, (list, tuple)) and len(args) >= 2 and os.path.basename(str(args[0])).startswith("python")):
        return None
    for i in range(1, len(args)):
        a = str(args[i])
        if a.endswith(".py"):
            return i if os.path.abspath(a) != LAUNCHER else None
        if not a.startswith("-") or a in ("-c", "-m", "-W", "-X"):
            return None
    return None


def _popen(self, args, *a, **kw):
    i = _script_index(args)
    if i is not None:
        args = [*args[:i], LAUNCHER, *args[i:]]
        _log(f"CHILD wrapped: {args[0]} {args[i + 1]}")
    else:
        _log(f"CHILD not wrapped: {str(args)[:200]}")
    _popen_init(self, args, *a, **kw)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.meta_path.insert(0, _PostImport())
    subprocess.Popen.__init__ = _popen
    os.environ["B3_PROTOCOL"] = "M-v1.1"
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    sys.path[0] = os.path.dirname(script)
    _log(f"LAUNCH {script} pid {os.getpid()}")
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()

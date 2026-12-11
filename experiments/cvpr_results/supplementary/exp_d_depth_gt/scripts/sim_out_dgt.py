"""Supplementary GT-depth upper bound (protocol DGT-v1, user 2026-11-21) -- Macarons++ closed loop, simulator side (magician env).
= experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/sim_out_d.py (frozen M protocol through task2 t24_out_sim.main,
unchanged) with a GT side channel: before every planner request of step t the simulator renders the TRUE first-surface distance t* of
the 64 x 114 scoring rays (the Experiment C / EXP5 S1 renderer t11_labels.Renderer on the full scene OBJ x 10, jitter 0, model units
k_M, inf = no hit) for every pose the planner may query at this step:
    the legal candidates of the svc record (their exact legal_R / legal_T) + every settings-grid neighbour of each legal candidate
    (h_policy.neighbours, pose-table R / T; superset of the layer-2 children of the D search),
and writes <root>/gtside/<tag>/gt_t<t>.npz {t, idx [n,5], R [n,3,3], T [n,3], tstar [n,7296] float32} atomically. The planner child
dgt_out_planner.py replaces the generated predictions by these t* (DGT_MODE=on) or only checks that every requested pose is in the file
and then uses the model (DGT_MODE=off, regression: must reproduce the Table 1 V3-T0-D1 episode bitwise). The renderer has its own mesh
copy; it never touches the simulator state (checked by the off-mode regression).
Usage: python sim_out_dgt.py --v3-ckpt PATH --policy d1|depth1 --mode on|off --group V2M --scene S --start K --root DIR
       (policy depth1 reads D_CONFIG = experiments/cvpr_results/fig/scripts/table3/kd_config.yaml, set by the caller)"""
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
X = os.path.join(REPO, "experiments")
EXP5 = os.path.join(X, "exp5_future_view")
DDIR = os.path.join(X, "exp6_v3", "ablation_study", "experiment_D_h3_lookahead")
sys.path.insert(0, os.path.join(EXP5, "task2", "scripts"))
import t24_out_sim as T24  # noqa: E402

sys.path.insert(0, os.path.join(EXP5, "task1", "scripts"))
sys.path.insert(0, os.path.join(X, "exp3b_macaronspp_transfer"))
sys.path.insert(0, os.path.join(X, "exp6_v3", "H", "scripts"))
import t11_labels as TL  # noqa: E402  (pytorch3d rasteriser of the scoring rays)
import h_policy as HP  # noqa: E402  (neighbours = MAGICIAN get_neighboring_poses; numpy only)

LC, C, CFG, T6, T6S, VS = T24.LC, T24.C, T24.CFG, T24.T6, T24.T6S, T24.VS
np, torch = T6S.np, T6S.torch
POSE_TABLES = os.path.join(REPO, "work_dirs", "exp6_v3", "H", "pose_tables")


class GTSide:
    def __init__(self, scene, out_dir):
        import exp3b_paths as P
        from pytorch3d.io import load_obj
        from pytorch3d.structures import Meshes
        self.dev = torch.device("cuda")
        objs = sorted(glob.glob(os.path.join(P.scene_dir(scene), "*.obj")))
        assert len(objs) == 1, objs
        verts, faces, _ = load_obj(objs[0], load_textures=False, device=self.dev)
        self.ren = TL.Renderer(Meshes(verts=[verts * 10.0], faces=[faces.verts_idx]), self.dev, 0, None, 8)   # = experiment C OutdoorGT
        self.k_M = float(TL.frame_of(scene).k_M)
        z = np.load(os.path.join(POSE_TABLES, f"{scene}.npz"))
        self.lut = {tuple(int(x) for x in r): j for j, r in enumerate(z["idx"])}
        self.R, self.T, self.grid = z["R"], z["T"], json.loads(str(z["grid"]))
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def write(self, t, svc_path):
        z = np.load(svc_path)
        assert int(z["t"]) == int(t), (svc_path, int(z["t"]), t)
        legal = [tuple(int(x) for x in r) for r in np.asarray(z["legal_idx"]).reshape(-1, 5)]
        idx, Rs, Ts = list(legal), [np.asarray(r, np.float64) for r in z["legal_R"]], [np.asarray(x, np.float64) for x in z["legal_T"]]
        seen = set(legal)
        for c in legal:
            for n in HP.neighbours(c, self.grid):
                n = tuple(int(x) for x in n)
                if n in seen:
                    continue
                seen.add(n)
                j = self.lut[n]
                idx.append(n); Rs.append(np.asarray(self.R[j], np.float64)); Ts.append(np.asarray(self.T[j], np.float64))
        ts = time.time()
        tstar = self.ren.tstar(Rs, Ts, [(0.0, 0.0)] * len(Rs), self.k_M).astype(np.float32) if Rs else np.zeros((0, 7296), np.float32)
        p = os.path.join(self.out, f"gt_t{int(t)}.npz")
        np.savez(p + ".tmp.npz", t=np.int64(t), idx=np.asarray(idx, np.int64).reshape(-1, 5), R=np.asarray(Rs).reshape(-1, 3, 3),
                 T=np.asarray(Ts).reshape(-1, 3), tstar=tstar, n_legal=np.int64(len(legal)))
        os.replace(p + ".tmp.npz", p)
        return {"n_poses": len(idx), "n_legal": len(legal), "render_s": time.time() - ts}


class Planner(T6S.PlannerClient):
    def __init__(self, a, resume_t, err_path):
        g = CFG["groups"][a.exp]
        cmd = [LC.SEEN2SCENE_PYTHON, os.path.join(HERE, "dgt_out_planner.py"), "--exp", a.exp, "--scene", a.scene,
               "--start", str(a.start), "--rep", str(a.rep), "--root", a.root, "--resume-t", str(resume_t),
               "--ckpt", os.path.join(C.REPO, g["checkpoint"]), "--sha256", g["sha256"]]
        side_dir = os.path.join(a.root, "gtside", LC.tag(a.exp, a.scene, a.start, a.rep))
        env = T6.seen2scene_env(os.environ)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["T3_P1_MODE"] = "b2"
        env["V3_CKPT"] = os.environ["V3_CKPT"]
        env["D_POLICY"] = os.environ["D_POLICY"]
        env["D_CONFIG"] = os.environ.get("D_CONFIG", os.path.join(DDIR, "configs", "d_config.yaml"))
        env["DGT_MODE"], env["DGT_DIR"] = os.environ["DGT_MODE"], side_dir
        if a.planner_gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(a.planner_gpu)
        self.err = open(err_path, "a")
        self.side = GTSide(a.scene, side_dir)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1, cwd=LC.REPO, env=env)
        self.hello = self._read()
        if not self.hello.get("ready"):
            raise RuntimeError(f"planner did not start: {self.hello}")

    def ask(self, t, svc_path):
        info = self.side.write(t, svc_path)
        ans = T6S.PlannerClient.ask(self, t, svc_path)
        ans["dgt_side"] = info
        return ans


if __name__ == "__main__":
    for flag, env in (("--v3-ckpt", "V3_CKPT"), ("--policy", "D_POLICY"), ("--mode", "DGT_MODE")):
        i = sys.argv.index(flag)
        os.environ[env] = os.path.abspath(sys.argv[i + 1]) if env == "V3_CKPT" else sys.argv[i + 1]
        del sys.argv[i:i + 2]
    assert os.environ["DGT_MODE"] in ("on", "off"), os.environ["DGT_MODE"]
    VS.Planner = Planner
    T24.main()

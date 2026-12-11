"""EXP9 Table 4 alignment T4-R1 (2026-11-14): sim_out_t4.py with the planner child t4r1_out_planner.py (latent re-encoded every step).

Original docstring of sim_out_t4.py: EXP9 Table 4 -- Macarons++ closed loop (magician env), equivalent to the Table 1 V3-T0-D1 entry
experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/sim_out_d.py --policy d1 with the Table 4 model hook installed:
task2 t24_out_sim.py unchanged (frozen M-protocol simulator, official coverage, per-step checkpoint and bitwise resume); planner child
t4_out_planner.py (= d_out_planner.py with planner_t4.install()); policy d1 and the frozen D config
experiment_D_h3_lookahead/configs/d_config.yaml (the default of sim_out_d.py; Table 1 never sets D_CONFIG). The planner client is
constructed exactly as in sim_out_d.py; only the child path differs.
Usage: python sim_out_t4.py --v3-ckpt PATH [--policy d1] --group V2M --scene S --start K --root DIR [--moves N] [--planner-gpu G]"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
X = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))))    # experiments/
sys.path.insert(0, os.path.join(X, "exp5_future_view", "task2", "scripts"))
import t24_out_sim as T24  # noqa: E402

LC, C, CFG, T6, T6S, VS = T24.LC, T24.C, T24.CFG, T24.T6, T24.T6S, T24.VS
D_DIR = os.path.join(X, "exp6_v3", "ablation_study", "experiment_D_h3_lookahead")


class Planner(T6S.PlannerClient):
    def __init__(self, a, resume_t, err_path):
        g = CFG["groups"][a.exp]
        cmd = [LC.SEEN2SCENE_PYTHON, os.path.join(HERE, "t4r1_out_planner.py"), "--exp", a.exp, "--scene", a.scene,
               "--start", str(a.start), "--rep", str(a.rep), "--root", a.root, "--resume-t", str(resume_t),
               "--ckpt", os.path.join(C.REPO, g["checkpoint"]), "--sha256", g["sha256"]]
        env = T6.seen2scene_env(os.environ)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["T3_P1_MODE"] = "b2"
        env["V3_CKPT"] = os.environ["V3_CKPT"]
        env["D_POLICY"] = os.environ["D_POLICY"]
        env["D_CONFIG"] = os.path.join(D_DIR, "configs", "d_config.yaml")
        if a.planner_gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(a.planner_gpu)
        self.err = open(err_path, "a")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1, cwd=LC.REPO, env=env)
        self.hello = self._read()
        if not self.hello.get("ready"):
            raise RuntimeError(f"planner did not start: {self.hello}")


if __name__ == "__main__":
    os.environ["D_POLICY"] = "d1"
    if "--policy" in sys.argv:
        i = sys.argv.index("--policy")
        if sys.argv[i + 1] != "d1":
            sys.exit("Table 4 closed loops use the frozen D1 policy only (--policy d1)")
        del sys.argv[i:i + 2]
    i = sys.argv.index("--v3-ckpt")
    os.environ["V3_CKPT"] = os.path.abspath(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    if "D_CONFIG" in os.environ and os.path.abspath(os.environ["D_CONFIG"]) != os.path.join(D_DIR, "configs", "d_config.yaml"):
        sys.exit(f"D_CONFIG={os.environ['D_CONFIG']} is set; Table 4 uses the frozen d_config.yaml only")
    VS.Planner = Planner
    T24.main()

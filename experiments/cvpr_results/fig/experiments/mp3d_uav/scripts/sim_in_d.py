"""EXP7 -- MP3D closed loop with V3 + D1 (magician env): task2 t23_in_sim.py unchanged (T0.12 grid simulator, official grid neighbours,
GT single-segment legality in the simulator only, C_obs evaluator, 150 moves), planner child d_in_planner.py. Same construction as
exp6_v3/shared/sim_in_v3.py (V3 + H0); only the child script and its D_POLICY / D_CONFIG environment differ.
Usage: python sim_in_d.py --v3-ckpt PATH --scan S --level L --start K --group V2M --out DIR [--moves N]"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
X = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
sys.path.insert(0, os.path.join(X, "exp5_future_view", "task2", "scripts"))
import t23_in_sim as T23  # noqa: E402

S, C, S2E = T23.S, T23.C, T23.S2E
D_CONFIG = os.path.join(os.path.dirname(HERE), "configs", "d_config_mp3d.yaml")


def child(group, key, tag, od, cfg):
    g = cfg["groups"][group]
    env = dict(os.environ, LD_PRELOAD=f"{S2E}/lib/libtbb.so", LD_LIBRARY_PATH=f"{S2E}/lib", PYTHONPATH=S.REPO, T3_P1_MODE="b2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", D_POLICY="d1", D_CONFIG=D_CONFIG)
    cmd = [f"{S2E}/bin/python", os.path.join(HERE, "d_in_planner.py"), "--group", group, "--card", key, "--tag", tag,
           "--ckpt", os.path.join(C.REPO, g["checkpoint"]), "--sha256", g["sha256"], "--svc-dir", os.path.join(od, "svc")]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.join(od, "planner.err"), "w"), text=True, env=env)
    hello = json.loads(p.stdout.readline())
    assert hello["ready"]
    hello.setdefault("info", {}).update({"t3_p1_mode": "b2", "v3_ckpt": env["V3_CKPT"], "d_policy": "d1", "d_config": D_CONFIG})
    return p, hello


if __name__ == "__main__":
    i = sys.argv.index("--v3-ckpt")
    os.environ["V3_CKPT"] = os.path.abspath(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    T23.child = child
    T23.main()

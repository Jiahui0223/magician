"""EXP9 Table 4 alignment (T4-R1, user 2026-11-14) -- planner child = t4_out_planner.py (frozen D1 chain + planner_t4 model hook) with the
latent re-encoded at EVERY step ("LR1"), so the latent and the explicit channels see the same, current map.

Why: the frozen loop (exp5 task1 v2_planner.py:146-195) re-encodes the latent h = core.pred.encode(geo.coarse()) only at the R10 refresh
steps 0, 10, ..., 90 and keeps it for the next 9 steps, while the 11 explicit channels are rebuilt from the current P1 map every step.
Here the final PC.score_state (D1 = d_policy wrapper around the frozen score_state, installed by DP.install) is wrapped once more: before
every call h is replaced by core.pred.encode(geo.coarse()) of the CURRENT geometry (the same call and input as the refresh; the encoder
returns mu, deterministic). Everything else is unchanged: the R10 noise schedule and seed keys (state["eps"]), the D1 lookahead (it uses
the h it is given), the candidate set, the choice rule. At refresh steps the fresh h equals the refreshed h, so step 0 must reproduce the
R10 run bitwise. Each call writes one "T4R1_ENCODE {...}" line (count, encode time, h checksum) to the planner stderr."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_out_planner as T4P  # noqa: E402  (sets the import paths of the frozen D chain; its main() is not run)

PF, PV3, DP, PT4, P24 = T4P.PF, T4P.PV3, T4P.DP, T4P.PT4, T4P.P24


def install_lr1():
    import torch
    import v2_plan_core as PC
    d_score = PC.score_state
    n = {"calls": 0}

    def score_state(core, geo, h, *a, **kw):
        tt = time.time()
        with torch.no_grad():
            h_now = core.pred.encode(geo.coarse())
        n["calls"] += 1

        def leaves(x):                                                   # h may be a tensor or a (nested) dict / list of tensors
            if isinstance(x, torch.Tensor):
                return [x]
            if isinstance(x, dict):
                return [t for k in sorted(x) for t in leaves(x[k])]
            if isinstance(x, (list, tuple)):
                return [t for v in x for t in leaves(v)]
            return []
        a_, b_ = leaves(h_now), leaves(h)
        same = (len(a_) == len(b_) and all(x.shape == y.shape and bool(torch.equal(x, y)) for x, y in zip(a_, b_))) if b_ else None
        sys.stderr.write("T4R1_ENCODE " + json.dumps({"call": n["calls"], "encode_s": round(time.time() - tt, 4),
                                                       "h_sum": float(sum(x.double().sum() for x in a_)), "equals_refresh_h": same}) + "\n")
        return d_score(core, geo, h_now, *a, **kw)
    PC.score_state = score_state


if __name__ == "__main__":
    sys.stderr.write(f"V3_CKPT={PV3.ckpt_override()}\n")
    sys.stderr.write(f"T3_P1_MODE={PF.patch()}\n")
    PT4.install()
    DP.install(os.environ["D_POLICY"])
    install_lr1()
    sys.stderr.write("T4R1 latent refresh = every step (LR1); noise schedule R10 unchanged\n")
    P24.main()

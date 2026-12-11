"""EXP9 Table 4 -- scratch training of one RayForge conditioning-ablation arm of V3-T0 with the UNCHANGED V3 trainer
(seen2scene.v3.trainer, arm t0, train_v3.json; seen2scene env, torchrun, 4 ranks). Module-level hooks only (the mechanism of
experiments/exp6_v3/ablation_study/experiment_XA_multiscale_ray_scene/scripts/train_xa.py):

  model_cfg  -> configs/model_<variant>.json (byte copy of model_v3.json + cond); guarded: every other field must equal the
                trainer's model_v3.json, and the trainer's rule xattn.enabled = (arm == "t1") is kept (false: arm t0)
  make_model -> torch.manual_seed(seed); model_t4.build(mcfg, seed) (T0 construction, then pruning; see model_t4.py), followed by
                an init audit against a freshly built T0 V3Model under the same seed (all keys except unet.inp.* / rays.* must be
                torch.equal, and the T0 common-module init hash must equal the one of the V3-T0 run manifest); any failure aborts.
                The audit and the sha256 of the code / configs are written to <out>/t4_manifest_<pid>.json (rank 0).
  getattr    -> the overfit-smoke gradient check of the trainer (trainer.py:279-281) iterates ("vae_enc", "vae_dec", "rays",
                "unet") with getattr(model, k).parameters(). trainer.getattr, a module global that shadows the builtin (the
                trainer calls getattr only on that line), maps an absent submodule (None, i.e. rays in explicit-only) to an empty
                nn.Module, so the check runs instead of raising AttributeError. The trainer then records norm 0.0 for rays and
                pass = false as it is; after trainer.main() the wrapper writes <out>/t4_grad_check.json with the verdict over the
                modules that exist in the arm (the trainer's record is copied unchanged next to it).

CFG_DIR stays experiments/exp6_v3/configs, so the train config is train_v3.json itself (sha256 checked against
experiments/exp6_v3/configs/FROZEN_SHA256.json, recorded by the trainer as config_sha256); --config is refused. Data, sampling stream,
losses (L_FM + lambda_rec * L_recon + beta * KL), optimiser, schedule, EMA, validation, early-stopping rule, checkpoints and the
EMA files (ema_<step>.pt with model_cfg incl. cond) are the trainer's (the T0 run).

torchrun ... train_t4.py --variant t4_explicit_only|t4_latent_only --out DIR [--smoke overfit|short|profile] [--override k=v ...]
"""
import hashlib
import json
import math
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from seen2scene.v3 import model as V3  # noqa: E402
from seen2scene.v3 import trainer  # noqa: E402

import model_t4 as MT4  # noqa: E402

T4_CFG_DIR = os.path.join(HERE, "configs")
T0_COMMON_INIT_SHA256 = "6a9d6071a22564c362177bcd2fac0ea8652fe83f3e60de655f299eed0363b513"   # work_dirs/exp6_v3/task0_vae/runs/main/run_none.json
STATE = {"variant": None, "out": None}


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def arm_cfg_path(variant):
    return os.path.join(T4_CFG_DIR, f"model_{variant}.json")


def _strip(d, keys):
    return {k: v for k, v in d.items() if k not in keys}


def model_cfg(arm, cfg):
    """Hook of trainer.model_cfg: the Table 4 model config of the selected variant (guarded to differ from model_v3.json only in
    version / note / cond)."""
    if arm != "t0":
        raise RuntimeError(f"Table 4 arms run through the trainer's t0 path only (got {arm})")
    if cfg["model"] != "model_v3.json":
        raise RuntimeError(f"train config must reference model_v3.json (got {cfg['model']})")
    mcfg = json.load(open(arm_cfg_path(STATE["variant"])))
    base = json.load(open(os.path.join(trainer.CFG_DIR, cfg["model"])))
    if _strip(mcfg, ("version", "note", "cond")) != _strip(base, ("version", "note")):
        raise RuntimeError(f"{arm_cfg_path(STATE['variant'])} differs from model_v3.json outside version / note / cond")
    if "cond" not in mcfg or MT4.cond_of(mcfg) != MT4.ARMS[STATE["variant"]]:
        raise RuntimeError(f"cond of {arm_cfg_path(STATE['variant'])} != {MT4.ARMS[STATE['variant']]}")
    mcfg["xattn"]["enabled"] = arm == "t1"                     # the trainer's rule (false for t0)
    return mcfg


def init_audit(model, mcfg, seed):
    """Every parameter / buffer of the arm except unet.inp.* (and rays.*) must be bitwise the T0 initial value under the same seed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        ref = V3.V3Model(_strip(mcfg, ("cond",)))
    sd, rd = model.state_dict(), ref.state_dict()
    pruned = ("unet.inp.",) + (() if model.rays is not None else ("rays.",))
    shared = [k for k in rd if not k.startswith(pruned)]
    mism = [k for k in shared if k not in sd or not torch.equal(sd[k], rd[k])]
    extra = sorted(set(sd) - set(rd))
    missing = sorted(k for k in rd if k not in sd and not k.startswith(pruned))
    t0_hash = V3.state_hash(V3.common_state(ref))
    out = {"seed": seed, "pruned_prefixes": list(pruned), "n_shared_keys": len(shared), "mismatched_keys": mism, "extra_keys": extra,
           "missing_keys": missing, "unet_inp_weight_shape": list(sd["unet.inp.weight"].shape),
           "t0_reference_common_init_sha256": t0_hash, "t0_reference_hash_matches_T0_run": t0_hash == T0_COMMON_INIT_SHA256,
           "arm_init_sha256": V3.state_hash(sd), "params": V3.param_counts(model), "t0_params": V3.param_counts(ref)}
    out["pass"] = not mism and not extra and not missing and out["t0_reference_hash_matches_T0_run"]
    return out


def make_model(mcfg, seed, dev):
    """Hook of trainer.make_model (T0: torch.manual_seed(seed); V3Model(mcfg).to(dev))."""
    torch.manual_seed(seed)
    model = MT4.build(mcfg, seed)
    audit = init_audit(model, mcfg, seed)
    if os.environ.get("RANK", "0") == "0" and STATE["out"]:
        os.makedirs(STATE["out"], exist_ok=True)
        man = {"variant": STATE["variant"], "model": MT4.describe(model), "init_audit": audit,
               "files_sha256": {"train_t4.py": sha256_file(os.path.abspath(__file__)), "model_t4.py": sha256_file(MT4.__file__),
                                os.path.basename(arm_cfg_path(STATE["variant"])): sha256_file(arm_cfg_path(STATE["variant"])),
                                "exp6_v3/configs/train_v3.json": sha256_file(os.path.join(trainer.CFG_DIR, "train_v3.json")),
                                "exp6_v3/configs/model_v3.json": sha256_file(os.path.join(trainer.CFG_DIR, "model_v3.json"))},
               "argv": sys.argv}
        json.dump(man, open(os.path.join(STATE["out"], f"t4_manifest_{os.getpid()}.json"), "w"), indent=1, default=str)
    if not audit["pass"]:
        raise RuntimeError(f"STOP: Table 4 init audit failed: {json.dumps(audit, default=str)[:2000]}")
    return model.to(dev)


_ABSENT = nn.Module()                                           # no parameters: grad norm 0.0 in the trainer's check
_builtin_getattr = getattr


def _gradcheck_getattr(obj, name, *default):
    v = _builtin_getattr(obj, name, *default)
    if v is None and isinstance(obj, nn.Module) and name in obj._modules:
        return _ABSENT
    return v


def write_grad_check(out):
    """Verdict of the trainer's step-10 gradient check over the modules that exist in this arm (overfit smoke only)."""
    p = os.path.join(out, "run_overfit.json")
    if not os.path.exists(p):
        return
    gc = json.load(open(p)).get("grad_check_step10")
    if not gc:
        return
    absent = [] if MT4.ARMS[STATE["variant"]]["latent"] else ["rays"]
    present = {k: v for k, v in gc["norms"].items() if k not in absent}
    res = {"variant": STATE["variant"], "trainer_record": gc, "absent_by_design": absent, "norms_present": present,
           "pass": all(v > 0 and math.isfinite(v) for v in present.values())}
    json.dump(res, open(os.path.join(out, "t4_grad_check.json"), "w"), indent=1)
    print("t4 grad check", json.dumps(res), flush=True)


def check_frozen_configs():
    frozen = json.load(open(os.path.join(trainer.CFG_DIR, "FROZEN_SHA256.json")))
    for rel, want in frozen.items():
        got = sha256_file(os.path.join(os.path.dirname(trainer.CFG_DIR), rel))
        if got != want:
            raise RuntimeError(f"STOP: {rel} sha256 {got} != frozen {want}")


trainer.model_cfg = model_cfg
trainer.make_model = make_model
trainer.getattr = _gradcheck_getattr

if __name__ == "__main__":
    i = sys.argv.index("--variant")
    STATE["variant"] = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    if STATE["variant"] not in MT4.ARMS:
        sys.exit(f"--variant must be one of {sorted(MT4.ARMS)}")
    if "--config" in sys.argv or "--arm" in sys.argv:
        sys.exit("--config / --arm are fixed by the wrapper (train_v3.json, t0)")
    STATE["out"] = sys.argv[sys.argv.index("--out") + 1]
    smoke = sys.argv[sys.argv.index("--smoke") + 1] if "--smoke" in sys.argv else "none"
    check_frozen_configs()
    sys.argv[1:1] = ["--arm", "t0"]
    trainer.main()
    if smoke == "overfit" and os.environ.get("RANK", "0") == "0":
        write_grad_check(STATE["out"])

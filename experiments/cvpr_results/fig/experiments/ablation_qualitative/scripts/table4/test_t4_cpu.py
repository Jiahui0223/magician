"""EXP9 Table 4 -- CPU code check of the conditioning-ablation code (no GPU, no training, no Slurm; nothing big is written).
  (a) init audit of both arms vs a freshly built T0 model (bitwise shared keys, new unet.inp, parameter counts, RNG neutrality,
      the wrapper's own init_audit / model_cfg hook / frozen-config check)
  (b) cond = {latent: true, explicit: true}: the subclass loads V3-T0 final.pt strictly; encode / view_cond (eval and train paths) /
      velocity / sample outputs bitwise equal to the original V3Model (CPU, float32)
  (c) each variant: forward shapes vs T0, cond dtype rule, the trainer's loss terms + backward, gradient routing, and the trainer's
      step-10 gradient-check expression through the train_t4 getattr hook
  (d) planner hook: T4Core / load_core from in-memory dummy checkpoints (model_cfg with cond) and from final.pt (no cond -> V3Model),
      sha check, planner_t4.install(), V3Predictor.sample shapes
  (e) static checks: py_compile of every script, bash -n of train_t4.sh, select_final_t4.py on a synthetic run made from the T0
      eval / log files (tiny fake EMA files in a temporary directory)
Writes experiments/cvpr_results/fig/experiments/ablation_qualitative/reports/table4_code_check.md.
Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=<repo> python test_t4_cpu.py [--scratch DIR] [--threads N]"""
import builtins
import copy
import hashlib
import io
import json
import os
import py_compile
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(R, "experiments", "exp5_future_view", "task1", "scripts"), os.path.join(R, "experiments", "exp6_v3", "shared"), HERE, R):
    sys.path.insert(0, p)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from seen2scene.v3 import losses as L  # noqa: E402
from seen2scene.v3 import model as V3  # noqa: E402
from seen2scene.v3 import predictor as V3P  # noqa: E402
from seen2scene.v3 import trainer  # noqa: E402

import model_t4 as MT4  # noqa: E402
import planner_t4 as PT4  # noqa: E402
import train_t4 as TT4  # noqa: E402   (installs the trainer hooks in this process)

REPORT = os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "ablation_qualitative", "reports", "table4_code_check.md")
T0_CKPT = os.path.join(R, "work_dirs", "exp6_v3", "task0_vae", "checkpoints", "final.pt")
T0_SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"
EXPECT_PARAMS = {"t0": 23539622, "t4_explicit_only": 23441894, "t4_latent_only": 23533286}
EXPECT_IN = {"t0": 78, "t4_explicit_only": 14, "t4_latent_only": 67}
CPU = torch.device("cpu")
RES = []


def check(cid, name, ok, detail=""):
    RES.append((cid, name, bool(ok), str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {cid} {name} {detail}", flush=True)
    return ok


def run_block(cid, fn):
    try:
        fn()
    except Exception as e:                                      # noqa: BLE001
        check(cid, "block raised an exception", False, f"{type(e).__name__}: {e} | {traceback.format_exc()[-1500:]}")


def base_cfg():
    c = json.load(open(os.path.join(R, "experiments", "exp6_v3", "configs", "model_v3.json")))
    c["xattn"]["enabled"] = False
    return c


def arm_cfg(arm):
    return json.load(open(os.path.join(HERE, "configs", f"model_{arm}.json")))


def t0_ref(seed=0):
    torch.manual_seed(seed)
    m = V3.V3Model(base_cfg())
    return m, torch.get_rng_state()


def inputs(seed=123, V=2, S=16):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    band = (r(1, 1, S, S, S) < 0.2).float()
    free = (r(1, 1, S, S, S) < 0.5).float() * (1 - band)
    x = torch.cat([r(1, 1, S, S, S) * 2 - 1, band, free], 1)
    valid = (r(1, 1, S, S, S) < 0.9).float()
    R_ = V3.GH * V3.GW
    d = torch.randn(V, R_, 3, generator=g)
    d = d / d.norm(dim=-1, keepdim=True)
    m_unk = r(V, V3.GH, V3.GW_PAD) < 0.5
    m_unk[..., V3.GW:] = False
    return {"x": x, "valid": valid, "o": 0.2 + 0.3 * r(V, 3), "d": d, "tcap": 0.1 + 0.4 * r(V, R_), "ch": torch.randn(V, 11, R_, generator=g),
            "xt": torch.randn(V, 2, V3.GH, V3.GW_PAD, generator=g), "tau": r(V), "m_unk": m_unk, "lmask": m_unk & (r(V, V3.GH, V3.GW_PAD) < 0.7),
            "x1": torch.randn(V, 2, V3.GH, V3.GW_PAD, generator=g), "eps": torch.randn(V, 2, V3.GH, V3.GW_PAD, generator=g)}


def sd_equal(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------------------------------------------------------- (a)
def block_a():
    ref, rng_ref = t0_ref(0)
    rd = ref.state_dict()
    h = V3.state_hash(V3.common_state(ref))
    check("a0", "T0 reference (seed 0) common-module init hash == V3-T0 run manifest", h == TT4.T0_COMMON_INIT_SHA256, h[:16])
    n0 = V3.param_counts(ref)["total"]
    check("a0", "T0 parameter count", n0 == EXPECT_PARAMS["t0"], f"{n0:,} (expect {EXPECT_PARAMS['t0']:,})")
    for arm in MT4.ARMS:
        cfg = arm_cfg(arm)
        torch.manual_seed(0)
        m = MT4.build(cfg, 0)
        rng_after = torch.get_rng_state()
        sd = m.state_dict()
        pruned = ("unet.inp.",) + (("rays.",) if not MT4.ARMS[arm]["latent"] else ())
        shared = [k for k in rd if not k.startswith(pruned)]
        mism = [k for k in shared if k not in sd or not torch.equal(sd[k], rd[k])]
        want_keys = set(shared) | {"unet.inp.weight", "unet.inp.bias"}
        check("a1", f"{arm}: class / cond flags", type(m) is MT4.V3ModelT4 and (m.cond_latent, m.cond_explicit) == (MT4.ARMS[arm]["latent"], MT4.ARMS[arm]["explicit"]),
              f"{type(m).__name__} latent={m.cond_latent} explicit={m.cond_explicit} rays={'None' if m.rays is None else 'module'}")
        check("a1", f"{arm}: state_dict keys = T0 keys minus {'/'.join(p + '*' for p in pruned[1:]) or 'nothing'} (unet.inp re-shaped)",
              set(sd) == want_keys, f"{len(sd)} keys (T0 {len(rd)}); extra {sorted(set(sd) - want_keys)[:3]} missing {sorted(want_keys - set(sd))[:3]}")
        check("a1", f"{arm}: all {len(shared)} shared keys torch.equal to the T0 init", not mism, f"mismatched {mism[:5]}")
        n_in = EXPECT_IN[arm]
        torch.manual_seed(0)
        conv = nn.Conv2d(n_in, 64, 3, padding=1)
        ok_inp = (tuple(sd["unet.inp.weight"].shape) == (64, n_in, 3, 3) and torch.equal(sd["unet.inp.weight"], conv.weight.detach())
                  and torch.equal(sd["unet.inp.bias"], conv.bias.detach()) and sd["unet.inp.weight"].dtype == rd["unet.inp.weight"].dtype)
        o_, n_ = ref.unet.inp, m.unet.inp
        same_args = all(getattr(o_, a) == getattr(n_, a) for a in ("out_channels", "kernel_size", "stride", "padding", "dilation", "groups", "padding_mode")) \
            and (o_.bias is None) == (n_.bias is None)
        check("a1", f"{arm}: unet.inp = Conv2d({n_in}, 64, 3, padding=1) right after torch.manual_seed(0), other args / dtype as T0",
              ok_inp and same_args, f"shape {tuple(sd['unet.inp.weight'].shape)}, args equal {same_args}")
        npar = V3.param_counts(m)["total"]
        check("a1", f"{arm}: parameter count", npar == EXPECT_PARAMS[arm], f"{npar:,} (expect {EXPECT_PARAMS[arm]:,}; delta vs T0 {npar - n0:,})")
        check("a1", f"{arm}: global CPU RNG state after construction == after T0 construction", torch.equal(rng_after, rng_ref))
        aud = TT4.init_audit(m, cfg, 0)
        check("a2", f"{arm}: train_t4.init_audit (the check run inside the training hook) passes", aud["pass"],
              f"shared {aud['n_shared_keys']}, mismatched {len(aud['mismatched_keys'])}, extra {aud['extra_keys']}, T0 hash ok {aud['t0_reference_hash_matches_T0_run']}")
        TT4.STATE.update(variant=arm, out=None)
        tcfg = json.load(open(os.path.join(trainer.CFG_DIR, "train_v3.json")))
        mc = trainer.model_cfg("t0", tcfg)
        check("a2", f"{arm}: hooked trainer.model_cfg('t0', train_v3.json) = arm config, xattn off", mc == arm_cfg(arm) and mc["xattn"]["enabled"] is False)
        try:
            trainer.model_cfg("t1", tcfg)
            ok_t1 = False
        except RuntimeError:
            ok_t1 = True
        check("a2", f"{arm}: hooked trainer.model_cfg refuses arm t1", ok_t1)
        mm = trainer.make_model(mc, tcfg["seed"], CPU)
        check("a2", f"{arm}: hooked trainer.make_model(mcfg, seed 0, cpu) == model_t4.build under seed 0", sd_equal(mm.state_dict(), sd))
    TT4.check_frozen_configs()
    check("a3", "train_v3.json / model_v3.json sha256 == experiments/exp6_v3/configs/FROZEN_SHA256.json", True,
          {k: v[:12] for k, v in json.load(open(os.path.join(trainer.CFG_DIR, "FROZEN_SHA256.json"))).items()})
    b = open(os.path.join(R, "experiments", "exp6_v3", "configs", "model_v3.json")).read()
    for arm in MT4.ARMS:
        a = open(os.path.join(HERE, "configs", f"model_{arm}.json")).read()
        da, db = json.loads(a), json.loads(b)
        same = {k: v for k, v in da.items() if k not in ("version", "note", "cond")} == {k: v for k, v in db.items() if k not in ("version", "note")}
        check("a3", f"configs/model_{arm}.json = model_v3.json (same order / formatting) except version / note / + cond",
              same and json.dumps(dict(db, version=da["version"], note=da["note"], cond=da["cond"]), indent=1) == a, f"cond {da['cond']}")


# ------------------------------------------------------------------------------------------------------------------------- (b)
def block_b():
    raw = open(T0_CKPT, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    check("b0", "V3-T0 final.pt sha256 == registry value", sha == T0_SHA, sha[:16])
    ck = torch.load(io.BytesIO(raw), map_location=CPU)
    check("b0", "final.pt model_cfg has no cond key and xattn disabled", "cond" not in ck["model_cfg"] and not ck["model_cfg"]["xattn"]["enabled"])
    orig = V3.V3Model(ck["model_cfg"])
    orig.load_state_dict(ck["ema"])
    cfg = copy.deepcopy(ck["model_cfg"])
    cfg["cond"] = {"latent": True, "explicit": True}
    sub = MT4.build(cfg)
    res = sub.load_state_dict(ck["ema"], strict=True)
    check("b1", "cond {latent: true, explicit: true}: V3ModelT4 loads final.pt with strict=True", type(sub) is MT4.V3ModelT4 and not res.missing_keys and not res.unexpected_keys,
          f"{type(sub).__name__}, missing {len(res.missing_keys)}, unexpected {len(res.unexpected_keys)}")
    check("b1", "loaded state bitwise equal to the original V3Model", sd_equal(sub.state_dict(), orig.state_dict()))
    x = inputs(123)
    orig.eval(); sub.eval()
    with torch.no_grad():
        ho, hs = orig.encode(x["x"], x["valid"]), sub.encode(x["x"], x["valid"])
        ok_h = all(torch.equal(ho[k], hs[k]) for k in ("mu", "logvar", "valid8", "band8", "free8", "ext"))
        co = orig.view_cond(ho, x["o"], x["d"], x["tcap"], x["ch"])
        cs = sub.view_cond(hs, x["o"], x["d"], x["tcap"], x["ch"])
        vo, vs = orig.velocity(x["xt"], x["tau"], co), sub.velocity(x["xt"], x["tau"], cs)
        so = V3.sample(orig, co, x["m_unk"], x["eps"], None, 2, False)
        ss = V3.sample(sub, cs, x["m_unk"], x["eps"], None, 2, False)
    check("b2", "eval / no_grad: encode outputs bitwise equal", ok_h)
    check("b2", "eval / no_grad: view_cond bitwise equal (shape, dtype)", torch.equal(co, cs) and co.dtype == cs.dtype, f"{tuple(cs.shape)} {cs.dtype}, max|rf part| {co[:, 11:75].abs().max():.3g}")
    check("b2", "eval / no_grad: velocity bitwise equal", torch.equal(vo, vs), f"{tuple(vs.shape)}, max|v| {vo.abs().max():.3g}")
    check("b2", "eval / no_grad: 2-step Euler sample bitwise equal", torch.equal(so, ss))
    orig.train(); sub.train()
    ho, hs = orig.encode(x["x"], x["valid"]), sub.encode(x["x"], x["valid"])
    co = orig.view_cond(ho, x["o"], x["d"], x["tcap"], x["ch"])
    cs = sub.view_cond(hs, x["o"], x["d"], x["tcap"], x["ch"])
    vo, vs = orig.velocity(x["xt"], x["tau"], co), sub.velocity(x["xt"], x["tau"], cs)
    check("b3", "train / grad (activation-checkpoint path): view_cond and velocity bitwise equal", torch.equal(co, cs) and torch.equal(vo, vs))
    (vo.float() ** 2).mean().backward(); (vs.float() ** 2).mean().backward()
    go, gs = dict(orig.named_parameters()), dict(sub.named_parameters())
    ok_g = all((go[k].grad is None) == (gs[k].grad is None) and (go[k].grad is None or torch.equal(go[k].grad, gs[k].grad)) for k in go)
    check("b3", "train / grad: all parameter gradients of a test loss bitwise equal", ok_g)


# ------------------------------------------------------------------------------------------------------------------------- (c)
def grad_check_expr(model, ga):
    """The trainer's step-10 gradient check (trainer.py:279-280) with getattr = ga."""
    return {k: float(sum((p_.grad.float() ** 2).sum() for p_ in ga(model, k).parameters() if p_.grad is not None) ** 0.5)
            for k in ("vae_enc", "vae_dec", "rays", "unet")}


def block_c():
    x = inputs(7)
    models = {"t0": t0_ref(0)[0]}
    for arm in MT4.ARMS:
        torch.manual_seed(0)
        models[arm] = MT4.build(arm_cfg(arm), 0)
    shapes = {}
    for nm, m in models.items():
        m.eval()
        with torch.no_grad():
            h = m.encode(x["x"], x["valid"])
            c = m.view_cond(h, x["o"], x["d"], x["tcap"], x["ch"])
            v = m.velocity(x["xt"], x["tau"], c)
        shapes[nm] = (tuple(c.shape), tuple(v.shape), c.dtype)
        ok_valid = torch.equal(c[:, -1, :, :V3.GW], torch.ones_like(c[:, -1, :, :V3.GW])) and not c[:, -1, :, V3.GW:].any() and not c[:, :, :, V3.GW:].any()
        check("c1", f"{nm}: forward on CPU (V = 2, R = 7296, 16^3 grid): cond {tuple(c.shape)} {c.dtype}, velocity {tuple(v.shape)}",
              c.shape[1] == EXPECT_IN[nm] - 2 and c.shape[1] == m.cond_ch and m.unet.inp.in_channels == EXPECT_IN[nm] and ok_valid and torch.isfinite(v).all(),
              f"U-Net input {m.unet.inp.in_channels}; valid column channel kept and padding zero: {ok_valid}")
        if nm == "t4_explicit_only":
            check("c1", "explicit-only: cond = [ch (11), valid] (explicit channels passed through unchanged)",
                  torch.equal(c[:, :11, :, :V3.GW], x["ch"].reshape(2, 11, V3.GH, V3.GW)))
        if nm == "t4_latent_only":
            mt = models["t0"]
            with torch.no_grad():
                rf_t0 = mt.rays(h["mu"], h["valid8"], h["ext"], x["o"][:, None].expand(2, x["d"].shape[1], 3).reshape(-1, 3), x["d"].reshape(-1, 3), x["tcap"].reshape(-1))
            check("c1", "latent-only: cond = [rf (64), valid] (rf identical to the T0-init ray encoder's output: shared init + same encoder input)",
                  torch.equal(c[:, :64, :, :V3.GW], rf_t0.reshape(2, -1, 64).transpose(1, 2).reshape(2, 64, V3.GH, V3.GW)))
    check("c1", "velocity output shape of every variant == T0", len({s[1] for s in shapes.values()}) == 1, {k: s[1] for k, s in shapes.items()})
    for nm, m in models.items():
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            h = m.encode(x["x"], x["valid"])
            c = m.view_cond(h, x["o"], x["d"], x["tcap"], x["ch"])
        shapes[nm] = shapes[nm] + (c.dtype,)
    check("c2", "cond dtype rule: float32 without autocast, the autocast dtype under (CPU) autocast, identical to T0 in every arm",
          len({s[2] for s in shapes.values()}) == 1 and len({s[3] for s in shapes.values()}) == 1, {k: (str(s[2]), str(s[3])) for k, s in shapes.items()})
    # Gradient routing is tested on "warm" weights: at init the U-Net output conv is zero (futureview/model.py UNet2D: zeros_ on
    # out[-1]), so NO gradient reaches the U-Net input in any arm (T0 included) -- the reason the trainer checks at step 10.
    # Test-only: every shape-compatible key gets the trained V3-T0 EMA value; each arm keeps its own (re-created) unet.inp.
    ema = torch.load(T0_CKPT, map_location=CPU)["ema"]
    for nm, m in models.items():
        sd = m.state_dict()
        m.load_state_dict({k: v for k, v in ema.items() if k in sd and sd[k].shape == v.shape}, strict=False)
    for nm, m in models.items():
        m.train()
        m.zero_grad(set_to_none=True)
        h = m.encode(x["x"], x["valid"])
        c = m.view_cond(h, x["o"], x["d"], x["tcap"], x["ch"])
        bt = {"cond": c, "m_unk": x["m_unk"], "lmask": x["lmask"], "x1": x["x1"]}
        esum, nray = L.fm_terms(m, bt, x["eps"], x["tau"], autocast=False)
        st = [{"mu": h["mu"], "logvar": h["logvar"], "valid8": h["valid8"], "x4": x["x"], "valid4": x["valid"]}]
        torch.manual_seed(1)
        rec, _ = L.recon_terms(m, st, autocast=False)
        kl, _ = L.kl_terms(st)
        loss = esum / (2.0 * nray.clamp(min=1.0)) + 1.0 * rec + 0.02 * kl
        loss.backward()
        try:
            gn_builtin = grad_check_expr(m, builtins.getattr)
            builtin_ok = True
        except AttributeError as e:
            gn_builtin, builtin_ok = str(e), False
        gn = grad_check_expr(m, trainer.getattr)
        if nm == "t4_explicit_only":
            check("c3", "explicit-only: the trainer's grad-check expression with the builtin getattr raises AttributeError (rays is None)", not builtin_ok, gn_builtin)
            check("c3", "explicit-only: with the train_t4 hook (trainer.getattr) it runs; rays 0.0, vae_enc / vae_dec / unet > 0",
                  trainer.getattr is TT4._gradcheck_getattr and gn["rays"] == 0.0 and all(gn[k] > 0 for k in ("vae_enc", "vae_dec", "unet")), gn)
        else:
            check("c3", f"{nm}: trainer grad-check expression (hooked getattr == builtin result here); all four modules > 0",
                  builtin_ok and gn == gn_builtin and all(v > 0 for v in gn.values()), gn)
        check("c3", f"{nm}: total loss L_FM + 1.0 L_recon + 0.02 KL finite (train mode, activation checkpoints)", torch.isfinite(loss).item(), f"{float(loss):.4f}")
        m.zero_grad(set_to_none=True)
        h = m.encode(x["x"], x["valid"])
        c = m.view_cond(h, x["o"], x["d"], x["tcap"], x["ch"])
        esum, nray = L.fm_terms(m, {"cond": c, "m_unk": x["m_unk"], "lmask": x["lmask"], "x1": x["x1"]}, x["eps"], x["tau"], autocast=False)
        (esum / (2.0 * nray)).backward()
        g_enc = sum(float(p.grad.abs().sum()) for p in m.vae_enc.parameters() if p.grad is not None)
        g_unet = sum(float(p.grad.abs().sum()) for p in m.unet.parameters() if p.grad is not None)
        if nm == "t4_explicit_only":
            check("c4", "explicit-only: L_FM alone sends no gradient to the VAE encoder (the VAE is a side task), but to the U-Net",
                  g_enc == 0.0 and g_unet > 0, f"sum|grad| vae_enc {g_enc:.3g}, unet {g_unet:.3g}")
        else:
            check("c4", f"{nm}: L_FM alone reaches the VAE encoder through the latent ray features", g_enc > 0 and g_unet > 0, f"sum|grad| vae_enc {g_enc:.3g}, unet {g_unet:.3g}")


# ------------------------------------------------------------------------------------------------------------------------- (d)
def block_d():
    mem = {}
    built = {}
    for arm, cond in list(MT4.ARMS.items()) + [("full_cond", {"latent": True, "explicit": True})]:
        cfg = arm_cfg(arm) if arm in MT4.ARMS else dict(base_cfg(), cond=cond)
        torch.manual_seed(5)
        m = MT4.build(cfg, 0)
        buf = io.BytesIO()
        torch.save({"ema": m.state_dict(), "step": 0, "model_cfg": cfg, "arm": "t0"}, buf)       # the trainer's ema_<step>.pt layout
        mem[f"mem://{arm}"] = buf.getvalue()
        built[arm] = m

    def fake_open(p, mode="r", *a, **k):
        if p in mem:
            return io.BytesIO(mem[p])
        return builtins.open(p, mode, *a, **k)
    MT4.open = fake_open                                       # serve the in-memory checkpoints to model_t4.load_core
    try:
        for arm, m in built.items():
            sha = hashlib.sha256(mem[f"mem://{arm}"]).hexdigest()
            core = PT4.T4Core(f"mem://{arm}", CPU, expect_sha=sha, steps=2)
            mm = core.model
            cond = MT4.ARMS.get(arm, {"latent": True, "explicit": True})
            check("d1", f"T4Core on an in-memory {arm} checkpoint (model_cfg.cond = {cond}) builds V3ModelT4 with that cond, strict load, eval",
                  type(mm) is MT4.V3ModelT4 and (mm.cond_latent, mm.cond_explicit) == (cond["latent"], cond["explicit"]) and not mm.training
                  and sd_equal(mm.state_dict(), m.state_dict()) and (mm.rays is None) == (not cond["latent"]) and core.ckpt_sha == sha
                  and isinstance(core.pred, V3P.V3Predictor), MT4.describe(mm)["unet_in_ch"])
            x = inputs(11)
            with torch.no_grad():
                h = mm.encode(x["x"], x["valid"])
                c = mm.view_cond(h, x["o"], x["d"], x["tcap"], x["ch"])
            pred = V3P.V3Predictor(mm, CPU, steps=2, autocast=False)
            b, y = pred.sample((c, None), x["m_unk"], x["eps"][:2])
            check("d2", f"{arm}: V3Predictor.sample (planner path, K = 2, 2 Euler steps) runs; b / y shape [V, K, R]",
                  tuple(b.shape) == (2, 2, V3.GH * V3.GW) and tuple(y.shape) == tuple(b.shape) and torch.isfinite(b).all(), tuple(b.shape))
        try:
            PT4.T4Core("mem://t4_latent_only", CPU, expect_sha="0" * 64)
            ok = False
        except RuntimeError:
            ok = True
        check("d3", "wrong expected sha256 -> RuntimeError (same rule as predictor.load_core)", ok)
    finally:
        del MT4.open
    core = PT4.T4Core(T0_CKPT, CPU, expect_sha=T0_SHA)
    m_ref, _, sha_ref = V3P.load_core(T0_CKPT, CPU, 10, T0_SHA)
    check("d4", "T4Core on V3-T0 final.pt (no cond key) builds exactly seen2scene.v3.model.V3Model, state bitwise = predictor.load_core",
          type(core.model) is V3.V3Model and sd_equal(core.model.state_dict(), m_ref.state_dict()) and core.ckpt_sha == sha_ref == T0_SHA
          and not core.model.training)
    PC = PT4.install()
    check("d5", "planner_t4.install() -> planner_v3.install() patch with v2_plan_core.Core = T4Core (CPU import of the planner core OK)",
          PC.Core is PT4.T4Core and hasattr(PC.Geometry, "coarse"))


# ------------------------------------------------------------------------------------------------------------------------- (e)
def block_e(scratch):
    py = [f for f in sorted(os.listdir(HERE)) if f.endswith(".py")]
    bad = []
    for f in py:
        try:
            py_compile.compile(os.path.join(HERE, f), cfile=os.path.join(scratch, f + "c"), doraise=True)
        except py_compile.PyCompileError as e:
            bad.append(f"{f}: {e}")
    check("e1", f"py_compile of {len(py)} scripts ({', '.join(py)})", not bad, bad)
    r = subprocess.run(["bash", "-n", os.path.join(HERE, "train_t4.sh")], capture_output=True, text=True)
    check("e1", "bash -n train_t4.sh", r.returncode == 0, r.stderr.strip())
    imp = ("import importlib.util, os, sys; s = importlib.util.spec_from_file_location('m', sys.argv[1]); m = importlib.util.module_from_spec(s); "
           "s.loader.exec_module(m); print('ok')")
    env0 = {k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "PYTHONPATH")}
    env0.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(["/bsuscratch/jiahuizhang/envs/magician/bin/python", "-W", "ignore", "-c", imp, os.path.join(HERE, "sim_out_t4.py")],
                       capture_output=True, text=True, env=env0, cwd=R)
    ok_p = r.returncode == 0 and os.path.exists(os.path.join(R, "experiments", "exp6_v3", "ablation_study", "experiment_D_h3_lookahead", "configs", "d_config.yaml"))
    r2 = subprocess.run([sys.executable, "-W", "ignore", "-c", imp, os.path.join(HERE, "t4_out_planner.py")], capture_output=True, text=True,
                        env=dict(env0, PYTHONPATH=R), cwd=R)
    check("e3", "closed-loop parent sim_out_t4.py imports in the magician env (t24_out_sim chain, frozen d_config.yaml exists); planner child "
          "t4_out_planner.py imports in the seen2scene env (t24_v2_out_planner, p1_full, planner_v3, d_policy, planner_t4); nothing executed",
          ok_p and r2.returncode == 0, f"parent rc {r.returncode} {r.stderr.strip()[-200:]}; child rc {r2.returncode} {r2.stderr.strip()[-200:]}")
    t0run = os.path.join(R, "work_dirs", "exp6_v3", "task0_vae", "runs", "main")
    t0fin = json.load(open(os.path.join(R, "work_dirs", "exp6_v3", "task0_vae", "checkpoints", "final.json")))
    env = dict(os.environ, PYTHONPATH=R, CUDA_VISIBLE_DEVICES="")
    for arm in MT4.ARMS:
        W = os.path.join(scratch, arm)
        run = os.path.join(W, "runs", "main")
        os.makedirs(run)
        for f in ("eval.jsonl", "log.jsonl"):
            shutil.copy(os.path.join(t0run, f), run)
        for e in map(json.loads, open(os.path.join(run, "eval.jsonl"))):          # tiny fake EMA files with the arm's model_cfg
            torch.save({"ema": {}, "step": e["step"], "model_cfg": arm_cfg(arm), "arm": "t0"}, os.path.join(run, f"ema_{e['step']:06d}.pt"))
        cmd = [sys.executable, os.path.join(HERE, "select_final_t4.py"), arm, "--root", W]
        r1 = subprocess.run(cmd + ["--dry"], capture_output=True, text=True, env=env)
        open(os.path.join(run, "train.log"), "w").write("start ...\nEXIT 1 t4 host date\n")
        r2 = subprocess.run(cmd, capture_output=True, text=True, env=env)            # no EXIT 0 line yet -> refused
        r2 = r2 if "EXIT 0" in r2.stderr + r2.stdout else subprocess.CompletedProcess(r2.args, 0, r2.stdout, r2.stderr)   # must be THAT refusal
        open(os.path.join(run, "train.log"), "a").write("start ...\nEXIT 0 t4 host date\n")
        r3 = subprocess.run(cmd, capture_output=True, text=True, env=env)
        fin = json.load(open(os.path.join(W, "checkpoints", "final.json"))) if os.path.exists(os.path.join(W, "checkpoints", "final.json")) else {}
        r4 = subprocess.run(cmd, capture_output=True, text=True, env=env)            # published once -> refused
        check("e2", f"select_final_t4.py {arm} on a synthetic run with the T0 eval / log files reproduces the T0 choice",
              r1.returncode == 0 and r2.returncode != 0 and r3.returncode == 0 and r4.returncode != 0 and fin.get("chosen_step") == t0fin["chosen_step"]
              and fin.get("chosen_score") == t0fin["chosen_score"] and fin.get("early_stopped") is False and fin.get("model_cfg_cond") == MT4.ARMS[arm],
              f"dry rc {r1.returncode}, no-EXIT rc {r2.returncode}, publish rc {r3.returncode}, re-publish rc {r4.returncode}; "
              f"chosen {fin.get('chosen_step')} score {fin.get('chosen_score')} (T0 {t0fin['chosen_step']} {t0fin['chosen_score']}), early_stopped {fin.get('early_stopped')}")
    other = {"t4_explicit_only": "t4_latent_only", "t4_latent_only": "t4_explicit_only"}
    W = os.path.join(scratch, "mismatch")
    run = os.path.join(W, "runs", "main")
    os.makedirs(run)
    for f in ("eval.jsonl", "log.jsonl"):
        shutil.copy(os.path.join(t0run, f), run)
    torch.save({"ema": {}, "step": 40000, "model_cfg": arm_cfg(other["t4_explicit_only"]), "arm": "t0"}, os.path.join(run, "ema_040000.pt"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "select_final_t4.py"), "t4_explicit_only", "--root", W, "--dry"], capture_output=True, text=True, env=env)
    check("e2", "select_final_t4.py refuses an EMA whose model_cfg.cond belongs to the other arm", r.returncode != 0, (r.stderr.strip().splitlines() or [""])[-1][:160])


def write_report(t_start, scratch, threads):
    n_pass = sum(r[2] for r in RES)
    lines = ["# Table 4 条件分支消融：代码检查（CPU）", "",
             f"> 由 `scripts/table4/test_t4_cpu.py` 自动生成，{time.strftime('%F %T')}，主机 {socket.gethostname().split('.')[0]}，"
             f"torch {torch.__version__}，CPU {threads} 线程（`CUDA_VISIBLE_DEVICES=` 为空），耗时 {time.time() - t_start:.0f} s。"
             "没有用 GPU，没有训练，没有提交 Slurm；只在临时目录写了几个 KB 的假 EMA 文件（运行后删除）。",
             f"> 结果：**{n_pass} / {len(RES)} 通过**{'' if n_pass == len(RES) else '，有失败项（见下表）'}。", "",
             "| 编号 | 检查项 | 结果 | 细节 |", "|---|---|---|---|"]
    for cid, name, ok, detail in RES:
        d = detail.replace("|", "/").replace("\n", " ")
        lines.append(f"| {cid} | {name} | {'PASS' if ok else '**FAIL**'} | {d[:400]} |")
    lines += ["", "## 各组含义", "",
              "- **a**：初值审计。两个消融臂与同 seed 新建的 T0 模型相比，除 `unet.inp.*`（以及 Explicit-only 的 `rays.*`）以外全部键 `torch.equal`；"
              "新 `unet.inp` 等于 `torch.manual_seed(0)` 后新建的 `Conv2d(n_in, 64, 3, padding=1)`；参数量与审计 §4.4 一致；"
              "构造后的全局 CPU RNG 状态与构造 T0 后相同；训练包装的 hook（`model_cfg` / `make_model` / `init_audit` / 冻结配置 sha）可用。",
              "- **b**：`cond = {latent: true, explicit: true}` 的子类严格加载 V3-T0 `final.pt`，encode / view_cond / velocity / 2 步 Euler 采样"
              "（eval 路径）以及 train 路径（激活检查点）的前向和梯度都与原 `V3Model` 逐位相同（CPU，float32）。",
              "- **c**：三个变体的 CPU 前向形状、cond dtype 规则、训练器的三项损失和反向；Explicit-only 中 L_FM 不回传到 VAE 编码器。"
              "c3 / c4 的梯度检查用“热”权重：所有形状相容的键载入训练好的 V3-T0 EMA，各臂保留自己新建的 `unet.inp`。原因是初始化时 U-Net 输出卷积为零"
              "（`futureview/model.py` 的 `UNet2D` 对 `out[-1]` 做 `zeros_`），任何臂（包括 T0）都没有梯度能传到 U-Net 输入，训练器也因此在第 10 步而不是第 0 步做梯度检查。"
              "用初始化权重时 T0 / Latent-only 的这 4 项会 FAIL，这是测试设计问题，不是代码问题；"
              "训练器第 10 步梯度检查表达式在 Explicit-only 下用内置 getattr 会因 `rays is None` 报 AttributeError，经 `train_t4.py` 的 `trainer.getattr` hook 后可运行"
              "（rays 记为 0.0，训练器自己的 pass 字段会是 false，包装另写 `t4_grad_check.json` 只对存在的模块判定）。",
              "- **d**：规划器 hook。`model_cfg` 带 `cond` 的内存 checkpoint 经 `planner_t4.T4Core` 建出 `V3ModelT4`（严格加载、eval、sha 校验）；"
              "不带 `cond` 的 V3-T0 `final.pt` 建出的正是 `seen2scene.v3.model.V3Model`，权重与 `predictor.load_core` 逐位相同；`planner_t4.install()` 在 CPU 上可导入并替换 `Core`。",
              "- **e**：所有脚本 `py_compile`、`bash -n train_t4.sh`；`select_final_t4.py` 用 T0 的 eval / log 文件和假 EMA 复现 T0 的选择（EMA@40000，1.38033，未早停），"
              "并拒绝未正常结束的运行、重复发布和 cond 不匹配的 EMA。", "",
              "## 只能在 GPU 上验证的部分（未运行，命令见 `scripts/table4/README.md`）", "",
              "1. CUDA bf16 autocast 下的训练循环、手写 DDP 梯度 all-reduce、`eval_dev` 评估和 `ema_<step>.pt` 写出（训练器 `main()` 需要 CUDA）："
              "单卡 overfit 冒烟（200 步固定 batch，含第 10 步梯度检查）+ 单卡 2 步完整流程冒烟。",
              "2. 4 卡 torchrun 下的 40K 正式训练（只在用户批准后启动）。",
              "3. 闭环：`sim_out_t4.py` 需要 magician 环境与 GPU。回归：用 V3-T0 `final.pt`（无 `cond`，走 `V3Model`）跑 liberty_s0，"
              "执行键和覆盖率应与 Table 1 的 V3-T0-D1 记录逐位一致；再用冒烟 EMA 跑几步，确认 `T4_MODEL` 日志行显示正确的变体。",
              "4. CUDA autocast 下 Explicit-only 的 cond dtype（应为 bf16，与 T0 相同）：逻辑与本表 c2 的 CPU autocast 检查相同，冒烟日志可顺带确认。"]
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w").write("\n".join(lines) + "\n")
    print(f"report {REPORT}: {n_pass}/{len(RES)} PASS")
    return n_pass == len(RES)


def main():
    threads = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 4
    torch.set_num_threads(threads)
    base = sys.argv[sys.argv.index("--scratch") + 1] if "--scratch" in sys.argv else None
    if base:
        os.makedirs(base, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix="t4_cpu_", dir=base)
    t = time.time()
    for cid, fn in (("a", block_a), ("b", block_b), ("c", block_c), ("d", block_d), ("e", lambda: block_e(scratch))):
        print(f"---- block {cid} ({time.time() - t:.0f} s)", flush=True)
        run_block(cid, fn)
    shutil.rmtree(scratch, ignore_errors=True)
    ok = write_report(t, scratch, threads)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

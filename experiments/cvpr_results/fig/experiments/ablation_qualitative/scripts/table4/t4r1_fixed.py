"""Table 4 alignment T4-R1 (2026-11-14) -- outdoor fixed-state evaluation with the latent re-encoded at EVERY evaluated state.

= t4_fixed.py (all three hooks: T4Core, D1 outdoor planner, fair ES) with ONE change: ct_fixed.run_outdoor encodes the latent h only at
t % 10 == 0 (the R10 refresh) and reuses it for the states at t % 10 == 5; here h is re-encoded from the state's own current geometry
(core.pred.encode(geo.coarse()), the planner's call) for every evaluated state. The noise eps4 keeps the R10 schedule and seed keys.
Outdoor only (confirm = Dev-5 main, explore = Train), user decision. Output group 'lr1' (the R10 rows in group 'main' are untouched).
Regression: states with t % 10 == 0 must equal the 'main' rows bitwise for every core; Explicit-only (T4E) must equal them at every
state (its generator does not read h).
Usage: python t4r1_fixed.py --set confirm|explore --group lr1 --ckpts T0,T4E,T4L"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_fixed as T4F  # noqa: E402  (installs the Table 4 V2 hooks on ct_fixed)

CT = T4F.CT
C, FR, torch, np = CT.C, CT.FR, CT.torch, CT.np


def run_outdoor_lr1(a, tag, kind, spec, cores, dev):
    P = FR.spec_of(None, tag, kind, spec, dev)
    Frows = {r["t"]: r for r in map(json.loads, open(os.path.join(CT.FW, f"{tag}.jsonl")))}
    targets = sorted(Frows) if a.tmax is None else [t for t in sorted(Frows) if t <= a.tmax]
    scene = P["scene"]
    fr, dims, dom = P["frame"]
    C.set_scene(scene)
    fu = CT.FX.m_p1.P1Fusion(fr, dims, dom, device=dev)
    kM = float(fr.k_M)
    isect = CT.FX.gt_mesh(scene)
    eps4 = None
    out = []
    for t in range(max(targets) + 1):
        rec = C.MC.load_service_record(P["svc"](t))
        fu.integrate_record(rec)
        if t % 10 == 0:                                                  # noise: unchanged R10 schedule and seed keys
            seeds = [int(P["seed"](t, kk)) for kk in range(4)]
            eps4 = C.PR.noise(dev, 4, lambda kk: seeds[kk])
        if t not in targets:
            continue
        geo = CT.PC.Geometry.from_fusion(fr, dims, dom, fu, dev)
        with torch.no_grad():                                            # LR1: latent of THIS state's geometry
            coarse = geo.coarse()
            h = {n: c.pred.encode(coarse) for n, c in cores.items()}
            del coarse
        tree = CT.HP.obs_tree()
        torch.cuda.reset_peak_memory_stats(dev)
        tb = time.time()
        meta = {"domain": "outdoor", "set": a.set, "tag": tag, "scene": scene, "start": P["meta"]["start"], "t": t, "src": P["meta"]["src"],
                "stratum": P["meta"].get("stratum"), "latent_refresh": "every state (LR1)"}
        rows = CT.outdoor_state(meta, P, geo, rec, h, eps4, cores, Frows[t], {}, isect, tree, fr, kM)
        out += rows
        print(f"{tag} t={t} " + " | ".join(f"{r['ckpt']} pick {int(np.argmax(r['score']))}" for r in rows) + f" | {time.time() - tb:.1f}s", flush=True)
        del geo
    del fu
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    if "--set" in sys.argv and sys.argv[sys.argv.index("--set") + 1] == "indoor":
        sys.exit("T4-R1 is outdoor only (user decision 2026-11-14)")
    CT.run_outdoor = run_outdoor_lr1
    T4F.main()

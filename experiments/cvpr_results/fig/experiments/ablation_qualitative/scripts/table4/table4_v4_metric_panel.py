# EXP9 Table 4 v4 metric panel (2026-11-16, user request): every available metric, no selection. Usage: python table4_v4_metric_panel.py OUT.csv
"""Full metric panel, Table 4 aligned rows: latent only (L1), geometry only (E1), both (F1). Prediction: Unseen-Dev-3 fixed states
(common states per metric); exploration: Unseen-6 closed loop (scene-equal means, scene bootstrap)."""
import sys, os, json, numpy as np
D="/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4"
sys.path.insert(0, D); os.chdir(D)
import make_table4_v4 as V
CA, L = V.CA, V.L
out=[]
# ---------------- prediction
FS=V.V3.fixed_states()["lr1"]
ks=[k for k,v in FS.items() if next(iter(v.values())).layer=="outdoor_dev" and next(iter(v.values())).scene in V.UNSEEN_DEV]
def pm(s):
    p=CA.pred_metrics(s.camlist, s.u); S=CA.sumc(s.camlist)
    ntp,nfp,nfn=S.get("new_tp",0),S.get("new_fp",0),S.get("new_fn",0)
    nf1=2*ntp/(2*ntp+nfp+nfn) if (2*ntp+nfp+nfn) else None
    best=s.dec["off_gain"]+s.dec["off_regret"]
    o={k:p.get(k) for k in ("precision","recall","f1","accuracy","brier","mae_tp","rel_tp","mae_unk","new_precision","new_recall","disagree","iv_cov","best_err","mean_err","within_best","within_mean","rho_spread_err")}
    o.update({"new_f1":nf1,"es":V.V2.state_metrics(s)["es"],"top1":s.dec["off_top1"],"regret":s.dec["off_regret"],"gain_ratio":(s.dec["off_gain"]/best if best>1e-9 else None),"rho":s.dec.get("rho"),"geo2_top1":s.dec.get("geo2_top1")})
    return o
M={k:{a:pm(FS[k][a]) for a in ("T4L","T4E","T0")} for k in ks}
HIGH={"precision":1,"recall":1,"f1":1,"accuracy":1,"brier":-1,"mae_tp":-1,"rel_tp":-1,"mae_unk":-1,"new_precision":1,"new_recall":1,"new_f1":1,"disagree":0,"iv_cov":1,"best_err":-1,"mean_err":-1,"within_best":1,"within_mean":1,"rho_spread_err":1,"es":-1,"top1":1,"regret":-1,"gain_ratio":1,"rho":1,"geo2_top1":1}
for m,hb in HIGH.items():
    ok=[k for k in ks if all(M[k][a][m] is not None and np.isfinite(M[k][a][m]) for a in ("T4L","T4E","T0"))]
    mean={a:np.mean([M[k][a][m] for k in ok]) for a in ("T4L","T4E","T0")}
    d=[M[k]["T4L"][m]-M[k]["T4E"][m] for k in ok]; bt=CA.boot(d,[k[0] for k in ok]); lo,hi=bt.get("ci") or [np.nan,np.nan]
    d2=[M[k]["T0"][m]-M[k]["T4E"][m] for k in ok]; bt2=CA.boot(d2,[k[0] for k in ok]); lo2,hi2=bt2.get("ci") or [np.nan,np.nan]
    rel=(mean["T4L"]-mean["T4E"])/abs(mean["T4E"]) if mean["T4E"] else np.nan
    out.append(("prediction",m,hb,len(ok),mean["T4L"],mean["T4E"],mean["T0"],bt["d"],lo,hi,rel,bt2["d"],lo2,hi2,f"{bt['wins']}/{bt['losses']}"))
# ---------------- exploration
E={k:L.load(m) for k,m in (("L1","V3-T0-LATENT-ONLY-D1-LR1"),("E1","V3-T0-EXPLICIT-ONLY-D1"),("F1","V3-T0-D1-LR1"))}
def ep_metrics(r):
    c=np.asarray(r["coverage_official"]); cm=np.asarray(r["coverage_mono"])
    o={f"AUC@{T}":L.auc(c,T) for T in (10,20,30,50,75,100)}; o.update({f"Cov@{T}":float(c[T]) for T in (10,20,30,50,75,100)})
    for thr in (0.5,0.7,0.8,0.9):
        hit=np.flatnonzero(c>=thr); o[f"steps_to_{int(thr*100)}"]=float(hit[0]) if len(hit) else 101.0
    fin=c[100]; hit=np.flatnonzero(c>=0.9*fin); o["steps_to_90pct_of_final"]=float(hit[0])
    o["mono_Final"]=float(cm[100]); o["mono_AUC@100"]=L.auc(cm,100)
    keys=[tuple(json.loads(k)) if isinstance(k,str) else tuple(k) for k in r["executed_keys"]]
    o["distinct_positions"]=float(len({k[:3] for k in keys})); o["distinct_poses"]=float(len(set(keys)))
    return o
HE={"steps_to_50":-1,"steps_to_70":-1,"steps_to_80":-1,"steps_to_90":-1,"steps_to_90pct_of_final":-1,"distinct_positions":0,"distinct_poses":0}
tab={a:{} for a in E}
for a,Ea in E.items():
    for s in V.UNSEEN6:
        eps=[ep_metrics(Ea[(s,i)]) for i in range(5)]
        tab[a][s]={m:float(np.mean([e[m] for e in eps])) for m in eps[0]}
for m in tab["L1"][V.UNSEEN6[0]]:
    hb=HE.get(m,1)
    mean={a:np.mean([tab[a][s][m] for s in V.UNSEEN6]) for a in tab}
    d,lo,hi,n,w,l=L.paired(tab["L1"],tab["E1"],V.UNSEEN6,m); d2,lo2,hi2,*_=L.paired(tab["F1"],tab["E1"],V.UNSEEN6,m)
    rel=(mean["L1"]-mean["E1"])/abs(mean["E1"]) if mean["E1"] else np.nan
    out.append(("exploration",m,hb,30,mean["L1"],mean["E1"],mean["F1"],d,lo,hi,rel,d2,lo2,hi2,f"{w}/{l}"))
import csv
with open(sys.argv[1],"w",newline="") as f:
    w=csv.writer(f); w.writerow(["family","metric","higher_better","n","latent_only","geometry_only","both","latent_minus_geometry","ci_lo","ci_hi","rel_gap","both_minus_geometry","ci2_lo","ci2_hi","latent_wins_losses"]); w.writerows(out)
for r in out:
    sig="sig" if (r[8]>0 or r[9]<0) else "n.s."
    sig2="sig" if (r[12]>0 or r[13]<0) else "n.s."
    print(f"{r[0][:4]} {r[1]:24s} hb{r[2]:+d} n{r[3]:3d} | L {r[4]:8.3f} E {r[5]:8.3f} B {r[6]:8.3f} | L-E {r[7]:+.3f} [{r[8]:+.3f},{r[9]:+.3f}] {sig:4s} rel {100*r[10]:+6.1f}% wins {r[14]:6s} | B-E {r[11]:+.3f} [{r[12]:+.3f},{r[13]:+.3f}] {sig2}")

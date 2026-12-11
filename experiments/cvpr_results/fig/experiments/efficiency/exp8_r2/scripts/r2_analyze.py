"""EXP8-R2 analysis (CPU, seen2scene env): Tasks C (micro summary), D (paired decision / cycle latency, memory, counts), E (coverage gain
per compute minute), F (time to target), G (coverage vs compute), H (Table 2 + detail tables), reproducibility vs EXP8.
Protocol: ../reports/BENCHMARK_PROTOCOL.md. Per-step timing rows are read with the frozen EXP8 loaders (eff_analyze.load_run for
outdoor, eff_in_analyze.rows_of for indoor), so every timing definition is identical to EXP8. Works on partial data (reports n).
Outputs: ../tables/*.csv|md|json, ../raw/*.csv.gz (per-step rows), ../figures/*. python r2_analyze.py"""
import csv
import glob
import gzip
import json
import os
import sys

import numpy as np

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
EFF = os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency")
sys.path.insert(0, os.path.join(EFF, "scripts"))
import eff_analyze as EA  # noqa: E402  (frozen EXP8 loaders)
import eff_in_analyze as EIA  # noqa: E402

W = os.path.join(R, "work_dirs", "cvpr_results", "efficiency", "exp8_r2")
OLD = os.path.join(R, "work_dirs", "cvpr_results", "efficiency")
E2 = os.path.join(EFF, "exp8_r2")
TAB, RAW, FIG = os.path.join(E2, "tables"), os.path.join(E2, "raw"), os.path.join(E2, "figures")
SCENES = ["dunnottar", "colosseum", "bannerman", "pantheon", "redeemer", "liberty", "pisa", "fushimi", "alhambra", "neuschwanstein",
          "eiffel", "bridge", "barts", "sestino_museum"]
LEVELS = ["2azQ1b91cZZ_L0_S60", "2azQ1b91cZZ_L1_S53", "8194nk5LbLH_L0_S0", "8194nk5LbLH_L1_S2", "EU6Fwq7SyZv_L0_S34", "EU6Fwq7SyZv_L1_S1",
          "EU6Fwq7SyZv_L2_S5", "QUCTc6BB5sX_L0_S31", "QUCTc6BB5sX_L1_S34", "TbHJrupSAjP_L0_S21", "TbHJrupSAjP_L1_S112", "TbHJrupSAjP_L2_S2",
          "X7HyMhZNoso_L0_S65", "X7HyMhZNoso_L1_S79", "Z6MFQCViBuw_L0_S6", "oLBMNvg9in8_L0_S12", "oLBMNvg9in8_L1_S36", "oLBMNvg9in8_L2_S50",
          "oLBMNvg9in8_L3_S8", "pLe4wQe7qrG_L0_S19", "x8F5xyUWy9e_L0_S3", "zsNo4HB9uLZ_L0_S38"]
ENV = {"out": dict(name="Outdoor (Macarons++)", T=100, win=(10, 99), units=SCENES, unit="scene"),
       "in": dict(name="Indoor (MP3D)", T=150, win=(10, 149), units=LEVELS, unit="level")}
THR = [0.30, 0.40, 0.50, 0.70, 0.80, 0.90]
LAB = {"OURS": "RAYSCOUT", "MAG": "MAGICIAN"}


def st(x):
    x = np.asarray([v for v in x if v is not None], float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)),
            "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "min": float(x.min()), "max": float(x.max())}


def boot(v, n=10000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return (None, None)
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def wcsv(name, head, rows):
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


# ------------------------------------------------------------------------------------------------ loading
def run_dir(env, s, method, unit, root=W):
    if env == "out":
        sub = {"P": ("runs", "OURS-K4D2", f"V3-T0-D1_{unit}_s0"), "Q": ("runs", "MAG-B", f"V3-T0-D1_{unit}_s0"), "M": ("runs", "MAG-B", f"MAG-B_{unit}_s0")}[s]
    else:
        sub = {"P": ("runs_in", "OURS-PROF", unit), "Q": ("runs_in", "MAG-B", unit), "M": ("runs_in_magown", "MAG-B", unit)}[s]
    return os.path.join(root, *sub)


def load(env, s, unit, root=W):
    d = run_dir(env, s, None, unit, root)
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    summ = json.load(open(os.path.join(d, "summary.json")))
    if env == "out":
        m, _, rows, peak = EA.load_run(d)
    else:
        m = d.split(os.sep)[-2]
        rows = EIA.rows_of(d, m)
        peak = summ.get("peak_mem_gb")
    rows = sorted(rows, key=lambda r: r["t"])
    pe = summ["picks_equal_recorded"]
    return {"env": env, "set": s, "unit": unit, "dir": d, "summ": summ, "rows": rows, "peak": peak, "picks": pe,
            "deterministic": pe.split("/")[0] == pe.split("/")[1], "n_steps": len(rows)}


def coverage(env, who, unit):
    if env == "out":
        r = json.load(open(os.path.join(R, "work_dirs", "cvpr_results", "table1", "episodes", "V3-T0-D1" if who == "OURS" else "MAG-B", f"{unit}_s0.json")))
        return np.asarray(r["coverage_official"], float)
    r = json.load(open(os.path.join(R, "work_dirs", "cvpr_results", "exp7", "episodes", "mp3d150", "OURS" if who == "OURS" else "MAG-B", f"{unit}.json")))
    return np.asarray(r["coverage"], float)


def views_of(env, r, who):
    """per-step evaluated views: RAYSCOUT = first-layer candidates + second-layer predicted views (each with K flow samples);
    MAGICIAN = candidate renders in the beam (expanded)."""
    if who == "MAG":
        return r.get("evaluated_views") if env == "out" else r.get("views")
    if env == "out":
        return (r.get("n_legal") or 0) + (r.get("l2_predicted_views") or 0)
    return r.get("views")


# ------------------------------------------------------------------------------------------------ Task D
def latency(data):
    out_rows, paired_json, per_run = [], {}, []
    for env, E in ENV.items():
        lo, hi = E["win"]
        paired_json[env] = {}
        for s, who in (("P", "OURS"), ("Q", "MAG"), ("M", "MAG")):
            runs = [data[(env, s, u)] for u in E["units"] if data.get((env, s, u))]
            for x in runs:
                win = [r for r in x["rows"] if lo <= r["t"] <= hi]
                v = [views_of(env, r, who) for r in win]
                per_run.append([env, s, LAB[who], x["unit"], x["n_steps"], x["picks"], x["deterministic"],
                                st([r["decision"] for r in win]).get("median"), st([r["decision"] for r in win]).get("p95"),
                                st([r["cycle"] for r in win]).get("median"), st([r["cycle"] for r in win]).get("mean"),
                                st([r["map_update"] for r in win]).get("mean"), x["peak"], st([r["n_legal"] for r in win]).get("mean"),
                                st(v).get("mean"), x["summ"].get("host"), x["summ"].get("gpu"), x["summ"].get("boot_s")])
            win = [r for x in runs for r in x["rows"] if lo <= r["t"] <= hi]
            med_units = [st([r["decision"] for r in x["rows"] if lo <= r["t"] <= hi]).get("median") for x in runs]
            dec, cyc = st([r["decision"] for r in win]), st([r["cycle"] for r in win])
            mu = st([r["map_update"] for r in win])
            peaks = st([x["peak"] for x in runs])
            out_rows.append([env, s, LAB[who], len(runs), len(E["units"]), dec.get("n"), dec.get("median"), dec.get("p95"), dec.get("mean"),
                             float(np.mean(med_units)) if med_units else None, cyc.get("median"), cyc.get("p95"), cyc.get("mean"), mu.get("mean"),
                             peaks.get("median"), peaks.get("min"), peaks.get("max"), st([r["n_legal"] for r in win]).get("mean"),
                             st([views_of(env, r, who) for r in win]).get("mean"),
                             st([r.get("l2_predicted_views") if env == "out" else r.get("l2_views") for r in win]).get("mean") if who == "OURS" else None])
        # paired same-state ratios (P vs Q)
        rat, faster, per_unit = [], 0, {}
        for u in E["units"]:
            p, q = data.get((env, "P", u)), data.get((env, "Q", u))
            if not (p and q):
                continue
            pd = {r["t"]: r for r in p["rows"]}
            qd = {r["t"]: r for r in q["rows"]}
            ts = [t for t in range(lo, hi + 1) if t in pd and t in qd]
            rr = [qd[t]["decision"] / pd[t]["decision"] for t in ts]
            rat += rr
            faster += sum(1 for t in ts if pd[t]["decision"] < qd[t]["decision"])
            per_unit[u] = {"median_ratio_mag_over_ours": float(np.median([qd[t]["decision"] for t in ts]) / np.median([pd[t]["decision"] for t in ts])),
                           "cycle_median_ratio": float(np.median([qd[t]["cycle"] for t in ts]) / np.median([pd[t]["cycle"] for t in ts])), "n": len(ts)}
        if rat:
            pr = [v["median_ratio_mag_over_ours"] for v in per_unit.values()]
            paired_json[env] = {"n_units": len(per_unit), "n_states": len(rat), "ours_faster_states": faster,
                                "state_ratio_median": float(np.median(rat)), "per_unit_ratio_min": float(min(pr)), "per_unit_ratio_max": float(max(pr)),
                                "units_ours_faster": int(sum(1 for v in pr if v > 1)), "per_unit": per_unit}
    wcsv("D_latency_by_set.csv", ["env", "set", "method", "units_done", "units_total", "n_decisions", "decision_median_s", "decision_p95_s",
                                   "decision_mean_s", "decision_mean_of_unit_medians_s", "cycle_median_s", "cycle_p95_s", "cycle_mean_s",
                                   "map_update_mean_s", "peak_mem_gb_median", "peak_mem_gb_min", "peak_mem_gb_max", "first_layer_candidates_mean",
                                   "evaluated_views_per_step_mean", "second_layer_views_mean"], out_rows)
    wcsv("D_latency_by_run.csv", ["env", "set", "method", "unit", "n_steps", "picks_equal_recorded", "deterministic", "decision_median_s",
                                   "decision_p95_s", "cycle_median_s", "cycle_mean_s", "map_update_mean_s", "peak_mem_gb", "first_layer_candidates_mean",
                                   "evaluated_views_mean", "host", "gpu", "boot_s"], per_run)
    json.dump(paired_json, open(os.path.join(TAB, "D_paired_same_state.json"), "w"), indent=1)
    return out_rows, paired_json


# ------------------------------------------------------------------------------------------------ Tasks E / F / G
def episodes(data):
    eps = {}
    for env, E in ENV.items():
        for s, who in (("P", "OURS"), ("M", "MAG")):
            for u in E["units"]:
                x = data.get((env, s, u))
                if not x:
                    continue
                c = coverage(env, who, u)
                cyc = np.asarray([r["cycle"] for r in x["rows"]], float)
                ok = x["deterministic"] and len(cyc) == E["T"] and len(c) == E["T"] + 1
                eps[(env, who, u)] = {"C": c, "cycle": cyc, "valid": ok, "picks": x["picks"]}
    return eps


def e_cov(eps):
    rows, summ = [], []
    for env, E in ENV.items():
        val = {}
        for who in ("OURS", "MAG"):
            for u in E["units"]:
                e = eps.get((env, who, u))
                if not e or not e["valid"]:
                    continue
                c, cyc = e["C"], e["cycle"]
                g = float(c[-1] - c[0])
                tot, tot1 = float(cyc.sum()), float(cyc[1:].sum())
                ec, ec1 = 60.0 * g / tot, 60.0 * g / tot1
                val.setdefault(who, {})[u] = (ec, ec1)
                rows.append([env, LAB[who], u, c[0], c[-1], g, tot, cyc[0], ec, 100 * ec, 100 * ec1])
        for who in ("OURS", "MAG"):
            v = val.get(who, {})
            a = [x[0] for x in v.values()]
            a1 = [x[1] for x in v.values()]
            lo, hi = boot(a)
            summ.append([env, LAB[who], len(a), len(E["units"]), 100 * np.mean(a) if a else None, 100 * lo if lo is not None else None,
                         100 * hi if hi is not None else None, 100 * np.mean(a1) if a1 else None, 100 * np.median(a) if a else None])
        both = [u for u in E["units"] if u in val.get("OURS", {}) and u in val.get("MAG", {})]
        if both:
            d = [val["OURS"][u][0] - val["MAG"][u][0] for u in both]
            r_ = [val["OURS"][u][0] / val["MAG"][u][0] for u in both]
            lo, hi = boot(d)
            summ.append([env, "RAYSCOUT − MAGICIAN (paired units)", len(both), len(E["units"]), 100 * np.mean(d), 100 * lo if lo is not None else None,
                         100 * hi if hi is not None else None, None, None, f"ratio mean {np.mean(r_):.2f}, ours higher {sum(1 for x in d if x > 0)}/{len(d)}"])
    wcsv("E_cov_per_episode.csv", ["env", "method", "unit", "C0", "CT", "gain", "sum_cycle_s", "cycle_t0_s", "E_cov_frac_per_min",
                                   "E_cov_pp_per_min", "E_cov_pp_per_min_excl_t0"], rows)
    wcsv("E_cov_summary.csv", ["env", "method", "n_units", "units_total", "E_cov_pp_per_min_mean", "ci95_lo", "ci95_hi", "excl_t0_mean",
                               "median", "note"], summ)
    return summ


def ttt(eps):
    rows, summ, main = [], [], {}
    for env, E in ENV.items():
        succ = {}
        for who in ("OURS", "MAG"):
            for u in E["units"]:
                e = eps.get((env, who, u))
                if not e or not e["valid"]:
                    continue
                c, cyc = e["C"], e["cycle"]
                cum = np.concatenate([[0.0], np.cumsum(cyc)])
                for th in THR:
                    hit = np.nonzero(c >= th)[0]
                    if len(hit):
                        s = int(hit[0])
                        rows.append([env, LAB[who], u, th, s, float(cum[s]), 1, 0])
                    else:
                        rows.append([env, LAB[who], u, th, E["T"], float(cum[-1]), 0, 1])
                    succ.setdefault((who, th), []).append(1 if len(hit) else 0)
        ok = [th for th in THR if all(len(succ.get((w, th), [])) and np.mean(succ[(w, th)]) >= 0.8 for w in ("OURS", "MAG"))]
        main[env] = max(ok) if ok else None
        for th in THR:
            for who in ("OURS", "MAG"):
                rr = [r for r in rows if r[0] == env and r[1] == LAB[who] and r[3] == th]
                if not rr:
                    continue
                summ.append([env, th, LAB[who], len(rr), float(np.mean([r[6] for r in rr])), float(np.median([r[4] for r in rr])),
                             float(np.median([r[5] for r in rr])), float(np.median([r[5] for r in rr if r[6]])) if any(r[6] for r in rr) else None,
                             "MAIN" if main[env] == th else ""])
            a = {r[2]: r for r in rows if r[0] == env and r[1] == "RAYSCOUT" and r[3] == th and r[6]}
            b = {r[2]: r for r in rows if r[0] == env and r[1] == "MAGICIAN" and r[3] == th and r[6]}
            both = [u for u in a if u in b]
            if both:
                d = [a[u][5] - b[u][5] for u in both]
                lo, hi = boot(d)
                summ.append([env, th, "paired time diff RAYSCOUT − MAGICIAN (both reached)", len(both), None,
                             float(np.median([a[u][4] - b[u][4] for u in both])), float(np.mean(d)), f"CI [{lo:.1f}, {hi:.1f}] s" if lo is not None else "",
                             f"ours faster {sum(1 for x in d if x < 0)}/{len(d)}"])
    wcsv("F_time_to_target_per_episode.csv", ["env", "method", "unit", "threshold", "steps_to_target", "cum_compute_s", "reached", "censored"], rows)
    wcsv("F_time_to_target_summary.csv", ["env", "threshold", "method", "n_episodes", "success_rate", "steps_median_censored_at_budget",
                                          "time_median_s_censored_at_budget", "time_median_s_reached_only", "main_threshold"], summ)
    json.dump({e: main[e] for e in main}, open(os.path.join(TAB, "F_main_threshold.json"), "w"), indent=1)
    return summ, main


def curves(eps):
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "scripts"))
    import render as RD
    plt = RD.plt
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"wspace": 0.28})
    col = {"OURS": ("#D55E00", "-", "RAYSCOUT"), "MAG": ("#555555", "--", "MAGICIAN")}
    info = {}
    for ax, (env, E) in zip(axs, ENV.items()):
        both = [u for u in E["units"] if eps.get((env, "OURS", u), {}).get("valid") and eps.get((env, "MAG", u), {}).get("valid")]
        if not both:
            ax.set_title(f"{E['name']}: no complete pair yet", fontsize=8)
            continue
        tmin = min(float(eps[(env, w, u)]["cycle"].sum()) for u in both for w in ("OURS", "MAG"))
        grid = np.linspace(0, tmin, 400)
        info[env] = {"units": len(both), "tau_min_s": tmin}
        for who in ("MAG", "OURS"):
            cs = []
            for u in both:
                e = eps[(env, who, u)]
                cum = np.concatenate([[0.0], np.cumsum(e["cycle"])])
                idx = np.searchsorted(cum, grid, side="right") - 1          # last completed step by time tau (no interpolation)
                cs.append(e["C"][idx])
            m = np.mean(cs, 0)
            c_, ls, lab = col[who]
            ax.plot(grid, m, color=c_, ls=ls, lw=2.0 if who == "OURS" else 1.5, label=lab)
        ax.set_xlim(0, tmin); ax.set_ylim(0, 1.0 if env == "out" else 0.8)
        ax.set_xlabel("Cumulative online compute time (s)"); ax.set_ylabel("Surface coverage")
        ax.set_title(f"({'a' if env == 'out' else 'b'}) {E['name']}, {len(both)} {E['unit']}s", fontsize=8.5)
        ax.grid(color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
        ax.legend(fontsize=7, loc="lower right")
    os.makedirs(FIG, exist_ok=True)
    RD.save(fig, os.path.join(FIG, "G_coverage_vs_compute"))
    json.dump(info, open(os.path.join(TAB, "G_truncation.json"), "w"), indent=1)
    return info


# ------------------------------------------------------------------------------------------------ Task C (micro)
def micro():
    rows, stages = [], []
    for f in sorted(glob.glob(os.path.join(W, "micro", "*.jsonl"))):
        b = os.path.basename(f)[:-6]
        env, meth = b.split("_")[0], b.split("_")[1]
        traj = "_".join(b.split("_")[2:])
        for line in open(f):
            r = json.loads(line)
            for k, v in r.items():
                if isinstance(v, dict) and "median" in v:
                    rows.append([env, "RAYSCOUT" if meth.startswith("OURS") else "MAGICIAN", traj, r["t"], k, v["n"], 1000 * v["median"], 1000 * v["mean"],
                                 1000 * v["p95"], r.get("n_legal") or r.get("n_candidates"), r.get("n_gaussians"), r.get("n_obs_points"),
                                 r["batched_all_legal_k4"]["views_per_s"] if k == "batched_all_legal_k4" else None])
            for kk, d in (r.get("stages_median_s") or {}).items():
                stages.append([env, traj, r["t"], kk] + [1000 * d.get(s, np.nan) for s in ("projection_s", "cond_s", "sampling_s", "decode_score_s", "value_cov_s")])
    wcsv("C_micro_per_state.csv", ["env", "method", "traj", "t", "item", "n", "median_ms", "mean_ms", "p95_ms", "candidates", "n_gaussians",
                                   "n_obs_points", "views_per_s"], rows)
    wcsv("C_micro_stages_per_state.csv", ["env", "traj", "t", "K", "projection_ms", "cond_ms", "sampling_ms", "decode_and_distp1_ms", "value_cov_ms"], stages)
    summ = []
    for env in ("out", "in"):
        for meth in ("RAYSCOUT", "MAGICIAN"):
            for item in dict.fromkeys(r[4] for r in rows if r[0] == env and r[1] == meth):
                rr = [r for r in rows if r[0] == env and r[1] == meth and r[4] == item]
                med = [r[6] for r in rr]
                summ.append([env, meth, item, len(rr), float(np.median(med)), float(min(med)), float(max(med)), float(np.median([r[8] for r in rr])),
                             float(np.median([r[12] for r in rr])) if rr[0][12] is not None else None])
    wcsv("C_micro_summary.csv", ["env", "method", "item", "n_states", "median_of_state_medians_ms", "min_state_median_ms", "max_state_median_ms",
                                 "median_of_state_p95_ms", "views_per_s"], summ)
    st_s = []
    for env in ("out", "in"):
        for K in ("k4", "k1"):
            rr = [r for r in stages if r[0] == env and r[3] == K]
            if rr:
                st_s.append([env, K, len(rr)] + [float(np.nanmedian([r[i] for r in rr])) for i in range(4, 9)])
    wcsv("C_micro_stages_summary.csv", ["env", "K", "n_states", "projection_ms", "cond_ms", "flow_sampling_ms", "decode_and_distp1_ms", "value_cov_ms"], st_s)
    return summ, st_s


# ------------------------------------------------------------------------------------------------ component breakdown
def components(data):
    out = []
    for env, E in ENV.items():
        lo, hi = E["win"]
        rows = [r for u in E["units"] if data.get((env, "P", u)) for r in data[(env, "P", u)]["rows"] if lo <= r["t"] <= hi]
        if not rows:
            continue
        keys = sorted({k for r in rows for k in r if (k.startswith("eff.") or k in ("map_update", "geometry", "geoanchor_refresh", "l1_projection",
                       "l1_conditioning", "l1_flow_sampling", "l1_decode_and_distp1", "l1_generation_total", "policy", "decision", "cycle",
                       "l2_predicted_views", "n_legal", "views", "l2_views")) and isinstance(r[k], (int, float))})
        for k in keys:
            v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
            out.append([env, k, len(v), float(np.mean(v)), float(np.median(v))])
    wcsv("H_rayscout_components.csv", ["env", "field", "n_steps", "mean", "median"], out)
    mag = []
    for env, E in ENV.items():                                   # MAGICIAN per-step stages on the same states (set Q)
        lo, hi = E["win"]
        rows = [r for u in E["units"] if data.get((env, "Q", u)) for r in data[(env, "Q", u)]["rows"] if lo <= r["t"] <= hi]
        for k in ("decision", "cycle", "map_update", "occupancy", "novelty", "beam", "evaluated_views", "views", "n_gaussians", "n_legal"):
            v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
            if v:
                mag.append([env, k, len(v), float(np.mean(v)), float(np.median(v))])
    wcsv("H_magician_components.csv", ["env", "field", "n_steps", "mean", "median"], mag)
    return out


# ------------------------------------------------------------------------------------------------ reproducibility vs EXP8
def repro(data):
    out = []
    for env, E in ENV.items():
        lo, hi = E["win"]
        for s in ("P", "Q", "M"):
            for u in E["units"]:
                new = data.get((env, s, u))
                if env == "out":
                    od = run_dir(env, s, None, u, OLD)
                else:
                    od = {"P": os.path.join(OLD, "runs_in", "OURS-PROF", u), "Q": os.path.join(OLD, "runs_in", "MAG-B", u), "M": None}[s]
                if not new or not od or not os.path.exists(os.path.join(od, "summary.json")):
                    continue
                old = load(env, s, u, OLD) if env == "out" else {"rows": EIA.rows_of(od, od.split(os.sep)[-2])}
                a = np.median([r["decision"] for r in new["rows"] if lo <= r["t"] <= hi])
                b = np.median([r["decision"] for r in old["rows"] if lo <= r["t"] <= hi])
                c1 = np.median([r["cycle"] for r in new["rows"] if lo <= r["t"] <= hi])
                c0 = np.median([r["cycle"] for r in old["rows"] if lo <= r["t"] <= hi])
                out.append([env, s, u, float(b), float(a), float(a / b - 1), float(c0), float(c1), float(c1 / c0 - 1)])
    wcsv("R_repro_vs_exp8.csv", ["env", "set", "unit", "exp8_decision_median_s", "r2_decision_median_s", "rel_diff", "exp8_cycle_median_s",
                                 "r2_cycle_median_s", "cycle_rel_diff"], out)
    return out


def dump_raw(data):
    os.makedirs(RAW, exist_ok=True)
    keys = ["t", "decision", "cycle", "map_update", "roundtrip", "n_legal", "pick_equal"]
    with gzip.open(os.path.join(RAW, "r2_steps.csv.gz"), "wt") as f:
        w = csv.writer(f)
        w.writerow(["env", "set", "unit"] + keys + ["views"])
        for (env, s, u), x in sorted(data.items()):
            if not x:
                continue
            who = "OURS" if s == "P" else "MAG"
            for r in x["rows"]:
                w.writerow([env, s, u] + [r.get(k) for k in keys] + [views_of(env, r, who)])


def main():
    data = {}
    for env, E in ENV.items():
        for s in ("P", "Q", "M"):
            for u in E["units"]:
                data[(env, s, u)] = load(env, s, u)
    lat, paired = latency(data)
    eps = episodes(data)
    ec = e_cov(eps)
    tt, main_thr = ttt(eps)
    cv = curves(eps)
    mc = micro()
    components(data)
    rp = repro(data)
    dump_raw(data)
    json.dump({"n_runs": {f"{e}-{s}": sum(1 for (e2, s2, _), x in data.items() if e2 == e and s2 == s and x) for e in ENV for s in "PQM"},
               "nondeterministic_own_runs": [f"{e}-{s}-{u} {x['picks']}" for (e, s, u), x in data.items() if x and s in "PM" and not x["deterministic"]],
               "main_threshold": main_thr, "paired": {e: {k: v for k, v in p.items() if k != "per_unit"} for e, p in paired.items()},
               "repro_max_abs_rel_diff": max((abs(r[5]) for r in rp), default=None)}, open(os.path.join(TAB, "r2_overview.json"), "w"), indent=1)
    print(json.dumps(json.load(open(os.path.join(TAB, "r2_overview.json"))), indent=1))


if __name__ == "__main__":
    main()

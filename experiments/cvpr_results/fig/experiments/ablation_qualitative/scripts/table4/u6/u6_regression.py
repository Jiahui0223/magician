"""Regression of the U6 wrappers on the reused episode conf_eiffel_s0 (t <= 10): F rows (new wrapper, smoke dir) == experiment F rows,
Table 4 rows (group u6_smoke) == group lr1 rows. Compared field by field after dropping timing / memory fields. CPU."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import u6_common as U  # noqa: E402

T4W = os.path.join(U.R, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "table4", "fixed", "states")
SKIP = ("seconds", "time", "timing", "peak_mem")                                # timing / memory fields only


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if not any(s in k for s in SKIP)}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def rows(p, tmax=10):
    return [clean(r) for r in map(json.loads, open(p)) if r.get("t", r.get("meta", {}).get("t")) is not None and (r.get("t", r.get("meta", {}).get("t")) <= tmax)]


def diff(a, b, path=""):
    if type(a) != type(b):
        return [f"{path}: type {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        out = [f"{path}.{k}: missing" for k in set(a) ^ set(b)]
        for k in set(a) & set(b):
            out += diff(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: len {len(a)} vs {len(b)}"]
        return sum((diff(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))), [])
    return [] if (a == b or (a != a and b != b)) else [f"{path}: {a} vs {b}"]


ok = True
for name, pa, pb in (("F rows", os.path.join(U.W6, "smoke", "states", "conf_eiffel_s0.jsonl"), os.path.join(U.W6, "states", "conf_eiffel_s0.jsonl")),
                     ("T4 rows", os.path.join(T4W, "u6_smoke", "conf_eiffel_s0.jsonl"), os.path.join(T4W, "lr1", "conf_eiffel_s0.jsonl"))):
    A, B = rows(pa), rows(pb)
    d = [f"n rows {len(A)} vs {len(B)}"] if len(A) != len(B) else sum((diff(x, y, f"row{i}") for i, (x, y) in enumerate(zip(A, B))), [])
    print(name, "rows", len(A), "differences", len(d), "PASS" if not d else "FAIL")
    for x in d[:10]:
        print("  ", x)
    ok &= not d
print("REGRESSION", "PASS" if ok else "FAIL")

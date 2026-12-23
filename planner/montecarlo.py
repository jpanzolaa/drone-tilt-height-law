"""Estudios de Monte Carlo del artículo. Escribe results/<estudio>.json.  python planner/montecarlo.py [M1 M2 M3 M4]"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quadsim import HERE, RAD, random_paths, simulate  # noqa: E402

LF = dict(kv=2.0, K=(0.5, 0.8, 0.5, 0.5), gamma=1.0)       # ajustado con las semillas 7 y 8 (planner/tune.py)
T = dict(mode="rigid", yaw="target")
METH = {"rigid": dict(mode="rigid", alt="fixed"), "rigidP": dict(mode="rigid"),
        "scale": dict(mode="rigid", alt="fixed", cap=True), "scaleP": dict(mode="rigid", cap=True),
        "planar": dict(alt="fixed"), "prop": {}, "slave": dict(alt="slave"), "nobias": dict(tilt_bias=False),
        "yaw": dict(T, alt="fixed"), "yawP": dict(T), "yawS": dict(T, alt="slave"),
        "lfyaw": dict(mode="lf", alt="fixed", lf=dict(LF, attitude="yaw")), "lfyawP": dict(mode="lf", lf=dict(LF, attitude="yaw")),
        "lf": dict(mode="lf", alt="fixed", lf=dict(LF)), "prop_nolayer": dict(safe=None), "yawP_nolayer": dict(T, safe=None)}


def job(a):
    study, key, meth, kmax, lam, w, seed, kw = a
    rng = np.random.default_rng(seed + 999); K = len(kmax); th = rng.uniform(-np.pi, np.pi, K)
    m = dict(METH[meth]); m.update(kw)
    if m.pop("cap", False):
        m["dcap"] = np.sin((30 - m.get("margin", 5.0)) * RAD) / kmax
    m.setdefault("noise", 1.0); m.setdefault("own", m["noise"]); m.setdefault("safe", {})
    if m["safe"] is None:
        m["own"] = m["noise"]
    if "gain" in m:                       # estudio M4: escala de las ganancias del lazo exterior del método lf
        q = m.pop("gain"); m["lf"] = dict(m["lf"], K=tuple(q * k for k in LF["K"]), kv=LF["kv"])
    r = simulate(random_paths(K, seed, kmax, lam), lam, wind=w[:, None] * np.c_[np.cos(th), np.sin(th)], gust=0.15 * w, seed=seed, **m)
    r.pop("rec")
    return study, key, meth, {k: np.asarray(v).round(4).tolist() for k, v in r.items()}


def main(which):
    J, meta = [], {}
    rng = np.random.default_rng(2027)
    k1, l1, w1 = rng.uniform(.05, .15, 100), rng.uniform(1, 4, 100), rng.uniform(0, 5, 100)
    meta["M1"] = dict(kmax=k1.tolist(), lam=l1.tolist(), wind=w1.tolist())
    if "M1" in which:
        J += [("M1", "main", m, k1, l1, w1, 1, {}) for m in METH]
    four = ("yaw", "yawP", "lf", "planar", "prop")
    if "M2" in which:
        k = rng.uniform(.06, .13, 30)
        J += [("M2", f"{l}_{w}", m, k, np.full(30, float(l)), np.full(30, float(w)), 2, {}) for l in (1, 2, 3, 4) for w in (0, 2, 4, 6, 8) for m in four]
    if "M3" in which:
        k = np.random.default_rng(3).uniform(.06, .13, 30); l, w = np.full(30, 2.5), np.full(30, 3.0)
        J += [("M3", f"{dep}_{al}", m, k, l, w, 3, dict(dep0=float(dep), alpha=float(al))) for dep in (0, 10, 20, 30) for al in (6, 9, 12, 15, 18, 23.4) for m in four]
    if "M4" in which:
        k = np.random.default_rng(4).uniform(.06, .13, 30); l, w = np.full(30, 2.5), np.full(30, 3.0)
        J += [("M4", f"noise_{q}", m, k, l, w, 4, dict(noise=float(q))) for q in (0, 1, 2, 4) for m in four]
        J += [("M4", f"gain_{q}", m, k, l, w, 4, dict(gain=q)) for q in (0.5, 1, 1.5, 2, 3) for m in ("lf", "lfyawP")]
    out = {}
    with ProcessPoolExecutor(int(os.environ.get("J", 9))) as ex:
        for s, key, m, r in ex.map(job, J):
            out.setdefault(s, {}).setdefault(key, {})[m] = r
            print(s, key, m, "éxito %.0f%%  vis %.1f  vis_h %.1f vis_v %.1f dev %.2f sep %.2f" % (100 * np.mean(np.array(r["vis"]) >= 99.999), *[np.median(r[k]) for k in ("vis", "vis_h", "vis_v", "dev", "sep")]), flush=True)
    for s in out:
        json.dump(dict(meta=meta.get(s), data=out[s]), open(os.path.join(HERE, "..", "results", s + ".json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1:] or ["M1", "M2", "M3", "M4"])

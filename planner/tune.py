"""Ajuste de las ganancias del método lf en 120 trayectorias distintas de las 100 del estudio M1
(semillas 7 y 8). Escribe results/tune.json.  python planner/tune.py"""
import json, os
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from quadsim import HERE, random_paths, simulate

B = (0.5, 0.8, 0.5, 0.5)
C = {"base": {}, "kv=1.5": dict(kv=1.5), "kv=3": dict(kv=3.0), "gamma=0.5": dict(gamma=0.5), "gamma=2": dict(gamma=2.0), "gamma=4": dict(gamma=4.0),
     "K=(.3,.5,.3,.3)": dict(K=(.3, .5, .3, .3)), "K=(.8,.8,.4,.8)": dict(K=(.8, .8, .4, .8)), "K=(.5,.8,.8,.5)": dict(K=(.5, .8, .8, .5)),
     "K=(.8,.8,.8,.8)": dict(K=(.8,) * 4), "K=(1.2,1.2,1.2,1.2)": dict(K=(1.2,) * 4), "K=(2,2,2,2)": dict(K=(2.0,) * 4), "yawP": None}


def run(a):
    n, seed = a; g = np.random.default_rng(5000 + seed); k, l, w = g.uniform(.05, .15, 60), g.uniform(1, 4, 60), g.uniform(0, 5, 60)
    th = np.random.default_rng(seed + 999).uniform(-np.pi, np.pi, 60)
    kw = dict(mode="rigid", yaw="target") if C[n] is None else dict(mode="lf", alt="fixed", lf={**dict(kv=2.0, K=B, gamma=1.0), **C[n]})
    r = simulate(random_paths(60, seed, k, l), l, wind=w[:, None] * np.c_[np.cos(th), np.sin(th)], gust=.15 * w, seed=seed, noise=1.0, own=1.0, safe={}, **kw)
    return n, seed, dict(success=float(100 * np.mean(r["vis"] >= 99.999)), dev=float(np.median(r["dev"])), max_v=float(np.median(r["max_v"])), max_h=float(np.median(r["max_h"])))


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(int(os.environ.get("J", 3))) as ex:
        for n, s, r in ex.map(run, [(n, s) for n in C for s in (7, 8)]):
            out.setdefault(n, {})[s] = r; print(n, s, r, flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "results", "tune.json"), "w"), indent=1)

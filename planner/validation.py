"""Compara el simulador rápido con los vuelos de Webots de la elipse (con ruido y capa); escribe results/validation.json."""
import json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from montecarlo import METH
from quadsim import HERE, ellipse, simulate


def run(a):
    lam, w, nm = a
    r = simulate(ellipse(np.full(8, lam)), np.full(8, lam), wind=np.tile(w * np.array([[.5, .75 ** .5]]), (8, 1)), gust=np.full(8, .15 * w), seed=5, noise=1.0, own=1.0, safe={}, **METH[nm])
    q = json.load(open(os.path.join(HERE, "..", "logs", f"scn_R_V{lam}W{w}_{nm}.json")))
    return f"V{lam}W{w}_{nm}", {k: [float(np.mean(r[k])), float(q[b])] for k, b in (("vis", "vis_all"), ("max_h", "max_h"), ("max_v", "max_v"), ("dev", "mean_dev"), ("hsep", "min_hsep"), ("tilt", "max_tilt"))}


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(9) as ex:
        for n, o in ex.map(run, [(l, w, m) for l in (1, 2, 3, 4) for w in (0, 4) for m in ("yaw", "yawP", "lf", "planar", "prop")]):
            out[n] = o
    json.dump(out, open(os.path.join(HERE, "..", "results", "validation.json"), "w"), indent=1)
    for w in (0, 4):
        for k in ("vis", "max_h", "max_v"):
            d = {n: round(o[k][1] - o[k][0], 1) for n, o in out.items() if f"W{w}_" in n}
            print("viento", w, k, "Webots - rápido: min", min(d.items(), key=lambda q: q[1]), "max", max(d.items(), key=lambda q: q[1]))

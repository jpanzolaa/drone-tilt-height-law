"""Escenarios de la revisión del artículo (prefijo R_): ruido de medición, capa de separación y método
de comparación lf. No tocan los escenarios del video. Uso: python planner/scenarios_r.py"""
import json, math, os
import numpy as np
import scenarios as sc
from montecarlo import LF
from quadsim import RAD, random_paths
from scenarios import DT, ROOT, TH0, TP0, W169, base, ellipse, line, s_curve

M = {"rigid": dict(mode="rigid", alt="fixed"), "rigidP": dict(mode="rigid"), "yaw": dict(mode="rigid", yaw="target", alt="fixed"),
     "yawP": dict(mode="rigid", yaw="target"), "lf": dict(mode="lf", yaw="target", alt="fixed", lf=LF),
     "lfyawP": dict(mode="lf", yaw="target", lf=dict(LF, attitude="yaw")), "planar": dict(alt="fixed"), "prop": {}, "prop_nolayer": dict(safe=None)}
C = dict(noise=1.0, safe={}, fastrotor=True, alpha=W169, dep0=20.0, res=[480, 270])


def mc_path(j):
    """Trayectoria j del estudio M1, precedida por un arco con la velocidad y curvatura iniciales."""
    rng = np.random.default_rng(2027); k, l, w = rng.uniform(.05, .15, 100), rng.uniform(1, 4, 100), rng.uniform(0, 5, 100)
    th = np.random.default_rng(1 + 999).uniform(-np.pi, np.pi, 100)
    q = {a: b[:, j] for a, b in random_paths(100, 1, k, l).items()}; lam = l[j]; dt = 0.02 / lam
    n = int(math.ceil((-TP0 + 1) / dt)); v0, w0, p0 = q["vt"][0], q["wt"][0], q["phi"][0]; t = np.arange(-n, 0) * dt
    ph = p0 + w0 * t; pm = p0 + w0 * t / 2; ch = v0 * t * np.sinc(w0 * t / 2 / np.pi)
    a = dict(x=np.r_[q["x"][0] + ch * np.cos(pm), q["x"]], y=np.r_[q["y"][0] + ch * np.sin(pm), q["y"]], phi=np.r_[ph, q["phi"]],
             vt=np.r_[np.full(n, v0), q["vt"]], wt=np.r_[np.full(n, w0), q["wt"]])
    T = np.r_[t, np.arange(len(q["x"])) * dt]; tt = np.arange(T[0], T[-1], 0.05); a = {b: np.interp(tt, T, c) for b, c in a.items()}
    a["x"] -= a["x"].mean(); a["y"] -= a["y"].mean(); a["t"] = tt
    return a, tt[-1] - 0.5, dict(lam=float(lam), wind=float(w[j]), wdir=float(th[j]), gust=0.15 * float(w[j]))


def build():
    S = []
    for lam in (1, 2, 3, 4):
        for w in (0, 4):
            k = dict(C, lam=float(lam), wind=float(w), wdir=math.radians(60), gust=0.15 * w)
            for m in ("yaw", "yawP", "lf", "planar", "prop") + (("rigid", "rigidP", "lfyawP") if lam == 3 else ()):
                S.append(base(f"R_V{lam}W{w}_{m}", ellipse(lam), 200 / lam, **dict(k, **M[m])))
    for j in list(range(10)) + [85, 95]:
        tr, T, k = mc_path(j)
        for m in ("yaw", "yawP", "lf", "prop") + (("prop_nolayer",) if j > 9 else ()):
            S.append(base(f"R_M{j}_{m}", tr, T, **dict(C, trees=False, floor=600, **{**k, **M[m]})))
    k = dict(noise=1.0, safe={}, fastrotor=True); tr, T = s_curve()
    S += [base("R_S_prop", tr, T, **k), base("R_S_yawP", tr, T, **dict(k, **M["yawP"]))]
    tr, T = line(); S.append(base("R_C_prop", tr, T, corridor=[-9.0, 9.0, 2.6], sep=1.6, **k))
    return S


if __name__ == "__main__":
    S = build()
    for s in S:
        json.dump(s, open(os.path.join(ROOT, "scenarios", s["name"] + ".json"), "w"))
    sc.worlds(S); print(" ".join(s["name"] for s in S)); print(len(S))

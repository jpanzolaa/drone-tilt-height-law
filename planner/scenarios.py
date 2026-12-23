"""Trayectorias del objetivo y valores por defecto de los escenarios (los usa planner/scenarios_r.py)."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "controllers"), HERE]
from common_plan import ROOT  # noqa: E402
from flight import TP0  # noqa: E402

TH0 = np.radians([-108.0, -36.0, 36.0, 108.0, 180.0])
D0, BETA, DT = 5.0, 30.0, 0.1
W43, W169 = math.degrees(math.atan(0.75 * math.tan(math.pi / 6))), math.degrees(math.atan(9 / 16 * math.tan(math.pi / 6)))


def from_curvature(t, v, kap, x0, y0, phi0):
    phi = phi0 + np.r_[0, np.cumsum((v * kap)[:-1] * DT)]
    pm = phi + v * kap * DT / 2
    x = x0 + np.r_[0, np.cumsum((v * np.cos(pm) * DT)[:-1])]; y = y0 + np.r_[0, np.cumsum((v * np.sin(pm) * DT)[:-1])]
    return dict(t=t, x=x, y=y, phi=phi, vt=v, wt=v * kap)


def ellipse(lam):
    t = np.arange(TP0 - 1, 200 / lam + 3, DT / lam); w = 2 * math.pi * lam / 200; A, B = 25.5, 12.8
    s, c = np.sin(w * t), np.cos(w * t); xd, yd = -A * w * s, B * w * c
    return dict(t=t, x=A * c, y=B * s, phi=np.unwrap(np.arctan2(yd, xd)), vt=np.hypot(xd, yd), wt=w * A * B / (A * A * s * s + B * B * c * c))


def s_curve(v=0.6, kmax=0.14):
    """Giro a la izquierda de 150 grados y a la derecha de 105, como al final del video original."""
    L1, L2 = 2 * math.radians(150) / kmax, 2 * math.radians(105) / kmax
    s0 = 6.0; L = s0 + L1 + L2 + 8
    t = np.arange(TP0 - 1, L / v + 3, DT); s = v * t
    b = lambda q, l: np.where((q > 0) & (q < l), 0.5 * (1 - np.cos(2 * np.pi * q / l)), 0)
    k = kmax * (b(s - s0, L1) - b(s - s0 - L1, L2))
    tr = from_curvature(t, np.full_like(t, v), k, 0, 0, math.radians(-75))
    m = t >= 0
    tr["x"] -= (tr["x"][m].min() + tr["x"][m].max()) / 2; tr["y"] -= (tr["y"][m].min() + tr["y"][m].max()) / 2
    return tr, L / v


def line(v=0.6, x0=-46.0, L=76.0):
    t = np.arange(TP0 - 1, L / v + 3, DT)
    return dict(t=t, x=x0 + v * t, y=0 * t, phi=0 * t, vt=np.full_like(t, v), wt=0 * t), L / v


def base(name, tr, tend, **kw):
    s = dict(name=name, tend=tend, lam=1.0, margin=5.0, theta0=TH0.tolist(), d0=D0, beta=BETA, alpha=W43, dep0=0.0, res=[400, 300],
             wind=0.0, wdir=0.0, gust=0.0, mode="filter", alt="tilt", yaw="nose", sep=None, corridor=None, d=None, th=None, seed=1)
    s.update({k: np.asarray(v).tolist() for k, v in tr.items()}); s.update(kw)
    return s


def worlds(S):
    import generate_worlds as gw
    for s in S:
        gw.scenario_world(s)

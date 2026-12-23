"""Simulador rápido de la formación de cuadrirrotores (numpy, K vuelos en paralelo).

Traslación con arrastre lineal y viento, actitud de segundo orden identificada con el Mavic 2 Pro de
Webots (identify.py), y el mismo guiado (controllers/enclosing3d.py) y las mismas ganancias que en Webots."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "controllers"))
from enclosing3d import G, RAD, Corridor, Guidance, body_axes, camera_angles, tilt_altitude, wrap  # noqa: E402
from lf_cbf import LeaderFollowerCBF  # noqa: E402
from safety import SeparationLayer  # noqa: E402

DRAG = 0.5                  # coeficiente que supone el control y con el que se aplica el viento (1/s)
DRAG_EFF = 0.692            # arrastre efectivo medido en los vuelos sin viento de Webots (1/s)
WN, ZT = 14.0, 0.8          # lazo de actitud (rad/s, -), ver identify.py
WY, ZY = 4.0, 1.0           # lazo de guiñada
TH0 = np.radians([-108.0, -36.0, 36.0, 108.0, 180.0])


def simulate(tr, lam, mode="filter", alt="tilt", yaw="nose", d0=5.0, beta=30.0, alpha=18.0, dep0=20.0, margin=5.0,
             wind=None, gust=None, noise=0.0, seed=0, T0=6.0, rec=False, dcap=None, tilt_bias=None, th0=TH0, dt0=0.02,
             delay=0.0, corridor=None, sep=None, safe=None, own=0.0, lf=None):
    """safe: opciones de SeparationLayer (None = sin capa); own: escala del ruido del estado propio;
    lf: opciones de LeaderFollowerCBF (sustituye al guiado; alt="tilt" le añade la ley de altura).
    tr: x, y, phi, vt, wt con forma (n, K) muestreados cada dt0/lam. Devuelve métricas por vuelo."""
    K, N, n = tr["x"].shape[1], len(th0), len(tr["x"])
    lam = np.broadcast_to(np.asarray(lam, float), (K,)); dt = (dt0 / lam)[:, None]
    rng = np.random.default_rng(seed)
    g = Guidance(th0, d0, beta * RAD, dep0 * RAD, lam, "rigid" if mode == "lf" else mode, alt, yaw, margin=margin * RAD, sep=sep,
                 tilt_bias=(alt == "tilt") if tilt_bias is None else tilt_bias, corridor=corridor)
    lay = SeparationLayer(**safe) if safe is not None else None; nact = np.zeros((K, N)); hsep = np.full(K, np.inf)
    o = dict(lf or {}); kvl, kil = o.pop("kv", 3.0), o.pop("ki", 1.0)
    L = LeaderFollowerCBF(th0, d0, beta * RAD, alpha * RAD, dep0 * RAD, margin * RAD, **o) if mode == "lf" else None
    nP, nV, nA, nJ = (np.zeros((K, N, 2)) for _ in range(4)); rngo = np.random.default_rng(seed + 77)
    P0 = lambda k, key: tr[key][k][:, None]
    if mode == "filter":
        g.f.warm_start(P0(0, "vt"), P0(0, "wt"))
    if dcap is not None:
        g.f.d[:] = np.minimum(d0, dcap)[:, None]
    wind = np.zeros((K, 2)) if wind is None else wind; gust = np.zeros(K) if gust is None else gust
    every = int(round(0.1 / dt0)); q = np.zeros((K, N, 2)); xi = None
    tp = lambda k: np.stack([tr["x"][k], tr["y"][k]], -1)
    a_cmd = np.zeros((K, N, 2)); a_cmd += DRAG * (tr["vt"][0][:, None, None] * np.stack([np.cos(tr["phi"][0]), np.sin(tr["phi"][0])], -1)[:, None] - wind[:, None])
    g.taf = a_cmd / G; g.tas = a_cmd / G; tau = a_cmd / G; dtau = np.zeros_like(tau); I = -DRAG * np.repeat(wind[:, None], N, 1)
    nz = np.array([0.05, 1.0 * RAD, 0.02, 0.5 * RAD]) * noise          # posición, rumbo, velocidad, giro
    est = None; hist = []; kd = np.round(np.broadcast_to(delay, (K,)) / dt[:, 0]).astype(int); ik = np.arange(K)
    acc = dict(ok=0, okh=0, okv=0, n=0); mh, mv = np.zeros((K, N)), np.zeros((K, N)); dev = np.zeros(K)
    smin, tmax, side = np.full(K, np.inf), np.zeros(K), np.zeros(K); okN = np.zeros((K, N)); R = []; wall = np.full(K, np.inf)
    P = V = None
    for k in range(n):
        if k % every == 0:
            j = np.maximum(k - kd, 0)
            m = np.stack([tr[c][j, ik] for c in ("x", "y", "phi", "vt", "wt")], 1)
            if noise:
                m = m + rng.standard_normal(m.shape) * np.array([nz[0], nz[0], nz[1], nz[2], nz[3]])
                e = m if est is None else est + np.r_[1, 1, 1, .35, .35] * (m - est)
                if est is not None:                                # filtro complementario con el modelo uniciclo
                    h = dt[:, 0] * every; pr = est.copy()
                    pr[:, 0] += est[:, 3] * np.cos(est[:, 2] + est[:, 4] * h / 2) * h; pr[:, 1] += est[:, 3] * np.sin(est[:, 2] + est[:, 4] * h / 2) * h
                    pr[:, 2] += est[:, 4] * h
                    e = pr + np.array([.35, .35, .35, .25, .15]) * (m - pr)
                est = e
            else:
                est = m
            if own:      # estado propio: 2 cm, 3 cm/s, 0,3 grados; posición de los vecinos por radio: 5 cm
                nP, nV, nA, nJ = (own * q_ * rngo.standard_normal((K, N, 2)) for q_ in (0.02, 0.03, 0.3 * RAD, 0.05))
            hist.append(est[:, 3:5].copy()); hist = hist[-(11 if noise else 6):]
            sl = (hist[-1] - hist[0]) / ((len(hist) - 1) * dt * every) if len(hist) > 1 else np.zeros((K, 2))
            c = lambda i: est[:, i:i + 1]
            g.tick(est[:, :2], c(2), c(3), c(4), sl[:, :1], sl[:, 1:], dt * every)
            ex = est.copy()
        p, v, a, yr, wr, dz, vz = g.reference(ex[:, :2], ex[:, 2:3], ex[:, 3:4], ex[:, 4:5], a_cmd, I, dt)
        ex[:, 0] += ex[:, 3] * np.cos(ex[:, 2]) * dt[:, 0]; ex[:, 1] += ex[:, 3] * np.sin(ex[:, 2]) * dt[:, 0]; ex[:, 2] += ex[:, 4] * dt[:, 0]
        if P is None:
            P, V, psi, dpsi, Z, W = p.copy(), v.copy(), yr.copy(), np.zeros((K, N)), dz.copy(), np.zeros((K, N))
        D3 = dt[..., None]
        Pm, Vm = P + nP, V + nV
        if L is None:
            eP = np.clip(p - Pm, -1.5, 1.5)
            free = 1.0 if lay is None else np.linalg.norm(a_cmd, axis=-1, keepdims=True) < 0.499 * G   # sin acumular en saturación
            I = np.clip(I + 0.6 * eP * D3 * free, -4, 4)
            a_cmd = a + DRAG * v + 1.6 * eP + 2.0 * (v - Vm) + I
        else:
            ue = np.concatenate([ex[:, None, :2] - Pm, -Z[..., None]], -1)
            vc, wc = L.step(ue, psi + nA[..., 0], tau + nA, ex[:, 2:3], ex[:, 3:4], ex[:, 4:5])
            vc0 = vc[..., :2]; ev = vc0 - Vm
            free = np.linalg.norm(a_cmd, axis=-1, keepdims=True) < 0.499 * G
            I = np.clip(I + kil * np.clip(ev, -1.5, 1.5) * D3 * free, -4, 4)
            a_cmd = a + DRAG * vc0 + kvl * ev + I; yr, wr = psi, wc      # a: prealimentación del vértice nominal
            if alt == "tilt":
                pass                              # dz, vz de la ley de altura, calculados por g.reference
            else:
                dz, vz = Z, np.clip(vc[..., 2], -1.5, 1.5)
        if lay is None:
            td = np.clip(a_cmd / G, -0.5, 0.5)
        else:
            cc = np.concatenate([np.cos(ex[:, 2:3]), np.sin(ex[:, 2:3])], 1); vtv = ex[:, 3:4] * cc
            atv = ex[:, 3:4] * ex[:, 4:5] * np.stack([-cc[:, 1], cc[:, 0]], 1)
            a_cmd = lay(a_cmd, DRAG * Vm + I, Pm + nJ, Vm, ex[:, :2], vtv, atv, 0.5 * G); nact += lay.active
            td = a_cmd / G
        dtau += (WN ** 2 * (td - tau) - 2 * ZT * WN * dtau) * D3; tau = tau + dtau * D3
        q += -q * D3 / 2.0 + gust[:, None, None] * np.sqrt(2 * D3 / 2.0) * rng.standard_normal(q.shape)
        V = V + (G * tau - DRAG_EFF * V + DRAG * (wind[:, None] + q)) * D3; P = P + V * D3
        dpsi += (WY ** 2 * wrap(yr - psi) + 2 * ZY * WY * (wr - dpsi)) * dt; psi = psi + dpsi * dt
        W += (4.0 * (dz - Z) + 3.5 * (vz - W)) * dt; Z = Z + W * dt
        if k % every:
            continue
        u = np.concatenate([tp(k)[:, None] - P, -Z[..., None]], -1)
        h, vv = camera_angles(u, body_axes(psi, tau), g.mount, dep0 * RAD)
        h, vv = np.abs(np.degrees(h)), np.degrees(vv); d = np.hypot(u[..., 0], u[..., 1])
        if rec:
            R.append((h[0], vv[0], d[0], Z[0].copy()))
        if k * dt0 < T0:
            continue
        oh, ov = h <= beta, np.abs(vv) <= alpha
        acc["n"] += 1; acc["ok"] = acc["ok"] + (oh & ov).all(1); acc["okh"] = acc["okh"] + oh.all(1); acc["okv"] = acc["okv"] + ov.all(1)
        mh, mv = np.maximum(mh, h), np.maximum(mv, np.abs(vv)); dev += np.abs(d - d0).mean(1)
        X = np.concatenate([P, Z[..., None]], -1); X = np.concatenate([X, np.concatenate([tp(k), np.zeros((K, 1))], -1)[:, None]], 1)
        hs = np.linalg.norm(X[:, :, None, :2] - X[:, None, :, :2], axis=-1) + 1e9 * np.eye(N + 1); hsep = np.minimum(hsep, hs.min((1, 2)))
        s = np.linalg.norm(X[:, :, None] - X[:, None], axis=-1) + 1e9 * np.eye(N + 1); smin = np.minimum(smin, s.min((1, 2)))
        tmax = np.maximum(tmax, np.degrees(np.arctan(np.linalg.norm(tau, axis=-1))).max(1))
        side = np.maximum(side, np.degrees(np.abs(wrap(psi - np.arctan2(V[..., 1], V[..., 0])))).max(1))
    c = acc["n"]
    return dict(vis=100 * acc["ok"] / c, vis_h=100 * acc["okh"] / c, vis_v=100 * acc["okv"] / c, max_h=mh.max(1), max_v=mv.max(1),
                dev=dev / c, sep=smin, hsep=hsep, layer=100 * nact.mean(1) / n, tilt=tmax, side=side, soft=100 * (g.f.soft / max(1, g.f.steps)).mean(1), rec=R)


def ellipse(lam, dt0=0.02):
    """Una vuelta de 200/lam s; lam: (K,)."""
    lam = np.atleast_1d(np.asarray(lam, float)); s = np.arange(-6.0, 200.0, dt0)[:, None]; w = 2 * math.pi / 200
    A, B = 25.5, 12.8; sn, c = np.sin(w * s), np.cos(w * s); o = np.ones_like(lam)[None]
    v = np.hypot(A * w * sn, B * w * c); k = w ** 3 * A * B / v ** 2
    return dict(x=A * c * o, y=B * sn * o, phi=np.unwrap(np.arctan2(B * w * c, -A * w * sn), axis=0) * o, vt=v * lam, wt=k * lam)


def random_paths(K, seed, kmax, lam, T=130.0, dt0=0.02):
    """Velocidad y curvatura: sumas normalizadas de senoides en el tiempo adimensional lam t."""
    rng = np.random.default_rng(seed); s = np.arange(0, T, dt0)[:, None]
    def sig():
        f, a, p = rng.uniform(0.004, 0.03, (4, K)), rng.uniform(0.3, 1, (4, K)), rng.uniform(0, 2 * np.pi, (4, K))
        y = sum(a[i] * np.sin(2 * np.pi * f[i] * s + p[i]) for i in range(4))
        return y / np.abs(y).max(0)
    v = 0.65 + 0.2 * sig(); k = np.asarray(kmax) * sig()
    phi = rng.uniform(-np.pi, np.pi, K) + np.cumsum(np.r_[np.zeros((1, K)), (v * k)[:-1]], 0) * dt0
    x = np.cumsum(v * np.cos(phi), 0) * dt0; y = np.cumsum(v * np.sin(phi), 0) * dt0
    return dict(x=x, y=y, phi=phi, vt=v * lam, wt=v * k * lam)

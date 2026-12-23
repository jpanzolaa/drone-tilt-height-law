"""Guiado de la formación de drones con cámara fija al cuerpo (experimentos 5-8 y artículo).

Todo está vectorizado con forma (K, N): K vuelos en paralelo, N drones. El mismo código
se usa en Webots (K = 1) y en el simulador rápido de Monte Carlo (planner/quadsim.py).

  camera_angles   ángulos horizontal y vertical del objetivo en la cámara, con la actitud real
  tilt_altitude   altura relativa que cancela la inclinación (forma cerrada, exacta)
  Filter3D        filtro CBF predictivo sobre (d, theta) con acimut corregido por inclinación,
                  paredes de un pasillo y separación entre drones
  Guidance        referencia completa (posición, velocidad, aceleración, guiñada y altura)
"""
import math


import numpy as np

G = 9.81
RAD = math.pi / 180


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def body_axes(yaw, tau):
    """Ejes del cuerpo (x, y, z) con guiñada ZYX = yaw y empuje paralelo a (tau, 1)."""
    n = np.sqrt(1 + (tau ** 2).sum(-1))
    b3 = np.concatenate([tau, np.ones_like(tau[..., :1])], -1) / n[..., None]
    c, s = np.cos(yaw), np.sin(yaw)
    y = np.stack([-s, c, np.zeros_like(c)], -1)          # b2 ~ b3 x xc
    xc = np.stack([c, s, np.zeros_like(c)], -1)
    b2 = np.cross(b3, xc); b2 /= np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.cross(b2, b3), b2, b3


def body_bearing(u, B, mount):
    """Acimut respecto al soporte y depresión (positiva hacia abajo) de u en el cuerpo."""
    x, y, z = ((u * b).sum(-1) for b in B)
    return wrap(np.arctan2(y, x) - mount), np.arctan2(-z, np.hypot(x, y))


def camera_angles(u, B, mount, dep0):
    """Ángulos (horizontal, vertical) en la imagen de una cámara con depresión dep0."""
    b, a = body_bearing(u, B, mount)
    X = np.cos(a) * np.cos(b) * math.cos(dep0) + np.sin(a) * math.sin(dep0)
    Y = np.cos(a) * np.sin(b)
    Zd = np.sin(a) * math.cos(dep0) - np.cos(a) * np.cos(b) * math.sin(dep0)
    return np.arctan2(Y, X), np.arctan2(Zd, X)


LO = -30 * RAD


def tilt_altitude(d, e, tau, dep0, lo=LO, hi=50 * RAD):
    """Altura sobre el objetivo que deja la depresión en el cuerpo igual a dep0.
    e: vector horizontal unitario dron -> objetivo; tau: inclinación (empuje ~ (tau, 1))."""
    s = (e * tau).sum(-1)
    q = np.clip(math.sin(dep0) * np.sqrt((1 + (tau ** 2).sum(-1)) / (1 + s * s)), -0.99, 0.99)
    return d * np.tan(np.clip(np.arctan(s) + np.arcsin(q), lo, hi))


class Corridor:
    """Pasillo recto de semiancho hw entre x0 y x1 (eje y = 0) con embudo de pendiente slope."""
    def __init__(self, x0, x1, hw, clear=0.8, slope=0.2):
        self.x0, self.x1, self.w, self.slope = x0, x1, hw - clear, slope

    def width(self, x):
        out = np.maximum(np.maximum(self.x0 - x, x - self.x1), 0.0)
        return self.w + self.slope * out


class Filter3D:
    """Rejilla 21 x 21 sobre las tasas (d', theta'). lam: escala de velocidad (1 = 0,65 m/s)."""
    def __init__(self, th0, d0, beta, lam=1.0, margin=3 * RAD, gamma=0.3, H=3.0, dmin=1.6, dmax=8.0,
                 dev=45 * RAD, sep=None, corridor=None, grid=21, wsm=20.0,
                 abud=1.2):
        self.th0 = np.asarray(th0, float)                  # (N,)
        self.N = len(self.th0)
        self.lam = np.atleast_1d(np.asarray(lam, float))[:, None]      # (K,1)
        K = len(self.lam)
        self.d0, self.bs, self.gamma = d0, beta - margin, gamma
        self.margin, self.H = margin, H / self.lam
        self.dmin, self.dmax, self.dev = dmin, dmax, dev
        # abud (m/s2): presupuesto de aceleración del filtro, unos 7 grados de inclinación añadida
        self.ad = np.minimum(0.15 * self.lam ** 2, abud); self.at = np.minimum(2.5 * RAD * self.lam ** 2, abud / d0)
        self.vd, self.vt = 1.0 * self.lam, 12 * RAD * self.lam
        self.k = 0.15 * self.lam
        self.wturn, self.wsm = 3 * RAD * self.lam, wsm
        self.sep, self.cor = sep, corridor
        self.gd = np.linspace(0, 1, grid)
        self.d = np.full((K, self.N), float(d0)); self.th = np.tile(self.th0, (K, 1))
        self.u = np.zeros((2, K, self.N)); self.rel_last = None
        self.soft = np.zeros((K, self.N)); self.steps = 0

    @staticmethod
    def rel(vt, wt, d, th, dd, thd):
        c, s = np.cos(th), np.sin(th)
        q = d * (wt + thd)
        return np.arctan2(dd * s + q * c, vt + dd * c - q * s)

    @staticmethod
    def speed(vt, wt, d, th, dd, thd):
        c, s = np.cos(th), np.sin(th)
        q = d * (wt + thd)
        return np.hypot(vt + dd * c - q * s, dd * s + q * c)

    def h(self, vt, wt, d, th, dd, thd, bias):
        th0 = self.th0.reshape((1, -1) + (1,) * (np.ndim(th) - 2))
        return self.bs - np.abs(wrap(th - th0 - self.rel(vt, wt, d, th, dd, thd) + bias))

    def warm_start(self, vt, wt, bias=0.0):
        """Configuración en reposo visible más cercana a la nominal."""
        ds = np.linspace(self.dmin, self.d0, 60)[:, None]; dv = np.linspace(-45, 45, 91)[None] * RAD
        for k in range(self.d.shape[0]):
            v, w = float(np.ravel(vt)[k]), float(np.ravel(wt)[k])
            for i, t0 in enumerate(self.th0):
                bi = float(np.broadcast_to(bias, self.d.shape)[k, i])
                r = self.rel(v, w, ds, t0 + dv, 0, 0)
                ok = self.bs - self.margin / 2 - np.abs(wrap(dv - r + bi)) >= 0
                c = np.where(ok, (ds - self.d0) ** 2 + (self.d0 * dv) ** 2, np.inf)
                a, b = np.unravel_index(np.argmin(c), c.shape)
                if np.isfinite(c[a, b]):
                    self.d[k, i], self.th[k, i] = ds[a, 0], t0 + dv[0, b]

    def step(self, vt, wt, dvt, dwt, dt, bias=0.0, pt=None, phit=None):
        """vt, wt, dvt, dwt, phit: (K,1); pt: (K,2); bias: (K,N). Actualiza self.u."""
        lam, d, th = self.lam, self.d, self.th
        ud, ut = self.u
        clip = np.clip
        goal, kd = self.d0, self.k
        if self.cor is not None:      # escala nominal común que cabe en el pasillo, vista con antelación
            x = pt[:, :1] + d * np.cos(phit + th) + vt * np.cos(phit) * self.H
            sn = np.maximum(np.abs(np.sin(phit + self.th0)), 0.05)
            goal = np.minimum(self.d0, (self.cor.width(x) / sn).min(1, keepdims=True) - 0.05)
            kd = np.where(goal < d, 0.6 * lam, self.k)
        nd = clip(-kd * (d - goal), -self.vd, self.vd)
        nt = clip(-self.k * (th - self.th0), -self.vt, self.vt)
        lo_d, hi_d = np.maximum(-self.vd, ud - self.ad * dt), np.minimum(self.vd, ud + self.ad * dt)
        lo_t, hi_t = np.maximum(-self.vt, ut - self.at * dt), np.minimum(self.vt, ut + self.at * dt)
        g = self.gamma / dt
        lo_d = np.maximum(lo_d, np.minimum(hi_d, -g * (d - self.dmin)))
        hi_d = np.minimum(hi_d, np.maximum(lo_d, g * (self.dmax - d)))
        e = th - self.th0
        lo_t = np.maximum(lo_t, np.minimum(hi_t, -g * (self.dev + e)))
        hi_t = np.minimum(hi_t, np.maximum(lo_t, g * (self.dev - e)))
        X = lambda q: np.broadcast_to(q, d.shape)[:, :, None, None]
        a = X(lo_d) + X(hi_d - lo_d) * self.gd[None, None, :, None]
        b = X(lo_t) + X(hi_t - lo_t) * self.gd[None, None, None, :]
        D, T, V, W, DV, DW, L, Hz, dtx = map(X, (d, th, vt, wt, dvt, dwt, lam, self.H, dt))
        bi = X(bias)
        pos = lambda q: np.maximum(0.0, q)
        h0 = self.h(vt, wt, d, th, ud, ut, bias)
        viol = pos(-self.h(V, W, D, T, a, b, bi))
        viol = viol + pos((1 - self.gamma) * np.minimum(X(h0), 0.2)
                          - self.h(V + DV * dtx, W + DW * dtx, D + a * dtx, T + b * dtx, a, b, bi))
        dH, tH = clip(D + a * Hz, self.dmin, self.dmax), T + b * Hz
        viol = viol + 0.5 * pos(-self.h(V + DV * Hz, W + DW * Hz, dH, tH, 0.0, 0.0, bi))
        if self.rel_last is not None:
            r = self.rel(V, W, D, T, a, b)
            viol = viol + 0.2 * pos(np.abs(wrap(r - X(self.rel_last))) / dtx - X(self.wturn)) / L
        if self.cor is not None:
            for f in (0.0, 0.5, 1.0):
                s = dtx + f * (Hz - dtx)
                ph = X(phit) + W * s
                pm = X(phit) + W * s / 2
                x = X(pt[:, :1]) + V * s * np.cos(pm) + (D + a * s) * np.cos(ph + T + b * s)
                y = X(pt[:, 1:]) + V * s * np.sin(pm) + (D + a * s) * np.sin(ph + T + b * s)
                viol = viol + 0.3 * pos(np.abs(y) - self.cor.width(x))
        if self.sep is not None:                       # separación con los vecinos (tasas conocidas)
            for sh in (1, -1):
                dn, tn = np.roll(d + ud * self.H, sh, 1), np.roll(th + ut * self.H, sh, 1)
                q = np.sqrt(np.maximum(dH ** 2 + X(dn) ** 2 - 2 * dH * X(dn) * np.cos(tH - X(tn)), 0))
                viol = viol + 0.3 * pos(self.sep - q)
        w2 = self.d0 ** 2
        cost = ((a - X(nd)) ** 2 + w2 * (b - X(nt)) ** 2
                + self.wsm * ((a - X(ud)) ** 2 + w2 * (b - X(ut)) ** 2))
        ok = viol <= 1e-12
        any_ok = ok.any((2, 3))
        key = np.where(X(any_ok), np.where(ok, cost, np.inf), viol * 1e6 + cost)
        j = key.reshape(d.shape + (-1,)).argmin(-1)
        ia, ib = np.unravel_index(j, (len(self.gd),) * 2)
        self.u = np.stack([lo_d + (hi_d - lo_d) * self.gd[ia], lo_t + (hi_t - lo_t) * self.gd[ib]])
        self.soft += ~any_ok; self.steps += 1
        self.rel_last = self.rel(vt, wt, d, th, *self.u)


class Guidance:
    """mode: 'rigid' | 'plan' (d(t), theta(t) dadas) | 'filter'
    alt: 'fixed' (altura relativa constante) | 'slave' (d tan dep0) | 'tilt' (tilt_altitude)
    yaw: 'nose' (morro al frente) | 'target' (guiñada libre hacia el objetivo)"""
    def __init__(self, th0, d0, beta, dep0, lam=1.0, mode="filter", alt="tilt", yaw="nose", tilt_bias=True, **kw):
        self.f = Filter3D(th0, d0, beta, lam, **kw)
        self.lam = self.f.lam
        self.mode, self.alt, self.yawmode, self.dep0 = mode, alt, yaw, dep0
        self.tilt_bias = tilt_bias and mode == "filter"
        self.mount = wrap(self.f.th0 + math.pi)
        self.dz0 = d0 * math.tan(dep0)
        K, N = self.f.d.shape
        self.dz, self.vz = np.full((K, N), self.dz0), np.zeros((K, N))
        self.taf = np.zeros((K, N, 2)); self.tas = np.zeros((K, N, 2)); self.prev = None
        self.at, self.an = np.zeros((K, N)), np.zeros((K, N)); self.wff = np.zeros((K, N))

    def bias(self, vt, wt, phit):
        """Corrección del acimut por inclinación. Usa la inclinación cuasiestática (arrastre, giro
        con el objetivo y viento estimado), sin las aceleraciones que produce el propio filtro: con
        ellas se cierra un lazo que se vuelve inestable a alta velocidad."""
        if not self.tilt_bias:
            return np.zeros(self.f.d.shape)
        r = self.f.rel(vt, wt, self.f.d, self.f.th, *self.f.u)
        psi = phit + r
        e = -np.stack([np.cos(phit + self.f.th), np.sin(phit + self.f.th)], -1)
        u = np.concatenate([e * self.f.d[..., None], -self.dz[..., None]], -1)
        b, _ = body_bearing(u, body_axes(psi, self.tas), self.mount)
        return np.clip(wrap(b - wrap(self.f.th - self.f.th0 - r)), -0.3, 0.3)

    def tick(self, pt, phit, vt, wt, dvt, dwt, dt, frozen=False):
        """Paso de decisión (periodo dt)."""
        f = self.f
        if self.mode == "filter" and not frozen:
            f.step(vt, wt, dvt, dwt, dt, self.bias(vt, wt, phit), pt, phit)
        r = f.rel(vt, wt, f.d, f.th, *f.u); v = f.speed(vt, wt, f.d, f.th, *f.u)
        if self.prev is not None:
            k = 1 - np.exp(-dt / (0.3 / self.lam ** 0.5))
            w = wt + wrap(r - self.prev[0]) / dt
            self.wff += k * (w - self.wff); self.at += k * ((v - self.prev[1]) / dt - self.at)
        else:
            self.wff = np.broadcast_to(wt, r.shape).copy()
        self.prev = (r, v)

    def reference(self, pt, phit, vt, wt, a_cmd, dist, dt, drag=0.5):
        """Referencia continua; a_cmd: fuerza específica horizontal ordenada;
        dist: parte de a_cmd que compensa el viento (acción integral). Ambas (K,N,2)."""
        f = self.f
        if self.mode == "filter":
            f.d = np.clip(f.d + f.u[0] * dt, f.dmin, f.dmax); f.th = f.th + f.u[1] * dt
        d, th = f.d, f.th
        r, v = f.rel(vt, wt, d, th, *f.u), f.speed(vt, wt, d, th, *f.u)
        course = phit + r
        e = np.stack([np.cos(phit + th), np.sin(phit + th)], -1)
        p = pt[:, None, :] + d[..., None] * e
        tg, nm = np.stack([np.cos(course), np.sin(course)], -1), np.stack([-np.sin(course), np.cos(course)], -1)
        vel = v[..., None] * tg
        acc = self.at[..., None] * tg + (v * self.wff)[..., None] * nm
        qs = (drag * vel + (v * wt)[..., None] * nm + dist) / G
        self.tas += (1 - np.exp(-np.asarray(dt) / 1.0))[..., None] * (qs - self.tas)
        self.taf += (1 - np.exp(-dt / 0.4))[..., None] * (a_cmd / G - self.taf) if np.ndim(dt) else \
            (1 - math.exp(-dt / 0.4)) * (a_cmd / G - self.taf)
        if self.alt == "fixed":
            goal = np.full(d.shape, self.dz0)
        elif self.alt == "slave":
            goal = d * math.tan(self.dep0)
        else:
            goal = tilt_altitude(d, -e, self.taf, self.dep0)
        vz = np.clip(3.0 * (goal - self.dz), -1.5, 1.5)
        self.vz += np.clip(vz - self.vz, -4 * dt, 4 * dt)
        self.dz = self.dz + self.vz * dt
        if self.yawmode == "nose":
            yaw, yr = course, self.wff
        else:
            yaw = np.arctan2(-e[..., 1], -e[..., 0]) - self.mount
            yr = wt + f.u[1]
        return p, vel, acc, wrap(yaw), yr, self.dz, self.vz

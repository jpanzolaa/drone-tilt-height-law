"""Dron objetivo de los escenarios 5-8: sigue su trayectoria y difunde pose y velocidades."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from controller import Robot  # noqa: E402
from scn_common import Quad, at, load  # noqa: E402
from flight import alt_ref, plan_time  # noqa: E402

import numpy as np  # noqa: E402


class Estimator:
    """Estimación ruidosa del objetivo, común al equipo: ruido blanco en cada periodo de decisión y
    filtro complementario con el modelo uniciclo, igual que en planner/quadsim.py."""
    SD = np.array([0.05, 0.05, math.radians(1.0), 0.02, math.radians(0.5)])
    K = np.array([.35, .35, .35, .25, .15])

    def __init__(self, scale, seed, T):
        self.s, self.T, self.rng, self.e, self.nxt = scale, T, np.random.default_rng(seed), None, 0.0

    def __call__(self, t, m, dt, k):
        """m: x, y, rumbo, velocidad y giro del plan; k: ritmo del arranque suave, que escala los dos últimos."""
        dt = dt * k
        if self.e is not None:
            e = self.e
            e[0] += e[3] * math.cos(e[2] + e[4] * dt / 2) * dt; e[1] += e[3] * math.sin(e[2] + e[4] * dt / 2) * dt; e[2] += e[4] * dt
        if t + 1e-9 >= self.nxt:
            self.nxt += self.T; z = np.array(m, float) + self.s * self.SD * self.rng.standard_normal(5)
            if self.e is None:
                self.e = z
            else:
                r = z - self.e; r[2] = (r[2] + math.pi) % (2 * math.pi) - math.pi
                self.e = self.e + self.K * r
        return self.e


robot = Robot(); ts = int(robot.getBasicTimeStep())
s = load(); uav = Quad(robot, ts); em = robot.getDevice("emitter")
est = Estimator(s["noise"], 100 + s["seed"], 0.1 / s["lam"]) if s.get("noise") else None
while robot.step(ts) != -1:
    t = robot.getTime()
    tp, rate, acc = plan_time(t)
    phi, v, w = at(s, "phi", tp), at(s, "vt", tp), at(s, "wt", tp)
    c, sn = math.cos(phi), math.sin(phi)
    vr, wr = v * rate, w * rate
    zr, vzr = alt_ref(t)
    uav.go((at(s, "x", tp), at(s, "y", tp)), (vr * c, vr * sn),
           (v * acc * c - vr * wr * sn, v * acc * sn + vr * wr * c), phi, wr, zr, vzr, t)
    x, y, z, ph = uav.pose()
    k = max(rate, 1e-4)
    q = [x, y, ph, v, w]
    if est:
        q = [float(j) for j in est(t, q, ts / 1000, k)]
    q[3] *= k; q[4] *= k
    em.send(json.dumps([t, *q, z]).encode())

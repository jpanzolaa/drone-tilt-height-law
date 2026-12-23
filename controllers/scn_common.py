"""Lectura de scenarios/<nombre>.json y vuelo con referencia vectorial."""
import json
import math
import os
import sys

import numpy as np

from common_plan import ROOT, wrap
from flight import Mavic, clamp


def load():
    name = next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("scn="))
    with open(os.path.join(ROOT, "scenarios", name + ".json")) as f:
        s = json.load(f)
    for k in ("t", "x", "y", "phi", "vt", "wt"):
        s[k] = np.array(s[k])
    if s.get("d"):
        s["d"], s["th"] = np.array(s["d"]), np.array(s["th"])
        dt = s["t"][1] - s["t"][0]
        s["dd"], s["dth"] = np.gradient(s["d"], dt, axis=1), np.gradient(s["th"], dt, axis=1)
    return s


def at(s, key, tp):
    if s[key].ndim == 1:
        return float(np.interp(tp, s["t"], s[key]))
    return np.array([np.interp(tp, s["t"], r) for r in s[key]])


class Quad(Mavic):
    """Igual que Mavic.fly, con velocidad y aceleración vectoriales, guiñada independiente y
    más autoridad para volar rápido o con viento. Guarda en a_cmd la fuerza específica ordenada."""
    a_cmd = (0.0, 0.0)
    iw = 0.0
    noise = (0.0,) * 4         # error de posición y velocidad del estado propio (x, y, vx, vy)
    layer = None               # función a, ff, P, V -> a (capa de separación)
    active = 0
    KA, KD = 30.0, 4.0

    def go(self, p, v, a, yaw_r, yr, zr, vzr, t, kvl=None):
        """kvl: si se da, p se ignora y v es una velocidad ordenada (método lf_cbf)."""
        x, y, z = self.gps.getValues()
        vx, vy, vz = self.gps.getSpeedVector()
        n = self.noise
        x, y, vx, vy = x + n[0], y + n[1], vx + n[2], vy + n[3]
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        wx, wy, wz = self.gyro.getValues()
        ex, ey = (clamp(p[0] - x, 1.5), clamp(p[1] - y, 1.5)) if p is not None else (0.0, 0.0)
        ez = clamp(zr - z, 1.0)
        kp, kv, ki, gx, gy = 1.6, 2.0, 0.6, ex, ey
        if kvl is not None:
            kp, kv, ki, gx, gy, ez = 0.0, kvl, 1.0, clamp(v[0] - vx, 1.5), clamp(v[1] - vy, 1.5), ez
        if t > 3.0 and (self.layer is None or math.hypot(*self.a_cmd) < 0.499 * self.G):
            self.ix = clamp(self.ix + ki * gx * self.dt, 4.0)
            self.iy = clamp(self.iy + ki * gy * self.dt, 4.0)
        self.iz = clamp(self.iz + 0.8 * ez * self.dt, 2.0)
        ax = a[0] + self.DRAG * v[0] + kp * ex + kv * (v[0] - vx) + self.ix
        ay = a[1] + self.DRAG * v[1] + kp * ey + kv * (v[1] - vy) + self.iy
        if self.layer:
            ax, ay = self.layer((ax, ay), (self.DRAG * vx + self.ix, self.DRAG * vy + self.iy), (x, y), (vx, vy))
        self.a_cmd = (ax, ay)
        az = 4.0 * ez + 3.5 * (vzr - vz) + self.iz
        cy, sy = math.cos(yaw), math.sin(yaw)
        ab, al = cy * ax + sy * ay, -sy * ax + cy * ay
        pitch_d = clamp(math.atan2(ab, self.G), 0.5)
        roll_d = clamp(-math.atan2(al, self.G), 0.5)
        self.att = (pitch_d, pitch, roll_d, roll, yaw_r, yaw, yr)
        lift = self.HOVER * math.sqrt(max(0.2, (1 + clamp(az, 5.0) / self.G)
                                          / max(0.5, math.cos(roll) * math.cos(pitch))))
        up = self.KA * (pitch - pitch_d) + self.KD * wy
        ur = self.KA * (roll - roll_d) + (self.KD - 0.5) * wx
        ew = clamp(wrap(yaw_r - yaw), 0.5)
        if t > 3.0:
            self.iw = clamp(self.iw + 6.0 * ew * self.dt, 5.0)
        uy = clamp(12.0 * ew + 9.0 * (yr - wz) + yr + self.iw, 12.0)
        w = (lift - uy + up - ur, lift + uy + up + ur, lift + uy - up - ur, lift - uy - up + ur)
        for m, (_, sg), wi in zip(self.m, self.MOTORS, w):
            m.setVelocity(sg * max(0.0, min(150.0, wi)))

"""Vuelo de los Mavic 2 Pro: fases del experimento, referencia temporal y control en
cascada (posición -> actitud -> motores). Solo biblioteca estándar.

Fases (t = tiempo de simulación):
  0  - 8 s   despegue vertical y vuelo estacionario sobre la posición inicial
  8  - 20 s  arranque suave: el tiempo del plan avanza con ritmo 0 -> 1
  20 - 28 s  tramo previo a la vuelta (ya a velocidad normal)
  28 s ...   vuelta completa a la elipse (tp = 0 ... T), la que se evalúa
Reparametrizar el tiempo escala vt y wt por igual, así que no cambia beta."""
import math

from common_plan import wrap

ALT = 3.0            # altitud de vuelo (m)
Z0 = 0.10            # altura de partida (m)
T_HOVER, T_RAMP, T_PRE = 8.0, 12.0, 8.0
T_FULL = T_HOVER + T_RAMP            # a partir de aquí, ritmo 1
T_LAP = T_FULL + T_PRE               # tp = 0
TP0 = -(T_PRE + T_RAMP / 2)


def plan_time(t):
    """Devuelve (tp, ritmo, aceleración del ritmo)."""
    if t <= T_HOVER:
        return TP0, 0.0, 0.0
    if t < T_FULL:
        s = (t - T_HOVER) / T_RAMP
        return (TP0 + T_RAMP * (s ** 3 - s ** 4 / 2), 3 * s * s - 2 * s ** 3,
                (6 * s - 6 * s * s) / T_RAMP)
    return t - T_LAP, 1.0, 0.0


def alt_ref(t):
    s = max(0.0, min(1.0, (t - 1.0) / 5.0))
    k = 3 * s * s - 2 * s ** 3
    return Z0 + (ALT - Z0) * k, (6 * s - 6 * s * s) / 5.0 * (ALT - Z0)


def clamp(v, a):
    return max(-a, min(a, v))


class Mavic:
    HOVER = 69.1          # rad/s que equilibran el peso
    G = 9.81
    DRAG = 0.5            # amortiguamiento lineal del mundo (1/s)
    MOTORS = (("front left propeller", 1), ("front right propeller", -1),
              ("rear left propeller", -1), ("rear right propeller", 1))

    def __init__(self, robot, ts):
        self.dt = ts / 1000.0
        g = robot.getDevice
        self.gps, self.imu, self.gyro = g("gps"), g("inertial unit"), g("gyro")
        for d in (self.gps, self.imu, self.gyro):
            d.enable(ts)
        self.m = [g(n) for n, _ in self.MOTORS]
        for m in self.m:
            m.setPosition(float("inf"))
            m.setVelocity(0.0)
        self.ix = self.iy = self.iz = 0.0

    def pose(self):
        x, y, z = self.gps.getValues()
        return x, y, z, self.imu.getRollPitchYaw()[2]

    def fly(self, xr, yr, phir, vr, wr, zr, vzr, t, ar=0.0):
        """Referencia de avance coordinado: el morro sigue a la velocidad (uniciclo)."""
        x, y, z = self.gps.getValues()
        vx, vy, vz = self.gps.getSpeedVector()
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        p, q, r = self.gyro.getValues()
        c, s = math.cos(phir), math.sin(phir)
        ex, ey, ez = clamp(xr - x, 1.5), clamp(yr - y, 1.5), clamp(zr - z, 1.0)
        if t > 3.0:
            self.ix = clamp(self.ix + 0.35 * ex * self.dt, 1.0)
            self.iy = clamp(self.iy + 0.35 * ey * self.dt, 1.0)
        self.iz = clamp(self.iz + 0.8 * ez * self.dt, 2.0)
        vxr, vyr = vr * c, vr * s
        ax = ar * c - vr * wr * s + self.DRAG * vxr + 1.6 * ex + 2.0 * (vxr - vx) + self.ix
        ay = ar * s + vr * wr * c + self.DRAG * vyr + 1.6 * ey + 2.0 * (vyr - vy) + self.iy
        az = 4.0 * ez + 3.5 * (vzr - vz) + self.iz
        cy, sy = math.cos(yaw), math.sin(yaw)
        ab, al = cy * ax + sy * ay, -sy * ax + cy * ay       # avance, izquierda
        pitch_d = clamp(math.atan2(ab, self.G), 0.35)
        roll_d = clamp(-math.atan2(al, self.G), 0.35)
        lift = self.HOVER * math.sqrt(max(0.2, (1 + clamp(az, 5.0) / self.G)
                                          / max(0.5, math.cos(roll) * math.cos(pitch))))
        up = 30.0 * (pitch - pitch_d) + 4.0 * q
        ur = 30.0 * (roll - roll_d) + 3.5 * p
        uy = clamp(12.0 * wrap(phir - yaw) + 9.0 * (wr - r) + wr, 8.0)
        w = (lift - uy + up - ur, lift + uy + up + ur,
             lift + uy - up - ur, lift - uy - up + ur)
        for m, (_, sg), wi in zip(self.m, self.MOTORS, w):
            m.setVelocity(sg * max(0.0, min(150.0, wi)))

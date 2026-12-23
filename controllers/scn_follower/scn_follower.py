"""Dron de la formación, escenarios 5-8. Cada dron ejecuta el filtro de toda la formación con
la misma estimación del objetivo (coordinación implícita, sin comunicación entre drones)."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
from controller import Robot  # noqa: E402
from scn_common import Quad, at, load  # noqa: E402
from common_plan import arg_int  # noqa: E402
from enclosing3d import RAD, Corridor, Guidance  # noqa: E402
from flight import T_FULL, TP0, alt_ref, plan_time  # noqa: E402
from lf_cbf import LeaderFollowerCBF  # noqa: E402
from safety import SeparationLayer  # noqa: E402

robot = Robot(); ts = int(robot.getBasicTimeStep()); dt = ts / 1000
s = load(); i = arg_int("index"); uav = Quad(robot, ts)
rx = robot.getDevice("receiver"); rx.enable(ts)
cam = robot.getDevice("fixed camera")
VIDEO = os.environ.get("FORMATION_VIDEO"); vk = 0; FDT = float(os.environ.get("FORMATION_FDT", 0.2))
if VIDEO:
    cam.enable(round(1000 * FDT)); os.makedirs(VIDEO, exist_ok=True)
lam = s["lam"]; LFM = s["mode"] == "lf"
g = Guidance(s["theta0"], s["d0"], s["beta"] * RAD, s["dep0"] * RAD, lam, "rigid" if LFM else s["mode"], s["alt"], s["yaw"],
             tilt_bias=s["alt"] == "tilt", margin=s["margin"] * RAD, sep=s.get("sep"), corridor=Corridor(*s["corridor"]) if s.get("corridor") else None)
C = lambda q: np.array([[float(q)]])
if s["mode"] == "rigid" and s.get("dcap"):
    g.f.d[:] = s["dcap"]
N = len(s["theta0"]); rng = np.random.default_rng(1000 * s["seed"] + i)
lfc = dict(s.get("lf") or {}); KVL = lfc.pop("kv", 2.0)
lf = LeaderFollowerCBF(s["theta0"], s["d0"], s["beta"] * RAD, s["alpha"] * RAD, s["dep0"] * RAD, s["margin"] * RAD, **lfc) if LFM else None
peers, natt = {}, np.zeros(2)
em = robot.getDevice("peer") if s.get("safe") is not None else None
if em:
    rx.setChannel(-1); sep = SeparationLayer(**s["safe"])

    def layer(a, ff, p, v):
        if msg is None or len(peers) < N - 1:
            return a
        P, V, A, F = (np.zeros((1, N, 2)) for _ in range(4))
        P[0, :, 0] = 1e3 * (1 + np.arange(N))
        for j, q in peers.items():
            P[0, j], V[0, j] = q[:2], q[2:]
        P[0, i], V[0, i], A[0, i], F[0, i] = p, v, a, ff
        c, sn = math.cos(msg[3]), math.sin(msg[3]); vt, wt = msg[4], msg[5]
        r = sep(A, F, P, V, np.array([msg[1:3]]), np.array([[vt * c, vt * sn]]), np.array([[-vt * wt * sn, vt * wt * c]]), 0.5 * 9.81)
        uav.active += bool(sep.active[0, i])
        return float(r[0, i, 0]), float(r[0, i, 1])
    uav.layer = layer
if s["mode"] == "filter":
    g.f.warm_start(C(at(s, "vt", TP0)), C(at(s, "wt", TP0)))
CTL = 0.1 / lam
nxt, hist, msg = 0.0, [], None
ATT = open(f"{os.environ['ATTLOG']}_{i + 1}.csv", "w") if os.environ.get("ATTLOG") else None
while robot.step(ts) != -1:
    t = robot.getTime()
    if VIDEO and t + 1e-9 >= FDT * vk:
        cam.saveImage(os.path.join(VIDEO, f"cam{i + 1}_{vk:05d}.jpg"), 88); vk += 1
    while rx.getQueueLength() > 0:
        q = json.loads(rx.getString()); rx.nextPacket()
        if isinstance(q[0], str):
            peers[int(q[0])] = q[1:]
        else:
            msg = q
    if msg is None:
        continue
    _, xt, yt, pht, vt, wt, zt = msg
    pt = np.array([[xt, yt]])
    tp, rate, _ = plan_time(t)
    if s["mode"] == "plan":
        g.f.d, g.f.th = at(s, "d", tp)[None], at(s, "th", tp)[None]
        g.f.u = np.stack([at(s, "dd", tp)[None], at(s, "dth", tp)[None]]) * max(rate, 1e-4)
    if t + 1e-9 >= nxt:
        nxt += CTL
        if s.get("noise"):
            z = s["noise"] * rng.standard_normal(8)
            uav.noise = tuple(z[:4] * (0.02, 0.02, 0.03, 0.03)); natt = z[4:6] * 0.3 * RAD; npos = z[6:8] * 0.05
        hist.append((t, vt, wt))
        while hist[0][0] < t - (1.0 if s.get("noise") else 0.5) / lam - 1e-6:
            hist.pop(0)
        sp = hist[-1][0] - hist[0][0]
        dv, dw = ((hist[-1][k] - hist[0][k]) / sp if sp > 0 else 0.0 for k in (1, 2))
        g.tick(pt, C(pht), C(vt), C(wt), C(dv), C(dw), CTL, frozen=t < T_FULL)
    p, v, a, yaw, yr, dz, vz = g.reference(pt, C(pht), C(vt), C(wt), np.tile(uav.a_cmd, (1, g.f.N, 1)),
                                         np.tile((uav.ix, uav.iy), (1, g.f.N, 1)), dt)
    if em:
        (x, y, _), (vx, vy, _), n = uav.gps.getValues(), uav.gps.getSpeedVector(), uav.noise
        e = npos if s.get("noise") else (0, 0)
        em.send(json.dumps([str(i), x + n[0] + e[0], y + n[1] + e[1], vx + n[2], vy + n[3]]).encode())
    up, vup = alt_ref(t)
    k = up / 3.0                                       # la altura relativa se abre durante el despegue
    if LFM and t >= T_FULL:
        x, y, z = uav.gps.getValues(); ro, pi_, ya = uav.imu.getRollPitchYaw(); n = uav.noise
        cr, sr, cp, sp_, cy, sy = math.cos(ro), math.sin(ro), math.cos(pi_), math.sin(pi_), math.cos(ya), math.sin(ya)
        b3 = np.array([cy * sp_ * cr + sy * sr, sy * sp_ * cr - cy * sr, cp * cr])
        u = np.tile([xt - x - n[0], yt - y - n[1], zt - z], (1, N, 1))
        vc, wc = lf.step(u, np.full((1, N), ya + natt[0]), np.tile(b3[:2] / b3[2] + natt, (1, N, 1)), C(pht), C(vt), C(wt))
        hz = (up + dz[0, i], vz[0, i]) if s["alt"] == "tilt" else (z, float(np.clip(vc[0, i, 2], -1.5, 1.5)))
        uav.go(None, vc[0, i, :2], a[0, i], ya, float(wc[0, i]), *hz, t, KVL)
        continue
    uav.go(p[0, i], v[0, i], a[0, i], yaw[0, i], yr[0, i], up + k * dz[0, i], vup * (1 + dz[0, i] / 3) + vz[0, i], t)
    if ATT:
        ATT.write(",".join(f"{q:.6f}" for q in (t, *uav.att, *p[0, i], *v[0, i], *a[0, i], *uav.a_cmd, uav.ix, uav.iy, xt, yt, pht, vt, wt, uav.active, *uav.gps.getValues(), *uav.gps.getSpeedVector())) + "\n"); ATT.flush()

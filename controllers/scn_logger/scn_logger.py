"""Supervisor de los escenarios 5-8: aplica viento y ráfagas, mide con la pose 3D real los
ángulos del objetivo en cada cámara y guarda logs/scn_<nombre>.csv y scn_<nombre>.json."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
from controller import Supervisor  # noqa: E402
from common_plan import ROOT  # noqa: E402
from enclosing3d import RAD, camera_angles, wrap  # noqa: E402
from flight import plan_time  # noqa: E402
from scn_common import Quad, load  # noqa: E402

sup = Supervisor(); ts = int(sup.getBasicTimeStep()); dt = ts / 1000
s = load(); N = len(s["theta0"])
nodes = [sup.getFromDef("TARGET")] + [sup.getFromDef(f"F{i + 1}") for i in range(N)]
mount = wrap(np.array(s["theta0"]) + math.pi)
VIDEO = os.environ.get("FORMATION_VIDEO"); vk = 0; FDT = float(os.environ.get("FORMATION_FDT", 0.2))
me = sup.getSelf().getField("translation"); c0 = me.getSFVec3f(); p0 = nodes[0].getPosition()
view = sup.getDevice("view")
if VIDEO:
    os.makedirs(VIDEO, exist_ok=True); view.enable(round(1000 * FDT))
    for i in range(N):
        for j in range(N):
            sup.getFromDef(f"FAN{i + 1}").setVisibility(sup.getFromDef(f"CAM{j + 1}"), False)
MASS, DRAG = 4 * 0.00026 * Quad.HOVER ** 2 / Quad.G, Quad.DRAG
COM = [-0.060, 0.0, -0.036]          # centro de masas del conjunto (cuerpo 0,4 kg + estabilizador 0,1 kg)
rng = np.random.default_rng(s.get("seed", 1))
wind = s["wind"] * np.array([math.cos(s["wdir"]), math.sin(s["wdir"])])
sg, Tg = s["gust"], 2.0
gust = np.zeros((N + 1, 2))
f = open(os.path.join(ROOT, "logs", f"scn_{s['name']}.csv"), "w")
f.write(",".join(["t", "tp", "xt", "yt", "zt", "phit"] + [f"{c}{i + 1}" for i in range(N) for c in
        ("x", "y", "z", "yaw", "roll", "pitch", "d", "h", "v")]) + "\n")
nxt, H, V, D, ZR, TI, sepm, wall = 0.0, [], [], [], [], [], np.inf, np.inf; hsep = np.inf
while sup.step(ts) != -1:
    t = sup.getTime()
    if s["wind"] or sg:
        r = min(1.0, max(0.0, (t - 6) / 6))
        gust += -gust * dt / Tg + sg * math.sqrt(2 * dt / Tg) * rng.standard_normal(gust.shape)
        for n, q in zip(nodes, gust):
            w = r * MASS * DRAG * (wind + q)
            n.addForceWithOffset([float(w[0]), float(w[1]), 0.0], COM, False)
    if VIDEO:
        p = nodes[0].getPosition()
        me.setSFVec3f([c0[0] + p[0] - p0[0], c0[1] + p[1] - p0[1], c0[2]])
        if t + 1e-9 >= FDT * vk:
            view.saveImage(os.path.join(VIDEO, f"view_{vk:05d}.jpg"), 90); vk += 1
    if t + 1e-9 < nxt:
        continue
    nxt += 0.1
    tp = plan_time(t)[0]
    P = np.array([n.getPosition() for n in nodes]); R = np.array([n.getOrientation() for n in nodes]).reshape(-1, 3, 3)
    u = P[0] - P[1:]
    h, v = camera_angles(u, [R[1:, :, k] for k in range(3)], mount, s["dep0"] * RAD)
    h, v, d = np.degrees(h), np.degrees(v), np.hypot(u[:, 0], u[:, 1])
    yaw, roll = np.degrees(np.arctan2(R[1:, 1, 0], R[1:, 0, 0])), np.degrees(np.arctan2(R[1:, 2, 1], R[1:, 2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-R[1:, 2, 0], -1, 1)))
    f.write(",".join(f"{q:.4f}" for q in [t, tp, *P[0], math.degrees(math.atan2(R[0, 1, 0], R[0, 0, 0])),
            *np.c_[P[1:], yaw, roll, pitch, d, h, v].ravel()]) + "\n")
    if tp >= 0:
        H.append(h); V.append(v); D.append(d); ZR.append(P[1:, 2] - P[0, 2]); TI.append(np.degrees(np.arccos(R[1:, 2, 2])))
        q = np.linalg.norm(P[:, None] - P[None], axis=-1) + 1e9 * np.eye(N + 1); sepm = min(sepm, q.min())
        q = np.linalg.norm(P[:, None, :2] - P[None, :, :2], axis=-1) + 1e9 * np.eye(N + 1); hsep = min(hsep, q.min())
        if s.get("corridor"):
            x0, x1, hw = s["corridor"]; ins = (P[:, 0] > x0) & (P[:, 0] < x1)
            if ins.any():
                wall = min(wall, float((hw - np.abs(P[ins, 1])).min()))
    if tp >= s["tend"] or (os.environ.get("FORMATION_TEND") and t > float(os.environ["FORMATION_TEND"])):
        break
f.close()
H, V, D = map(np.array, (H, V, D)); bh, bv = s["beta"], s["alpha"]
if len(H):
    ok = (np.abs(H) <= bh) & (np.abs(V) <= bv)
    out = dict(name=s["name"], vis_all=100 * ok.all(1).mean(), vis_worst=100 * ok.mean(0).min(),
               max_h=np.abs(H).max(), max_v=np.abs(V).max(), v_range=[V.min(), V.max()], mean_dev=np.abs(D - s["d0"]).mean(),
               d_range=[D.min(), D.max()], dz_range=[np.min(ZR), np.max(ZR)], max_tilt=np.max(TI), min_sep=sepm, min_hsep=hsep,
               min_wall=wall if np.isfinite(wall) else None)
    out = json.loads(json.dumps(out, default=float))
    json.dump(out, open(os.path.join(ROOT, "logs", f"scn_{s['name']}.json"), "w"), indent=1); print(json.dumps(out))
sup.simulationQuit(0) if os.environ.get("FORMATION_AUTOQUIT") else sup.simulationSetMode(0)
sup.step(ts)

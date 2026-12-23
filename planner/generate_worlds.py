"""Genera worlds/scn_<nombre>.wbt a partir de un escenario (lo usa planner/scenarios_r.py)."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "controllers"))
from common_plan import ROOT, wrap  # noqa: E402
from flight import TP0, Z0  # noqa: E402

V = "R2027a"
URL = f"https://raw.githubusercontent.com/cyberbotics/webots/{V}/projects"
COL = ["0.12 0.47 0.71", "1 0.5 0.05", "0.17 0.63 0.17", "0.84 0.15 0.16", "0.58 0.4 0.74"]
VIEW_OFF, VIEW_Z = (0.0, -15.0), 14.5      # la vista mira al objetivo desde el sur


def look(dx, dy, dz):
    """Eje-ángulo del Viewpoint (x adelante, z arriba) que mira en la dirección dada."""
    y, p = math.atan2(dy, dx) / 2, math.atan2(-dz, math.hypot(dx, dy)) / 2
    w, a, b, c = (math.cos(y) * math.cos(p), -math.sin(y) * math.sin(p),
                  math.cos(y) * math.sin(p), math.sin(y) * math.cos(p))
    n = math.sqrt(a * a + b * b + c * c)
    return f"{a / n:.6f} {b / n:.6f} {c / n:.6f} {2 * math.acos(w):.6f}"


def mat(c, extra=""):
    return f"appearance PBRAppearance {{ baseColor {c} roughness 0.6 metalness 0 {extra} }}"


def sector(i, c, mount, beta, r=5.0, n=16):
    """Abanico translúcido que dibuja el campo de visión de la cámara."""
    pts = ["0 0 0"] + [f"{r * math.cos(mount - beta + 2 * beta * k / n):.4f} "
                       f"{r * math.sin(mount - beta + 2 * beta * k / n):.4f} 0" for k in range(n + 1)]
    idx = " ".join(f"0 {k + 1} {k + 2} -1 0 {k + 2} {k + 1} -1" for k in range(n))
    return (f"DEF FAN{i + 1} Pose {{ translation 0 0 {-0.10 - 0.02 * i:.2f} children [ Shape {{ {mat(c, 'transparency 0.6')} castShadows FALSE "
            f"geometry IndexedFaceSet {{ coord Coordinate {{ point [ {', '.join(pts)} ] }} coordIndex [ {idx} ] }} }} ] }}")


def drone(name, d, x, y, phi, ctl, args, slot):
    a = " ".join(f'"{s}"' for s in args)
    return f"""DEF {d} Mavic2Pro {{
  translation {x:.4f} {y:.4f} {Z0}
  rotation 0 0 1 {phi:.6f}
  name "{name}"
  controller "{ctl}"
  controllerArgs [ {a} ]
  bodySlot [
{slot}
  ]
  cameraSlot [ ]
}}
"""


def scenario_world(s):
    """Mundo de un escenario."""
    at = lambda k: float(s[k][min(range(len(s["t"])), key=lambda j: abs(s["t"][j] - TP0))])
    beta, dep, th0s = math.radians(s["beta"]), math.radians(s["dep0"]), s["theta0"]
    xt, yt, pt, vt, wt = (at(k) for k in ("x", "y", "phi", "vt", "wt"))
    k0 = min(range(len(s["t"])), key=lambda j: abs(s["t"][j] - TP0))
    off, vz = (0.0, -15.0), VIEW_Z - 2.3
    out = f"#VRML_SIM {V} utf8\n\n" + "".join(f'EXTERNPROTO "{URL}/{q}.proto"\n' for q in (
        "objects/backgrounds/protos/TexturedBackground", "objects/backgrounds/protos/TexturedBackgroundLight",
        "objects/floors/protos/Floor", "appearances/protos/Grass", "objects/trees/protos/Pine",
        "robots/dji/mavic/protos/Mavic2Pro")) + ('EXTERNPROTO "../protos/Mavic2ProR.proto"\n' if s.get("fastrotor") else "") + f"""
WorldInfo {{ title "Drones - {s['name']}" basicTimeStep {s.get('step', 8)} defaultDamping Damping {{ linear 0.5 angular 0.5 }} }}
Viewpoint {{ orientation {look(-off[0], -off[1], -vz)} position {xt:.3f} {yt + off[1]:.3f} {VIEW_Z} }}
TexturedBackground {{ }}
TexturedBackgroundLight {{ luminosity 1.7 }}
Floor {{ size {s.get('floor', 240)} {s.get('floor', 240)} tileSize 4 4 appearance Grass {{ }} }}
"""
    for k, (x, y) in enumerate([(-44, 6), (-41, -14), (-33, 27), (-19, 31), (-4, 28), (11, 32), (26, 29), (40, 18), (45, 2)] if s.get("trees", True) else []):
        out += f'Pine {{ translation {x} {y} 0 name "pine{k}" }}\n'
    if s["corridor"]:
        x0, x1, hw = s["corridor"]
        for q, sg in enumerate((1, -1)):
            out += (f'Solid {{ translation {(x0 + x1) / 2} {sg * (hw + 0.15)} 2 name "wall{q}" children [ DEF WALL{q} Shape {{ '
                    f'{mat("0.55 0.5 0.45", "transparency 0.35" if sg < 0 else "")} geometry Box {{ size {x1 - x0} 0.3 4 }} }} ] '
                    f'boundingObject Box {{ size {x1 - x0} 0.3 4 }} }}\n')
    out += f"""Robot {{
  name "logger" controller "scn_logger" controllerArgs [ "scn={s['name']}" ] supervisor TRUE
  translation {xt:.3f} {yt + off[1]:.3f} {VIEW_Z} rotation {look(-off[0], -off[1], -vz)}
  children [ Camera {{ name "view" fieldOfView 0.64 width 1280 height 776 antiAliasing TRUE }} ]
}}
"""
    out += drone("target", "TARGET", xt, yt, pt, "scn_target", [f"scn={s['name']}"],
                 f"""    Emitter {{ name "emitter" channel 1 range -1 }}
    Pose {{ translation -0.05 0 0.3 children [ Shape {{ {mat("0.9 0.05 0.05")} geometry Sphere {{ radius 0.25 subdivision 3 }} }} ] }}""")
    for i, th0 in enumerate(th0s):
        d, th = (s["d"][i][k0], s["th"][i][k0]) if s["d"] else (s["d0"], th0)
        rel = math.atan2(d * wt * math.cos(th), vt - d * wt * math.sin(th))
        m = wrap(th0 + math.pi)
        yaw = wrap(pt + rel) if s["yaw"] == "nose" else wrap(pt + th + math.pi - m)
        # eje de la cámara: guiñada m y luego cabeceo dep (hacia abajo)
        c, sn, cd, sd = math.cos(m / 2), math.sin(m / 2), math.cos(dep / 2), math.sin(dep / 2)
        q = (c * cd, -sn * sd, c * sd, sn * cd)
        q = q if abs(q[0]) < 1 - 1e-12 else (1.0, 0.0, 0.0, 1e-9)
        n = max(1e-9, math.sqrt(max(0.0, 1 - q[0] ** 2)))
        out += drone(f"drone{i + 1}", f"F{i + 1}", xt + d * math.cos(pt + th), yt + d * math.sin(pt + th), yaw,
                     "scn_follower", [f"scn={s['name']}", f"index={i}"], ('    Emitter { name "peer" channel 2 range -1 }\n' if s.get("safe") is not None else "") + f"""    Receiver {{ name "receiver" channel 1 }}
    DEF CAM{i + 1} Camera {{
      name "fixed camera" translation 0 0 0.2
      rotation {q[1] / n:.6f} {q[2] / n:.6f} {q[3] / n:.6f} {2 * math.acos(q[0]):.6f}
      fieldOfView {2 * beta:.6f} width {s['res'][0]} height {s['res'][1]}
    }}
    Pose {{ translation -0.05 0 0.05 children [ Shape {{ {mat(COL[i])} geometry Cylinder {{ height 0.05 radius 0.1 }} }} ] }}
    Pose {{ rotation {q[1] / n:.6f} {q[2] / n:.6f} {q[3] / n:.6f} {2 * math.acos(q[0]):.6f} children [ {sector(i, COL[i], 0.0, beta)} ] }}""")
    if s.get("fastrotor"):
        out = out.replace(" Mavic2Pro {", " Mavic2ProR {")
    with open(os.path.join(ROOT, "worlds", f"scn_{s['name']}.wbt"), "w", encoding="utf8") as f:
        f.write(out)


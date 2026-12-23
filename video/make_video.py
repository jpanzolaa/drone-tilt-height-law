"""Compone el video del artículo (versión 3) a partir de los vuelos R_* de Webots, sus fotogramas y results/.
  python make_video.py <parte> <carpeta fotogramas> <carpeta salida> [--only k]
Partes: intro tilt height lf filter layer spath corridor results    (--only k: solo el fotograma k, en PNG)
Los fotogramas se graban con  FORMATION_FDT=0.08 ./run_scn.sh -f <carpeta> <escenarios>  (0,2 s en R_S_* y R_C_*).
Todas las cifras se leen de logs/ y results/, las mismas fuentes que usa planner/figures.py para el artículo."""
import argparse
import json
import math
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle, Wedge  # noqa: E402
from PIL import Image  # noqa: E402

COL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]      # = colores en Webots
RED, TGT, BG, INK, SEC, LOST = "#d62728", "#7a0000", "#f2f2f2", "#191919", "#555555", "#ffc800"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a94a0"
W, H, DPI, FPS, BETA, N = 1920, 1080, 100, 25, 30.0, 5
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
J = lambda *p: json.load(open(os.path.join(ROOT, *p)))
MONO, B = dict(family="DejaVu Sans Mono"), dict(weight="bold")
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})


def writer(out):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-threads", "3", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                             out], stdin=subprocess.PIPE)


def render(fig, draw, frames, name):
    out = os.path.join(a.out, name + ".mp4")
    if a.only is not None:
        draw(a.only); fig.savefig(out + ".png", dpi=DPI, facecolor=BG); return
    p = writer(out); last = None
    for k in frames:
        if k != last:
            draw(k); fig.canvas.draw(); buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes(); last = k
        p.stdin.write(buf)
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg falló")
    plt.close(fig); print("ok", out, flush=True)


def card(name, lines, secs, extra=None):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    for x, y, s, kw in lines:
        fig.text(x, y, s, **{**dict(ha="center", va="center", fontsize=23, linespacing=1.45, color=INK), **kw})
    if extra:
        extra(fig)
    png = os.path.join(a.out, name + ".png"); fig.savefig(png, dpi=DPI, facecolor=BG); plt.close(fig)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", png, "-t", str(secs), "-r", str(FPS), "-vf",
                    f"fade=in:0:10,fade=out:st={secs - 0.4}:d=0.4", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                    os.path.join(a.out, name + ".mp4")], check=True)


def table(rows, cw, fs, rh, box, bold=()):
    def f(fig):
        ax = fig.add_axes(box); ax.axis("off")
        tb = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center", colWidths=list(cw))
        tb.auto_set_font_size(False); tb.set_fontsize(fs); tb.scale(1, rh)
        for (r, _), c in tb.get_celld().items():
            c.set_edgecolor("#bbb"); c.set_facecolor("#dde3ea" if r == 0 else "#e6f0fc" if r in bold else "white")
            if r == 0 or r in bold:
                c.set_text_props(weight="bold")
    return f


def page(title, sub=""):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    fig.text(0.012, 0.965, title, fontsize=24, va="center", **B)
    if sub:
        fig.text(0.012, 0.927, sub, fontsize=15, va="center", color="#333")
    return fig, fig.text(0.988, 0.965, "", fontsize=20, ha="right", va="center", **MONO)


class Flight:
    """Registro de un vuelo (tramo evaluado) y sus fotogramas."""
    def __init__(s, name, fdt):
        q = np.genfromtxt(os.path.join(ROOT, "logs", f"scn_{name}.csv"), delimiter=",", names=True); q = q[q["tp"] >= 0]
        g = lambda c: np.stack([q[f"{c}{i + 1}"] for i in range(N)], 1)
        s.name, s.fdt, s.s, s.q = name, fdt, J("scenarios", name + ".json"), J("logs", f"scn_{name}.json")
        for k in ("t", "tp", "xt", "yt", "zt"):
            setattr(s, k, q[k])
        for k in ("x", "y", "z", "yaw", "d", "h", "v"):
            setattr(s, k, g(k))
        s.dz = s.z - s.zt[:, None]; s.cam = np.radians(s.yaw) + np.array(s.s["theta0"]) + np.pi
        s.ok = (np.abs(s.h) <= s.s["beta"]) & (np.abs(s.v) <= s.s["alpha"]); s.al = s.ok.all(1)
        assert abs(100 * s.al.mean() - s.q["vis_all"]) < 0.02, (name, s.al.mean(), s.q["vis_all"])
        X, Y = np.c_[s.x, s.xt], np.c_[s.y, s.yt]
        s.sep = (np.hypot(X[:, :, None] - X[:, None], Y[:, :, None] - Y[:, None]) + 1e9 * np.eye(N + 1)).min((1, 2))
        d = os.path.join(a.frames, name); s.n = min(sum(f.startswith(p) for f in os.listdir(d)) for p in ("view", "cam1", "cam5")) - 1

    def j(s, tp):
        return int(min(len(s.tp) - 1, np.searchsorted(s.tp, tp + 1e-6)))

    def img(s, f, tp):
        k = max(1, min(s.n, int(round((s.t[0] - s.tp[0] + tp) / s.fdt))))
        return np.asarray(Image.open(os.path.join(a.frames, s.name, f"{f}_{k:05d}.jpg")).convert("RGB"))


def top(ax, r=4.0, ms=30):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#aaa")
    return dict(tr=ax.plot([], [], color=TGT, lw=2)[0], trs=[ax.plot([], [], color=c, lw=0.9)[0] for c in COL], poly=ax.plot([], [], color="#444", lw=1)[0],
                ws=[ax.add_patch(Wedge((0, 0), r, 0, 1, color=c, alpha=0.3, lw=0)) for c in COL],
                dots=ax.scatter([0] * N, [0] * N, c=COL, s=ms, zorder=5), star=ax.scatter([0], [0], c=TGT, s=2.6 * ms, marker="*", zorder=6))


def upd(p, L, j):
    p["tr"].set_data(L.xt[:j + 1], L.yt[:j + 1])
    o = np.argsort(np.arctan2(L.y[j] - L.yt[j], L.x[j] - L.xt[j])); o = np.r_[o, o[0]]
    p["poly"].set_data(L.x[j, o], L.y[j, o]); p["dots"].set_offsets(np.c_[L.x[j], L.y[j]]); p["star"].set_offsets([[L.xt[j], L.yt[j]]])
    for i, w in enumerate(p["ws"]):
        p["trs"][i].set_data(L.x[:j + 1, i], L.y[:j + 1, i]); c = np.degrees(L.cam[j, i])
        w.set_center((L.x[j, i], L.y[j, i])); w.set_theta1(c - BETA); w.set_theta2(c + BETA)
        w.set_color(COL[i] if L.ok[j, i] else LOST); w.set_alpha(0.3 if L.ok[j, i] else 0.8)


# ---------------------------------------------------------------- partes
def intro():
    card("00", [(0.5, 0.66, "Choosing the height to keep the view", dict(fontsize=42, **B)),
                (0.5, 0.54, "A tilt-compensating altitude law for multirotor formations\nwith body-fixed cameras", dict(fontsize=27)),
                (0.5, 0.35, "John Petearson Anzola Anzola", dict(fontsize=23)),
                (0.5, 0.3, "Fundación Universitaria Los Libertadores, Bogotá, Colombia", dict(fontsize=18, color=SEC)),
                (0.5, 0.15, "Supplementary video. The flights shown are simulated in Webots with DJI Mavic 2 Pro models.", dict(fontsize=18, color=SEC))], 6)
    card("01", [(0.5, 0.88, "The task", dict(fontsize=34, **B)),
                (0.5, 0.5, "Five drones surround a moving target drone (red sphere) in a pentagon of radius 5 m.\n"
                 "Each one carries a camera fixed to its body: ±30° horizontal, ±18° vertical, pointing 20° down.\n\n"
                 "A drone tilts to accelerate, to beat drag and to resist wind, and its camera tilts with it.\n\n"
                 "The flights include measurement noise and, unless stated otherwise, a separation layer\n"
                 "that acts on the measured positions and is the same for all the methods.\n\n"
                 "“All views” is the percentage of the time in which the five cameras see the target at once.", dict(fontsize=22))], 13)


def tilt():
    """Esquema animado: inclinación, altura fija y ley de altura."""
    fig, _ = page("1 · Tilt moves the target up and down in the image. Height can cancel it", "Schematic side view: the drone leans towards and away from the target; its camera points 20° below the body")
    U = []; d, a0, av = 5.0, 20.0, 18.0
    for q, t in enumerate(("Fixed height", "Proposed height")):
        ax = fig.add_axes([0.02 + 0.5 * q, 0.16, 0.33, 0.72]); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.6, 6); ax.set_ylim(-3.6, 6)
        ax.text(2.2, 5.75, t, fontsize=21, ha="center", **B); ax.plot(d, 0, "*", color=TGT, ms=26, zorder=5); ax.text(d, -0.55, "target", ha="center", fontsize=14)
        w = ax.add_patch(Wedge((0, 0), 6.4, 0, 1, color=BLUE, alpha=0.15, lw=0))
        ln = [ax.plot([], [], **k)[0] for k in (dict(color=INK, lw=7, solid_capstyle="round"), dict(color=TGT, lw=1.3), dict(color=BLUE, lw=1.2, ls="-."), dict(color=SEC, lw=1, ls=":"))]
        im = fig.add_axes([0.375 + 0.5 * q, 0.36, 0.1, 0.24]); im.set_xlim(-1, 1); im.set_ylim(-34, 34); im.set_xticks([]); im.set_yticks([-18, 0, 18], ["18", "0", "18"]); im.tick_params(labelsize=11)
        im.add_patch(Rectangle((-1, -av), 2, 2 * av, fc="white", ec=INK, lw=1.5)); im.set_title("image\n(vertical angle, deg)", fontsize=12)
        for sp in im.spines.values():
            sp.set_visible(False)
        U.append((q, w, ln, im.plot([], [], "*", color=TGT, ms=22, clip_on=False)[0], im.text(0, -32, "", ha="center", fontsize=13, **B), fig.text(0.185 + 0.5 * q, 0.125, "", fontsize=16, ha="center", **MONO)))
    fig.text(0.5, 0.075, r"$\Delta z^\star = d\,\tan(\arctan s+\arcsin q)$,   $s$: tilt towards the target,   $q=\sin\alpha_0\sqrt{(1+\|\tau\|^2)/(1+s^2)}$,   computed from the commanded force, without a wind sensor",
             fontsize=17, ha="center", va="center")
    n = 14 * FPS

    def draw(k):
        s = 22 * math.sin(2 * math.pi * k / FPS / 7)
        for q, w, ln, st, lab, tx in U:
            z = d * math.tan(math.radians(a0 + (s if q else 0))); dep = math.degrees(math.atan2(z, d)); v = s - (dep - a0); r = math.radians(s)
            b = np.array([math.cos(r), -math.sin(r)]); ax0 = -s - a0; e = np.array([math.cos(math.radians(ax0)), math.sin(math.radians(ax0))])
            w.set_center((0, z)); w.set_theta1(ax0 - av); w.set_theta2(ax0 + av)
            ln[0].set_data([-0.8 * b[0], 0.8 * b[0]], [z - 0.8 * b[1], z + 0.8 * b[1]]); ln[1].set_data([0, d], [z, 0]); ln[2].set_data([0, 6.4 * e[0]], [z, z + 6.4 * e[1]]); ln[3].set_data([0, 0], [0, z])
            ok = abs(v) <= av; st.set_data([0], [max(-30, min(30, v))]); lab.set_text("" if ok else "LOST"); lab.set_color(RED); w.set_color(BLUE if ok else LOST); w.set_alpha(0.15 if ok else 0.4)
            tx.set_text(f"tilt {s:+5.1f}°   height above target {z:4.2f} m")
    render(fig, draw, range(n), "02")


def duo(name, title, sub, S, rows, labels):
    """Dos vuelos en paralelo: vista 3D, cinco cámaras y dos señales. Velocidad ×2."""
    LL = [Flight(s, 0.08) for s, _ in S]; fig, clock = page(title, sub); U = []
    for q, ((_, nm), L) in enumerate(zip(S, LL)):
        x = 0.008 + q * 0.5
        fig.text(x + 0.242, 0.89, nm, fontsize=18, ha="center", va="center", **B)
        ax = fig.add_axes([x + 0.055, 0.5, 0.374, 0.375]); ax.axis("off"); iv = ax.imshow(L.img("view", 0), aspect="auto"); cams = []
        for i in range(N):
            ax = fig.add_axes([x + i * 0.097, 0.385, 0.094, 0.094]); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(4)
            cams.append((ax, ax.imshow(L.img(f"cam{i + 1}", 0), aspect="auto")))
            ax.text(0.03, 0.94, f"drone {i + 1}", transform=ax.transAxes, va="top", color="w", fontsize=9, bbox=dict(fc=COL[i], alpha=0.8, lw=0, pad=1.5))
        ln = []
        for r, key in enumerate(rows):
            ax = fig.add_axes([x + 0.042, 0.215 - r * 0.15, 0.44, 0.13]); lim = dict(v=L.s["alpha"], h=BETA).get(key)
            if lim:
                ax.axhspan(-lim, lim, color="#2ca02c", alpha=0.08); ax.set_ylim(-1.7 * lim, 1.7 * lim)
                for v in (-lim, lim):
                    ax.axhline(v, color=RED, ls="--", lw=1)
            else:
                ax.set_ylim(min(-0.3, min(l.dz.min() for l in LL) - 0.2), max(l.dz.max() for l in LL) + 0.3)
            ax.set_xlim(0, L.s["tend"]); ax.set_ylabel(labels[r], fontsize=10); ax.tick_params(labelsize=10, labelbottom=r == 1)
            ln.append((key, [ax.plot([], [], color=c, lw=1.3)[0] for c in COL]))
        ax.set_xlabel("time (s)", fontsize=11, labelpad=1)
        U.append((L, iv, cams, ln, fig.text(x + 0.242, 0.364, "", ha="center", va="center", fontsize=14, **MONO)))
    n = int(LL[0].s["tend"] / 0.08)

    def draw(k):
        k = min(k, n); tp = k * 0.08; clock.set_text(f"t = {tp:4.1f} s   (×2)")
        for L, iv, cams, ln, tx in U:
            j = L.j(tp); s = slice(0, j + 1) if k < n else slice(None); iv.set_data(L.img("view", tp))
            for i, (ax, im) in enumerate(cams):
                im.set_data(L.img(f"cam{i + 1}", tp)); ok = L.ok[j, i]
                for sp in ax.spines.values():
                    sp.set_color(COL[i] if ok else LOST); sp.set_linestyle("-" if ok else (0, (2, 1)))
            for key, ls in ln:
                for i, l in enumerate(ls):
                    l.set_data(L.tp[s], getattr(L, key)[s, i])
            tx.set_text(f"all views {100 * L.al[s].mean():5.1f}%   max |vertical| {np.abs(L.v[s]).max():4.1f}°   max |horizontal| {np.abs(L.h[s]).max():4.1f}°")
    render(fig, draw, list(range(n + 1)) + [n] * 75, name)


WIND = "Ellipse at up to 3.2 m/s in wind of 4 m/s with gusts. Yellow dashed frame: that camera has lost the target"
VZ = ("vertical angle (deg)", "height above target (m)")


def height():
    duo("03", "2 · Free yaw: one height for the team or one height for each drone", WIND, [("R_V4W4_yaw", "Fixed height"), ("R_V4W4_yawP", "Proposed height law")], ("v", "dz"), VZ)


def lf():
    duo("04", "3 · The height law and a recent feedback method", WIND + ". Leader–follower CBF: our implementation of Santjoko et al. (2026)",
        [("R_V4W4_yawP", "Free yaw + proposed height law"), ("R_V4W4_lf", "Leader–follower CBF, feedback in the body frame")], ("v", "dz"), VZ)


def filt():
    duo("05", "4 · Drones that must fly nose-first: predictive filter as a complement", WIND, [("R_V4W4_planar", "Filter, fixed height"), ("R_V4W4_prop", "Tilt-aware filter + proposed height law")],
        ("v", "h"), ("vertical angle (deg)", "horizontal angle (deg)"))


def layer():
    S = [("R_M85_prop_nolayer", "Without separation layer"), ("R_M85_prop", "With separation layer")]; LL = [Flight(s, 0.08) for s, _ in S]
    fig, clock = page("5 · Separation layer: random path 85, one of the two most demanding",
                      f"Nose-first filter, mean target speed {0.65 * LL[0].s['lam']:.1f} m/s, wind {LL[0].s['wind']:.1f} m/s. The drones reach their tilt limit and cannot follow their references"); U = []
    for q, ((_, nm), L) in enumerate(zip(S, LL)):
        x = 0.008 + 0.5 * q; fig.text(x + 0.242, 0.885, nm, fontsize=18, ha="center", va="center", **B)
        ax = fig.add_axes([x, 0.45, 0.292, 0.4]); ax.axis("off"); iv = ax.imshow(L.img("view", 0), aspect="auto")
        ax = fig.add_axes([x + 0.3, 0.45, 0.182, 0.4]); p = top(ax, 3.5, 60); ax.set_title("top view", fontsize=13); near = ax.plot([], [], color=RED, lw=4, zorder=4)[0]
        ag = fig.add_axes([x + 0.042, 0.09, 0.44, 0.26]); ag.set_xlim(0, L.s["tend"]); ag.set_ylim(0, 6.5); ag.axhline(1.5, color=RED, ls="--", lw=1.2); ag.text(0.4, 1.62, "configured separation, 1.5 m", fontsize=11, color=INK)
        ag.set_xlabel("time (s)"); ag.set_ylabel("smallest horizontal\nseparation (m)"); U.append((L, iv, ax, p, near, ag.plot([], [], color=BLUE if q else GREY, lw=2.4)[0], fig.text(x + 0.242, 0.4, "", ha="center", va="center", fontsize=15, **MONO)))
    n = int(LL[0].s["tend"] / 0.08)

    def draw(k):
        k = min(k, n); tp = k * 0.08; clock.set_text(f"t = {tp:4.1f} s   (×2)")
        for L, iv, ax, p, near, ln, tx in U:
            j = L.j(tp); s = slice(0, j + 1) if k < n else slice(None); iv.set_data(L.img("view", tp)); upd(p, L, j); ln.set_data(L.tp[s], L.sep[s])
            ax.set_xlim(L.xt[j] - 7, L.xt[j] + 7); ax.set_ylim(L.yt[j] - 8.6, L.yt[j] + 8.6)
            X = np.c_[np.r_[L.x[j], L.xt[j]], np.r_[L.y[j], L.yt[j]]]; D = np.hypot(*(X[:, None] - X[None]).T) + 1e9 * np.eye(N + 1); u, v = np.unravel_index(D.argmin(), D.shape)
            near.set_data(*(X[[u, v]].T if D.min() < 2 else np.zeros((2, 0))))
            tx.set_text(f"now {L.sep[j]:4.2f} m   smallest so far {L.sep[s].min():4.2f} m   all views {100 * L.al[s].mean():5.1f}%")
    render(fig, draw, list(range(n + 1)) + [n] * 75, "06")


def spath():
    S = [("R_S_yawP", "Free yaw + height law: rigid formation, drones fly sideways"), ("R_S_prop", "Nose-first filter + height law: the formation adapts")]; LL = [Flight(s, 0.2) for s, _ in S]
    fig, clock = page("6 · S-shaped path", "Target at 0.6 m/s in calm air. Level cameras, ±30° × ±23.4°"); U = []
    for q, ((_, nm), L) in enumerate(zip(S, LL)):
        x = 0.008 + 0.5 * q; fig.text(x + 0.242, 0.885, nm, fontsize=17, ha="center", va="center", **B)
        ax = fig.add_axes([x, 0.46, 0.484, 0.4]); p = top(ax); ax.set_xlim(-43, 43); ax.set_ylim(-19, 21)
        ax = fig.add_axes([x + 0.1, 0.04, 0.284, 0.35]); ax.axis("off"); U.append((L, p, ax.imshow(L.img("view", 0), aspect="auto"), fig.text(x + 0.242, 0.425, "", ha="center", va="center", fontsize=14, **MONO)))
    n = int(LL[0].s["tend"] / 0.4)

    def draw(k):
        k = min(k, n); tp = 0.4 * k; clock.set_text(f"t = {tp:5.1f} s   (×10)")
        for L, p, iv, tx in U:
            j = L.j(tp); s = slice(0, j + 1) if k < n else slice(None); upd(p, L, j); iv.set_data(L.img("view", tp))
            tx.set_text(f"all views {100 * L.al[s].mean():5.1f}%   max |horizontal| {np.abs(L.h[s]).max():4.1f}°   mean |d−5| {np.abs(L.d[s] - 5).mean():4.2f} m")
    render(fig, draw, list(range(n + 1)) + [n] * 60, "07")


def corridor():
    L = Flight("R_C_prop", 0.2); fig, clock = page("7 · Narrow corridor", "The filter knows the walls and shrinks the formation online; it does not know the future path of the target. Corridor 5.2 m wide")
    ax = fig.add_axes([0.02, 0.6, 0.96, 0.29]); p = top(ax, 5.0, 50); ax.set_xlim(-46, 33); ax.set_ylim(-6.7, 6.7); x0, x1, hw = L.s["corridor"]
    for sg in (1, -1):
        ax.plot([x0, x0, x1, x1], [sg * 6.6, sg * hw, sg * hw, sg * 6.6], color="k", lw=4)
    ax = fig.add_axes([0.02, 0.04, 0.42, 0.49]); ax.axis("off"); iv = ax.imshow(L.img("view", 0), aspect="auto"); cams = []
    for i in range(N):
        ax = fig.add_axes([0.46 + 0.107 * i, 0.4, 0.103, 0.13]); ax.set_xticks([]); ax.set_yticks([]); cams.append((ax, ax.imshow(L.img(f"cam{i + 1}", 0), aspect="auto")))
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(4)
    ax = fig.add_axes([0.5, 0.09, 0.48, 0.2]); ax.set_xlim(0, L.s["tend"]); ax.set_ylim(0, 5.6); ax.set_xlabel("time (s)"); ax.set_ylabel("distance to\ntarget (m)"); ln = [ax.plot([], [], color=c, lw=1.6)[0] for c in COL]
    tx = fig.text(0.725, 0.345, "", ha="center", va="center", fontsize=14, **MONO); n = int(L.s["tend"] / 0.4)

    def draw(k):
        k = min(k, n); tp = 0.4 * k; clock.set_text(f"t = {tp:5.1f} s   (×10)"); j = L.j(tp); s = slice(0, j + 1) if k < n else slice(None); upd(p, L, j); iv.set_data(L.img("view", tp))
        for i, (ax_, im) in enumerate(cams):
            im.set_data(L.img(f"cam{i + 1}", tp)); ln[i].set_data(L.tp[s], L.d[s, i])
            for sp in ax_.spines.values():
                sp.set_color(COL[i] if L.ok[j, i] else LOST)
        m = (L.x[s] > x0) & (L.x[s] < x1); c = f"{(hw - np.abs(L.y[s][m])).min():4.2f} m" if m.any() else "  –   "
        tx.set_text(f"all views {100 * L.al[s].mean():5.1f}%   closest to a wall {c}   min. separation {L.sep[s].min():4.2f} m")
    render(fig, draw, list(range(n + 1)) + [n] * 60, "08")


def results():
    d = J("results", "M1.json")["data"]["main"]; ok = lambda k: int((np.array(d[k]["vis"]) >= 99.999).sum())
    P = [("rigid", "rigidP", "Rigid, nose-first"), ("scale", "scaleP", "Constant scale, nose-first"), ("planar", "prop", "Predictive filter, nose-first"), ("yaw", "yawP", "Rigid, free yaw"),
         ("lfyaw", "lfyawP", "Leader–follower CBF, yaw frame")]

    def bars(fig):
        ax = fig.add_axes([0.33, 0.27, 0.55, 0.5]); ax.set_facecolor(BG)
        for q, (f, p, _) in enumerate(P):
            u, v = ok(f), ok(p); print(f, u, p, v); ax.plot([u, v], [-q, -q], color=SEC, lw=2, zorder=1)
            ax.plot(u, -q, "o", color=GREY, ms=16, label="fixed height" if q == 0 else None); ax.plot(v, -q, "o", color=BLUE, ms=16, label="proposed height law" if q == 0 else None)
            ax.text(u - 2.4, -q, u, ha="right", va="center", fontsize=18); ax.text(v + 2.4, -q, v, ha="left", va="center", fontsize=18)
        ax.plot(ok("lf"), -5, "s", color=ORANGE, ms=15, label="own vertical control"); ax.text(ok("lf") + 2.4, -5, ok("lf"), va="center", fontsize=18)
        ax.set_yticks([-q for q in range(6)], [t for *_, t in P] + ["Leader–follower CBF, body frame"], fontsize=17); ax.tick_params(axis="y", length=0); ax.set_ylim(-5.6, 0.6); ax.set_xlim(20, 110)
        ax.set_xlabel("flights in which no camera lost the target, out of 100", fontsize=16); fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="center", bbox_to_anchor=(0.5, 0.82), fontsize=16, frameon=False)
    mv = lambda k: np.median(d[k]["max_v"]); sep = lambda k: min(d[k]["hsep"])
    card("09", [(0.5, 0.91, "One hundred random flights with noise and wind", dict(fontsize=32, **B)),
                (0.5, 0.11, f"The leader–follower method in the body frame also succeeds in all flights.\nIts median largest vertical angle is {mv('lf'):.1f}°, against {mv('yawP'):.1f}° for free yaw with the law.\n"
                 f"With the filter, the separation layer raises the smallest distance between vehicles from {sep('prop_nolayer'):.2f} m to {sep('prop'):.2f} m.\n"
                 "Fast simulator with the attitude response and drag identified in Webots.", dict(fontsize=16, color="#333"))], 14, bars)
    rows = [["Method", "wind (m/s)"] + [f"{v} m/s" for v in ("0.8", "1.6", "2.4", "3.2")] + ["largest vertical angle"]]
    for m, t in (("yaw", "Free yaw, fixed height"), ("yawP", "Free yaw, proposed height"), ("lf", "Leader–follower CBF, body frame"), ("planar", "Filter, nose-first, fixed height"), ("prop", "Filter, nose-first, proposed height")):
        for w in (0, 4):
            q = [J("logs", f"scn_R_V{l}W{w}_{m}.json") for l in (1, 2, 3, 4)]; rows.append([t, str(w)] + [f"{x['vis_all']:.1f} %" for x in q] + [f"{max(x['max_v'] for x in q):.1f}°"]); print(rows[-1])
    card("10", [(0.5, 0.93, "Webots flights on the ellipse: time with the target in all views", dict(fontsize=32, **B)),
                (0.5, 0.06, "Columns: peak speed of the target. Vertical image limit: ±18°.", dict(fontsize=17, color="#333"))], 13,
         table(rows, (0.32, 0.11, 0.11, 0.11, 0.11, 0.11, 0.18), 17, 2.75, [0.05, 0.12, 0.9, 0.75], (3, 4)))
    card("11", [(0.5, 0.86, "What this video does not show", dict(fontsize=32, **B)),
                (0.5, 0.52, "All results come from simulation. Flight tests remain to be done.\n\n"
                 "The target position is a noisy estimate sent by radio; it is not measured from the images.\n\n"
                 "The leader–follower method was reimplemented from its paper, with adaptations.\n\n"
                 "The motor torque limit of the Webots drone model was raised 20 times, for all drones and methods,\nbecause its rotors respond much more slowly than real ones.\n\n"
                 "The separation layer reduces the risk of collision, but it does not guarantee its absence.", dict(fontsize=21))], 12)


ap = argparse.ArgumentParser(); ap.add_argument("part"); ap.add_argument("frames"); ap.add_argument("out"); ap.add_argument("--only", type=int); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dict(intro=intro, tilt=tilt, height=height, lf=lf, filter=filt, layer=layer, spath=spath, corridor=corridor, results=results)[a.part]()

"""Figuras y tablas del artículo (paper/figures, paper/tables)."""
import json, math, os, sys
from math import comb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Wedge

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
sys.path[:0] = [os.path.join(R, "controllers")]
FIG, TAB = os.path.join(R, "paper", "figures"), os.path.join(R, "paper", "tables")
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]        # orden fijo de la paleta validada
INK, SEC, LIM = "#191919", "#666666", "#ec4647"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "axes.edgecolor": SEC, "xtick.color": SEC, "ytick.color": SEC, "axes.labelcolor": INK, "legend.frameon": False, "pdf.fonttype": 42})
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
RAD = math.pi / 180; TH0 = np.radians([-108, -36, 36, 108, 180])
J = lambda *p: json.load(open(os.path.join(R, *p)))
N = 5


def save(fig, n):
    fig.savefig(os.path.join(FIG, n + ".pdf"), bbox_inches="tight", pad_inches=0.02); fig.savefig(os.path.join(FIG, n + ".png"), dpi=130, bbox_inches="tight"); plt.close(fig)


def load(n):
    a = np.genfromtxt(os.path.join(R, "logs", f"scn_{n}.csv"), delimiter=",", names=True); a = a[a["tp"] >= 0]
    g = lambda c: np.stack([a[f"{c}{i + 1}"] for i in range(N)], 1)
    return dict(tp=a["tp"], xt=a["xt"], yt=a["yt"], zt=a["zt"], **{k: g(k) for k in ("x", "y", "z", "yaw", "d", "h", "v")})


def geometry():
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(width_ratios=[1, 1.35]))
    a = ax[0]; a.set_aspect("equal"); a.axis("off"); ps = math.radians(90)
    P = np.c_[5 * np.cos(ps + TH0), 5 * np.sin(ps + TH0)]
    a.plot(*P[[0, 1, 2, 3, 4, 0]].T, color=SEC, lw=0.8)
    for i, p in enumerate(P):
        c = math.degrees(math.atan2(-p[1], -p[0])); a.add_patch(Wedge(p, 4.2, c - 30, c + 30, color=C[i], alpha=0.25, lw=0))
        a.annotate("", p + [0, 1.7], p, arrowprops=dict(arrowstyle="->", lw=1, color=INK)); a.plot(*p, "o", color=C[i], ms=6)
        q = p * 1.2; a.text(q[0], q[1] - (0.5 if i else 0), str(i + 1), ha="center", va="center")
    a.plot(0, 0, "*", color="#7a0000", ms=11); a.annotate("", (0, 1.9), (0, 0), arrowprops=dict(arrowstyle="->", lw=1.3, color="#7a0000"))
    a.text(0.3, 1.5, r"$\phi_t$"); a.plot([0, P[3][0]], [0, P[3][1]], ":", color=SEC, lw=0.8); a.text(-2.6, -1.25, r"$d_i$"); a.set_xlim(-6.6, 6.6); a.set_ylim(-6.2, 6.4)
    a.set_title("(a) top view", fontsize=8)
    a = ax[1]; a.set_aspect("equal"); a.axis("off"); a.set_title("(b) side view, plane of drone and target", fontsize=8)
    q, t = np.array([0, 2.0]), np.array([5.2, 0]); s = math.radians(10)
    a.plot(*t, "*", color="#7a0000", ms=12); a.text(5.45, -0.1, "target")
    body = np.array([math.cos(s), -math.sin(s)]); n = np.array([math.sin(s), math.cos(s)])
    a.plot(*np.c_[q - 0.7 * body, q + 0.7 * body], color=INK, lw=3); a.annotate("", q + 1.5 * n, q, arrowprops=dict(arrowstyle="->", lw=1.2, color=C[0]))
    a.text(*(q + 1.55 * n + [0.1, 0]), r"$\mathbf{b}_3\parallel(\boldsymbol{\tau},1)$", color=INK)
    a.plot([0, 0], [2, 3.5], "--", color=SEC, lw=0.7); a.text(-0.08, 3.3, "vertical", ha="right", color=SEC, fontsize=7)
    ax0 = math.degrees(-s) - 20; a.add_patch(Wedge(q, 4.6, ax0 - 18, ax0 + 18, color=C[0], alpha=0.13, lw=0))
    a.plot(*np.c_[q, q + 4.6 * np.array([math.cos(ax0 * RAD), math.sin(ax0 * RAD)])], "-.", color=C[0], lw=0.9)
    a.text(2.5, -0.65, "optical axis", fontsize=7, color=INK, rotation=-29)
    a.plot([0, 5.2], [2, 2], "--", color=SEC, lw=0.7); a.plot(*np.c_[q, t], color="#7a0000", lw=0.9)
    a.add_patch(Arc(q, 4.4, 4.4, theta1=-21, theta2=0, color=INK, lw=0.8)); a.text(2.3, 1.5, r"$\alpha_i$")
    a.annotate("", (5.2, 0.12), (5.2, 2), arrowprops=dict(arrowstyle="<->", lw=0.7, color=INK)); a.text(5.3, 1.0, r"$\Delta z_i$")
    a.annotate("", (0, -1.35), (5.2, -1.35), arrowprops=dict(arrowstyle="<->", lw=0.7, color=INK)); a.text(2.6, -1.75, r"$d_i$"); a.set_xlim(-1.3, 7); a.set_ylim(-2, 4)
    save(fig, "fig_geometry")


def window():
    """Ventana de distancias con altura fija y ley de altura."""
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.35)); a = ax[0]
    v = np.linspace(0.3, 3.6, 200); dz, k, c, g = 5 * math.tan(20 * RAD), 0.156, 0.5, 9.81; dmax = math.sin(25 * RAD) / k
    a.axhspan(0, dmax, color=C[2], alpha=0.12, lw=0); a.axhline(dmax, color=C[2], lw=1.6); a.text(3.6, dmax - 0.12, r"$d_{\max}$: horizontal FOV, $\bar\kappa=0.156$ m$^{-1}$", ha="right", va="top", fontsize=7)
    for w, col in ((0, C[0]), (4, C[1])):
        t = np.arctan(np.hypot(c * (v + w), v * v * 0.0) / g); y = dz / np.tan(38 * RAD - t); a.plot(v, y, color=col, lw=1.6); a.text(1.2, np.interp(1.9, v, y) + 0.32, rf"$d_{{\min}}$, wind {w} m/s", fontsize=7)
    a.set_ylim(1.5, 6); a.set_xlabel("target speed (m/s)"); a.set_ylabel("distance $d$ (m)"); a.set_title("(a) fixed height: admissible distances", fontsize=8)
    a = ax[1]; s = np.linspace(-0.35, 0.35, 200)
    for dep, col in ((0, C[0]), (20, C[1]), (30, C[2])):
        y = np.tan(np.arctan(s) + math.sin(dep * RAD) * 0 + dep * RAD); a.plot(s, y, color=col, lw=1.6); a.text(0.355, y[-1], rf"$\alpha_0={dep}^\circ$", va="center", fontsize=7)
    a.axvline(0, color=SEC, lw=0.5); a.set_xlabel(r"tilt towards the target $s_i=\mathbf{e}_i\cdot\boldsymbol{\tau}_i$"); a.set_ylabel(r"$\Delta z_i^\star/d_i$"); a.set_title("(b) height that cancels the tilt", fontsize=8)
    fig.tight_layout(); save(fig, "fig_window")


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return 100 * (c - h), 100 * (c + h)


def mcnemar(a, b):
    n1, n2 = int((a & ~b).sum()), int((~a & b).sum()); n = n1 + n2
    return n1, n2, min(1.0, 2 * sum(comb(n, i) for i in range(min(n1, n2) + 1)) / 2 ** n) if n else 1.0


OK = lambda r: np.array(r["vis"]) >= 99.999
PAIRS = (("rigid", "rigidP", "Rigid, nose-first"), ("scale", "scaleP", "Constant scale, nose-first"), ("planar", "prop", "Predictive filter, nose-first"),
         ("yaw", "yawP", "Rigid, free yaw"), ("lfyaw", "lfyawP", "Leader--follower CBF, yaw frame"))
GREY = "#8a94a0"


def random_flights():
    """Estudio M1: cada política horizontal con altura fija y con la altura propuesta."""
    D = J("results", "M1.json"); d = D["data"]["main"]; ok = {k: OK(v) for k, v in d.items()}
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.5), gridspec_kw=dict(width_ratios=[1.35, 1])); a = ax[0]; rows = []
    def row(k, t, h, ref):
        n = int(ok[k].sum()); lo, hi = wilson(n, 100); md = lambda c: np.median(d[k][c]); p = ""
        if ref:
            n1, n2, p = mcnemar(ok[k], ok[ref]); print(k, ref, n1, n2, p); p = "$<10^{-3}$" if p < 1e-3 else f"{p:.3f}"
        rows.append(f"{t} & {h} & {n} ({lo:.0f}--{hi:.0f}) & {np.mean(d[k]['vis']):.1f} & {md('max_h'):.1f} & {md('max_v'):.1f} & {md('dev'):.2f} & {min(d[k]['hsep']):.2f} & {md('side'):.0f} & {p or '--'}\\\\")
        return n, lo, hi
    for q, (f, p, t) in enumerate(PAIRS):
        r = [row(f, t, "fixed", None), row(p, "", "proposed", f)]
        a.plot([r[0][0], r[1][0]], [-q, -q], color=SEC, lw=0.8, zorder=1)
        for (n, lo, hi), c, dy in zip(r, (GREY, C[0]), (0.13, -0.13)):
            a.plot([lo, hi], [-q + dy] * 2, color=c, lw=0.9); a.plot(n, -q + dy, "o", color=c, ms=6, label={GREY: "fixed height", C[0]: "proposed height law"}[c] if q == 0 else None)
            a.text(lo - 1.5 if dy > 0 else max(hi, n + 1.5) + 1.5, -q + dy, str(n), ha="right" if dy > 0 else "left", va="center", fontsize=7)
    n, lo, hi = row("lf", "Leader--follower CBF, body frame", "own", "yawP"); q = len(PAIRS)
    a.plot([lo, hi], [-q, -q], color=C[1], lw=0.9); a.plot(n, -q, "s", color=C[1], ms=6, label="own vertical control"); a.text(n + 3, -q, str(n), ha="left", va="center", fontsize=7)
    a.set_yticks([-q for q in range(6)], [t.replace("--", "–") for _, _, t in PAIRS] + ["Leader–follower CBF, body frame"], fontsize=7); a.tick_params(axis="y", length=0, colors=INK); a.set_ylim(-5.7, 0.7)
    a.set_xlim(8, 114); a.set_xlabel("successful flights out of 100"); a.set_title("(a) random flights", fontsize=8); a.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    open(os.path.join(TAB, "tab_m1.tex"), "w").write("\n".join(rows))
    M = J("results", "M4.json")["data"]; a = ax[1]; g = (0.5, 1, 1.5, 2, 3)
    for k, l, c, m in (("lfyawP", "yaw frame + proposed", C[0], "o"), ("lf", "body frame, own", C[1], "s")):
        y = [100 * OK(M[f"gain_{x}"][k]).mean() for x in g]; print("gain", k, y); a.plot(g, y, m + "-", color=c, lw=1.6, ms=5, label=l)
    a.set_ylim(-4, 105); a.set_xlabel("scale of the outer-loop gains"); a.set_ylabel("successful flights (%)"); a.set_title("(b) leader–follower CBF, 30 flights per point", fontsize=8); a.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.25))
    fig.tight_layout(); save(fig, "fig_policies")
    for k in ("noise_0", "noise_1", "noise_2", "noise_4"):
        print(k, {q: round(100 * OK(v).mean()) for q, v in M[k].items()})
    for k in ("prop", "yawP"):
        n1, n2, p = mcnemar(ok[k], ok[k + "_nolayer"]); h = lambda q: np.sort(d[q]["hsep"])[:4].round(2)
        print("capa", k, ok[k].sum(), ok[k + "_nolayer"].sum(), p, "hsep con", h(k), "sin", h(k + "_nolayer"), "activa %", np.mean(d[k]["layer"]).round(3))
    print("prop fallos: solo h", int((~ok["prop"] & (np.array(d["prop"]["vis_v"]) >= 99.999)).sum()), "con v", int((np.array(d["prop"]["vis_v"]) < 99.999).sum()))


def sweeps():
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("b", ["#f3f7fc", "#257de0", "#0b3d78"]); M = J("results", "M2.json")["data"]; W = (0, 2, 4, 6, 8)
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.8), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.4]))
    for a, k, t in ((ax[0], "yaw", "(a) free yaw,\nfixed height"), (ax[1], "yawP", "(b) free yaw,\nproposed height"), (ax[2], "lf", "(c) leader–follower\nCBF, body frame")):
        Z = np.array([[100 * OK(M[f"{l}_{w}"][k]).mean() for l in (1, 2, 3, 4)] for w in W]); print(k, Z.round().tolist())
        a.imshow(Z, cmap=cm, vmin=0, vmax=100, origin="lower", aspect="auto")
        for i in range(len(W)):
            for j in range(4):
                a.text(j, i, f"{Z[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if Z[i, j] > 45 else INK)
        a.set_xticks(range(4), ["0.65", "1.3", "1.95", "2.6"], fontsize=6.5); a.set_yticks(range(len(W)), W); a.set_xlabel("target speed (m/s)"); a.set_title(t, fontsize=7.5); a.tick_params(length=0)
    ax[0].set_ylabel("mean wind (m/s)")
    for k in ("planar", "prop"):
        print(k, [[round(100 * OK(M[f"{l}_{w}"][k]).mean()) for l in (1, 2, 3, 4)] for w in W])
    M = J("results", "M3.json")["data"]; a = ax[3]; al = [6, 9, 12, 15, 18, 23.4]
    for k, c, l, m in (("yaw", GREY, "free yaw, fixed height", "^"), ("yawP", C[0], "free yaw, proposed height", "o"), ("lf", C[1], "leader–follower CBF", "s")):
        Y = np.array([[100 * OK(M[f"{dep}_{q}"][k]).mean() for q in al] for dep in (0, 10, 20, 30)]); print(k, Y.round().tolist())
        a.fill_between(al, Y.min(0), Y.max(0), color=c, alpha=0.18, lw=0); a.plot(al, Y.mean(0), m + "-", color=c, lw=1.6, ms=4, label=l)
    a.set_xlabel("vertical half-angle (deg)"); a.set_ylabel("successful flights (%)"); a.set_ylim(0, 105); a.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.36)); a.set_title("(d) image height", fontsize=7.5)
    fig.tight_layout(w_pad=0.5); save(fig, "fig_sweeps")


def webots():
    """Vuelos de Webots con ruido y capa: serie temporal, tabla de la elipse y trayectorias aleatorias."""
    S = (("R_V3W4_yaw", "Free yaw, fixed height"), ("R_V3W4_yawP", "Free yaw, proposed height"), ("R_V3W4_lf", "Leader–follower CBF"))
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 3.0), sharex=True, sharey="row")
    for c, (n, t) in enumerate(S):
        L = load(n); ax[0, c].set_title(t, fontsize=8); a = ax[0, c]; a.axhspan(-18, 18, color=C[2], alpha=0.08, lw=0)
        for q in (-18, 18):
            a.axhline(q, color=LIM, lw=0.8, ls="--")
        for i in range(N):
            a.plot(L["tp"], L["v"][:, i], color=C[i], lw=0.8, label=f"drone {i + 1}"); ax[1, c].plot(L["tp"], L["z"][:, i] - L["zt"], color=C[i], lw=0.8)
        ax[1, c].set_xlabel("time (s)")
    ax[0, 0].set_ylabel("vertical angle (deg)"); ax[1, 0].set_ylabel("height above target (m)")
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.05), fontsize=7); fig.tight_layout(); save(fig, "fig_series")
    q = lambda n: J("logs", f"scn_{n}.json"); rows = []
    for m, t in (("yaw", "Free yaw, fixed height"), ("yawP", "Free yaw, proposed height"), ("lf", "Leader--follower CBF, body frame"), ("planar", "Filter, nose-first, fixed height"), ("prop", "Filter, nose-first, proposed height")):
        for w in (0, 4):
            rows.append((t if w == 0 else "") + f" & {w}" + "".join(f" & {q(f'R_V{l}W{w}_{m}')['vis_all']:.1f}" for l in (1, 2, 3, 4)) + "".join(f" & {q(f'R_V{l}W{w}_{m}')['max_v']:.1f}" for l in (1, 2, 3, 4)) + "\\\\")
    open(os.path.join(TAB, "tab_webots.tex"), "w").write("\n".join(rows)); print("\n".join(rows))
    for m in ("rigid", "rigidP", "lfyawP"):
        print(m, [(w, q(f"R_V3W{w}_{m}")["vis_all"], q(f"R_V3W{w}_{m}")["max_v"], q(f"R_V3W{w}_{m}")["max_h"]) for w in (0, 4)])
    M1 = J("results", "M1.json"); mt = M1["meta"]; d = M1["data"]["main"]; I = list(range(10)) + [85, 95]; rows = []
    for m in ("yaw", "yawP", "lf", "prop"):
        W = [q(f"R_M{j}_{m}") for j in I]; S_ = [d[m]["vis"][j] for j in I]
        print(m, "webots", [round(x["vis_all"], 1) for x in W], "rápido", [round(x, 1) for x in S_], "éxitos", sum(x["vis_all"] >= 99.999 for x in W), sum(x >= 99.999 for x in S_), "hsep", min(x["min_hsep"] for x in W))
    for j in (85, 95):
        print(j, {m: (q(f"R_M{j}_{m}")["min_hsep"], q(f"R_M{j}_{m}")["vis_all"], q(f"R_M{j}_{m}")["max_tilt"]) for m in ("prop", "prop_nolayer")}, "rápido", d["prop"]["hsep"][j], d["prop_nolayer"]["hsep"][j])
    for n in ("R_S_prop", "R_S_yawP", "R_C_prop"):
        print(n, {k: v for k, v in q(n).items() if k in ("vis_all", "max_h", "max_v", "mean_dev", "d_range", "min_hsep", "min_wall")})


def separation():
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.1))
    for a, j in zip(ax, (85, 95)):
        for n, c, l in ((f"R_M{j}_prop_nolayer", GREY, "without layer"), (f"R_M{j}_prop", C[0], "with layer")):
            L = load(n); X = np.c_[L["x"], L["xt"]]; Y = np.c_[L["y"], L["yt"]]
            D = np.hypot(X[:, :, None] - X[:, None], Y[:, :, None] - Y[:, None]) + 1e9 * np.eye(N + 1); a.plot(L["tp"], D.min((1, 2)), color=c, lw=1.4, label=l)
        a.axhline(1.5, color=LIM, lw=0.8, ls="--"); a.text(0.5, 1.55, "$d_s$", color=INK, fontsize=7, va="bottom"); a.set_ylim(0, 7); a.set_xlabel("time (s)"); a.set_title(f"({'ab'[j > 90]}) random path {j}", fontsize=8)
    ax[0].set_ylabel("smallest horizontal\nseparation (m)"); ax[0].legend(fontsize=7, loc="upper left", ncol=2); fig.tight_layout(); save(fig, "fig_separation")


def paths():
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.2), gridspec_kw=dict(width_ratios=[1, 2.4]))
    for a, n, t, xs in ((ax[0], "R_S_prop", "(a) S-shaped path", None), (ax[1], "R_C_prop", "(b) corridor 5.2 m wide", (-30, -15, 0, 15, 27))):
        L = load(n); a.set_aspect("equal"); a.axis("off"); a.set_title(t, fontsize=8)
        for i in range(N):
            a.plot(L["x"][:, i], L["y"][:, i], color=C[i], lw=0.8)
        a.plot(L["xt"], L["yt"], color="#7a0000", lw=1.3)
        for j in (range(0, len(L["tp"]), 300) if xs is None else [int(np.argmin(np.abs(L["xt"] - x))) for x in xs]):
            a.plot(L["x"][j, [0, 1, 2, 3, 4, 0]], L["y"][j, [0, 1, 2, 3, 4, 0]], color=SEC, lw=0.6)
        if xs:
            x0, x1, w = J("scenarios", n + ".json")["corridor"]
            for sg in (1, -1):
                a.plot([x0, x0, x1, x1], [sg * 6.3, sg * w, sg * w, sg * 6.3], color=INK, lw=1.8)
            a.set_xlim(-40, 33); a.set_ylim(-6.5, 6.5)
    fig.tight_layout(); save(fig, "fig_paths")


if __name__ == "__main__":
    F = dict(geometry=geometry, window=window, random=random_flights, sweeps=sweeps, webots=webots, separation=separation, paths=paths)
    for f in sys.argv[1:] or F:
        F[f]()

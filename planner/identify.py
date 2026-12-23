"""Ajusta los lazos de actitud y guiñada del simulador rápido con registros de Webots a 125 Hz.
  ATTLOG=<ruta> ./run_scn.sh V3W4_P ; python planner/identify.py <ruta>_1.csv ..."""
import sys

import numpy as np

A = [np.loadtxt(f, delimiter=",") for f in sys.argv[1:]]


def fit(cols, wns, zs, rate=None):
    best = None
    for wn in wns:
        for z in zs:
            e = n = 0
            for a in A:
                a = a[a[:, 0] > 25]; dt = np.diff(a[:, 0]).mean()
                for u, y in cols:
                    r, m = np.unwrap(a[:, u]), np.unwrap(a[:, y]); m = m + 2 * np.pi * np.round((r[0] - m[0]) / 2 / np.pi)
                    x, v = m[0], 0.0; o = np.empty(len(r))
                    for k in range(len(r)):
                        ff = 2 * z * wn * a[k, rate] if rate else 0.0
                        v += (wn * wn * (r[k] - x) - 2 * z * wn * v + ff) * dt; x += v * dt; o[k] = x
                    q = o - m; q -= q.mean(); e += (q ** 2).sum(); n += len(q); v0 = (m - m.mean()).std()
            e = np.degrees(np.sqrt(e / n))
            if best is None or e < best[0]:
                best = (e, wn, z, np.degrees(v0))
    return best


print("actitud: RMS %.3f deg, wn %.1f rad/s, zeta %.2f (desv. de la señal %.2f deg)" % fit([(1, 2), (3, 4)], np.arange(3, 26, 1.0), np.arange(0.4, 1.9, 0.1)))
print("guiñada: RMS %.3f deg, wn %.1f rad/s, zeta %.2f (%.1f deg)" % fit([(5, 6)], np.arange(0.5, 8, 0.5), np.arange(0.4, 2.5, 0.2), 7))

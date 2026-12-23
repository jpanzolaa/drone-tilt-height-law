"""Capa de separación sobre posiciones medidas (certificados de barrera de Wang, Ames y Egerstedt, T-RO 2017).

Corrige la aceleración horizontal ordenada de cada dron lo mínimo necesario para que la distancia
horizontal a los demás no baje de ds. Entre seguidores, cada uno asume la mitad; frente al
objetivo, que no coopera, el seguidor asume todo. Formas (K,N,2). Vale para cualquier guiado."""
import numpy as np


class SeparationLayer:
    def __init__(self, ds=1.5, ab=2.0, gamma=2.0, bmax=5.0):
        self.ds, self.ab, self.gamma, self.bmax = ds, ab, gamma, bmax

    def bound(self, dp, dv, alpha):
        """Cota inferior de n . (aceleración relativa) y normal n."""
        rho = np.maximum(np.linalg.norm(dp, axis=-1), 1e-3); n = dp / rho[..., None]
        rd = (n * dv).sum(-1); gap = rho - self.ds
        s = np.sqrt(2 * alpha * np.maximum(gap, 0.05))
        h = np.where(gap > 0, s, gap * self.gamma) + rd
        tang = np.maximum((dv ** 2).sum(-1) - rd ** 2, 0) / rho
        b = -self.gamma * h - np.where(gap > 0, alpha * rd / s, 0) - tang
        return n, np.minimum(b, self.bmax)

    def __call__(self, a, ff, P, V, pt, vt, at, amax):
        """a: fuerza específica ordenada; ff: la parte que solo equilibra arrastre y viento."""
        N = P.shape[1]
        nt, bt = self.bound(P - pt[:, None], V - vt[:, None], self.ab)
        A, B = [nt], [bt + (nt * at[:, None]).sum(-1) + (nt * ff).sum(-1)]
        for s in range(1, N):
            n, b = self.bound(P - np.roll(P, s, 1), V - np.roll(V, s, 1), 2 * self.ab)
            A.append(n); B.append(b / 2 + (n * ff).sum(-1))
        x = a.copy(); act = np.zeros(a.shape[:2], bool)
        for _ in range(12):
            for n, b in zip(A, B):
                g = b - (n * x).sum(-1); act |= g > 1e-6
                x = x + np.maximum(g, 0)[..., None] * n
            m = np.linalg.norm(x, axis=-1, keepdims=True); x = x * np.minimum(1, amax / np.maximum(m, 1e-9))
        self.active = act
        return np.where(act[..., None], x, a)

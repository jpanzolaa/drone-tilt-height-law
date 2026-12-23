"""Método aéreo de comparación: formación líder-seguidor 3D con filtro CBF-QP del campo visual.

Reimplementación de I. R. Santjoko, R. R. Suganda, M. Pan y B. Hu, "Distributed 3D Leader-Follower
Formation Control with Field-of-View Safety via Control Barrier Functions", arXiv:2605.17533 (2026):
control nominal en coordenadas esféricas (ec. 10) y QP de mínima desviación con las caras del
tronco de visión (ecs. 13-16) con holguras. La cinemática supone vuelo casi estacionario (ec. 18).
Adaptaciones: cámara montada con acimut `mount` y depresión dep0 (en el original mira al frente),
rumbo relativo deseado = el del vértice nominal, y líder con velocidad (vt, 0, 0) y giro wt.
attitude: 'full' mide q en los ejes reales del cuerpo (ec. 5); 'yaw' usa el marco solo de guiñada."""
import math

import numpy as np

from enclosing3d import RAD, body_axes, wrap


class LeaderFollowerCBF:
    def __init__(self, th0, d0, beta, alpha, dep0, margin=5 * RAD, K=(0.8, 0.8, 0.8, 0.8), gamma=2.0, near=1.6, far=12.0,
                 attitude="full", dmax=20.0):
        self.th0 = np.asarray(th0, float); self.mount = wrap(self.th0 + math.pi); self.att = attitude
        self.L, self.dep = d0 / math.cos(dep0), dep0
        self.K, self.gamma, self.dmax = K, gamma, dmax
        tb, ta = math.tan(beta - margin), math.tan(alpha - min(margin, alpha / 3))
        c, s = math.cos(dep0), math.sin(dep0)
        X, Z = np.array([c, 0, -s]), np.array([s, 0, c]); Y = np.array([0, 1.0, 0])     # ejes de la cámara en el marco de guiñada
        self.n = np.stack([X, -X, tb * X + Y, tb * X - Y, ta * X + Z, ta * X - Z])        # caras del tronco (6,3)
        self.n0 = np.array([-near, far, 0, 0, 0, 0])

    def step(self, u, psi, tau, phit, vt, wt):
        """u: vector dron -> objetivo en el mundo (K,N,3). Devuelve velocidad (mundo) y giro ordenados."""
        cam = psi + self.mount
        if self.att == "full":
            B = body_axes(psi, tau); b = np.stack([(u * q).sum(-1) for q in B], -1)
            c, s = np.cos(self.mount), np.sin(self.mount)
        else:
            b, c, s = u, np.cos(cam), np.sin(cam)
        q = np.stack([c * b[..., 0] + s * b[..., 1], -s * b[..., 0] + c * b[..., 1], b[..., 2]], -1)
        x, y, z = np.moveaxis(q, -1, 0); r = np.hypot(x, y); L = np.linalg.norm(q, axis=-1)
        al, be = np.arctan2(y, x), np.arctan2(z, r); ga = wrap(phit - cam - al)
        k = self.K; dL, dal, dbe, dga = -k[0] * (L - self.L), -k[1] * al, -k[2] * wrap(be + self.dep), -k[3] * wrap(ga + self.mount)
        ca, sa, cb, sb = np.cos(al), np.sin(al), np.cos(be), np.sin(be)
        qd = np.stack([dL * cb * ca - L * sb * dbe * ca - L * cb * sa * dal, dL * cb * sa - L * sb * dbe * sa + L * cb * ca * dal,
                       dL * sb + L * cb * dbe], -1)
        w = wt - dal - dga
        h = phit - cam; vl = np.stack([np.cos(h) * vt, np.sin(h) * vt, np.zeros_like(h)], -1)
        v = -qd + vl + w[..., None] * np.stack([y, -x, 0 * x], -1)
        U = np.concatenate([v, w[..., None]], -1)
        # QP: min |U - Unom|^2,  n.(-v + vl + w (y,-x,0)) >= -gamma h ; ascenso dual por coordenadas
        n = self.n; A = np.stack([np.stack([np.broadcast_to(-m[0], x.shape), np.broadcast_to(-m[1], x.shape), np.broadcast_to(-m[2], x.shape),
                                            m[0] * y - m[1] * x], -1) for m in n], -2)
        b0 = -self.gamma * (np.einsum("ij,...j->...i", n, q) + self.n0) - np.einsum("ij,...j->...i", n, vl)
        lam = np.zeros(b0.shape); nn = (A ** 2).sum(-1); X = U.copy()
        for _ in range(25):
            for i in range(6):
                g = np.clip(lam[..., i] + (b0[..., i] - (A[..., i, :] * X).sum(-1)) / nn[..., i], 0, self.dmax) - lam[..., i]
                lam[..., i] += g; X = X + g[..., None] * A[..., i, :]
        self.active = (lam > 1e-6).any(-1)
        c, s = np.cos(cam), np.sin(cam)
        V = np.stack([c * X[..., 0] - s * X[..., 1], s * X[..., 0] + c * X[..., 1], X[..., 2]], -1)
        return V, X[..., 3]

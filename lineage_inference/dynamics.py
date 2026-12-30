"""Canonical per-frame mask index container and unit-integral transition log-densities (pure NumPy/SciPy)."""
from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial import cKDTree

NEIGHBORS = 4
STEPS = 4
QUAD = 4
LOG2PI = math.log(2.0 * math.pi)
JITTER = 1e-6


def as_np64(x) -> np.ndarray:
    """Convert NumPy array or PyTorch tensor seamlessly to contiguous float64 ndarray."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


class Movie:
    """Canonical flattened mask-slot container for Stage 2 inference and unsupervised miss-rate estimation."""

    def __init__(self, obs: dict):
        fs = obs["frames"]
        self.T = len(fs)
        self.count = np.asarray([int(q["K"]) for q in fs], dtype=np.int64)
        self.ptr = np.r_[0, self.count.cumsum()]
        self.n = int(self.ptr[-1])
        self.times = np.repeat(np.arange(self.T), self.count)
        self.parts = np.arange(self.n) - self.ptr[self.times]

        def collect(name: str, dim: int) -> np.ndarray:
            if self.n == 0:
                return np.zeros((0, dim), dtype=np.float64)
            return np.concatenate([np.asarray(f[name], float).reshape(-1, dim) for f in fs])

        self.pos = collect("x_pos", 2)
        self.x = np.c_[self.pos, collect("u_morph", 4)]
        self.q = collect("q_orient", 2)
        self.area = collect("areas", 1).ravel()
        self.shift = math.log(2.0) / float(obs["std_log_area"])
        x0, x1, y0, y1 = obs["fov_bounds"]
        self.field = float((x1 - x0) * (y1 - y0))
        self.border = np.minimum(self.pos - [x0, y0], [x1, y1] - self.pos).min(1) if self.n else np.zeros((0,))
        self.xy_px = collect("xy_px", 2)
        self.obs_per_px = 1.0 / float(obs["xy_scale"])
        self.pixel = 1.0 / float(obs["r0_px"])
        self.trees = [cKDTree(self.pos[l:r]) if r > l else None for l, r in zip(self.ptr, self.ptr[1:])]
        self.nn = self.edges(1)

        first = self.nearest(1)
        second = self.nearest(2)
        total = missed = 0
        for t in range(self.T - 2):
            i = np.arange(self.ptr[t], self.ptr[t + 1])
            if not len(i) or not self.count[t + 2]:
                continue
            j = second[i]
            back = self.trees[t].query(self.pos[j])[1] + self.ptr[t]
            mutual = back == i
            total += int(mutual.sum())
            missed += int((mutual & ((first[i] < 0) | (first[first[i]] != j))).sum())
        self.miss = float((missed + 0.5) / (total + 1.0))
        self.spatial_bg = self.count[self.times] / max(self.field, 1e-8) if self.n else np.zeros((0,))
        self.digest = hashlib.sha256(np.ascontiguousarray(self.pos).tobytes()).hexdigest()[:16]

    def nearest(self, dt: int) -> np.ndarray:
        out = np.full(self.n, -1, dtype=np.int64)
        for t in range(self.T - dt):
            l, r = self.ptr[t : t + 2]
            if r > l and self.count[t + dt]:
                out[l:r] = self.ptr[t + dt] + self.trees[t + dt].query(self.pos[l:r])[1]
        return out

    def edges(self, dt: int) -> np.ndarray:
        out = np.full((self.n, NEIGHBORS), -1, dtype=np.int64)
        for t in range(self.T - dt):
            l, r = self.ptr[t : t + 2]
            k = min(NEIGHBORS, int(self.count[t + dt]))
            if r > l and k:
                q_idx = self.trees[t + dt].query(self.pos[l:r], k=list(range(1, k + 1)))[1]
                out[l:r, :k] = self.ptr[t + dt] + np.asarray(q_idx).reshape(r - l, k)
        return out


def normal(delta, L) -> np.ndarray:
    """Unit-integral multivariate Gaussian log-density with lower Cholesky factor L."""
    d_arr = np.atleast_2d(as_np64(delta))
    L_arr = as_np64(L)
    w = solve_triangular(L_arr, d_arr.T, lower=True).T
    return -0.5 * (np.sum(w * w, axis=1) + d_arr.shape[1] * LOG2PI) - np.sum(np.log(np.diag(L_arr)))


def t5(d2) -> np.ndarray:
    """Standardized 4D Student-t (nu=5) log-density term."""
    d2_arr = as_np64(d2)
    return math.lgamma(4.5) - math.lgamma(2.5) - 2.0 * math.log(3.0 * math.pi) - 4.5 * np.log1p(d2_arr / 3.0)


def transition(z0, z1, params: tuple, robust: bool = False) -> np.ndarray:
    """Single-cell 6D transition log-density (2D Gaussian or Student-t2 spatial + 4D Student-t5 shape)."""
    z0_arr = np.atleast_2d(as_np64(z0))
    z1_arr = np.atleast_2d(as_np64(z1))
    A, b, C = as_np64(params[0]), as_np64(params[1]), as_np64(params[2])
    L = cholesky(0.5 * (C + C.T), lower=True)
    w = solve_triangular(L, (z1_arr - z0_arr @ A.T - b).T, lower=True).T
    d = np.sum(w[:, :2] ** 2, axis=1)
    pos = -2.0 * np.log1p(0.5 * d) if robust else -0.5 * d
    return pos - LOG2PI + t5(np.sum(w[:, 2:] ** 2, axis=1)) - np.sum(np.log(np.diag(L)))

"""Stage 2: Competing split interpretations (D, C, U, F), mask-only external tracker adapter,
and binary MILP with donor capacity, fragment-donor mutual exclusion, and birth-clock propagation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.special import i0e, log_ndtr, logsumexp, ndtr

from .dynamics import LOG2PI, QUAD, STEPS, Movie, as_np64, normal, t5, transition
from .metrics import EvalTree


def student_t5_logpdf(delta, L) -> np.ndarray:
    """Multivariate Student-t (nu=5) log-density with lower Cholesky factor L."""
    d_arr = np.atleast_2d(as_np64(delta))
    L_arr = as_np64(L)
    dim = d_arr.shape[1]
    w = solve_triangular(L_arr, d_arr.T, lower=True).T
    d2 = np.sum(w * w, axis=1)
    c = math.lgamma(0.5 * (5.0 + dim)) - math.lgamma(2.5) - 0.5 * dim * math.log(3.0 * math.pi)
    return c - 0.5 * (5.0 + dim) * np.log1p(d2 / 3.0) - np.sum(np.log(np.diag(L_arr)))


def student_t2_2d_logpdf(delta_pos, L_pos) -> np.ndarray:
    """Bivariate Student-t (nu=2) log-density."""
    d_arr = np.atleast_2d(as_np64(delta_pos))
    L_arr = as_np64(L_pos)
    w = solve_triangular(L_arr, d_arr.T, lower=True).T
    d2 = np.sum(w * w, axis=1)
    return -LOG2PI - 2.0 * np.log1p(0.5 * d2) - np.sum(np.log(np.diag(L_arr)))


def maxwell_shell_2d_logpdf(r_pos, v_shell: float, w_noise: float) -> float:
    """2D Maxwell-Gaussian contact-separation shell log-density."""
    r_arr = as_np64(r_pos).ravel()
    r2 = float(np.dot(r_arr, r_arr))
    s = max(v_shell + w_noise, 1e-12)
    return -LOG2PI - math.log(s) + math.log(max(w_noise / s + v_shell * r2 / (2.0 * s * s), 1e-30)) - r2 / (2.0 * s)


def _bingham_maxwell_2d_nll(
    z_minus_pos: np.ndarray,
    v_cleave: float,
    w_diff: float,
    q_orient_mother: Optional[np.ndarray] = None,
    beta_axis: float = 0.0,
) -> np.ndarray:
    if v_cleave == 0.0:
        return math.log(2.0 * math.pi * w_diff) + (z_minus_pos * z_minus_pos).sum(axis=1) / (2.0 * w_diff)
    dx = z_minus_pos[:, 0]
    dy = z_minus_pos[:, 1]
    rm2 = np.maximum(dx * dx + dy * dy, 0.0)
    v = max(float(v_cleave), 1e-6)
    w = max(float(w_diff), 0.0)
    s2 = v + w
    poly = np.maximum((w / s2) + (v * rm2) / (2.0 * s2 * s2), 1e-12)
    nll_rad = math.log(2.0 * math.pi * s2) - np.log(poly) + rm2 / (2.0 * s2)
    if q_orient_mother is None or abs(float(beta_axis)) < 1e-6:
        return nll_rad
    qx0, qy0 = float(q_orient_mother[0]), float(q_orient_mother[1])
    e0 = math.hypot(qx0, qy0)
    if e0 < 1e-5:
        return nll_rad
    beta_eff = float(beta_axis) * (v / max(s2, 1e-8))
    if abs(beta_eff) < 1e-6:
        return nll_rad
    inv_r2 = 1.0 / np.maximum(rm2, 1e-10)
    dot_q = np.where(rm2 > 1e-10, qx0 * (dx * dx - dy * dy) * inv_r2 + qy0 * (2.0 * dx * dy) * inv_r2, 0.0)
    kap = 0.5 * abs(beta_eff) * e0
    log_i0 = kap + math.log(max(float(i0e(kap)), 1e-30))
    return nll_rad + log_i0 - 0.5 * beta_eff * dot_q


def estimate_post_coalescence_miss(m: Movie) -> float:
    """Unsupervised 1-frame missing-bridge rate after unlabeled 2->1->2 Voronoi merge-splits."""
    first = m.nearest(1)
    second = m.nearest(2)
    rev = np.full(m.n, -1, dtype=np.int64)
    for t in range(m.T - 1):
        l, r = m.ptr[t + 1 : t + 3]
        if r > l and m.count[t]:
            rev[l:r] = m.ptr[t] + m.trees[t].query(m.pos[l:r])[1]

    fwd_in_deg = np.bincount(first[first >= 0], minlength=m.n)
    rev_in_deg = np.bincount(rev[rev >= 0], minlength=m.n)

    mut_2 = np.zeros(m.n, dtype=bool)
    broke_2 = np.zeros(m.n, dtype=bool)
    for t in range(m.T - 2):
        ii = np.arange(m.ptr[t], m.ptr[t + 1])
        if not len(ii) or not m.count[t + 2]:
            continue
        jj = second[ii]
        back = m.trees[t].query(m.pos[jj])[1] + m.ptr[t]
        mut = back == ii
        mut_2[ii] = mut
        broke_2[ii] = mut & ((first[ii] < 0) | (first[first[ii]] != jj))

    a_nn, b_nn = m.nn[:, :2].T
    src = np.arange(m.n)
    splits = np.flatnonzero((rev_in_deg == 2) & (b_nn >= 0) & (rev[a_nn] == src) & (rev[b_nn] == src))

    post_slots = set()
    for u in splits:
        cur = int(u)
        had_merge = False
        for _ in range(STEPS + 1):
            if fwd_in_deg[cur] >= 2:
                had_merge = True
                break
            prev = int(rev[cur])
            if prev < 0 or first[prev] != cur:
                break
            cur = prev
        if not had_merge:
            continue
        for child in (int(a_nn[u]), int(b_nn[u])):
            c = child
            for _ in range(STEPS):
                if c < 0:
                    break
                post_slots.add(c)
                nxt = int(first[c])
                if nxt < 0 or rev[nxt] != c:
                    break
                c = nxt

    if not post_slots:
        return float(m.miss)
    idx = np.fromiter(post_slots, dtype=np.int64)
    total = int(mut_2[idx].sum())
    missed = int(broke_2[idx].sum())
    if total < 4:
        return float(m.miss)
    return float(max(m.miss, (missed + 0.5) / (total + 1.0)))


def _stage1_local_density(model, z_list, x: dict):
    """Sub-frame Gauss-Legendre two-body cleavage log-likelihood from the fitted Stage-1 model."""
    import torch

    powers = model.equal_step_powers(6, 1.0)
    A, a, C = powers[1]
    eye = torch.eye(len(A), dtype=A.dtype)
    Ai = torch.linalg.solve(A + 1e-8 * eye, eye)
    extra = Ai @ C @ Ai.T
    jac = float(torch.linalg.slogdet(A)[1])
    gl = {
        "11": model.build_subframe_branching_quadrature(1.0, C),
        "12": model.build_subframe_branching_quadrature(1.0, C, extra_daughter2_cov=0.5 * (extra + extra.T)),
        "22": model.build_subframe_branching_quadrature(2.0, powers[2][2]),
    }
    beta = float(model.beta_axis) if model.enable_spindle_dipole else 0.0

    def density(ev):
        _, tm, im, t1, j1, t2, j2, _tau = ev
        mode = f"{t1 - tm}{t2 - tm}"
        src = z_list[tm][im : im + 1]
        l = z_list[t1][j1].numpy()
        r = z_list[t2][j2].numpy()
        rr = r if mode != "12" else ((z_list[t2][j2] - a) @ Ai.T).numpy()
        plus = (l + rr) / math.sqrt(2.0)
        minus = (l - rr) / math.sqrt(2.0)
        orient = x["frames"][tm]["q_orient"][im] if mode != "22" and model.enable_spindle_dipole else None
        terms = []
        for h in gl[mode]:
            mu = model.division_common_mode_mean_at_node(src, h)[0].numpy()
            p = (plus - math.sqrt(2.0) * mu) @ h["L_zp_inv_T"]
            s = minus[2:] @ h["L_sis_inv_T"]
            sep = _bingham_maxwell_2d_nll(minus[None, :2], h["v_q"], h["w_q"], orient, beta)[0]
            terms.append(h["log_w"] - 0.5 * float(p @ p + s @ s) - h["const_zp"] - h["const_sis"] - float(sep))
        tot = float(logsumexp(terms))
        return float(tot - (jac if mode == "12" else 0.0))

    return density


class CandidateForest:
    """Canonical candidate lineage forest over fixed mask slots (collapsing 1-to-1 segments)."""

    def __init__(self, m: Movie, y: dict, *, mature_scale: Optional[float] = None, quad_age: bool = True):
        self.m = m
        self.y = y
        self.quad_age = bool(quad_age)

        self.rows = {int(k): (int(a), int(b), int(p)) for k, a, b, p in y["tracks"]}
        freq = Counter(p for _a, _b, p in self.rows.values() if p)
        self.root: Dict[int, int] = {}
        self.parent: Dict[int, int] = {}
        self.children: Dict[int, List[int]] = defaultdict(list)
        for k, (_a, _b, p) in sorted(self.rows.items(), key=lambda q: (q[1][0], q[0])):
            u = self.root[p] if p and freq[p] == 1 else k
            self.root[k] = u
            if u == k and p:
                self.parent[u] = self.root[p]
                self.children[self.root[p]].append(u)

        self.ids = np.concatenate(y["tids"]).astype(int) if m.n else np.zeros((0,), dtype=int)
        self.obj = np.array([self.root[k] for k in self.ids], dtype=int)
        self.obs: Dict[int, Dict[int, int]] = defaultdict(dict)
        for j, (u, t) in enumerate(zip(self.obj, m.times)):
            self.obs[int(u)][int(t)] = j
        self.first = {u: next(iter(v.values())) for u, v in self.obs.items()}
        self.last = {u: next(reversed(v.values())) for u, v in self.obs.items()}
        self.ends: Dict[int, List[int]] = defaultdict(list)
        self.starts: Dict[int, List[int]] = defaultdict(list)
        for u in self.obs:
            if u not in self.children:
                self.ends[int(m.times[self.last[u]])].append(u)
            if u not in self.parent:
                self.starts[int(m.times[self.first[u]])].append(u)

        spans = [m.times[self.last[u]] - m.times[self.last[p]] for u, p in self.parent.items() if u in self.children]
        self.scale = (
            float(mature_scale)
            if mature_scale is not None
            else (max(4.0, float(np.median(spans))) if len(spans) >= 6 else 0.75 * float(m.T))
        )
        self.radius = np.sqrt(m.area / np.pi) * m.obs_per_px
        assert all(len(c) == 2 for c in self.children.values())

    def mature(self, elapsed: float) -> float:
        """Two-stage serial maturation log-factor R(a) (Eq. 4)."""
        return 2.0 * math.log(min(max(1e-6, float(elapsed)) / self.scale, 1.0))

    def orphan_birth(self, when: float, child_branch: Optional[int] = None):
        return None


def _lower_median(values: np.ndarray, axis: int = 0):
    """Lower-middle order statistic matching torch.median on even sample counts."""
    k = (values.shape[axis] - 1) // 2
    return np.take(np.partition(values, k, axis=axis), k, axis=axis)


class Stage1WindowAdapter:
    """Bridge from fitted Stage-1 dynamics to Stage-2 competing window models."""

    def __init__(self, model, z_list, x: dict, m: Movie):
        import torch

        with torch.no_grad():
            self.raw_model = model
            self.model = self
            model.p_miss = m.miss
            z_cat = torch.cat(z_list)
            self.z = as_np64(z_cat)
            self.u_morph = as_np64(model.coord_map.inverse(z_cat[:, 2:]))
            self.std_log_area = float(model.std_log_area)

            nn_valid = np.where(m.nn[:, 0] >= 0)[0]
            if len(nn_valid):
                du0 = float(_lower_median(np.abs(self.u_morph[nn_valid, 0] - self.u_morph[m.nn[nn_valid, 0], 0])))
                self.sig_u0_1 = max(du0 / 0.67448975, 0.05)
            else:
                self.sig_u0_1 = 0.25
            u_shape = self.u_morph[:, 1:4]
            self.mu_u_shape = u_shape.mean(axis=0, keepdims=True)
            centered_shape = u_shape - self.mu_u_shape
            cov_shape = (centered_shape.T @ centered_shape) / max(len(u_shape) - 1, 1) + 1e-4 * np.eye(3)
            self.L_u_shape = cholesky(0.5 * (cov_shape + cov_shape.T), lower=True)

            raw_flows = model.equal_step_powers(STEPS + 3, 1.0)
            self.flows = {dt: tuple(as_np64(v) for v in raw_flows[dt]) for dt in raw_flows}
            a1, b1, c1 = raw_flows[1]
            div, death = model.integrated_survival_hazards(z_cat, 1.0)
            exit_p, _, en = model.fov_exit_and_entry_density(z_cat, z_cat, a1, b1, c1)
            self.entry = -en.numpy() + np.log(m.count[m.times] / m.n)
            self.cont = (1.0 - exit_p.numpy()) * np.exp(-(div + death).numpy())
            self.stop = exit_p.numpy() + (1.0 - exit_p.numpy()) * (-np.expm1(-death.numpy()))

            mu = as_np64(model.mu0_morph)
            L = cholesky(as_np64(model.cov0_morph), lower=True)
            w = solve_triangular(L, (self.z[:, 2:] - mu).T, lower=True).T
            self.background = (t5(np.sum(w * w, axis=1)) - np.sum(np.log(np.diag(L)))) + np.log(m.spatial_bg)

            density = _stage1_local_density(model, z_list, x)
            self.miss = float(model.p_miss)
            self.post_coal_miss = estimate_post_coalescence_miss(m)

            self.pullback_pos = {0: (None, None, 0.0, np.zeros((2, 2), dtype=np.float64))}
            for lag in (1, 2):
                Ad, bd, Cd = self.flows[lag]
                Ap = Ad[:2, :2]
                bp = bd[:2]
                Cp = Cd[:2, :2]
                Api = np.linalg.solve(Ap + 1e-8 * np.eye(2), np.eye(2))
                jac_p = float(np.linalg.slogdet(Ap)[1])
                sig_p = 0.5 * (Api @ Cp @ Api.T + (Api @ Cp @ Api.T).T)
                self.pullback_pos[lag] = (Api, bp, jac_p, sig_p)

            self.chol_pos_step = {dt: cholesky(0.5 * (self.flows[dt][2][:2, :2] + self.flows[dt][2][:2, :2].T), lower=True) for dt in range(1, STEPS + 4)}
            self.chol_mor_step = {dt: cholesky(0.5 * (self.flows[dt][2][2:, 2:] + self.flows[dt][2][2:, 2:].T), lower=True) for dt in range(1, STEPS + 4)}

            self.chol_c_pos = {}
            self.noise_r_pos = {}
            for dt0 in (1, 2):
                C0p = self.flows[dt0][2][:2, :2]
                for lag in (0, 1, 2):
                    sc_p = 0.5 * ((C0p + 0.5 * self.pullback_pos[lag][3]) + (C0p + 0.5 * self.pullback_pos[lag][3]).T)
                    self.chol_c_pos[dt0, lag] = cholesky(sc_p, lower=True)
                    self.noise_r_pos[dt0, lag] = float(np.trace(sc_p) / 2.0)

            self.ll = {}
            self.div = {}
            for event in x["rec"]["raw_div_tuples"]:
                _, t, i, t1, j, t2, k, frac = event
                left = int(m.ptr[t] + i)
                self.div[left] = (int(m.ptr[t1] + j), int(m.ptr[t2] + k), float(frac) * (t1 - t))
                ll = density(event)
                dt = t1 - t
                il, ik = model.integrated_survival_hazards(z_list[t][i : i + 1], float(dt))
                lpr = np.log(2.0 * (1.0 - float(exit_p[left]))) - float(ik) + np.log(-np.expm1(-float(il)))
                n_miss = (t1 - t - 1) + (t2 - t - 1)
                lpr += 2.0 * np.log1p(-self.miss) + n_miss * np.log(self.miss)
                self.ll[left] = ll + lpr

    def flow(self, dt: int):
        return self.flows[dt]

    def div_score(self, i, j, k, dt, lag):
        return np.array([self.ll[a] for a in i]), None


def build_pure_mask_movie(ext_pkg: dict) -> Tuple[Movie, List[np.ndarray], np.ndarray, float]:
    """Extract 6D mask-only geometric observations from external tracker masks."""
    masks_src = ext_pkg["masks"]
    tids_all = ext_pkg["rec"]["tids"]
    raw_frames = []
    compact_masks = []
    all_areas = []
    H, W = masks_src[0].shape[:2]

    for mask_raw, tids_t in zip(masks_src, tids_all):
        mask = np.asarray(mask_raw, dtype=np.int32)
        lut = np.zeros(int(mask.max()) + 1, dtype=np.int32)
        if tids_t:
            lut[tids_t] = np.arange(1, len(tids_t) + 1)
        small = lut[mask]
        compact_masks.append(small)

        K = len(tids_t)
        if K == 0:
            raw_frames.append(dict(K=0, xy_px=np.zeros((0, 2)), areas=np.zeros((0,)), u_raw=np.zeros((0, 4)), q_orient=np.zeros((0, 2))))
            continue

        yy, xx = np.nonzero(small)
        lbl = small[yy, xx]
        cnts = np.bincount(lbl, minlength=K + 1)[1:].astype(np.float64)
        sx = np.bincount(lbl, weights=xx, minlength=K + 1)[1:]
        sy = np.bincount(lbl, weights=yy, minlength=K + 1)[1:]
        cx = sx / np.maximum(cnts, 1.0)
        cy = sy / np.maximum(cnts, 1.0)

        dx = xx - cx[lbl - 1]
        dy = yy - cy[lbl - 1]
        sxx = np.bincount(lbl, weights=dx * dx, minlength=K + 1)[1:] / np.maximum(cnts, 1.0) + 1.0 / 12.0
        syy = np.bincount(lbl, weights=dy * dy, minlength=K + 1)[1:] / np.maximum(cnts, 1.0) + 1.0 / 12.0
        sxy = np.bincount(lbl, weights=dx * dy, minlength=K + 1)[1:] / np.maximum(cnts, 1.0)

        tr = sxx + syy
        det_cov = np.maximum(sxx * syy - sxy * sxy, 1e-6)
        disc = np.sqrt(np.maximum(0.25 * tr * tr - det_cov, 0.0))
        lam1 = np.maximum(0.5 * tr + disc, 1.0 / 12.0)
        lam2 = np.maximum(0.5 * tr - disc, 1.0 / 12.0)

        r_pix = np.sqrt(dx * dx + dy * dy)
        rmax = np.zeros(K, dtype=np.float64)
        np.maximum.at(rmax, lbl - 1, r_pix)
        req = np.sqrt(np.maximum(cnts, 1.0) / np.pi)

        u0 = np.log(np.maximum(cnts, 1.0))
        u1 = 0.5 * np.log((lam1 + 0.25) / (lam2 + 0.25))
        u2 = np.log(np.maximum(cnts, 1.0) / (4.0 * np.pi * np.sqrt((lam1 + 0.25) * (lam2 + 0.25))))
        u3 = (rmax + 0.5) / np.maximum(req, 1.0)
        u_raw = np.column_stack([u0, u1, u2, u3])

        ang2 = np.arctan2(2.0 * sxy, sxx - syy)
        ecc = np.tanh(u1)
        q_or = np.column_stack([ecc * np.cos(ang2), ecc * np.sin(ang2)])

        all_areas.append(cnts)
        raw_frames.append(dict(K=K, xy_px=np.column_stack([cx, cy]), areas=cnts, u_raw=u_raw, q_orient=q_or))

    areas_cat = np.concatenate(all_areas) if all_areas else np.array([400.0])
    med_area = float(np.median(areas_cat))
    r0_px = float(np.clip(math.sqrt(med_area / math.pi), 4.0, 120.0))
    xy_center = np.array([0.5 * W, 0.5 * H], dtype=np.float64)
    xy_scale = float(max(6.0, 1.25 * r0_px))
    fov_bounds = np.array(
        [-xy_center[0] / xy_scale, (W - xy_center[0]) / xy_scale, -xy_center[1] / xy_scale, (H - xy_center[1]) / xy_scale],
        dtype=np.float64,
    )

    u_all = np.vstack([f["u_raw"] for f in raw_frames if f["K"] > 0])
    u_mean = u_all.mean(0)
    cnt_all = u_all - u_mean[None, :]
    std_log_area = float(max(cnt_all[:, 0].std(), 0.15))
    u0_all = cnt_all[:, 0:1] / std_log_area
    denom = max(float((u0_all.T @ u0_all).item()), 1e-8)
    beta_0 = (u0_all.T @ cnt_all[:, 1:]) / denom
    rem = cnt_all[:, 1:] - u0_all @ beta_0
    cov_rem = (rem.T @ rem) / max(len(rem) - 1, 1) + 1e-4 * np.eye(3)
    eigvals, eigvecs = np.linalg.eigh(cov_rem)
    zca_rem = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-4))) @ eigvecs.T

    frames_obs = []
    for f in raw_frames:
        if f["K"] > 0:
            x_pos = (f["xy_px"] - xy_center[None, :]) / xy_scale
            cnt = f["u_raw"] - u_mean[None, :]
            u0_f = cnt[:, 0:1] / std_log_area
            u_rest = (cnt[:, 1:] - u0_f @ beta_0) @ zca_rem.T
            u_morph = np.clip(np.hstack([u0_f, u_rest]), -6.0, 6.0)
        else:
            x_pos = np.zeros((0, 2))
            u_morph = np.zeros((0, 4))
        frames_obs.append(dict(K=f["K"], x_pos=x_pos, u_morph=u_morph, q_orient=f["q_orient"], areas=f["areas"], xy_px=f["xy_px"]))

    obs_dict = dict(frames=frames_obs, std_log_area=std_log_area, fov_bounds=fov_bounds, xy_scale=xy_scale, r0_px=r0_px)
    return Movie(obs_dict), compact_masks, fov_bounds, std_log_area


class ClosedFormMaskAdapter:
    """Closed-form 6D mask-only adapter for revising external tracker outputs."""

    def __init__(self, m: Movie, sc_raw: CandidateForest, fov_bounds: np.ndarray, std_log_area: float):
        self.model = self
        self.z = m.x.copy()
        self.u_morph = self.z[:, 2:].copy()
        self.std_log_area = float(std_log_area)
        self.miss = float(m.miss)
        self.post_coal_miss = estimate_post_coalescence_miss(m)

        nn_i = np.where(m.nn[:, 0] >= 0)[0]
        if len(nn_i):
            nz = _lower_median(np.abs(self.z[nn_i] - self.z[m.nn[nn_i, 0]]), axis=0)
            scale = np.maximum(nz / 0.67448975, m.pixel / math.sqrt(12.0))
        else:
            scale = np.full((6,), 0.25, dtype=np.float64)
        self.sig_u0_1 = max(float(scale[2]), 0.05)
        Q1 = np.diag(scale * scale)

        u_shape = self.u_morph[:, 1:4]
        self.mu_u_shape = u_shape.mean(axis=0, keepdims=True)
        c_sh = u_shape - self.mu_u_shape
        cov_sh = (c_sh.T @ c_sh) / max(len(u_shape) - 1, 1) + 1e-4 * np.eye(3)
        self.L_u_shape = cholesky(0.5 * (cov_sh + cov_sh.T), lower=True)

        max_dt = STEPS + 4
        raw_divs = {}
        for _u, ch in sc_raw.children.items():
            i = sc_raw.last[_u]
            j, k = sc_raw.first[ch[0]], sc_raw.first[ch[1]]
            if m.times[j] > m.times[k]:
                j, k = k, j
            t_i, t_j, t_k = int(m.times[i]), int(m.times[j]), int(m.times[k])
            max_dt = max(max_dt, t_k - max(0, t_i - STEPS) + 2)
            raw_divs[i] = (j, k, t_j - t_i, t_k - t_j)

        eye6 = np.eye(6, dtype=np.float64)
        zero6 = np.zeros(6, dtype=np.float64)
        self.flows = {dt: (eye6, zero6, float(dt) * Q1 + 1e-6 * eye6) for dt in range(1, max_dt + 1)}

        self.pullback_pos = {0: (None, None, 0.0, np.zeros((2, 2), dtype=np.float64))}
        eye2 = np.eye(2, dtype=np.float64)
        zero2 = np.zeros(2, dtype=np.float64)
        for lag in range(1, max_dt + 1):
            Cp = self.flows[lag][2][:2, :2]
            self.pullback_pos[lag] = (eye2, zero2, 0.0, Cp)

        self.chol_pos_step = {dt: cholesky(self.flows[dt][2][:2, :2], lower=True) for dt in range(1, max_dt + 1)}
        self.chol_mor_step = {dt: cholesky(self.flows[dt][2][2:, 2:], lower=True) for dt in range(1, max_dt + 1)}

        self.chol_c_pos = {}
        self.noise_r_pos = {}
        for dt0 in range(1, max_dt + 1):
            C0p = self.flows[dt0][2][:2, :2]
            for lag in range(0, max_dt + 1):
                if dt0 + lag > max_dt:
                    continue
                sc_p = C0p + 0.5 * self.pullback_pos[lag][3]
                self.chol_c_pos[dt0, lag] = cholesky(sc_p, lower=True)
                self.noise_r_pos[dt0, lag] = float(np.trace(sc_p) / 2.0)

        rev = np.full(m.n, -1, dtype=int)
        for h in range(m.T - 1):
            a_p, b_p = m.ptr[h + 1 : h + 3]
            if b_p > a_p and m.count[h]:
                rev[a_p:b_p] = m.ptr[h] + m.trees[h].query(m.pos[a_p:b_p])[1]
        a_nn, b_nn = m.nn[:, :2].T
        cnt = np.bincount(rev[rev >= 0], minlength=m.n)
        src_idx = np.arange(m.n)
        u_vor = np.flatnonzero((cnt == 2) & (b_nn >= 0) & (rev[a_nn] == src_idx) & (rev[b_nn] == src_idx))
        center_sd = scale.copy()
        sister_sd = scale[2:].copy()
        reset_mor = np.zeros(4, dtype=np.float64)
        sep_sd = float(max(0.25, m.pixel))
        if len(u_vor):
            zl, zr = self.z[a_nn[u_vor]], self.z[b_nn[u_vor]]
            delta = 0.5 * (zl + zr) - self.z[u_vor]
            delta[:, 2] += m.shift
            mid = _lower_median(delta, axis=0)
            reset_mor = mid[2:].copy()
            center_sd = np.maximum(_lower_median(np.abs(delta - mid), axis=0) / 0.67448975, scale)
            sister_sd = np.maximum(_lower_median(np.abs((zl[:, 2:] - zr[:, 2:]) / math.sqrt(2.0)), axis=0) / 0.67448975, scale[2:])
            sep_sd = float(max((np.mean(np.sum((zl[:, :2] - zr[:, :2]) ** 2, axis=1)) / 8.0) ** 0.5, m.pixel))

        xmin, xmax, ymin, ymax = [float(v) for v in fov_bounds]
        sig_x = float(math.sqrt(Q1[0, 0]))
        sig_y = float(math.sqrt(Q1[1, 1]))
        px = self.z[:, 0]
        py = self.z[:, 1]

        pin_x = np.clip(ndtr((xmax - px) / sig_x) - ndtr((xmin - px) / sig_x), 1e-6, 1.0)
        pin_y = np.clip(ndtr((ymax - py) / sig_y) - ndtr((ymin - py) / sig_y), 1e-6, 1.0)
        p_exit = np.clip(1.0 - 0.9995 * (pin_x * pin_y), 1e-6, 0.995)

        n_post0 = max(1, m.n - int(m.count[0]))
        n_preT = max(1, m.n - int(m.count[-1]))
        n_divs_raw = len(sc_raw.children)
        n_ends_int = sum(1 for u in sc_raw.obs if u not in sc_raw.children and m.times[sc_raw.last[u]] < m.T - 1)
        n_starts = sum(1 for u in sc_raw.obs if u not in sc_raw.parent and m.times[sc_raw.first[u]] > 0)

        lam_div = (n_divs_raw + 0.5) / (n_preT + 1.0)
        kap_stop = max(1e-4, (n_ends_int + 0.5) / (n_preT + 1.0) - float(p_exit[m.times < m.T - 1].mean() if n_preT else 0.01))
        p_start = (n_starts + 0.5) / (n_post0 + 1.0)

        self.cont = (1.0 - p_exit) * math.exp(-(lam_div + kap_stop))
        self.stop = p_exit + (1.0 - p_exit) * (1.0 - math.exp(-kap_stop))

        mu0 = self.z[:, 2:].mean(axis=0, keepdims=True)
        cz = self.z[:, 2:] - mu0
        cov0 = (cz.T @ cz) / max(m.n - 1, 1) + 1e-4 * np.eye(4)
        L0 = cholesky(0.5 * (cov0 + cov0.T), lower=True)
        w0 = solve_triangular(L0, cz.T, lower=True).T
        morph_bg = t5(np.sum(w0 * w0, axis=1)) - np.sum(np.log(np.diag(L0)))
        self.background = morph_bg + np.log(m.spatial_bg)

        qx = np.linspace(xmin, xmax, 32)
        qy = np.linspace(ymin, ymax, 32)
        int_px = (xmax - xmin) * np.mean(np.clip(ndtr((xmax - qx) / sig_x) - ndtr((xmin - qx) / sig_x), 1e-6, 1.0))
        int_py = (ymax - ymin) * np.mean(np.clip(ndtr((ymax - qy) / sig_y) - ndtr((ymin - qy) / sig_y), 1e-6, 1.0))
        area_tot = (xmax - xmin) * (ymax - ymin)
        p_en_bdr = np.clip(1.0 - pin_x * pin_y, 1e-4, 0.999)
        z_bdr = max(area_tot - int_px * int_py, 1e-4)
        start_slots = [sc_raw.first[u] for u in sc_raw.obs if u not in sc_raw.parent and m.times[sc_raw.first[u]] > 0]
        bdr_frac = float(np.clip(np.mean(p_en_bdr[start_slots] > 0.05), 0.10, 0.95)) if start_slots else 0.80
        spatial_entry = m.count[m.times] * p_start * (bdr_frac * (p_en_bdr / z_bdr) + (1.0 - bdr_frac) / area_tot)
        self.entry = np.log(np.maximum(spatial_entry, 1e-15)) + morph_bg

        nodes_gl, weights_gl = np.polynomial.legendre.leggauss(QUAD)
        half_shift = np.array([-m.shift, 0.0, 0.0, 0.0], dtype=np.float64) + reset_mor
        self.ll = {}
        self.div = {}
        eye4 = np.eye(4, dtype=np.float64)

        for i, (j, k, dt, lag) in raw_divs.items():
            zm = self.z[i : i + 1]
            zl = self.z[j : j + 1]
            zr = self.z[k : k + 1]
            plus = (zl + zr) / math.sqrt(2.0)
            minus = (zl - zr) / math.sqrt(2.0)
            r2 = max(float(minus[0, 0] ** 2 + minus[0, 1] ** 2), 1e-16)

            terms = []
            theta_vals = []
            for u_q, w_q in zip(0.5 * (nodes_gl + 1.0), 0.5 * weights_gl):
                tau_f = float(u_q)
                theta_vals.append(tau_f)
                C_pre = (dt * tau_f) * Q1
                C_post = (dt * (1.0 - tau_f)) * Q1
                C_lag = float(lag) * Q1
                sig_plus = 2.0 * (C_pre + np.diag(center_sd * center_sd)) + C_post + 0.5 * C_lag + 1e-6 * eye6
                sig_minus_mor = C_post[2:, 2:] + np.diag(sister_sd * sister_sd) + 0.5 * C_lag[2:, 2:] + 1e-6 * eye4
                L_p = cholesky(0.5 * (sig_plus + sig_plus.T), lower=True)
                L_m = cholesky(0.5 * (sig_minus_mor + sig_minus_mor.T), lower=True)
                v_q = sep_sd * sep_sd
                noise_q = float(np.trace(C_post[:2, :2]) / 2.0 + 0.25 * np.trace(C_lag[:2, :2]))
                s_q = v_q + noise_q
                rad = -LOG2PI - math.log(s_q) + math.log(max(noise_q / s_q + v_q * r2 / (2.0 * s_q * s_q), 1e-30)) - r2 / (2.0 * s_q)

                mu_d = zm.copy()
                mu_d[:, 2:] = mu_d[:, 2:] + half_shift[None, :]
                ll_q = math.log(float(w_q)) + float(normal(plus - math.sqrt(2.0) * mu_d, L_p)[0]) + float(normal(minus[:, 2:], L_m)[0]) + rad
                terms.append(ll_q)

            ll_kin = float(logsumexp(terms))
            probs = np.exp(np.asarray(terms) - ll_kin)
            tau_hat = float(probs @ np.asarray(theta_vals)) * dt
            self.div[i] = (j, k, tau_hat)

            n_miss = (dt - 1) + (dt + lag - 1)
            lpr = (
                math.log(2.0 * (1.0 - float(p_exit[i])))
                - float(dt) * kap_stop
                + math.log(max(1.0 - math.exp(-float(dt) * lam_div), 1e-12))
                + 2.0 * math.log(1.0 - self.miss)
                + n_miss * math.log(self.miss)
            )
            self.ll[i] = ll_kin + lpr

    def flow(self, dt: int):
        return self.flows[dt]

    def div_score(self, i, j, k, dt, lag):
        return np.array([self.ll[a] for a in i]), None


def score_competing_actions(
    sc: CandidateForest,
    rates,
    divisions: dict,
    *,
    shared_window: bool = True,
    post_coal_vis: bool = True,
    allow_contact: bool = True,
    allow_fragment: bool = True,
    allow_sister_fusion: bool = True,
):
    """Score competing split actions D, C(d, l), U(l), F(l) relative to D (Sec. 2.2, Eq. 3)."""
    m = sc.m
    proposal = defaultdict(list)
    when = {}
    details = {}
    h1 = defaultdict(list)
    h2 = defaultdict(list)

    for i, (j, k, frac) in divisions.items():
        t = int(m.times[i])
        u, l, r = map(int, sc.obj[[i, j, k]])
        assert set(sc.children[u]) == {l, r}
        when[u] = t + frac
        details[u] = (i, j, k)
        h2[m.times[j] - t, m.times[k] - m.times[j]].append((i, j, k))

    logD = {}
    z = as_np64(rates.z)
    u_morph = as_np64(rates.u_morph)
    mu_u_shape = as_np64(rates.mu_u_shape)
    for (dt, lag), rows in h2.items():
        a, b, c = np.array(rows).T
        ll, _ = rates.div_score(a, b, c, int(dt), int(lag))
        logD.update(zip(a, ll))

    lc = np.log(np.clip(rates.cont, 1e-15, None))
    le = rates.entry
    stop = np.log(np.clip(rates.stop, 1e-15, None))
    isolated = [
        u for u in sc.obs if u not in sc.children and u not in sc.parent and len(sc.obs[u]) == 1 and 0 < m.times[sc.first[u]] < m.T - 1
    ]
    pnoise = (len(isolated) + 0.5) / (m.n + 1.0)
    radius = sc.radius

    rates_motion = {}

    def request(a: int, b: int):
        h1[int(m.times[b] - m.times[a])].append((a, b))

    triples = []
    u_ordered_slots = {}
    for u, (i, j, k) in details.items():
        t = int(m.times[i])
        request(i, j)
        request(i, k)
        u_times = sorted(th for th in sc.obs[u] if max(0, t - STEPS) <= th <= t)
        u_slots = [sc.obs[u][th] for th in u_times]
        u_ordered_slots[u] = (u_times, u_slots)
        for s_a, s_b in zip(u_slots[:-1], u_slots[1:]):
            request(s_a, s_b)

        if allow_contact:
            for h in range(max(0, t - STEPS), t + 1):
                if h not in sc.obs[u]:
                    continue
                a = sc.obs[u][h]
                for d in sc.ends[h]:
                    if d == u:
                        continue
                    b = sc.last[d]
                    is_sister = bool(u in sc.parent and sc.parent[u] == sc.parent.get(d))
                    if len(sc.obs[d]) < 2 and not (allow_sister_fusion and is_sister):
                        continue
                    if not allow_sister_fusion and len(sc.obs[d]) == 1:
                        continue
                    distance = float(np.linalg.norm(m.pos[a] - m.pos[b]))
                    if distance > radius[a] + radius[b] + radius[i]:
                        continue
                    for left, right in [(j, k), (k, j)]:
                        request(a, left)
                        request(b, right)
                        triples.append((u, d, a, b, left, right, distance))

    for dt, indices in h1.items():
        uniq = list(set(indices))
        a, b = np.asarray(uniq).T
        lik = transition(z[a], z[b], rates.model.flow(dt), True)
        rates_motion.update(zip(uniq, lik))

    visible = np.log1p(-rates.miss)
    miss = np.log(rates.miss)
    coal_vis_llr_vis = np.log1p(-rates.post_coal_miss) - visible
    coal_vis_llr_miss = np.log(rates.post_coal_miss) - miss

    for u, (i, j, k) in details.items():
        t_i = int(m.times[i])
        proposal[u].append(("D", 0, 0, 0.0, None))
        for a, b in [(j, k), (k, j)]:
            l, r = int(sc.obj[a]), int(sc.obj[b])
            dt = int(m.times[a] - t_i)
            ll = rates_motion[i, a] + dt * lc[i] + visible + (dt - 1) * miss
            proposal[u].append(("U", l, 0, float(ll + le[b] - logD[i]), None))
            if not allow_fragment:
                continue
            end = sc.last[r]
            if r in sc.children or m.times[end] == m.T - 1:
                continue
            span = int(m.times[end] - m.times[b] + 1)
            life = sum(lc[t_s] for t_s in sc.obs[r].values() if t_s != end) + stop[end]
            dist2 = np.sum((m.pos[b] - m.pos[i]) ** 2) / (radius[i] ** 2)
            extra = rates.background[b] - np.log(m.spatial_bg[b]) - LOG2PI - 2.0 * np.log(radius[i]) - 2.0 * np.log1p(0.5 * dist2)
            f_gain = ll + extra + np.log(pnoise) - np.log(span * (span + 1.0)) - life - logD[i]
            proposal[u].append(("F", l, 0, float(f_gain), None))

    pos_var = float(np.trace(as_np64(rates.model.flow(1)[2])[:2, :2]) / 2.0)

    for u, d, a, b, j, k, dist in triples:
        i = details[u][0]
        t_i = int(m.times[i])
        t_a = int(m.times[a])
        gap = t_i - t_a
        reach = float(log_ndtr((radius[a] + radius[b] - dist) / math.sqrt(2.0 * pos_var)))
        lag_sum = int((m.times[j] - t_i - 1) + (m.times[k] - t_i - 1))
        dur = -math.log((gap + 1.0) * (gap + 2.0))

        if (not shared_window) or gap == 0:
            dt_j = int(m.times[j] - t_a) if shared_window else 1
            dt_k = int(m.times[k] - t_a) if shared_window else 1
            alt = (
                rates_motion[a, j]
                + rates_motion[b, k]
                + dt_j * lc[a]
                + dt_k * lc[b]
                + 2.0 * visible
                + lag_sum * miss
                + reach
                + dur
                - logD[i]
                - stop[b]
            )
            proposal[u].append(("C", int(sc.obj[j]), int(d), float(alt), (a, b, j, k)))
            continue

        _, u_slots = u_ordered_slots[u]
        pos_a = u_slots.index(a)
        path_slots = u_slots[pos_a:]
        p1 = path_slots[1]
        dt1 = int(m.times[p1] - t_a)

        ll_onset_D = rates_motion[a, p1]
        ll_surv_D = sum(int(m.times[s1] - m.times[s0]) * lc[s0] for s0, s1 in zip(path_slots[:-1], path_slots[1:]))

        aa, ab = float(m.area[a]), float(m.area[b])
        wa = aa / (aa + ab)
        wb = 1.0 - wa
        z_bar = wa * z[a : a + 1] + wb * z[b : b + 1]
        A_d1, b_d1, _ = [as_np64(v) for v in rates.model.flow(dt1)]
        mu_p1_pos = (z_bar @ A_d1.T + b_d1[None, :])[:, :2]
        ll_p1_pos = float(student_t2_2d_logpdf(z[p1 : p1 + 1, :2] - mu_p1_pos, rates.chol_pos_step[dt1])[0])

        u_a0 = float(u_morph[a, 0])
        u_b0 = float(u_morph[b, 0])
        u_sum_pred = wa * u_a0 + wb * u_b0 + (math.log(aa + ab) - (wa * math.log(aa) + wb * math.log(ab))) / rates.std_log_area
        L_u0 = np.array([[rates.sig_u0_1 * math.sqrt(dt1)]], dtype=np.float64)
        ll_p1_area = float(student_t5_logpdf(u_morph[p1 : p1 + 1, 0:1] - u_sum_pred, L_u0)[0])
        ll_p1_shape = float(student_t5_logpdf(u_morph[p1 : p1 + 1, 1:4] - mu_u_shape, rates.L_u_shape)[0])
        ll_onset_C = ll_p1_pos + ll_p1_area + ll_p1_shape

        t_j, t_k = int(m.times[j]), int(m.times[k])
        t_min = min(t_j, t_k)
        dt0 = t_min - t_i
        diff_jk = abs(t_j - t_k)
        xj = z[j : j + 1, :2]
        xk = z[k : k + 1, :2]
        Api, bp, jac_pos_lag, _ = rates.pullback_pos[diff_jk]
        if diff_jk == 0:
            xj_hat, xk_hat = xj, xk
        elif t_k > t_j:
            xj_hat, xk_hat = xj, (xk - as_np64(bp)[None, :]) @ as_np64(Api).T
        else:
            xj_hat, xk_hat = (xj - as_np64(bp)[None, :]) @ as_np64(Api).T, xk

        c_pos = (xj_hat + xk_hat) / math.sqrt(2.0)
        r_pos = (xj_hat - xk_hat) / math.sqrt(2.0)

        A0, b0, _ = [as_np64(v) for v in rates.model.flow(dt0)]
        mu_c_pos = math.sqrt(2.0) * (z[i : i + 1] @ A0.T + b0[None, :])[:, :2]
        ll_c_pos = float(student_t2_2d_logpdf(c_pos - mu_c_pos, rates.chol_c_pos[dt0, diff_jk])[0])

        v_shell = ((float(radius[a]) + float(radius[b])) ** 2) / 8.0
        w_noise = rates.noise_r_pos[dt0, diff_jk]
        ll_r_pos = maxwell_shell_2d_logpdf(r_pos, v_shell, w_noise)

        dt_aj = t_j - t_a
        dt_bk = t_k - t_a
        A_aj, b_aj, _ = [as_np64(v) for v in rates.model.flow(dt_aj)]
        A_bk, b_bk, _ = [as_np64(v) for v in rates.model.flow(dt_bk)]
        mu_j_mor = (z[a : a + 1] @ A_aj.T + b_aj[None, :])[:, 2:]
        mu_k_mor = (z[b : b + 1] @ A_bk.T + b_bk[None, :])[:, 2:]
        ll_j_mor = float(student_t5_logpdf(z[j : j + 1, 2:] - mu_j_mor, rates.chol_mor_step[dt_aj])[0])
        ll_k_mor = float(student_t5_logpdf(z[k : k + 1, 2:] - mu_k_mor, rates.chol_mor_step[dt_bk])[0])

        ll_sep_C = ll_c_pos + ll_r_pos - jac_pos_lag + ll_j_mor + ll_k_mor
        ll_surv_C = dt_aj * lc[a] + dt_bk * lc[b]
        vis_term = 2.0 * visible + lag_sum * miss

        if post_coal_vis:
            n_vis_em = 1
            n_miss_em = int(t_k - t_i - 1)
            horizon = min(m.T - 1, t_i + STEPS)
            br_k = int(sc.obj[k])
            t_end_k = min(int(m.times[sc.last[br_k]]), horizon)
            for tt in range(t_k + 1, t_end_k + 1):
                if tt in sc.obs[br_k]:
                    n_vis_em += 1
                else:
                    n_miss_em += 1
            vis_term += n_vis_em * coal_vis_llr_vis + n_miss_em * coal_vis_llr_miss

        alt = (ll_onset_C - ll_onset_D) - ll_surv_D + ll_sep_C + ll_surv_C + vis_term + reach + dur - logD[i] - stop[b]
        proposal[u].append(("C", int(sc.obj[j]), int(d), float(alt), (a, b, j, k)))

    assert len(proposal) == len(sc.children)
    return proposal, when


def solve_lineage_milp(
    sc: CandidateForest,
    opts: dict,
    when: dict,
    *,
    age: bool = True,
    revocations: Optional[int] = None,
):
    """Global HiGHS binary MILP enforcing fragment-donor exclusivity, donor capacity, and clock flows (Eq. 5)."""
    if not opts:
        assert revocations in (None, 0)
        return {}, dict(vars=0, score=0.0, gap=0.0, fragment_donor_conflicts=0)

    arrivals = defaultdict(lambda: defaultdict(list))
    donor = defaultdict(list)
    weights: List[float] = []
    equations = []
    choices = []
    potential_donors = {d for q in opts.values() for mode, l, d, g, inf in q if d}

    def var(w: float = 0.0) -> int:
        weights.append(float(w))
        return len(weights) - 1

    def constraint(pos, neg=(), lo=0, hi=0):
        equations.append((list(pos), list(neg), lo, hi))

    def states(u):
        return arrivals[u] if u in sc.parent else {None: []}

    spent = defaultdict(list)
    origins = {}
    for u in sorted(opts, key=lambda v: sc.last[v]):
        tr = list(states(u).items())
        assert tr
        origins[u] = tr
        route = defaultdict(list)
        use = defaultdict(list)
        children = sc.children[u]
        for act in opts[u]:
            mode, l, d, gain, info = act
            w = var(gain)
            choices.append((w, u, act))
            use[l].append(w)
            if mode == "D":
                for c in children:
                    arrivals[c][when[u] if age else None].append(w)
                continue
            r = children[1] if l == children[0] else children[0]
            if mode == "F":
                assert r not in sc.children
                donor[r].append(w)
                continue
            if mode == "C":
                donor[d].append(w)
            if mode != "C" or (r not in opts and r not in potential_donors):
                stamp = sc.orphan_birth(when[u], r) if mode != "C" and age else None
                arrivals[r][stamp].append(w)
                continue
            stamps = []
            for stamp in states(d):
                t = var()
                spent[d, stamp].append(t)
                arrivals[r][stamp].append(t)
                stamps.append(t)
            constraint(stamps, [w])
        for birth, incoming in tr:
            path = []
            for l in use:
                cost = 0.0
                if not l and birth is not None and age:
                    cost = sc.mature(when[u] - birth)
                t = var(cost)
                path.append(t)
                route[l].append(t)
                if l:
                    arrivals[l][birth].append(t)
            if u in sc.parent:
                constraint(path, incoming)
            else:
                constraint(path, (), 1, 1)
        for l in use:
            constraint(route[l], use[l])

    for (d, stamp), q in spent.items():
        if d in sc.parent:
            constraint(q, arrivals[d][stamp], -np.inf, 0)
    for a in donor.values():
        constraint(a, (), 0, 1)
    if revocations is not None:
        assert 0 <= revocations <= len(opts)
        constraint([v for v, _, a in choices if a[0] != "D"], (), revocations, revocations)

    ri, ci, vs, lo, hi = [], [], [], [], []
    for row, (p, q, l, h) in enumerate(equations):
        ri.extend([row] * (len(p) + len(q)))
        ci.extend(p + q)
        vs.extend([1.0] * len(p) + [-1.0] * len(q))
        lo.append(l)
        hi.append(h)
    H = coo_matrix((vs, (ri, ci)), shape=(len(lo), len(weights))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*")
        res = milp(
            -np.array(weights),
            bounds=Bounds(0, 1),
            integrality=1,
            constraints=LinearConstraint(H, lo, hi),
            options={"mip_rel_gap": 0.0},
        )
    if not res.success:
        raise RuntimeError(res.message)
    assert max(abs(res.x - np.rint(res.x))) < 1e-6

    ans = {}
    for w, u, act in choices:
        if res.x[w] < 0.5:
            continue
        born = [b for b, inc in origins[u] if u not in sc.parent or any(res.x[v] > 0.5 for v in inc)]
        assert len(born) == 1 and u not in ans
        ans[u] = (act, born[0])
    assert len(ans) == len(opts)
    assert len({a[2] for a, b in ans.values() if a[2]}) == sum(bool(a[2]) for a, b in ans.values())
    fragments = {r for u, ((mode, l, *_), _) in ans.items() if mode == "F" for r in sc.children[u] if r != l}
    donors_used = {a[2] for a, _ in ans.values() if a[0] == "C"}
    assert fragments.isdisjoint(donors_used)
    return ans, dict(vars=len(weights), score=-float(res.fun), gap=float(res.mip_gap or 0.0), fragment_donor_conflicts=0)


def render_revised_forest(sc: CandidateForest, chosen: dict) -> dict:
    """Relabel track table and per-frame mask IDs while preserving all mask slots."""
    replace = {}
    for u, ((mode, l, d, _score, _info), _birth) in chosen.items():
        if mode == "D":
            continue
        for v in sc.children[u]:
            source = u if v == l else d
            replace[v] = int(sc.ids[sc.last[source]]) if source else 0

    rows = {}
    remap = {0: 0}
    for k, a, b, p in sorted(sc.y["tracks"], key=lambda q: (q[1], q[0])):
        parent = remap[replace.get(k, p)]
        if k in replace and parent and rows[parent][2] + 1 == a:
            remap[k] = parent
            rows[parent][2] = b
        else:
            remap[k] = k
            rows[k] = [k, a, b, parent]
    return dict(tracks=[tuple(z) for z in rows.values()], tids=[[remap[k] for k in frame] for frame in sc.y["tids"]])


def validate_rendered_tracks(m: Movie, y: dict) -> bool:
    """Verify CTC track-table and mask-slot consistency."""
    rows = {k: (a, b, p) for k, a, b, p in y["tracks"]}
    assert len(rows) == len(y["tracks"]) and len(y["tids"]) == m.T
    cover = Counter()
    for t, ids in enumerate(y["tids"]):
        assert len(ids) == len(set(ids)) == m.count[t]
        for k in ids:
            assert k > 0 and rows[k][0] <= t <= rows[k][1]
            cover[k] += 1
    assert all(cover[k] == b - a + 1 and (not p or rows[p][1] < a) for k, (a, b, p) in rows.items())
    assert all(q <= 2 for q in Counter(p for _a, _b, p in rows.values() if p).values())
    return True


def equal_budget_pruning(sc: CandidateForest, opts: dict, when: dict, n_revoke: int, shortest_cycle: bool = True) -> dict:
    """Equal-budget revocation control (Table 2: Shortest-Cycle Pruning / Local-Confidence Pruning)."""
    alt = {u: max([z for z in row if z[0] == "U"], key=lambda x: x[3]) for u, row in opts.items()}
    span = {u: min([when[c] - when[u] for c in sc.children[u] if c in when], default=float("inf")) for u in opts}
    order = sorted(opts, key=lambda u: (span[u] if shortest_cycle else 0.0, -alt[u][3], sc.last[u]))
    take = set(order[:n_revoke])
    actions = {u: ((alt[u] if u in take else next(a for a in row if a[0] == "D")), None) for u, row in opts.items()}
    return render_revised_forest(sc, actions)


def run_stage2_revision(
    obs: dict,
    model,
    z_list,
    stage1_pkg: dict,
    *,
    allow_contact: bool = True,
    allow_fragment: bool = True,
    allow_sister_fusion: bool = True,
    post_coal_vis: bool = True,
    use_maturity: bool = True,
    equal_budget_mode: Optional[str] = None,
) -> dict:
    """Execute Stage 2 inference (or Table 2 ablations and equal-budget controls) on a Stage 1 forest."""
    m = Movie(obs)
    if stage1_pkg.get("independent_decoding", False):
        from .stage1 import independent_view

        model = independent_view(model)
    law = Stage1WindowAdapter(model, z_list, stage1_pkg, m)
    sc = CandidateForest(m, stage1_pkg["rec"], mature_scale=stage1_pkg["scale"])
    opts, when = score_competing_actions(
        sc,
        law,
        law.div,
        shared_window=True,
        post_coal_vis=post_coal_vis,
        allow_contact=allow_contact,
        allow_fragment=allow_fragment,
        allow_sister_fusion=allow_sister_fusion,
    )
    sol_full, info_full = solve_lineage_milp(sc, opts, when, age=use_maturity)

    if equal_budget_mode is not None:
        n_rev = sum(a[0] != "D" for a, _ in sol_full.values())
        if equal_budget_mode == "shortest_cycle":
            rendered = equal_budget_pruning(sc, opts, when, n_rev, shortest_cycle=True)
            info = {"mode": equal_budget_mode, "revoked": n_rev, "gap": 0.0, "fragment_donor_conflicts": 0}
        elif equal_budget_mode == "local_confidence":
            rendered = equal_budget_pruning(sc, opts, when, n_rev, shortest_cycle=False)
            info = {"mode": equal_budget_mode, "revoked": n_rev, "gap": 0.0, "fragment_donor_conflicts": 0}
        elif equal_budget_mode == "single_id_milp":
            du_opts = {u: [a for a in row if a[0] in ("D", "U")] for u, row in opts.items()}
            sol_du, info = solve_lineage_milp(sc, du_opts, when, age=True, revocations=n_rev)
            rendered = render_revised_forest(sc, sol_du)
        else:
            raise ValueError(f"Unknown equal_budget_mode: {equal_budget_mode}")
    else:
        rendered = render_revised_forest(sc, sol_full)
        info = info_full

    validate_rendered_tracks(m, rendered)
    return {
        "movie": m,
        "forest": sc,
        "rendered": rendered,
        "info": info,
        "scale": sc.scale,
        "miss": law.miss,
        "post_coal_miss": law.post_coal_miss,
    }


def run_external_tracker_revision(ext_pkg: dict) -> dict:
    """Apply mask-only Stage 2 lineage revision to an external tracker's masks and tracks (Table 3)."""
    m, compact_masks, bounds, std_log_area = build_pure_mask_movie(ext_pkg)
    n_frames = len(ext_pkg["rec"]["tids"])
    trk_dict = {int(k): (int(a), int(b), int(p)) for k, a, b, p in ext_pkg["rec"]["tracks"]}
    tr = EvalTree(trk_dict)
    durations = [tr.end[c] - tr.end[u] for u, cc in tr.div.items() for c in cc if c in tr.div]
    scale = max(4.0, float(np.median(durations))) if len(durations) >= 6 else max(18.0, 0.75 * float(n_frames))
    sc = CandidateForest(m, ext_pkg["rec"], mature_scale=scale)
    if not sc.children:
        rendered = {"tracks": list(ext_pkg["rec"]["tracks"]), "tids": [list(fr) for fr in ext_pkg["rec"]["tids"]]}
        info = {"vars": 0, "score": 0.0, "gap": 0.0, "fragment_donor_conflicts": 0}
    else:
        law = ClosedFormMaskAdapter(m, sc, bounds, std_log_area)
        opts, when = score_competing_actions(sc, law, law.div, shared_window=True, post_coal_vis=True)
        sol, info = solve_lineage_milp(sc, opts, when, age=True)
        rendered = render_revised_forest(sc, sol)
        validate_rendered_tracks(m, rendered)

    out_masks = [np.asarray([0] + list(tids_h), dtype=np.uint16)[im] for im, tids_h in zip(compact_masks, rendered["tids"])]
    return {"rendered": rendered, "masks": out_masks, "info": info, "scale": scale}

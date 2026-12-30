"""Stage 1: Continuous-time single-cell and two-body daughter cleavage dynamics, unlabeled EM fitting, and candidate forest."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.optimize import Bounds, LinearConstraint, linprog, milp as _scipy_milp
from scipy.sparse import csc_matrix, hstack as _sp_hstack


def _highs_wrapper(c_arr, indptr, indices, data, lhs, rhs, lb_v, ub_v, integ, options):
    """SciPy HiGHS MILP/LP solver wrapper."""
    mat = csc_matrix((data, indices, indptr), shape=(len(lhs), len(c_arr)))
    opts = {"presolve": bool(options.get("presolve", True))}
    if "time_limit" in options:
        opts["time_limit"] = float(options["time_limit"])
    if "mip_rel_gap" in options and np.any(integ):
        opts["mip_rel_gap"] = float(options["mip_rel_gap"])
    res = _scipy_milp(
        c=np.asarray(c_arr, dtype=np.float64),
        integrality=np.asarray(integ, dtype=np.int8),
        bounds=Bounds(np.asarray(lb_v, dtype=np.float64), np.asarray(ub_v, dtype=np.float64)),
        constraints=LinearConstraint(mat, np.asarray(lhs, dtype=np.float64), np.asarray(rhs, dtype=np.float64)),
        options=opts,
    )
    return {"x": res.x, "mip_gap": getattr(res, "mip_gap", 0.0), "success": bool(res.success)}

from scipy.special import gammainc, i0e, i1e
import torch
import torch.nn as nn
import torch.nn.functional as F


MORPH_DIM = 4
POS_DIM = 2
STATE_DIM = POS_DIM + MORPH_DIM
NU_MORPH = 5.0
ERLANG_K = 6
_GAUSS_POS_CONST = float(0.5 * POS_DIM * math.log(2.0 * math.pi))
_STUDENT_T_MORPH_CONST = float(
    math.lgamma(0.5 * NU_MORPH)
    - math.lgamma(0.5 * (NU_MORPH + MORPH_DIM))
    + 0.5 * MORPH_DIM * math.log((NU_MORPH - 2.0) * math.pi)
)


def morph_student_t_nll_torch(d2_morph: torch.Tensor, logdet_morph: torch.Tensor) -> torch.Tensor:
    """Normalized multivariate Student-t (nu=5, Cov=C) negative log-likelihood on R^{MORPH_DIM}."""
    return (
        0.5 * (NU_MORPH + MORPH_DIM) * torch.log1p(d2_morph.clamp_min(0.0) / (NU_MORPH - 2.0))
        + 0.5 * logdet_morph
        + _STUDENT_T_MORPH_CONST
    )


def split_pos_gauss_morph_t_nll_torch(
    mu_src: torch.Tensor,
    z_tgt: torch.Tensor,
    L_C: torch.Tensor,
) -> torch.Tensor:
    """Normalized transition negative log-likelihood `-ln p(z_tgt | mu_src, C)` on R^2_pos x R^4_morph."""
    ws = torch.linalg.solve_triangular(L_C, mu_src.T, upper=False).T
    wt = torch.linalg.solve_triangular(L_C, z_tgt.T, upper=False).T
    ws_p, ws_m = ws[:, :POS_DIM], ws[:, POS_DIM:]
    wt_p, wt_m = wt[:, :POS_DIM], wt[:, POS_DIM:]

    d2_pos = (ws_p.square().sum(dim=1, keepdim=True) + wt_p.square().sum(dim=1).unsqueeze(0) - 2.0 * (ws_p @ wt_p.T)).clamp_min(0.0)
    d2_morph = (ws_m.square().sum(dim=1, keepdim=True) + wt_m.square().sum(dim=1).unsqueeze(0) - 2.0 * (ws_m @ wt_m.T)).clamp_min(0.0)

    diag_L = torch.diagonal(L_C)
    logdet_pos = 2.0 * torch.log(diag_L[:POS_DIM]).sum()
    logdet_morph = 2.0 * torch.log(diag_L[POS_DIM:]).sum()

    nll_pos = 0.5 * d2_pos + 0.5 * logdet_pos + _GAUSS_POS_CONST
    nll_morph = morph_student_t_nll_torch(d2_morph, logdet_morph)
    return nll_pos + nll_morph


def bingham_maxwell_ou_2d_nll_np(
    z_minus_pos: np.ndarray,
    v_cleave: float,
    w_diff: float,
    q_orient_mother: Optional[np.ndarray] = None,
    beta_axis: float = 0.0,
) -> np.ndarray:
    """Closed-form 2D Maxwell-Gaussian daughter separation NLL with Bingham spindle-axis dipole factor."""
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

    # Exact post-cleavage Brownian angular SNR attenuation `gamma = v_cleave / (v_cleave + w_diff) in (0, 1]`
    beta_eff = float(beta_axis) * (v / max(s2, 1e-8))
    if abs(beta_eff) < 1e-6:
        return nll_rad

    inv_r2 = 1.0 / np.maximum(rm2, 1e-10)
    q_sep_x = (dx * dx - dy * dy) * inv_r2
    q_sep_y = (2.0 * dx * dy) * inv_r2
    dot_q = np.where(rm2 > 1e-10, qx0 * q_sep_x + qy0 * q_sep_y, 0.0)

    kap = 0.5 * abs(beta_eff) * e0
    log_i0 = kap + math.log(max(float(i0e(kap)), 1e-30))
    nll_ang = log_i0 - 0.5 * beta_eff * dot_q
    return nll_rad + nll_ang


def fit_bingham_beta_mle(q0_arr: np.ndarray, qsep_arr: np.ndarray, weights: np.ndarray) -> float:
    """Concave 1D empirical-Bayes regularized Newton MLE for spindle-axis dipole `beta_axis in [-4.5, 4.5]`."""
    if len(weights) == 0 or float(np.sum(weights)) < 4.0:
        return 0.0
    w = np.asarray(weights, dtype=np.float64)
    e0 = np.hypot(q0_arr[:, 0], q0_arr[:, 1])
    valid = (e0 > 0.06) & (w > 1e-4)
    if int(np.sum(valid)) < 6:
        return 0.0
    w_v = w[valid]
    e_v = e0[valid]
    # Require sufficient effective elongation-weighted mitotic mass (`>= 4.0`) to prevent small-sample overfitting
    if float(np.sum(w_v * e_v)) < 4.0:
        return 0.0
    dots = np.sum(q0_arr[valid] * qsep_arr[valid], axis=1)

    reg = 8.0
    beta = 0.0
    for _ in range(8):
        x = 0.5 * beta * e_v
        ax = np.abs(x)
        ratio = np.sign(x) * (i1e(ax) / np.maximum(i0e(ax), 1e-30))
        grad = float(np.sum(w_v * (0.5 * dots - 0.5 * e_v * ratio))) - reg * beta
        d_ratio = np.where(ax > 1e-4, 1.0 - (i1e(ax) / (np.maximum(i0e(ax), 1e-30) * np.maximum(ax, 1e-4))) - ratio * ratio, 0.5)
        hess = -float(np.sum(w_v * 0.25 * (e_v * e_v) * np.maximum(d_ratio, 0.02))) - reg
        step = grad / min(hess, -1e-4)
        beta = float(np.clip(beta - step, -4.5, 4.5))
        if abs(step) < 1e-4:
            break
    return beta


def erlang_survival_and_maturation_multiplier(
    age_steps: float,
    mean_cycle_steps: float,
    is_left_censored: bool,
    k_shape: int = ERLANG_K,
) -> float:
    """Semi-Markov Erlang(k) age maturation factor for uncensored daughters and left-censored roots."""
    T_m = max(float(mean_cycle_steps), 6.0)
    rate = float(k_shape) / T_m
    x = max(0.0, rate * float(age_steps))

    if not is_left_censored:
        cdf_val = float(gammainc(k_shape, x))
        return max(5e-4, min(1.20, cdf_val))

    s_cur = 1.0 - float(gammainc(k_shape, x))
    if s_cur < 1e-9:
        return 1.30
    tail_sum = sum(max(0.0, 1.0 - float(gammainc(j + 1, x))) for j in range(k_shape))
    if tail_sum < 1e-9:
        return 1.30
    psi_c = float(k_shape) * s_cur / tail_sum
    return float(np.clip(psi_c, 1.0, 1.30))


def estimate_kaplan_meier_cycle_steps(
    uncensored_cycles: List[float],
    right_censored_ages: List[float],
    total_frames: int,
    min_biological_steps: float = 4.0,
) -> float:
    """Right-censored Kaplan-Meier median estimator for Stage-1 cell-cycle duration (in frames)."""
    ev_times = [float(d) for d in uncensored_cycles if float(d) >= min_biological_steps]
    cens_times = [float(c) for c in right_censored_ages if float(c) >= min_biological_steps]

    if len(ev_times) < 3:
        return float(max(18.0, min(90.0, 0.45 * float(total_frames))))

    all_t = sorted(set(ev_times))
    surv = 1.0
    km_median: Optional[float] = None
    last_t = all_t[0]
    for t_val in all_t:
        n_at_risk = sum(1 for d in ev_times if d >= t_val) + sum(1 for c in cens_times if c >= t_val)
        d_cur = sum(1 for d in ev_times if abs(d - t_val) < 1e-6)
        if n_at_risk > 0:
            surv *= (1.0 - float(d_cur) / float(n_at_risk))
            last_t = t_val
            if surv <= 0.50 and km_median is None:
                km_median = float(t_val)

    if km_median is not None:
        return float(np.clip(km_median, 8.0, max(24.0, 1.25 * float(total_frames))))

    # Extrapolate survival quantile when fewer than half of newborn branches divide before sequence end
    s_clamped = min(0.92, max(0.51, surv))
    t_extrap = float(last_t) * math.sqrt(math.log(2.0) / max(-math.log(s_clamped), 1e-3))
    emp_med = float(np.median(ev_times))
    est = max(emp_med, min(t_extrap, 1.25 * float(total_frames)))
    return float(np.clip(est, 8.0, 120.0))


def _box_filter_np(img: np.ndarray, k: int) -> np.ndarray:
    return ndimage.uniform_filter(img.astype(np.float32), size=int(k), mode="reflect")


def compute_standardized_optical_channels(raw_frame: np.ndarray, r0_px: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform 3-channel optical representation (intensity, signed local contrast, gradient energy)."""
    arr = np.asarray(raw_frame, dtype=np.float32)
    flat = arr.ravel()
    sub = flat[:: max(1, flat.size // 200000)]
    p1, p99 = float(np.percentile(sub, 1.0)), float(np.percentile(sub, 99.0))
    span = max(p99 - p1, 1e-3)
    c0 = np.clip((arr - p1) / span, -0.15, 1.35).astype(np.float32)

    k_bg = max(33, int(round(4.5 * r0_px)) | 1)
    bg = _box_filter_np(c0, k_bg)
    diff = c0 - bg
    c1 = np.clip(diff / (1.5 * (float(diff.std()) + 1e-4)), -4.0, 4.0).astype(np.float32)

    gy, gx = np.gradient(c0)
    gmag2 = gx * gx + gy * gy
    k_loc = max(5, min(21, int(round(0.8 * r0_px)) | 1))
    tex = np.sqrt(np.maximum(_box_filter_np(diff * diff, k_loc) + 4.0 * _box_filter_np(gmag2, k_loc), 1e-6))
    t_sub = tex.ravel()[:: max(1, tex.size // 200000)]
    t_med = float(np.percentile(t_sub, 35.0))
    c2 = np.clip((tex - t_med) / (1.25 * (float(tex.std()) + 1e-4)), -1.0, 4.5).astype(np.float32)
    return c0, c1, c2


def extract_video_observations(
    masks_list: List[np.ndarray],
    raw_frames: List[np.ndarray],
) -> Dict:
    """Extract per-instance 6D observations `(x_pos, u_morph)` and quadrupole orientations `q_orient`."""
    T = len(masks_list)
    H, W = masks_list[0].shape[:2]

    sample_areas = []
    for t in np.unique(np.linspace(0, T - 1, min(24, T), dtype=int)):
        m = masks_list[int(t)]
        cnts = np.bincount(m.ravel())
        if len(cnts) > 1:
            pos_c = cnts[1:][cnts[1:] >= 5]
            if len(pos_c) > 0:
                sample_areas.append(pos_c.astype(np.float64))
    all_a_init = np.concatenate(sample_areas) if sample_areas else np.array([400.0])
    med_area_init = float(np.median(all_a_init))
    r0_px = float(np.clip(math.sqrt(med_area_init / math.pi), 4.0, 120.0))
    min_px = max(5, int(round(0.06 * math.pi * r0_px * r0_px)))

    xy_center = np.array([0.5 * W, 0.5 * H], dtype=np.float64)
    xy_scale = float(max(6.0, 1.25 * r0_px))
    fov_bounds = np.array([
        (0.0 - xy_center[0]) / xy_scale,
        (float(W) - xy_center[0]) / xy_scale,
        (0.0 - xy_center[1]) / xy_scale,
        (float(H) - xy_center[1]) / xy_scale,
    ], dtype=np.float64)

    frames_data: List[Dict] = []
    raw_morph_pool: List[np.ndarray] = []

    for t in range(T):
        m_in = np.asarray(masks_list[t], dtype=np.int32)
        rf = raw_frames[t]
        if rf.ndim == 3:
            rf = rf.mean(axis=-1) if rf.shape[-1] <= 4 else rf.mean(axis=0)
        _c0, c1, _c2 = compute_standardized_optical_channels(rf, r0_px)
        slices = ndimage.find_objects(m_in)

        orig_ids_list: List[int] = []
        core_xy_list: List[List[float]] = []
        areas_list: List[float] = []
        morph_list: List[np.ndarray] = []
        q_orient_list: List[List[float]] = []
        new_id = 0

        for old_id_minus1, sl in enumerate(slices):
            if sl is None:
                continue
            old_id = old_id_minus1 + 1
            sub = (m_in[sl] == old_id)
            area = int(sub.sum())
            if area < min_px:
                continue

            edt = ndimage.distance_transform_edt(sub).astype(np.float64)
            ys_l, xs_l = np.nonzero(sub)
            ys_g = ys_l.astype(np.float64) + float(sl[0].start)
            xs_g = xs_l.astype(np.float64) + float(sl[1].start)

            w_edt = edt[ys_l, xs_l]
            w_sum = float(w_edt.sum())
            if w_sum > 1e-6:
                cx = float(np.dot(w_edt, xs_g) / w_sum)
                cy = float(np.dot(w_edt, ys_g) / w_sum)
            else:
                cx = float(xs_g.mean())
                cy = float(ys_g.mean())

            dx = xs_g - float(xs_g.mean())
            dy = ys_g - float(ys_g.mean())
            ixx = float(np.mean(dx * dx)) + 1.0 / 12.0
            iyy = float(np.mean(dy * dy)) + 1.0 / 12.0
            ixy = float(np.mean(dx * dy))
            tr_i = ixx + iyy
            q_xx = (ixx - iyy) / max(tr_i, 1e-6)
            q_xy = (2.0 * ixy) / max(tr_i, 1e-6)

            log_rel_area = math.log(float(area) / max(med_area_init, 1.0))
            log_elong = math.log(max(1.0, 2.0 * math.pi * tr_i / float(area)))

            v_c1 = c1[sl][sub]
            m_c1 = float(v_c1.mean())
            med_e = float(np.median(w_edt))
            core_sel = w_edt >= med_e
            rim_sel = w_edt <= med_e
            core_minus_rim = float(v_c1[core_sel].mean() - v_c1[rim_sel].mean())

            u_raw = np.array([
                log_rel_area,
                log_elong,
                core_minus_rim,
                m_c1,
            ], dtype=np.float64)

            new_id += 1
            orig_ids_list.append(int(old_id))
            core_xy_list.append([cx, cy])
            areas_list.append(float(area))
            morph_list.append(u_raw)
            q_orient_list.append([float(q_xx), float(q_xy)])

        if new_id == 0:
            frames_data.append({
                "K": 0,
                "orig_ids": np.zeros((0,), dtype=np.int32),
                "xy_px": np.zeros((0, 2), dtype=np.float64),
                "x_pos": np.zeros((0, 2), dtype=np.float64),
                "areas": np.zeros((0,), dtype=np.float64),
                "u_raw": np.zeros((0, MORPH_DIM), dtype=np.float64),
                "q_orient": np.zeros((0, 2), dtype=np.float64),
            })
        else:
            xy_px = np.asarray(core_xy_list, dtype=np.float64)
            x_pos = (xy_px - xy_center[None, :]) / xy_scale
            u_arr = np.vstack(morph_list)
            raw_morph_pool.append(u_arr)
            frames_data.append({
                "K": new_id,
                "orig_ids": np.asarray(orig_ids_list, dtype=np.int32),
                "xy_px": xy_px,
                "x_pos": x_pos,
                "areas": np.asarray(areas_list, dtype=np.float64),
                "u_raw": u_arr,
                "q_orient": np.asarray(q_orient_list, dtype=np.float64),
            })

    pool = np.vstack(raw_morph_pool) if raw_morph_pool else np.zeros((16, MORPH_DIM), dtype=np.float64)
    u_mean = pool.mean(axis=0)
    centered = pool - u_mean[None, :]
    std_log_area = float(max(np.std(centered[:, 0]), 0.18))

    c0_col = centered[:, 0:1] / std_log_area
    rem = centered[:, 1:]
    beta_0 = (c0_col.T @ rem) / max(float(len(pool)), 1.0)
    rem_orth = rem - c0_col @ beta_0
    cov_rem = (rem_orth.T @ rem_orth) / max(float(len(pool)), 1.0)
    diag_cov = np.diag(np.maximum(np.diag(cov_rem), 1e-3))
    cov_reg = 0.85 * cov_rem + 0.15 * diag_cov + 1e-3 * np.eye(MORPH_DIM - 1)
    eigvals, eigvecs = np.linalg.eigh(cov_reg)
    zca_rem = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-4))) @ eigvecs.T

    for fd in frames_data:
        if fd["K"] == 0:
            fd["u_morph"] = np.zeros((0, MORPH_DIM), dtype=np.float64)
            continue
        cnt = fd["u_raw"] - u_mean[None, :]
        u0 = cnt[:, 0:1] / std_log_area
        u_rest = (cnt[:, 1:] - u0 @ beta_0) @ zca_rem.T
        fd["u_morph"] = np.clip(np.hstack([u0, u_rest]), -6.0, 6.0)

    return {
        "T": T,
        "H": H,
        "W": W,
        "r0_px": r0_px,
        "med_area_px": med_area_init,
        "xy_center": xy_center,
        "xy_scale": xy_scale,
        "fov_bounds": fov_bounds,
        "std_log_area": std_log_area,
        "u_mean": u_mean,
        "beta_0": beta_0,
        "zca_rem": zca_rem,
        "frames": frames_data,
    }


class UnitJacobianCouplingLayer(nn.Module):
    """Additive coupling layer with unit Jacobian determinant and analytical inverse."""

    def __init__(self, dim: int, hidden: int = 48, swap: bool = False):
        super().__init__()
        self.d1 = dim // 2
        self.d2 = dim - self.d1
        self.swap = swap
        in_d = self.d2 if swap else self.d1
        out_d = self.d1 if swap else self.d2
        self.net = nn.Sequential(
            nn.Linear(in_d, hidden, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(hidden, out_d, dtype=torch.float64),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        u1, u2 = u[:, : self.d1], u[:, self.d1 :]
        if self.swap:
            return torch.cat([u1 + self.net(u2), u2], dim=1)
        return torch.cat([u1, u2 + self.net(u1)], dim=1)

    def inverse(self, v: torch.Tensor) -> torch.Tensor:
        v1, v2 = v[:, : self.d1], v[:, self.d1 :]
        if self.swap:
            return torch.cat([v1 - self.net(v2), v2], dim=1)
        return torch.cat([v1, v2 - self.net(v1)], dim=1)


class VolumePreservingCoordMap(nn.Module):
    """Alternating orthogonal mixing `O_l = exp(K_l - K_l^T)` and unit-Jacobian coupling layers (`|det J| == 1`)."""

    def __init__(self, dim: int = MORPH_DIM, n_layers: int = 4, hidden: int = 48, enabled: bool = True):
        super().__init__()
        self.dim = dim
        self.enabled = enabled
        self.couplings = nn.ModuleList([
            UnitJacobianCouplingLayer(dim=dim, hidden=hidden, swap=(i % 2 == 1))
            for i in range(n_layers)
        ])
        self.skew_mats = nn.ParameterList([
            nn.Parameter(torch.zeros((dim, dim), dtype=torch.float64))
            for _ in range(n_layers)
        ])

    def _orth_all(self) -> List[torch.Tensor]:
        K_stack = torch.stack([K - K.T for K in self.skew_mats], dim=0)
        O_stack = torch.matrix_exp(K_stack)
        return [O_stack[i] for i in range(len(self.couplings))]

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if (not self.enabled) or u.shape[0] == 0:
            return u
        Os = self._orth_all()
        z = u
        for idx, cp in enumerate(self.couplings):
            z = cp(z @ Os[idx].T)
        return z

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        if (not self.enabled) or z.shape[0] == 0:
            return z
        Os = self._orth_all()
        u = z
        for idx in range(len(self.couplings) - 1, -1, -1):
            u = self.couplings[idx].inverse(u)
            u = u @ Os[idx]
        return u


class AsynchronousMultiHorizonLineageModel(nn.Module):
    """Continuous-time interphase and two-body daughter cleavage model (Sec. 2.1)."""

    def __init__(
        self,
        fov_bounds: np.ndarray,
        std_log_area: float,
        med_area_px: float = 400.0,
        enable_spindle_dipole: bool = True,
        p_miss: float = 0.035,
    ):
        super().__init__()
        self.dim = STATE_DIM
        self.d_m = MORPH_DIM
        self.std_log_area = float(std_log_area)
        self.med_area_px = float(med_area_px)
        self.enable_spindle_dipole = bool(enable_spindle_dipole)
        self.p_miss = float(p_miss)

        self.register_buffer("fov_bounds", torch.tensor(fov_bounds, dtype=torch.float64))
        e_area = torch.zeros((self.d_m,), dtype=torch.float64)
        e_area[0] = -math.log(2.0) / self.std_log_area
        self.register_buffer("e_area_halving", e_area)

        # 1. Volume-preserving invertible coordinate map
        self.coord_map = VolumePreservingCoordMap(dim=self.d_m, n_layers=4, hidden=48, enabled=True)

        # 2. Continuous-time interphase generator (B, b, Q) on R^6
        self.B_dissip = nn.Parameter(0.12 * torch.eye(self.dim, dtype=torch.float64))
        self.B_skew = nn.Parameter(torch.zeros((self.dim, self.dim), dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros((self.dim,), dtype=torch.float64))

        init_q_diag = torch.full((self.dim,), 0.35, dtype=torch.float64)
        self.raw_L_diag = nn.Parameter(torch.log(torch.expm1(init_q_diag)))
        self.raw_L_tril = nn.Parameter(torch.zeros((self.dim, self.dim), dtype=torch.float64))

        # 3. Marginal latent morphology statistics (mu_0, Sigma_0)
        self.register_buffer("mu0_morph", torch.zeros((self.d_m,), dtype=torch.float64))
        self.register_buffer("cov0_morph", torch.eye(self.d_m, dtype=torch.float64))

        # 4. Daughter common-mode reset and separation parameters
        self.delta_div_res = nn.Parameter(torch.zeros((self.d_m,), dtype=torch.float64))
        self.register_buffer("sigma_sis_diag", torch.full((self.d_m,), 0.38, dtype=torch.float64))
        init_cm_extra = torch.tensor([0.20, 0.20, 0.55, 0.28, 0.28, 0.28], dtype=torch.float64)
        self.register_buffer("sigma_cm_extra", init_cm_extra)
        self.register_buffer("sigma_sep", torch.tensor(0.85, dtype=torch.float64))
        self.register_buffer("beta_axis", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("rho_entry", torch.tensor(0.022, dtype=torch.float64))

        # Continuous-time hazards `lambda(z_m)` (mitosis) and `kappa(z_m)` (interior apoptosis)
        self.w_div = nn.Parameter(torch.zeros((self.d_m,), dtype=torch.float64))
        self.b_div = nn.Parameter(torch.tensor(-3.6, dtype=torch.float64))
        self.w_dead = nn.Parameter(torch.zeros((self.d_m,), dtype=torch.float64))
        self.b_dead = nn.Parameter(torch.tensor(-4.5, dtype=torch.float64))

        gl_x, gl_w = np.polynomial.legendre.leggauss(64)
        self.register_buffer("quad_01_x", torch.tensor(0.5 * (gl_x + 1.0), dtype=torch.float64))
        self.register_buffer("quad_01_w", torch.tensor(0.5 * gl_w, dtype=torch.float64))

        gl4_x, gl4_w = np.polynomial.legendre.leggauss(4)
        self.tau_frac_nodes = 0.5 * (gl4_x + 1.0)
        self.tau_frac_weights = 0.5 * gl4_w

    def batch_map_frames(
        self,
        x_pos_list: List[torch.Tensor],
        u_all_cat: torch.Tensor,
        counts: List[int],
    ) -> List[torch.Tensor]:
        if u_all_cat.shape[0] > 0:
            zm_all = self.coord_map(u_all_cat)
        else:
            zm_all = u_all_cat
        out: List[torch.Tensor] = []
        off = 0
        for xp, cnt in zip(x_pos_list, counts):
            if cnt == 0:
                out.append(torch.zeros((0, self.dim), dtype=torch.float64, device=xp.device))
            else:
                out.append(torch.cat([xp, zm_all[off : off + cnt]], dim=1))
                off += cnt
        return out

    def generator_B(self) -> torch.Tensor:
        eye = torch.eye(self.dim, dtype=torch.float64, device=self.b.device)
        G = self.B_dissip
        S = 0.015 * eye - G @ torch.linalg.solve(eye + (G.T @ G) / 8.0, G.T)
        A = self.B_skew - self.B_skew.T
        return S + A

    def diffusion_Q(self) -> torch.Tensor:
        eye = torch.eye(self.dim, dtype=torch.float64, device=self.b.device)
        d_pos = F.softplus(self.raw_L_diag) + 1e-3
        L = torch.tril(self.raw_L_tril, diagonal=-1) + torch.diag(d_pos)
        return L @ L.T + 1e-5 * eye

    def van_loan_step(self, h: torch.Tensor | float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Closed-form Gaussian transition `(A_h, a_h, C_h)` via Van Loan (1978) block matrix exponential."""
        d = self.dim
        B = self.generator_B()
        Q = self.diffusion_Q()
        device = B.device
        eye = torch.eye(d, dtype=torch.float64, device=device)
        h_t = h if isinstance(h, torch.Tensor) else torch.tensor(float(h), dtype=torch.float64, device=device)
        h_t = h_t.clamp(1e-4, 24.0)

        zero_dd = torch.zeros((d, d), dtype=torch.float64, device=device)
        M_cov = torch.cat([
            torch.cat([B, Q], dim=1),
            torch.cat([zero_dd, -B.T], dim=1),
        ], dim=0) * h_t
        E_cov = torch.matrix_exp(M_cov)
        A_h = E_cov[:d, :d]
        U_h = E_cov[:d, d:]
        C_h = 0.5 * (U_h @ A_h.T + (U_h @ A_h.T).T) + 1e-5 * eye

        M_aff = torch.zeros((d + 1, d + 1), dtype=torch.float64, device=device)
        M_aff[:d, :d] = B * h_t
        M_aff[:d, d] = self.b * h_t
        a_h = torch.matrix_exp(M_aff)[:d, d]
        return A_h, a_h, C_h

    def equal_step_powers(self, max_m: int = 5, base_h: float = 1.0) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Evaluate one matrix exponential at `base_h` and build spans `m = 1..max_m` by semigroup recursion."""
        A1, a1, C1 = self.van_loan_step(base_h)
        out = {1: (A1, a1, C1)}
        Am, am, Cm = A1, a1, C1
        eye = torch.eye(self.dim, dtype=torch.float64, device=A1.device)
        for m in range(2, max_m + 1):
            am = A1 @ am + a1
            Cm = 0.5 * ((A1 @ Cm @ A1.T + C1) + (A1 @ Cm @ A1.T + C1).T) + 1e-6 * eye
            Am = A1 @ Am
            out[m] = (Am, am, Cm)
        return out

    def hazards(self, z_morph: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if z_morph.shape[0] == 0:
            z0 = torch.zeros((0,), dtype=torch.float64, device=z_morph.device)
            return z0, z0
        lam = 0.45 * torch.sigmoid(z_morph @ self.w_div + self.b_div) + 1e-5
        kap = 0.40 * torch.sigmoid(z_morph @ self.w_dead + self.b_dead) + 1e-5
        return lam, kap

    def integrated_survival_hazards(
        self,
        z_src: torch.Tensor,
        h_val: float,
        A_half: Optional[torch.Tensor] = None,
        a_half: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if z_src.shape[0] == 0:
            z0 = torch.zeros((0,), dtype=torch.float64, device=z_src.device)
            return z0, z0
        lam0, kap0 = self.hazards(z_src[:, 2:])
        if A_half is None or a_half is None:
            A_half, a_half, _ = self.van_loan_step(0.5 * h_val)
        z_mid = z_src @ A_half.T + a_half.unsqueeze(0)
        A_full = A_half @ A_half
        a_full = A_half @ a_half + a_half
        z_end = z_src @ A_full.T + a_full.unsqueeze(0)
        lam_m, kap_m = self.hazards(z_mid[:, 2:])
        lam_e, kap_e = self.hazards(z_end[:, 2:])
        int_lam = float(h_val) * (lam0 + 4.0 * lam_m + lam_e) / 6.0
        int_kap = float(h_val) * (kap0 + 4.0 * kap_m + kap_e) / 6.0
        return int_lam, int_kap

    def fov_exit_and_entry_density(
        self,
        z_src: torch.Tensor,
        z_tgt: torch.Tensor,
        A_h: torch.Tensor,
        a_h: torch.Tensor,
        C_h: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xmin, xmax, ymin, ymax = self.fov_bounds[0], self.fov_bounds[1], self.fov_bounds[2], self.fov_bounds[3]
        sig_x = torch.sqrt(C_h[0, 0].clamp_min(1e-5))
        sig_y = torch.sqrt(C_h[1, 1].clamp_min(1e-5))

        if z_src.shape[0] > 0:
            mu_fwd = z_src @ A_h.T + a_h.unsqueeze(0)
            mux, muy = mu_fwd[:, 0], mu_fwd[:, 1]
            pin_x = (torch.special.ndtr((xmax - mux) / sig_x) - torch.special.ndtr((xmin - mux) / sig_x)).clamp(1e-6, 1.0)
            pin_y = (torch.special.ndtr((ymax - muy) / sig_y) - torch.special.ndtr((ymin - muy) / sig_y)).clamp(1e-6, 1.0)
            p_exit = (1.0 - 0.9995 * (pin_x * pin_y)).clamp(1e-10, 0.995)
        else:
            p_exit = torch.zeros((0,), dtype=torch.float64, device=C_h.device)

        eps_interior = 2.5e-4
        qx = xmin + (xmax - xmin) * self.quad_01_x
        qy = ymin + (ymax - ymin) * self.quad_01_x
        pin_qx = (torch.special.ndtr((xmax - qx) / sig_x) - torch.special.ndtr((xmin - qx) / sig_x)).clamp(1e-6, 1.0)
        pin_qy = (torch.special.ndtr((ymax - qy) / sig_y) - torch.special.ndtr((ymin - qy) / sig_y)).clamp(1e-6, 1.0)
        int_pin_x = (xmax - xmin) * torch.sum(self.quad_01_w * pin_qx)
        int_pin_y = (ymax - ymin) * torch.sum(self.quad_01_w * pin_qy)
        area_tot = (xmax - xmin) * (ymax - ymin)
        Z_bdr = (area_tot - (1.0 - eps_interior) * int_pin_x * int_pin_y).clamp_min(1e-4)

        if z_tgt.shape[0] > 0:
            tx, ty = z_tgt[:, 0], z_tgt[:, 1]
            pin_tx = (torch.special.ndtr((xmax - tx) / sig_x) - torch.special.ndtr((xmin - tx) / sig_x)).clamp(1e-6, 1.0)
            pin_ty = (torch.special.ndtr((ymax - ty) / sig_y) - torch.special.ndtr((ymin - ty) / sig_y)).clamp(1e-6, 1.0)
            p_en_raw = (1.0 - (1.0 - eps_interior) * (pin_tx * pin_ty)).clamp(eps_interior, 0.999)

            n_tgt_scale = max(float(z_tgt.shape[0]), 1.0)
            rho_bdr = self.rho_entry.clamp(1e-3, 0.35)
            rho_int = 8.0e-4
            spatial_arrival = n_tgt_scale * (rho_bdr * (p_en_raw / Z_bdr) + rho_int / area_tot)
            nll_pos_arrival = -torch.log(spatial_arrival.clamp_min(1e-12))

            zm_t = z_tgt[:, 2:]
            L_0 = torch.linalg.cholesky(self.cov0_morph)
            logdet_0 = 2.0 * torch.log(torch.diagonal(L_0)).sum()
            w_0 = torch.linalg.solve_triangular(L_0, (zm_t - self.mu0_morph.unsqueeze(0)).T, upper=False).T
            nll_morph_0 = morph_student_t_nll_torch(w_0.square().sum(dim=1), logdet_0)
            nll_entry = nll_pos_arrival + nll_morph_0
        else:
            p_en_raw = torch.zeros((0,), dtype=torch.float64, device=C_h.device)
            nll_entry = torch.zeros((0,), dtype=torch.float64, device=C_h.device)

        return p_exit, p_en_raw, nll_entry

    @torch.no_grad()
    def build_subframe_branching_quadrature(
        self,
        h_val: float,
        C_h: torch.Tensor,
        extra_daughter2_cov: Optional[torch.Tensor] = None,
    ) -> List[Dict]:
        """Precompute 4-node Gauss-Legendre sub-frame branching quadrature on `(0, h_val)`."""
        device = C_h.device
        eye = torch.eye(self.dim, dtype=torch.float64, device=device)
        eye_m = torch.eye(self.d_m, dtype=torch.float64, device=device)

        fracs = self.tau_frac_nodes.tolist()
        weights = self.tau_frac_weights.tolist()

        sig_sep = max(float(self.sigma_sep.item()), 0.18)
        cm_extra = self.sigma_cm_extra.clone()
        cm_extra[:POS_DIM] = 0.24 * sig_sep
        Sigma_reset = torch.diag(cm_extra.square())
        Sigma_sis0 = torch.diag(self.sigma_sis_diag.clamp_min(0.12).square())

        extra_full = 0.5 * extra_daughter2_cov if extra_daughter2_cov is not None else None
        extra_mm = 0.5 * extra_daughter2_cov[POS_DIM:, POS_DIM:] if extra_daughter2_cov is not None else None
        extra_w_pos = 0.25 * float((extra_daughter2_cov[0, 0] + extra_daughter2_cov[1, 1]).item()) if extra_daughter2_cov is not None else 0.0

        B_np = self.generator_B().cpu().numpy()
        quad_nodes: List[Dict] = []
        for theta_q, w_gl in zip(fracs, weights):
            tau_q = max(1e-4, float(theta_q) * float(h_val))
            s_q = max(1e-4, float(h_val) - tau_q)
            A_tau, a_tau, C_tau = self.van_loan_step(tau_q)
            A_s, a_s, C_s = self.van_loan_step(s_q)

            C_base_plus = 2.0 * (A_s @ C_tau @ A_s.T) + C_s
            Sigma_plus = C_base_plus + 2.0 * (A_s @ Sigma_reset @ A_s.T) + 1e-5 * eye
            if extra_full is not None:
                Sigma_plus = Sigma_plus + extra_full
            L_zp = np.linalg.cholesky(Sigma_plus.cpu().numpy())
            L_zp_inv_T = np.linalg.inv(L_zp).T
            const_zp = 0.5 * (self.dim * math.log(2.0 * math.pi) + 2.0 * float(np.log(np.diag(L_zp)).sum()))

            As_mm = A_s[POS_DIM:, POS_DIM:]
            Cs_mm = C_s[POS_DIM:, POS_DIM:]
            Sigma_minus_m = Cs_mm + (As_mm @ Sigma_sis0 @ As_mm.T) + 1e-5 * eye_m
            if extra_mm is not None:
                Sigma_minus_m = Sigma_minus_m + extra_mm
            L_sis = np.linalg.cholesky(Sigma_minus_m.cpu().numpy())
            L_sis_inv_T = np.linalg.inv(L_sis).T
            const_sis = 0.5 * (self.d_m * math.log(2.0 * math.pi) + 2.0 * float(np.log(np.diag(L_sis)).sum()))

            As_pp = A_s[:POS_DIM, :POS_DIM].cpu().numpy()
            alpha2_q = max(0.05, 0.5 * float(np.sum(As_pp * As_pp)))
            v_q = alpha2_q * (sig_sep * sig_sep)
            w_q = max(0.0, 0.5 * float((C_s[0, 0] + C_s[1, 1]).item())) + extra_w_pos

            A_s_inv = torch.matrix_exp(torch.tensor(-s_q * B_np, dtype=torch.float64, device=device)).cpu().numpy()

            quad_nodes.append({
                "theta": float(theta_q),
                "tau": tau_q,
                "s": s_q,
                "log_w": math.log(max(float(w_gl), 1e-12)),
                "A_tau": A_tau,
                "a_tau": a_tau,
                "A_s": A_s,
                "a_s": a_s,
                "A_s_np": A_s.cpu().numpy(),
                "a_s_np": a_s.cpu().numpy(),
                "A_s_inv_np": A_s_inv,
                "L_zp_inv_T": L_zp_inv_T,
                "const_zp": const_zp,
                "L_sis_inv_T": L_sis_inv_T,
                "const_sis": const_sis,
                "alpha2": alpha2_q,
                "v_q": v_q,
                "w_q": w_q,
            })
        return quad_nodes

    def division_common_mode_mean_at_node(self, z_src: torch.Tensor, qnode: Dict) -> torch.Tensor:
        if z_src.shape[0] == 0:
            return z_src
        mu_tau = z_src @ qnode["A_tau"].T + qnode["a_tau"].unsqueeze(0)
        u_tau_minus = self.coord_map.inverse(mu_tau[:, 2:])
        u_tau_plus = u_tau_minus + (self.e_area_halving + self.delta_div_res).unsqueeze(0)
        z_tau_plus = torch.cat([mu_tau[:, :2], self.coord_map(u_tau_plus)], dim=1)
        return z_tau_plus @ qnode["A_s"].T + qnode["a_s"].unsqueeze(0)

    @torch.no_grad()
    def refresh_marginal_stats(self, z_list: List[torch.Tensor]) -> None:
        non_empty = [z[:, 2:].detach() for z in z_list if z.shape[0] > 0]
        if not non_empty:
            return
        all_zm = torch.cat(non_empty, dim=0)
        mu = all_zm.mean(dim=0)
        centered = all_zm - mu.unsqueeze(0)
        cov = (centered.T @ centered) / max(float(all_zm.shape[0]), 1.0)
        eye = torch.eye(self.d_m, dtype=torch.float64, device=all_zm.device)
        cov_reg = 0.85 * cov + 0.15 * torch.diag(torch.diagonal(cov).clamp_min(0.1)) + 1e-2 * eye
        self.mu0_morph.copy_(mu)
        self.cov0_morph.copy_(cov_reg)

    @torch.no_grad()
    def enumerate_and_score_branching(
        self,
        z_src: torch.Tensor,
        z_tgt: torch.Tensor,
        A_h: torch.Tensor,
        a_h: torch.Tensor,
        C_h: torch.Tensor,
        h_val: float,
        p_exit_src: torch.Tensor,
        q_orient_src: Optional[np.ndarray] = None,
        max_per_mother: int = 5,
        extra_nll_penalty: float = 0.0,
        quad_nodes: Optional[List[Dict]] = None,
        z_tgt_second: Optional[torch.Tensor] = None,
        extra_jacobian_nll: float = 0.0,
    ) -> List[Tuple[int, int, int, float, float, np.ndarray]]:
        """Score candidate `1 -> 2` daughter sets `{j1, j2}` under sub-frame quadrature (Eq. 2)."""
        ns, nt1 = z_src.shape[0], z_tgt.shape[0]
        asymmetric_mode = (z_tgt_second is not None)
        nt2 = z_tgt_second.shape[0] if asymmetric_mode else nt1
        if ns == 0 or nt1 == 0 or nt2 == 0 or (not asymmetric_mode and nt1 < 2):
            return []

        int_lam, int_kap = self.integrated_survival_hazards(z_src, h_val)
        obs_factor = 1.0 if asymmetric_mode else ((1.0 - self.p_miss) ** 2)
        p_div_fate = ((1.0 - p_exit_src) * torch.exp(-int_kap) * (1.0 - torch.exp(-int_lam)) * obs_factor).clamp_min(1e-8)
        nll_div_fate = (-torch.log(p_div_fate)).cpu().numpy() + float(extra_nll_penalty) + float(extra_jacobian_nll)

        if quad_nodes is None:
            quad_nodes = self.build_subframe_branching_quadrature(h_val, C_h)
        Q_n = len(quad_nodes)
        mu_cm_per_q = [self.division_common_mode_mean_at_node(z_src, qn).cpu().numpy() for qn in quad_nodes]
        mu_pos_anchor = 0.5 * (mu_cm_per_q[0][:, :2] + mu_cm_per_q[-1][:, :2])

        zt1_np = z_tgt.cpu().numpy()
        zt2_np = z_tgt_second.cpu().numpy() if asymmetric_mode else zt1_np

        sig_sep = max(float(self.sigma_sep.item()), 0.18)
        rad_gate = min(6.0, max(3.0, 3.2 * sig_sep + 2.7 * math.sqrt(float((C_h[0, 0] + C_h[1, 1]).item()))))
        rad_gate_sq = rad_gate * rad_gate
        xt1_pos = zt1_np[:, :2]
        xt2_pos = zt2_np[:, :2]

        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        sqrt2 = math.sqrt(2.0)
        ln2 = math.log(2.0)
        beta_ax = float(self.beta_axis.item()) if self.enable_spindle_dipole else 0.0
        thetas_arr = np.asarray([qn["theta"] for qn in quad_nodes], dtype=np.float64)
        triu_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        hyperedges: List[Tuple[int, int, int, float, float, np.ndarray]] = []
        for i in range(ns):
            anc = mu_pos_anchor[i][None, :]
            d1_sq = np.sum((xt1_pos - anc) ** 2, axis=1)
            c1 = np.where(d1_sq <= rad_gate_sq)[0]
            if len(c1) > 12:
                c1 = np.sort(c1[np.argpartition(d1_sq[c1], 12)[:12]])

            if not asymmetric_mode:
                mc = len(c1)
                if mc < 2:
                    continue
                if mc not in triu_cache:
                    triu_cache[mc] = np.triu_indices(mc, k=1)
                ia, ib = triu_cache[mc]
                j1_arr = c1[ia]
                j2_arr = c1[ib]
            else:
                if len(c1) == 0:
                    continue
                d2_sq = np.sum((xt2_pos - anc) ** 2, axis=1)
                c2 = np.where(d2_sq <= rad_gate_sq)[0]
                if len(c2) == 0:
                    continue
                if len(c2) > 10:
                    c2 = np.sort(c2[np.argpartition(d2_sq[c2], 10)[:10]])
                g1, g2 = np.meshgrid(c1, c2, indexing="ij")
                j1_arr = g1.ravel()
                j2_arr = g2.ravel()

            z1 = zt1_np[j1_arr]
            z2 = zt2_np[j2_arr]
            z_plus = (z1 + z2) * inv_sqrt2
            z_minus = (z1 - z2) * inv_sqrt2
            zm_pos = z_minus[:, :POS_DIM]
            zm_diff = z_minus[:, POS_DIM:]
            q_mom = q_orient_src[i] if (q_orient_src is not None and self.enable_spindle_dipole) else None

            log_q_terms = np.empty((Q_n, len(j1_arr)), dtype=np.float64)
            for qi, qn in enumerate(quad_nodes):
                w_zp = (z_plus - (sqrt2 * mu_cm_per_q[qi][i])[None, :]) @ qn["L_zp_inv_T"]
                nll_zp = 0.5 * np.sum(w_zp * w_zp, axis=1) + qn["const_zp"]

                w_sis = zm_diff @ qn["L_sis_inv_T"]
                nll_sis = 0.5 * np.sum(w_sis * w_sis, axis=1) + qn["const_sis"]

                nll_sep = bingham_maxwell_ou_2d_nll_np(zm_pos, qn["v_q"], qn["w_q"], q_mom, beta_ax)
                log_q_terms[qi] = qn["log_w"] - (nll_zp + nll_sis + nll_sep)

            max_lq = np.max(log_q_terms, axis=0)
            exp_lq = np.exp(np.clip(log_q_terms - max_lq[None, :], -60.0, 0.0))
            sum_exp = np.maximum(np.sum(exp_lq, axis=0), 1e-30)
            log_int_density = max_lq + np.log(sum_exp)
            q_post = exp_lq / sum_exp[None, :]
            tau_hat_frac = np.sum(thetas_arr[:, None] * q_post, axis=0)

            # For ordered asymmetric `(j1@t+1, j2@t+2)`, symmetry factor `2 * p(1-p)` is already in `extra_nll_penalty`
            sym_bonus = 0.0 if asymmetric_mode else ln2
            tot_div_nll = float(nll_div_fate[i]) - (sym_bonus + log_int_density)

            n_keep = min(max_per_mother, len(tot_div_nll))
            top_idx = np.argsort(tot_div_nll)[:n_keep]
            for idx_p in top_idx:
                hyperedges.append((
                    i,
                    int(j1_arr[idx_p]),
                    int(j2_arr[idx_p]),
                    float(tot_div_nll[idx_p]),
                    float(tau_hat_frac[idx_p]),
                    q_post[:, idx_p].copy(),
                ))

        return hyperedges

    @staticmethod
    def _solve_bethe_offspring_set_sinkhorn(
        c_pair_np: np.ndarray,
        c_leave_np: np.ndarray,
        c_entry_np: np.ndarray,
        he_list: List[Tuple[int, int, int, float, float, np.ndarray]],
        temp: float = 0.65,
        n_iters: int = 28,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float], np.ndarray, np.ndarray]:
        """Hypergraph Bethe Sinkhorn over offspring sets `Y_i in {empty, {j}, {j1, j2}}`."""
        ns, nt = c_pair_np.shape
        inv_t = 1.0 / float(temp)

        keep_mask = np.zeros((ns, nt), dtype=bool)
        k_row = min(12, nt)
        row_part = np.argpartition(c_pair_np, k_row - 1, axis=1)[:, :k_row]
        keep_mask[np.arange(ns)[:, None], row_part] = True
        k_col = min(6, ns)
        col_part = np.argpartition(c_pair_np, k_col - 1, axis=0)[:k_col, :]
        keep_mask[col_part, np.arange(nt)[None, :]] = True
        e1_i, e1_j = np.nonzero(keep_mask)
        e1_c = c_pair_np[e1_i, e1_j]

        M2 = len(he_list)
        if M2 > 0:
            e2_i = np.asarray([h[0] for h in he_list], dtype=np.int32)
            e2_j1 = np.asarray([h[1] for h in he_list], dtype=np.int32)
            e2_j2 = np.asarray([h[2] for h in he_list], dtype=np.int32)
            e2_c = np.asarray([h[3] for h in he_list], dtype=np.float64)
        else:
            e2_i = e2_j1 = e2_j2 = np.zeros((0,), dtype=np.int32)
            e2_c = np.zeros((0,), dtype=np.float64)

        use_2body = M2 > 0
        psi = np.zeros((nt,), dtype=np.float64)
        log_k0 = -c_leave_np * inv_t

        for it in range(n_iters):
            log_w1 = (-e1_c + psi[e1_j]) * inv_t
            log_w2 = (-e2_c + psi[e2_j1] + psi[e2_j2]) * inv_t if use_2body else np.zeros((0,), dtype=np.float64)

            row_max = log_k0.copy()
            np.maximum.at(row_max, e1_i, log_w1)
            if use_2body:
                np.maximum.at(row_max, e2_i, log_w2)

            sum_exp = np.exp(np.clip(log_k0 - row_max, -80.0, 0.0))
            w1_exp = np.exp(np.clip(log_w1 - row_max[e1_i], -80.0, 0.0))
            np.add.at(sum_exp, e1_i, w1_exp)
            if use_2body:
                w2_exp = np.exp(np.clip(log_w2 - row_max[e2_i], -80.0, 0.0))
                np.add.at(sum_exp, e2_i, w2_exp)
            else:
                w2_exp = np.zeros((0,), dtype=np.float64)

            inv_Z = 1.0 / np.maximum(sum_exp, 1e-30)
            q1_e = w1_exp * inv_Z[e1_i]
            q2_e = w2_exp * inv_Z[e2_i] if use_2body else w2_exp

            q_arr = np.exp(np.clip((-c_entry_np + psi) * inv_t, -80.0, 60.0))
            col_claim = q_arr.copy()
            np.add.at(col_claim, e1_j, q1_e)
            if use_2body:
                np.add.at(col_claim, e2_j1, q2_e)
                np.add.at(col_claim, e2_j2, q2_e)

            damp = 0.85 if (not use_2body) else 0.65
            err = np.log(np.maximum(col_claim, 1e-30))
            psi = psi - damp * float(temp) * err
            if it >= 6 and float(np.max(np.abs(col_claim - 1.0))) < 1e-3:
                break

        log_w1 = (-e1_c + psi[e1_j]) * inv_t
        row_max_nd = log_k0.copy()
        np.maximum.at(row_max_nd, e1_i, log_w1)
        sum_exp_nd = np.exp(np.clip(log_k0 - row_max_nd, -80.0, 0.0))
        w1_nd = np.exp(np.clip(log_w1 - row_max_nd[e1_i], -80.0, 0.0))
        np.add.at(sum_exp_nd, e1_i, w1_nd)
        row_nondiv_eff_nll = -float(temp) * (row_max_nd + np.log(np.maximum(sum_exp_nd, 1e-30)))

        if use_2body:
            log_w2 = (-e2_c + psi[e2_j1] + psi[e2_j2]) * inv_t
            row_max = np.maximum(row_max_nd, -1e18)
            np.maximum.at(row_max, e2_i, log_w2)
            sum_exp = np.exp(np.clip(log_k0 - row_max, -80.0, 0.0))
            w1_exp = np.exp(np.clip(log_w1 - row_max[e1_i], -80.0, 0.0))
            np.add.at(sum_exp, e1_i, w1_exp)
            w2_exp = np.exp(np.clip(log_w2 - row_max[e2_i], -80.0, 0.0))
            np.add.at(sum_exp, e2_i, w2_exp)
            inv_Z = 1.0 / np.maximum(sum_exp, 1e-30)
            q1_mat = np.zeros((ns, nt), dtype=np.float64)
            q1_mat[e1_i, e1_j] = w1_exp * inv_Z[e1_i]
            q2_vals = w2_exp * inv_Z[e2_i]
            r_div = np.zeros((ns,), dtype=np.float64)
            np.add.at(r_div, e2_i, q2_vals)
            r_div = np.clip(r_div, 0.0, 0.999)
            q2_list = [float(v) for v in q2_vals]
            col_matched = q1_mat.sum(axis=0).copy()
            np.add.at(col_matched, e2_j1, q2_vals)
            np.add.at(col_matched, e2_j2, q2_vals)
        else:
            inv_Z_nd = 1.0 / np.maximum(sum_exp_nd, 1e-30)
            q1_mat = np.zeros((ns, nt), dtype=np.float64)
            q1_mat[e1_i, e1_j] = w1_nd * inv_Z_nd[e1_i]
            r_div = np.zeros((ns,), dtype=np.float64)
            q2_list = []
            col_matched = np.clip(q1_mat.sum(axis=0), 0.0, 1.0)

        prob_entered = np.clip(1.0 - col_matched, 0.0, 1.0)
        return q1_mat, r_div, prob_entered, q2_list, psi, row_nondiv_eff_nll

    @torch.no_grad()
    def e_step_regime_posteriors(self, z_list: List[torch.Tensor], obs_frames: List[Dict]) -> Dict:
        """Compute sub-stochastic continuation posteriors and daughter pullback samples across the sequence."""
        T = len(z_list)
        device = self.b.device
        powers = self.equal_step_powers(max_m=4, base_h=1.0)
        A1, a1, C1 = powers[1]
        L_C1 = torch.linalg.cholesky(C1)
        shared_quad_1 = self.build_subframe_branching_quadrature(1.0, C1)

        Q_sub_cont_list: List[Optional[torch.Tensor]] = []

        div_samples_res: List[np.ndarray] = []
        div_samples_sis: List[np.ndarray] = []
        div_samples_sep2: List[float] = []
        div_samples_q0: List[np.ndarray] = []
        div_samples_qsep: List[np.ndarray] = []
        div_samples_weight: List[float] = []

        all_zm_for_haz: List[torch.Tensor] = []
        all_r_div_for_haz: List[float] = []
        all_r_dead_for_haz: List[float] = []
        entry_fracs: List[float] = []
        adj_records = []

        for k in range(T - 1):
            zs, zt = z_list[k], z_list[k + 1]
            ns, nt = zs.shape[0], zt.shape[0]
            if ns == 0 or nt == 0:
                adj_records.append(None)
                Q_sub_cont_list.append(None)
                continue

            mu_s = zs @ A1.T + a1.unsqueeze(0)
            nll_cont_target = split_pos_gauss_morph_t_nll_torch(mu_s, zt, L_C1)
            p_exit, p_en_bdr_raw, nll_entry = self.fov_exit_and_entry_density(zs, zt, A1, a1, C1)
            int_lam, int_kap = self.integrated_survival_hazards(zs, 1.0)

            p_cont_out = ((1.0 - p_exit) * torch.exp(-(int_kap + int_lam)) * (1.0 - self.p_miss)).clamp_min(1e-8)
            p_miss_out = ((1.0 - p_exit) * torch.exp(-(int_kap + int_lam)) * self.p_miss).clamp_min(1e-8)
            p_apop_out = ((1.0 - p_exit) * (1.0 - torch.exp(-int_kap))).clamp_min(1e-8)

            c_pair = -torch.log(p_cont_out).unsqueeze(1) + nll_cont_target
            p_leave_tot = (p_exit + p_miss_out + p_apop_out).clamp(1e-6, 0.9999)
            c_leave = -torch.log(p_leave_tot)

            q_ori_k = obs_frames[k].get("q_orient", None)
            he_list = self.enumerate_and_score_branching(
                zs, zt, A1, a1, C1, 1.0, p_exit, q_orient_src=q_ori_k, max_per_mother=4, quad_nodes=shared_quad_1
            )

            q1_np, r_div, prob_entered_np, q2_weights, _psi, _rnd = self._solve_bethe_offspring_set_sinkhorn(
                c_pair.cpu().numpy(),
                c_leave.cpu().numpy(),
                nll_entry.cpu().numpy(),
                he_list,
                temp=0.65,
                n_iters=28,
            )
            prob_matched_1step_np = np.clip(q1_np.sum(axis=1), 0.0, 1.0)
            q1_sub_t = torch.tensor(q1_np, dtype=torch.float64, device=device)

            bdr_mask_np = (p_en_bdr_raw.cpu().numpy() > 0.15).astype(np.float64)
            entry_fracs.append(float(np.sum(prob_entered_np * bdr_mask_np) / max(float(nt), 1.0)))

            if he_list and shared_quad_1:
                zt_np = zt.cpu().numpy()
                zs_np = zs.cpu().numpy()
                selected_he = []
                used_m_em, used_t_em = set(), set()
                for idx_h in np.argsort(-np.asarray(q2_weights, dtype=np.float64)):
                    w2 = float(q2_weights[int(idx_h)])
                    if w2 < 0.18:
                        break
                    i_m, j1, j2, _tc, _th, q_post_vec = he_list[int(idx_h)]
                    if (i_m in used_m_em) or (j1 in used_t_em) or (j2 in used_t_em):
                        continue
                    used_m_em.add(i_m)
                    used_t_em.add(j1)
                    used_t_em.add(j2)
                    selected_he.append((i_m, j1, j2, w2, q_post_vec))

                if selected_he:
                    Q_n = len(shared_quad_1)
                    M_sel = len(selected_he)
                    im_arr = np.asarray([x[0] for x in selected_he], dtype=np.int32)
                    j1_s = np.asarray([x[1] for x in selected_he], dtype=np.int32)
                    j2_s = np.asarray([x[2] for x in selected_he], dtype=np.int32)
                    z_bars = 0.5 * (zt_np[j1_s] + zt_np[j2_s])
                    dxy = zt_np[j1_s, :2] - zt_np[j2_s, :2]
                    rm2_s = 0.5 * np.sum(dxy ** 2, axis=1)
                    r2_raw = np.maximum(np.sum(dxy ** 2, axis=1), 1e-10)
                    q_sep_batch = np.stack([(dxy[:, 0] ** 2 - dxy[:, 1] ** 2) / r2_raw, (2.0 * dxy[:, 0] * dxy[:, 1]) / r2_raw], axis=1)
                    sis_ds = (zt_np[j1_s, 2:] - zt_np[j2_s, 2:]) / math.sqrt(2.0)
                    zs_sel = zs_np[im_arr]

                    zm_batch_list = []
                    for qn in shared_quad_1:
                        mu_tau_m = (zs_sel @ qn["A_tau"].cpu().numpy().T + qn["a_tau"].cpu().numpy()[None, :])[:, 2:]
                        z_tp_m = ((z_bars - qn["a_s_np"][None, :]) @ qn["A_s_inv_np"].T)[:, 2:]
                        zm_batch_list.append(mu_tau_m)
                        zm_batch_list.append(z_tp_m)
                    zm_cat = torch.tensor(np.vstack(zm_batch_list), dtype=torch.float64, device=device)
                    u_cat_inv = self.coord_map.inverse(zm_cat).cpu().numpy()
                    e_half_np = self.e_area_halving.cpu().numpy()

                    res_per_q, sep2_per_q = [], []
                    for qi, qn in enumerate(shared_quad_1):
                        u_tm = u_cat_inv[(2 * qi) * M_sel : (2 * qi + 1) * M_sel]
                        u_tp = u_cat_inv[(2 * qi + 1) * M_sel : (2 * qi + 2) * M_sel]
                        res_per_q.append(u_tp - (u_tm + e_half_np[None, :]))
                        sep2_per_q.append(np.maximum(0.09, rm2_s - 2.0 * qn["w_q"]) / (4.0 * qn["alpha2"]))

                    for m_idx, (im_v, _j1, _j2, w_eff, q_post_vec) in enumerate(selected_he):
                        res_acc = np.zeros((self.d_m,), dtype=np.float64)
                        sep2_acc = 0.0
                        for qi in range(Q_n):
                            pq = float(q_post_vec[qi])
                            res_acc += pq * res_per_q[qi][m_idx]
                            sep2_acc += pq * float(sep2_per_q[qi][m_idx])
                        div_samples_res.append(res_acc)
                        div_samples_sis.append(sis_ds[m_idx])
                        div_samples_sep2.append(sep2_acc)
                        div_samples_q0.append(q_ori_k[im_v] if q_ori_k is not None else np.zeros((2,)))
                        div_samples_qsep.append(q_sep_batch[m_idx])
                        div_samples_weight.append(w_eff)

            Q_sub_cont_list.append(q1_sub_t)
            adj_records.append({
                "prob_matched_1step": prob_matched_1step_np,
                "prob_entered_next": prob_entered_np,
                "p_exit": p_exit.cpu().numpy(),
                "r_div": r_div,
            })

        for k in range(T - 1):
            rec = adj_records[k]
            if rec is None:
                continue
            zs = z_list[k]
            ns = zs.shape[0]
            unmatched_prob = np.clip(1.0 - rec["prob_matched_1step"] - rec["r_div"], 0.0, 1.0)
            p_ex = rec["p_exit"]

            local_orphan_prob = np.zeros((ns,), dtype=np.float64)
            if z_list[k + 1].shape[0] > 0:
                orph1 = np.where(rec["prob_entered_next"] > 0.25)[0]
                if len(orph1) > 0:
                    d_loc = torch.cdist(zs[:, :2], z_list[k + 1][orph1, :2]).min(dim=1).values.cpu().numpy()
                    local_orphan_prob = np.exp(-0.5 * (d_loc / 1.35) ** 2)

            reappear_prob = np.zeros((ns,), dtype=np.float64)
            for m_gap in (2, 3, 4):
                if k + m_gap >= T or z_list[k + m_gap].shape[0] == 0:
                    continue
                rec_dest = adj_records[k + m_gap - 1]
                if rec_dest is None:
                    continue
                cand_orph = np.where(rec_dest["prob_entered_next"] > 0.25)[0]
                if len(cand_orph) == 0:
                    continue
                Am, am, Cm = powers[m_gap]
                Lc_m = torch.linalg.cholesky(Cm)
                mu_m = zs @ Am.T + am.unsqueeze(0)
                wm_s = torch.linalg.solve_triangular(Lc_m, mu_m.T, upper=False).T
                wm_t = torch.linalg.solve_triangular(Lc_m, z_list[k + m_gap][cand_orph].T, upper=False).T
                d2_m = (wm_s.square().sum(dim=1, keepdim=True) + wm_t.square().sum(dim=1).unsqueeze(0) - 2.0 * (wm_s @ wm_t.T)).clamp_min(0.0)
                min_d2 = d2_m.min(dim=1).values.cpu().numpy()
                p_re = np.exp(-0.5 * np.maximum(0.0, min_d2 - float(self.dim)))
                reappear_prob = np.maximum(reappear_prob, p_re)

            r_dead = unmatched_prob * (1.0 - p_ex) * (1.0 - reappear_prob) * (1.0 - local_orphan_prob)
            all_zm_for_haz.append(zs[:, 2:].detach())
            all_r_div_for_haz.extend(rec["r_div"].tolist())
            all_r_dead_for_haz.extend(r_dead.tolist())

        return {
            "Q_sub_cont": Q_sub_cont_list,
            "div_res": div_samples_res,
            "div_sis": div_samples_sis,
            "div_sep2": div_samples_sep2,
            "div_q0": div_samples_q0,
            "div_qsep": div_samples_qsep,
            "div_w": div_samples_weight,
            "haz_zm": torch.cat(all_zm_for_haz, dim=0) if all_zm_for_haz else None,
            "haz_r_div": torch.tensor(all_r_div_for_haz, dtype=torch.float64, device=device) if all_r_div_for_haz else None,
            "haz_r_dead": torch.tensor(all_r_dead_for_haz, dtype=torch.float64, device=device) if all_r_dead_for_haz else None,
            "mean_entry_frac": float(np.mean(entry_fracs)) if entry_fracs else 0.018,
        }

    @staticmethod
    def _weighted_reg_inv_cov(z: torch.Tensor, weights: torch.Tensor, base_diag: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
        w = weights / weights.sum().clamp_min(1e-12)
        n_eff = float((1.0 / (w.square().sum().clamp_min(1e-12))).item())
        mu = (w.unsqueeze(1) * z).sum(dim=0, keepdim=True)
        zc = z - mu
        cov = zc.T @ (w.unsqueeze(1) * zc)
        if n_eff > 16.0:
            shrink = 18.0 / (n_eff + 18.0)
            diag_c = torch.diag(torch.diagonal(cov).clamp_min(1e-3))
            V_reg = (1.0 - shrink) * cov + shrink * diag_c + 1e-3 * eye
        else:
            v_d = torch.diagonal(cov).clamp_min(1e-3) if n_eff >= 4.0 else base_diag
            V_reg = torch.diag((0.5 * v_d + 0.5 * base_diag).clamp_min(1e-2)) + 1e-3 * eye
        return torch.linalg.inv(V_reg)

    @torch.no_grad()
    def prepare_drift_moments(
        self,
        z_det_list: List[torch.Tensor],
        estep: Dict,
        max_span: int = 4,
    ) -> Dict:
        """Accumulate sub-stochastic survivor-semigroup multi-span moments (`Pi_{r,s} = Q_r ... Q_{s-1}`)."""
        T = len(z_det_list)
        device = self.b.device
        Q_steps = estep["Q_sub_cont"]

        eye = torch.eye(self.dim, dtype=torch.float64, device=device)
        pooled_vars = [z.var(dim=0, unbiased=False) for z in z_det_list if z.shape[0] >= 4]
        base_diag = torch.stack(pooled_vars).mean(dim=0).clamp_min(1e-2) if pooled_vars else torch.ones((self.dim,), dtype=torch.float64, device=device)

        grouped = defaultdict(list)
        n_spans = 0
        for r in range(T - 1):
            if Q_steps[r] is None or z_det_list[r].shape[0] == 0:
                continue
            Pi_rs = Q_steps[r].clone()
            zr = z_det_list[r]
            ones_r = torch.ones((zr.shape[0], 1), dtype=torch.float64, device=device)
            Fr = torch.cat([zr, ones_r], dim=1)

            for m in range(1, min(max_span, T - 1 - r) + 1):
                s = r + m
                if m > 1:
                    if Q_steps[s - 1] is None:
                        break
                    Pi_rs = Pi_rs @ Q_steps[s - 1]
                if z_det_list[s].shape[0] == 0:
                    continue
                mass = Pi_rs.sum()
                if float(mass.item()) < 1e-3:
                    continue
                Pi_n = Pi_rs / mass
                zs_t = z_det_list[s]
                ones_s = torch.ones((zs_t.shape[0], 1), dtype=torch.float64, device=device)
                Fs = torch.cat([zs_t, ones_s], dim=1)

                pr = Pi_n.sum(dim=1)
                qs = Pi_n.sum(dim=0)
                Vr_i = self._weighted_reg_inv_cov(zr, pr, base_diag, eye)
                Vs_i = self._weighted_reg_inv_cov(zs_t, qs, base_diag, eye)

                M_rr = Fr.T @ (pr.unsqueeze(1) * Fr)
                M_ss = Fs.T @ (qs.unsqueeze(1) * Fs)
                M_rs = Fr.T @ (Pi_n @ zs_t)
                M_sr = Fs.T @ (Pi_n.T @ zr)
                grouped[m].append((Vr_i, Vs_i, M_rr, M_ss, M_rs, M_sr))
                n_spans += 1

        if n_spans == 0:
            return {"n_spans": 0, "batched": {}}

        batched = {}
        for m, items in grouped.items():
            batched[m] = (
                torch.stack([x[0] for x in items], dim=0),
                torch.stack([x[1] for x in items], dim=0),
                torch.stack([x[2] for x in items], dim=0),
                torch.stack([x[3] for x in items], dim=0),
                torch.stack([x[4] for x in items], dim=0),
                torch.stack([x[5] for x in items], dim=0),
            )
        return {"n_spans": n_spans, "batched": batched}

    def multi_span_drift_loss_from_moments(self, cache: Dict) -> torch.Tensor:
        device = self.b.device
        if cache["n_spans"] == 0:
            return torch.tensor(0.0, dtype=torch.float64, device=device, requires_grad=True)

        eye = torch.eye(self.dim, dtype=torch.float64, device=device)
        powers = self.equal_step_powers(max_m=max(cache["batched"].keys()), base_h=1.0)

        total_loss = torch.tensor(0.0, dtype=torch.float64, device=device)
        for m, (Vr_b, Vs_b, Mrr_b, Mss_b, Mrs_b, Msr_b) in cache["batched"].items():
            Am, am, _ = powers[m]
            Wm = torch.cat([Am, am.unsqueeze(1)], dim=1)
            P_fwd = Wm.T @ Vs_b @ Wm
            f_term = (Mrr_b * P_fwd).sum(dim=(-2, -1)) - 2.0 * ((Mrs_b @ Vs_b) * Wm.T.unsqueeze(0)).sum(dim=(-2, -1))
            total_loss = total_loss + f_term.sum()

            Am_inv = torch.linalg.solve(Am + 1e-7 * eye, eye)
            bm_inv = -(Am_inv @ am)
            Wm_inv = torch.cat([Am_inv, bm_inv.unsqueeze(1)], dim=1)
            P_rev = Wm_inv.T @ Vr_b @ Wm_inv
            r_term = (Mss_b * P_rev).sum(dim=(-2, -1)) - 2.0 * ((Msr_b @ Vr_b) * Wm_inv.T.unsqueeze(0)).sum(dim=(-2, -1))
            total_loss = total_loss + r_term.sum()

        reg = 1e-3 * (self.B_dissip.square().sum() + self.B_skew.square().sum() + self.b.square().sum())
        return total_loss / float(cache["n_spans"]) + reg

    def sequence_coordinate_and_diffusion_loss(
        self,
        x_pos_list: List[torch.Tensor],
        u_all_cat: torch.Tensor,
        counts: List[int],
        estep: Dict,
        device: torch.device,
    ) -> torch.Tensor:
        z_list = self.batch_map_frames(x_pos_list, u_all_cat, counts)
        T = len(z_list)
        Q_steps = estep["Q_sub_cont"]

        B_det = self.generator_B().detach()
        b_det = self.b.detach()
        Q_cur = self.diffusion_Q()
        d = self.dim
        eye = torch.eye(d, dtype=torch.float64, device=device)
        zero_dd = torch.zeros((d, d), dtype=torch.float64, device=device)

        M_cov = torch.cat([
            torch.cat([B_det, Q_cur], dim=1),
            torch.cat([zero_dd, -B_det.T], dim=1),
        ], dim=0)
        E_cov = torch.matrix_exp(M_cov)
        A1_d = E_cov[:d, :d]
        U1_d = E_cov[:d, d:]
        C1_q = 0.5 * (U1_d @ A1_d.T + (U1_d @ A1_d.T).T) + 1e-5 * eye

        M_aff = torch.zeros((d + 1, d + 1), dtype=torch.float64, device=device)
        M_aff[:d, :d] = B_det
        M_aff[:d, d] = b_det
        a1_d = torch.matrix_exp(M_aff)[:d, d]
        L_C1 = torch.linalg.cholesky(C1_q)

        total_nll = torch.tensor(0.0, dtype=torch.float64, device=device)
        total_w = 0.0
        for k in range(T - 1):
            Qk = Q_steps[k]
            if Qk is None or z_list[k].shape[0] == 0 or z_list[k + 1].shape[0] == 0:
                continue
            mass_k = float(Qk.sum().item())
            if mass_k < 1e-3:
                continue
            mu_k = z_list[k] @ A1_d.T + a1_d.unsqueeze(0)
            nll_mat = split_pos_gauss_morph_t_nll_torch(mu_k, z_list[k + 1], L_C1)
            total_nll = total_nll + (Qk * nll_mat).sum()
            total_w += mass_k

        if total_w < 1e-3:
            return torch.tensor(0.0, dtype=torch.float64, device=device, requires_grad=True)

        reg_coord = torch.tensor(0.0, dtype=torch.float64, device=device)
        if self.coord_map.enabled:
            for p in self.coord_map.parameters():
                reg_coord = reg_coord + p.square().sum()
        return (total_nll / total_w) + 5e-4 * reg_coord

    def m_step_branching_and_hazards(self, estep: Dict) -> None:
        """Empirical-Bayes M-step update for sub-frame cleavage, spindle dipole `beta_axis`, and hazards."""
        device = self.b.device
        with torch.no_grad():
            self.rho_entry.copy_(torch.tensor(float(np.clip(estep["mean_entry_frac"], 0.003, 0.22)), dtype=torch.float64, device=device))

            if len(estep["div_w"]) > 0:
                w_arr = np.asarray(estep["div_w"], dtype=np.float64)
                w_tot = float(w_arr.sum())
                n_prior = 4.0
                res_mat = np.vstack(estep["div_res"])
                sis_mat = np.vstack(estep["div_sis"])
                sep2_arr = np.asarray(estep["div_sep2"], dtype=np.float64)

                mean_res = (w_arr[:, None] * res_mat).sum(axis=0) / (w_tot + n_prior)
                mean_res[0] = float(np.clip(mean_res[0], -1.95, 0.55))
                self.delta_div_res.copy_(torch.tensor(np.clip(mean_res, -1.95, 1.95), dtype=torch.float64, device=device))

                res_diff = res_mat - mean_res[None, :]
                cm_morph_var = ((w_arr[:, None] * (res_diff ** 2)).sum(axis=0) + n_prior * (0.35 ** 2)) / (w_tot + n_prior)
                self.sigma_cm_extra[POS_DIM:].copy_(torch.tensor(np.clip(np.sqrt(cm_morph_var), 0.20, 0.70), dtype=torch.float64, device=device))

                sis_var = ((w_arr[:, None] * (sis_mat ** 2)).sum(axis=0) + n_prior * (0.38 ** 2)) / (w_tot + n_prior)
                self.sigma_sis_diag.copy_(torch.tensor(np.clip(np.sqrt(sis_var), 0.15, 0.85), dtype=torch.float64, device=device))

                sep_var = (float(np.dot(w_arr, sep2_arr)) + n_prior * (0.85 ** 2)) / (w_tot + n_prior)
                self.sigma_sep.copy_(torch.tensor(float(np.clip(math.sqrt(sep_var), 0.30, 2.35)), dtype=torch.float64, device=device))

                if self.enable_spindle_dipole and len(estep["div_q0"]) > 0:
                    q0_m = np.vstack(estep["div_q0"])
                    qsep_m = np.vstack(estep["div_qsep"])
                    beta_hat = fit_bingham_beta_mle(q0_m, qsep_m, w_arr)
                    self.beta_axis.copy_(torch.tensor(beta_hat, dtype=torch.float64, device=device))
                else:
                    self.beta_axis.zero_()

        zm_h = estep["haz_zm"]
        if zm_h is None or zm_h.shape[0] < 8:
            return
        r_div_t = estep["haz_r_div"].clamp(2e-4, 0.44)
        r_dead_t = estep["haz_r_dead"].clamp(1e-4, 0.14)

        params_h = [self.w_div, self.b_div, self.w_dead, self.b_dead]
        opt_h = torch.optim.Adam(params_h, lr=1.5e-2)
        for _ in range(15):
            opt_h.zero_grad(set_to_none=True)
            lam, kap = self.hazards(zm_h)
            p_d = (1.0 - torch.exp(-lam)).clamp(1e-6, 1.0 - 1e-6)
            bce_d = -(r_div_t * torch.log(p_d) + (1.0 - r_div_t) * torch.log(1.0 - p_d)).mean()
            p_k = (1.0 - torch.exp(-kap)).clamp(1e-6, 1.0 - 1e-6)
            bce_k = -(r_dead_t * torch.log(p_k) + (1.0 - r_dead_t) * torch.log(1.0 - p_k)).mean()
            loss_h = bce_d + 0.05 * self.w_div.square().sum() + bce_k + 0.05 * self.w_dead.square().sum()
            loss_h.backward()
            opt_h.step()

    @torch.no_grad()
    def _build_multi_horizon_bethe_consensus(
        self,
        obs_frames: List[Dict],
        z_list: List[torch.Tensor],
        base_h: float,
        powers: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> Dict:
        """Precompute Bethe Sinkhorn duals and mutual 1-to-1 continuation backbones at spans `{1, 2, 4}`."""
        T = len(z_list)
        fwd_bb: List[Dict[int, int]] = [dict() for _ in range(T - 1)]
        bwd_bb: List[Dict[int, int]] = [dict() for _ in range(T - 1)]

        span_duals: Dict[int, List[Optional[Dict]]] = {1: [], 2: [], 4: []}
        spans_to_run = (1, 2, 4) if T >= 6 else (1,)

        for m in spans_to_run:
            Am, am, Cm = powers[m]
            hm = float(m) * float(base_h)
            L_Cm = torch.linalg.cholesky(Cm)
            A_hm_half, a_hm_half, _ = self.van_loan_step(0.5 * hm)
            qn_m = self.build_subframe_branching_quadrature(hm, Cm)

            for k in range(T - m):
                zs, zt = z_list[k], z_list[k + m]
                ns, nt = zs.shape[0], zt.shape[0]
                if ns == 0 or nt == 0:
                    span_duals[m].append(None)
                    continue
                mu_s = zs @ Am.T + am.unsqueeze(0)
                nll_c = split_pos_gauss_morph_t_nll_torch(mu_s, zt, L_Cm)
                p_ex, _, nll_en = self.fov_exit_and_entry_density(zs, zt, Am, am, Cm)
                ilam, ikap = self.integrated_survival_hazards(zs, hm, A_hm_half, a_hm_half)

                p_miss_eff = 1.0 - ((1.0 - self.p_miss) ** m)
                p_c_out = ((1.0 - p_ex) * torch.exp(-(ikap + ilam)) * (1.0 - p_miss_eff)).clamp_min(1e-8)
                p_m_out = ((1.0 - p_ex) * torch.exp(-(ikap + ilam)) * p_miss_eff).clamp_min(1e-8)
                p_a_out = ((1.0 - p_ex) * (1.0 - torch.exp(-ikap))).clamp_min(1e-8)

                c_pair = (-torch.log(p_c_out).unsqueeze(1) + nll_c).cpu().numpy()
                c_leave = (-torch.log((p_ex + p_m_out + p_a_out).clamp(1e-6, 0.9999))).cpu().numpy()
                c_entry = nll_en.cpu().numpy()

                q_ori_k = obs_frames[k].get("q_orient", None) if m == 1 else None
                mu_cm_q_m = [self.division_common_mode_mean_at_node(zs, qn).cpu().numpy() for qn in qn_m] if qn_m else []
                he_m = self.enumerate_and_score_branching(
                    zs, zt, Am, am, Cm, hm, p_ex, q_orient_src=q_ori_k, max_per_mother=4, quad_nodes=qn_m
                )
                q1_np, _rd, _pe, _q2, psi_m, nondiv_nll_m = self._solve_bethe_offspring_set_sinkhorn(
                    c_pair, c_leave, c_entry, he_m, temp=0.65, n_iters=24
                )

                int_lam_m, int_kap_m = ilam, ikap
                obs_fac_m = (1.0 - self.p_miss) ** 2
                p_div_m = ((1.0 - p_ex) * torch.exp(-int_kap_m) * (1.0 - torch.exp(-int_lam_m)) * obs_fac_m).clamp_min(1e-8)
                nll_div_fate_m = (-torch.log(p_div_m)).cpu().numpy()

                he_lookup = {}
                for i_m, j1, j2, tot_c, _th, _qp in he_m:
                    ja, jb = (j1, j2) if j1 < j2 else (j2, j1)
                    delta_m = float(nondiv_nll_m[i_m] - (tot_c - psi_m[j1] - psi_m[j2]))
                    he_lookup[(i_m, ja, jb)] = delta_m

                span_duals[m].append({
                    "psi": psi_m,
                    "nondiv_nll": nondiv_nll_m,
                    "he_delta": he_lookup,
                    "qn": qn_m,
                    "mu_cm_q": mu_cm_q_m,
                    "nll_div_fate": nll_div_fate_m,
                    "zt_np": zt.cpu().numpy(),
                    "q_ori": q_ori_k,
                })

                if m == 1:
                    # Extract mutual high-confidence 1-to-1 backbone links (`q1 >= 0.45`) for tracing multi-horizon paths & dropout checks
                    best_j = np.argmax(q1_np, axis=1)
                    best_i = np.argmax(q1_np, axis=0)
                    for i_s in range(ns):
                        j_t = int(best_j[i_s])
                        if int(best_i[j_t]) == i_s and float(q1_np[i_s, j_t]) >= 0.45:
                            fwd_bb[k][i_s] = j_t
                            bwd_bb[k][j_t] = i_s

        return {
            "fwd_bb": fwd_bb,
            "bwd_bb": bwd_bb,
            "span_duals": span_duals,
        }

    @torch.no_grad()
    def _score_single_coarse_pair_delta(
        self,
        i_anc: int,
        j1_desc: int,
        j2_desc: int,
        sd_entry: Dict,
    ) -> float:
        """Evaluate coarse-horizon Bethe division log-odds `Delta^{(m)}` from cached `mu_cm_q`."""
        ja, jb = (j1_desc, j2_desc) if j1_desc < j2_desc else (j2_desc, j1_desc)
        key = (i_anc, ja, jb)
        if key in sd_entry["he_delta"]:
            return float(sd_entry["he_delta"][key])

        qn_list = sd_entry["qn"]
        if not qn_list:
            return -8.0
        zt_np = sd_entry["zt_np"]
        z1 = zt_np[ja : ja + 1]
        z2 = zt_np[jb : jb + 1]
        inv_s2 = 1.0 / math.sqrt(2.0)
        s2 = math.sqrt(2.0)
        z_plus = (z1 + z2) * inv_s2
        z_minus = (z1 - z2) * inv_s2
        zm_pos = z_minus[:, :POS_DIM]
        zm_diff = z_minus[:, POS_DIM:]
        q_mom = sd_entry["q_ori"][i_anc] if (sd_entry["q_ori"] is not None and self.enable_spindle_dipole) else None
        beta_ax = float(self.beta_axis.item()) if self.enable_spindle_dipole else 0.0

        lqs = np.empty((len(qn_list),), dtype=np.float64)
        for qi, qn in enumerate(qn_list):
            w_zp = (z_plus - (s2 * sd_entry["mu_cm_q"][qi][i_anc])[None, :]) @ qn["L_zp_inv_T"]
            nll_zp = 0.5 * float(np.sum(w_zp * w_zp)) + qn["const_zp"]
            w_sis = zm_diff @ qn["L_sis_inv_T"]
            nll_sis = 0.5 * float(np.sum(w_sis * w_sis)) + qn["const_sis"]
            nll_sep = float(bingham_maxwell_ou_2d_nll_np(zm_pos, qn["v_q"], qn["w_q"], q_mom, beta_ax)[0])
            lqs[qi] = qn["log_w"] - (nll_zp + nll_sis + nll_sep)

        ml = float(np.max(lqs))
        log_int = ml + math.log(max(float(np.sum(np.exp(np.clip(lqs - ml, -60.0, 0.0)))), 1e-30))
        tot_c = float(sd_entry["nll_div_fate"][i_anc]) - (math.log(2.0) + log_int)
        psi_m = sd_entry["psi"]
        delta_val = float(sd_entry["nondiv_nll"][i_anc]) - (tot_c - float(psi_m[ja]) - float(psi_m[jb]))
        sd_entry["he_delta"][key] = delta_val
        return delta_val

    @torch.no_grad()
    def _solve_single_pass_milp(
        self,
        obs_frames: List[Dict],
        z_list: List[torch.Tensor],
        powers: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        mh_info: Dict,
        eval_step_h: float,
        max_gap: int,
        age_info: Optional[Dict] = None,
    ) -> Dict:
        """Build and solve the Stage-1 candidate-forest hypergraph MILP via HiGHS."""
        T = len(z_list)
        A1, a1, C1 = powers[1]
        A_half_1, a_half_1, _ = self.van_loan_step(0.5 * float(eval_step_h))
        eye = torch.eye(self.dim, dtype=torch.float64, device=A1.device)

        node_id_of: Dict[Tuple[int, int], int] = {}
        nodes_list: List[Tuple[int, int]] = []
        for t in range(T):
            Kt = z_list[t].shape[0]
            for i in range(Kt):
                node_id_of[(t, i)] = len(nodes_list)
                nodes_list.append((t, i))

        if not nodes_list:
            return {"selected_vars": [], "node_id_of": node_id_of, "nodes_list": nodes_list}

        out_row: Dict[int, int] = {}
        in_row: Dict[int, int] = {}
        n_eq_rows = 0
        for u, (t, _i) in enumerate(nodes_list):
            if t < T - 1:
                out_row[u] = n_eq_rows
                n_eq_rows += 1
            if t > 0:
                in_row[u] = n_eq_rows
                n_eq_rows += 1

        costs: List[float] = []
        rows_idx: List[int] = []
        cols_idx: List[int] = []
        vals_list: List[float] = []
        var_meta: List[Tuple] = []

        # Track incoming/outgoing division variable IDs per node for exact refractory cuts
        div_in_vars_of_node: Dict[int, List[int]] = defaultdict(list)
        div_out_vars_of_node: Dict[int, List[int]] = defaultdict(list)

        def _add_var(cost_v: float, r_list: List[int], meta: Tuple) -> int:
            vid = len(costs)
            costs.append(float(cost_v))
            var_meta.append(meta)
            for r in r_list:
                rows_idx.append(r)
                cols_idx.append(vid)
                vals_list.append(1.0)
            return vid

        def _age_nll_shift(t_m: int, i_m: int) -> float:
            if age_info is None:
                return 0.0
            node_ages = age_info["node_age_map"]
            T_cyc = age_info["mean_cycle_steps"]
            if (t_m, i_m) not in node_ages:
                return 0.0
            age_val, is_cens = node_ages[(t_m, i_m)]
            psi_a = erlang_survival_and_maturation_multiplier(age_val, T_cyc, is_cens)
            return -math.log(max(psi_a, 1e-4))

        def _multi_horizon_cost_adj(
            base_cost: float,
            t_m: int,
            i_m: int,
            t_d1: int,
            j1: int,
            t_d2: int,
            j2: int,
            delta_1_val: Optional[float],
        ) -> float:
            if T < 6 or delta_1_val is None:
                return base_cost
            fwd_bb = mh_info["fwd_bb"]
            bwd_bb = mh_info["bwd_bb"]
            sd = mh_info["span_duals"]

            # Trace span-2 (`t_a -> t_a + 2`) bracketing this division
            d2_val: Optional[float] = None
            if t_d1 == t_m + 1 and t_d2 == t_m + 1:
                if t_m >= 1 and (i_m in bwd_bb[t_m - 1]) and (t_m - 1) < len(sd[2]) and sd[2][t_m - 1] is not None:
                    i_anc2 = bwd_bb[t_m - 1][i_m]
                    if j1 != j2:
                        d2_val = self._score_single_coarse_pair_delta(i_anc2, j1, j2, sd[2][t_m - 1])
                elif t_m + 2 < T and (j1 in fwd_bb[t_m + 1]) and (j2 in fwd_bb[t_m + 1]) and t_m < len(sd[2]) and sd[2][t_m] is not None:
                    j1_n = fwd_bb[t_m + 1][j1]
                    j2_n = fwd_bb[t_m + 1][j2]
                    if j1_n != j2_n:
                        d2_val = self._score_single_coarse_pair_delta(i_m, j1_n, j2_n, sd[2][t_m])
            elif t_d1 == t_m + 1 and t_d2 == t_m + 2 and t_m < len(sd[2]) and sd[2][t_m] is not None:
                if j1 in fwd_bb[t_m + 1]:
                    j1_n = fwd_bb[t_m + 1][j1]
                    if j1_n != j2:
                        d2_val = self._score_single_coarse_pair_delta(i_m, j1_n, j2, sd[2][t_m])

            # Trace span-4 (`t_a -> t_a + 4`) bracketing this division
            d4_val: Optional[float] = None
            t_a4 = t_m - 1 if (t_m >= 1 and (i_m in bwd_bb[t_m - 1])) else t_m
            i_a4 = bwd_bb[t_m - 1][i_m] if t_a4 == t_m - 1 else i_m
            t_b4 = t_a4 + 4
            if t_b4 < T and t_a4 < len(sd[4]) and sd[4][t_a4] is not None:
                cur1, cur2 = j1, j2
                ok1, ok2 = True, True
                for ts in range(t_d1, t_b4):
                    if cur1 in fwd_bb[ts]:
                        cur1 = fwd_bb[ts][cur1]
                    else:
                        ok1 = False
                        break
                for ts in range(t_d2, t_b4):
                    if cur2 in fwd_bb[ts]:
                        cur2 = fwd_bb[ts][cur2]
                    else:
                        ok2 = False
                        break
                if ok1 and ok2 and cur1 != cur2:
                    d4_val = self._score_single_coarse_pair_delta(i_a4, cur1, cur2, sd[4][t_a4])

            w1, w2, w4 = 0.55, (0.25 if d2_val is not None else 0.0), (0.20 if d4_val is not None else 0.0)
            w_sum = w1 + w2 + w4
            delta_mh = (w1 * delta_1_val + (w2 * d2_val if d2_val is not None else 0.0) + (w4 * d4_val if d4_val is not None else 0.0)) / w_sum
            adj = float(np.clip(delta_1_val - delta_mh, -5.5, 6.5))
            return base_cost + adj

        p_exit_per_t, nll_entry_per_t = [], []
        int_lam_per_t, int_kap_per_t = [], []
        div_no_age_lo_by_vid: Dict[int, float] = {}
        shared_quad_1 = self.build_subframe_branching_quadrature(float(eval_step_h), C1)
        sd1_list = mh_info["span_duals"][1]

        # 1) 1-step continuations `1 -> 1` & synchronous `1 -> 2`
        for k in range(T - 1):
            hk = float(eval_step_h)
            int_lam_k, int_kap_k = self.integrated_survival_hazards(z_list[k], hk, A_half_1, a_half_1)
            zs, zt = z_list[k], z_list[k + 1]
            p_ex, _, nll_en = self.fov_exit_and_entry_density(zs, zt, A1, a1, C1)
            p_exit_per_t.append(p_ex)
            nll_entry_per_t.append(nll_en)
            int_lam_per_t.append(int_lam_k.cpu().numpy())
            int_kap_per_t.append(int_kap_k.cpu().numpy())

            ns, nt = zs.shape[0], zt.shape[0]
            if ns == 0 or nt == 0:
                continue

            L_C = torch.linalg.cholesky(C1)
            mu_s = zs @ A1.T + a1.unsqueeze(0)
            nll_cont_np = split_pos_gauss_morph_t_nll_torch(mu_s, zt, L_C).cpu().numpy()

            L_C_pos = torch.linalg.cholesky(C1[:2, :2])
            ws_p = torch.linalg.solve_triangular(L_C_pos, mu_s[:, :2].T, upper=False).T
            wt_p = torch.linalg.solve_triangular(L_C_pos, zt[:, :2].T, upper=False).T
            d2_pos_mah = (ws_p.square().sum(dim=1, keepdim=True) + wt_p.square().sum(dim=1).unsqueeze(0) - 2.0 * (ws_p @ wt_p.T)).clamp_min(0.0).cpu().numpy()
            d2_pos_raw = ((mu_s[:, :2].unsqueeze(1) - zt[:, :2].unsqueeze(0)).square().sum(dim=-1)).cpu().numpy()

            p_ex_np = p_ex.cpu().numpy()
            ilam_np, ikap_np = int_lam_per_t[k], int_kap_per_t[k]
            lam_t_raw, kap_t_raw = self.hazards(zt[:, 2:])
            sum_haz_tgt = (lam_t_raw + kap_t_raw).cpu().numpy()

            raw_pos_cap = 12.0 * max(1.0, hk)
            for i in range(ns):
                u_s = node_id_of[(k, i)]
                cand_js = np.where((d2_pos_mah[i] <= 18.0) & (d2_pos_raw[i] <= raw_pos_cap))[0]
                if len(cand_js) > 8:
                    cand_js = cand_js[np.argsort(nll_cont_np[i, cand_js])[:8]]
                for j in cand_js:
                    path_haz = 0.5 * (float(ilam_np[i] + ikap_np[i]) + hk * float(sum_haz_tgt[int(j)]))
                    p_c_out = max(1e-8, (1.0 - float(p_ex_np[i])) * math.exp(-path_haz) * (1.0 - self.p_miss))
                    _add_var(-math.log(p_c_out) + float(nll_cont_np[i, int(j)]), [out_row[u_s], in_row[node_id_of[(k + 1, int(j))]]], ("1to1", k, i, int(j)))

            if nt >= 2:
                q_ori_k = obs_frames[k].get("q_orient", None)
                he_list = self.enumerate_and_score_branching(
                    zs, zt, A1, a1, C1, hk, p_ex, q_orient_src=q_ori_k, max_per_mother=4, quad_nodes=shared_quad_1
                )
                sd1_k = sd1_list[k] if k < len(sd1_list) else None
                for i_m, j1, j2, tot_div_nll, tau_hat_frac, _qp in he_list:
                    delta1 = None
                    if sd1_k is not None:
                        delta1 = float(sd1_k["nondiv_nll"][i_m] - (tot_div_nll - float(sd1_k["psi"][j1]) - float(sd1_k["psi"][j2])))
                    c_mh_no_age = _multi_horizon_cost_adj(tot_div_nll, k, i_m, k + 1, j1, k + 1, j2, delta1)
                    no_age_lo1 = float(sd1_k["nondiv_nll"][i_m] - (c_mh_no_age - float(sd1_k["psi"][j1]) - float(sd1_k["psi"][j2]))) if sd1_k is not None else float(-c_mh_no_age)
                    c_eff = c_mh_no_age + _age_nll_shift(k, i_m)
                    if sd1_k is not None:
                        eff_lo = float(sd1_k["nondiv_nll"][i_m] - (c_eff - float(sd1_k["psi"][j1]) - float(sd1_k["psi"][j2])))
                        if eff_lo < -3.8:
                            continue
                    u_m = node_id_of[(k, i_m)]
                    u_1 = node_id_of[(k + 1, j1)]
                    u_2 = node_id_of[(k + 1, j2)]
                    vid = _add_var(c_eff, [out_row[u_m], in_row[u_1], in_row[u_2]], ("1to2", k, i_m, k + 1, j1, k + 1, j2, tau_hat_frac))
                    div_no_age_lo_by_vid[vid] = no_age_lo1
                    div_out_vars_of_node[u_m].append(vid)
                    div_in_vars_of_node[u_1].append(vid)
                    div_in_vars_of_node[u_2].append(vid)

        # 2) Asynchronous division and transient merge-split hyperedges
        if T >= 3:
            # 2a) Two-step gapped divisions `(k, i_m) -> {(k+2, j1), (k+2, j2)}`
            A2, a2, C2 = powers[2]
            h2 = 2.0 * float(eval_step_h)
            shared_quad_2 = self.build_subframe_branching_quadrature(h2, C2)
            nebd_miss_pen = -math.log(max(self.p_miss, 1e-4))
            sd2_list = mh_info["span_duals"][2]

            # 1-step inverse pullback for asymmetric daughter lag `(k, i_m) -> {(k+1, j1), (k+2, j2)}`
            A1_inv = torch.linalg.solve(A1 + 1e-8 * eye, eye)
            log_abs_det_A1 = float(torch.linalg.slogdet(A1)[1].item())
            extra_c_d2 = 0.5 * ((A1_inv @ C1 @ A1_inv.T) + (A1_inv @ C1 @ A1_inv.T).T)
            shared_quad_asym = self.build_subframe_branching_quadrature(float(eval_step_h), C1, extra_daughter2_cov=extra_c_d2)
            asym_pen = -math.log(max(2.0 * self.p_miss * ((1.0 - self.p_miss) ** 2), 1e-6))

            for k in range(T - 2):
                zs, zt1, zt2 = z_list[k], z_list[k + 1], z_list[k + 2]
                if zs.shape[0] == 0:
                    continue
                q_ori_k = obs_frames[k].get("q_orient", None)

                miss_m_idx = np.array([im for im in range(zs.shape[0]) if im not in mh_info["fwd_bb"][k]], dtype=np.int32)
                if zt2.shape[0] >= 2 and len(miss_m_idx) > 0:
                    zs_m = zs[miss_m_idx]
                    p_ex2, _, _ = self.fov_exit_and_entry_density(zs_m, zt2, A2, a2, C2)
                    he2_list = self.enumerate_and_score_branching(
                        zs_m, zt2, A2, a2, C2, h2, p_ex2, q_orient_src=None,
                        max_per_mother=2, extra_nll_penalty=nebd_miss_pen, quad_nodes=shared_quad_2,
                    )
                    sd1_k = sd1_list[k] if k < len(sd1_list) else None
                    sd1_k1 = sd1_list[k + 1] if (k + 1) < len(sd1_list) else None
                    sd2_k = sd2_list[k] if k < len(sd2_list) else None
                    for i_sub, j1, j2, tot_div2_nll, tau2_frac, _qp2 in he2_list:
                        if (j1 in mh_info["bwd_bb"][k + 1]) and (j2 in mh_info["bwd_bb"][k + 1]):
                            continue
                        i_m = int(miss_m_idx[i_sub])
                        d2_lo = None
                        if sd2_k is not None:
                            d2_lo = float(sd2_k["nondiv_nll"][i_m] - ((tot_div2_nll - nebd_miss_pen) - float(sd2_k["psi"][j1]) - float(sd2_k["psi"][j2])))
                        c2_mh_no_age = _multi_horizon_cost_adj(tot_div2_nll, k, i_m, k + 2, j1, k + 2, j2, d2_lo)
                        no_age_lo2 = float(sd1_k["nondiv_nll"][i_m] - (c2_mh_no_age - float(sd1_k1["psi"][j1]) - float(sd1_k1["psi"][j2]))) if (sd1_k is not None and sd1_k1 is not None) else float(-c2_mh_no_age)
                        c2_eff = c2_mh_no_age + _age_nll_shift(k, i_m)
                        if sd1_k is not None and sd1_k1 is not None:
                            lo2 = float(sd1_k["nondiv_nll"][i_m] - (c2_eff - float(sd1_k1["psi"][j1]) - float(sd1_k1["psi"][j2])))
                            if lo2 < -2.0:
                                continue
                        u_m = node_id_of[(k, i_m)]
                        u_1 = node_id_of[(k + 2, j1)]
                        u_2 = node_id_of[(k + 2, j2)]
                        vid = _add_var(c2_eff, [out_row[u_m], in_row[u_1], in_row[u_2]], ("1to2", k, i_m, k + 2, j1, k + 2, j2, tau2_frac))
                        div_no_age_lo_by_vid[vid] = no_age_lo2
                        div_out_vars_of_node[u_m].append(vid)
                        div_in_vars_of_node[u_1].append(vid)
                        div_in_vars_of_node[u_2].append(vid)

                # Asymmetric daughter lag `(k, i_m) -> {(k+1, j1), (k+2, j2)}` for unparented `j2` at `k+2`
                orphan_j2_idx = np.array([j for j in range(zt2.shape[0]) if j not in mh_info["bwd_bb"][k + 1]], dtype=np.int32)
                if zt1.shape[0] >= 1 and len(orphan_j2_idx) >= 1:
                    zt2_pulled = (zt2[orphan_j2_idx] - a1.unsqueeze(0)) @ A1_inv.T
                    he_asym = self.enumerate_and_score_branching(
                        zs, zt1, A1, a1, C1, float(eval_step_h), p_exit_per_t[k], q_orient_src=q_ori_k,
                        max_per_mother=2, extra_nll_penalty=asym_pen, quad_nodes=shared_quad_asym,
                        z_tgt_second=zt2_pulled, extra_jacobian_nll=log_abs_det_A1,
                    )
                    sd1_k = sd1_list[k] if k < len(sd1_list) else None
                    sd1_k1 = sd1_list[k + 1] if (k + 1) < len(sd1_list) else None
                    for i_m, j1, j2_sub, tot_asym_nll, tau_a_frac, _qpa in he_asym:
                        j2 = int(orphan_j2_idx[j2_sub])
                        if mh_info["fwd_bb"][k + 1].get(j1, -1) == j2:
                            continue
                        da_lo = None
                        if sd1_k is not None and sd1_k1 is not None:
                            da_lo = float(sd1_k["nondiv_nll"][i_m] - ((tot_asym_nll - asym_pen) - float(sd1_k["psi"][j1]) - float(sd1_k1["psi"][j2])))
                        ca_mh_no_age = _multi_horizon_cost_adj(tot_asym_nll, k, i_m, k + 1, j1, k + 2, j2, da_lo)
                        no_age_loa = float(sd1_k["nondiv_nll"][i_m] - (ca_mh_no_age - float(sd1_k["psi"][j1]) - float(sd1_k1["psi"][j2]))) if (sd1_k is not None and sd1_k1 is not None) else float(-ca_mh_no_age)
                        ca_eff = ca_mh_no_age + _age_nll_shift(k, i_m)
                        if sd1_k is not None and sd1_k1 is not None:
                            loa = float(sd1_k["nondiv_nll"][i_m] - (ca_eff - float(sd1_k["psi"][j1]) - float(sd1_k1["psi"][j2])))
                            if loa < -1.5:
                                continue
                        u_m = node_id_of[(k, i_m)]
                        u_1 = node_id_of[(k + 1, j1)]
                        u_2 = node_id_of[(k + 2, j2)]
                        vid = _add_var(ca_eff, [out_row[u_m], in_row[u_1], in_row[u_2]], ("1to2", k, i_m, k + 1, j1, k + 2, j2, tau_a_frac))
                        div_no_age_lo_by_vid[vid] = no_age_loa
                        div_out_vars_of_node[u_m].append(vid)
                        div_in_vars_of_node[u_1].append(vid)
                        div_in_vars_of_node[u_2].append(vid)

        # 2b) Short 1-to-2 frame contact coalescence `(i1, i2)@k -> m_{1..L} -> (j1, j2)@(k+L+1)` (`L in {1, 2}`)
        if T >= 3:
            coal_rate_pen = -math.log(0.045)
            mid_pos_cov = 0.5 * C1[:2, :2].cpu().numpy() + (0.35 ** 2) * np.eye(2)
            inv_var_mid = np.linalg.inv(mid_pos_cov)
            logdet_mid = float(np.linalg.slogdet(mid_pos_cov)[1])
            coal_morph_cov = C1[2:, 2:] + (0.42 ** 2) * torch.eye(self.d_m, dtype=torch.float64, device=C1.device)
            L_coal_m = torch.linalg.cholesky(coal_morph_cov)
            logdet_coal_m = float((2.0 * torch.log(torch.diagonal(L_coal_m)).sum()).item())
            L_coal_m_inv_T = np.linalg.inv(L_coal_m.cpu().numpy()).T

            for L_coal in (1, 2):
                if T < L_coal + 2:
                    continue
                span_c = L_coal + 1
                Ac, ac, Cc = powers[span_c]
                L_Cc = torch.linalg.cholesky(Cc)
                hc = float(span_c) * float(eval_step_h)

                for k in range(T - span_c):
                    zs, zm1, zt = z_list[k], z_list[k + 1], z_list[k + span_c]
                    ns, nm1, nt = zs.shape[0], zm1.shape[0], zt.shape[0]
                    if ns < 2 or nm1 < 1 or nt < 2:
                        continue
                    areas_s = obs_frames[k]["areas"]
                    areas_m1 = obs_frames[k + 1]["areas"]
                    u_s_np = obs_frames[k]["u_morph"]

                    mu_c = zs @ Ac.T + ac.unsqueeze(0)
                    nll_c_mat = split_pos_gauss_morph_t_nll_torch(mu_c, zt, L_Cc).cpu().numpy()
                    mu_1 = (zs @ A1.T + a1.unsqueeze(0)).cpu().numpy()
                    zm1_np = zm1.cpu().numpy()
                    zt_np = zt.cpu().numpy()
                    p_ex_np = p_exit_per_t[k].cpu().numpy()
                    haz_s = int_lam_per_t[k] + int_kap_per_t[k]

                    nll_m1_m2_np = None
                    if L_coal == 2 and z_list[k + 2].shape[0] > 0:
                        mu_m1_next = zm1 @ A1.T + a1.unsqueeze(0)
                        nll_m1_m2_np = split_pos_gauss_morph_t_nll_torch(mu_m1_next, z_list[k + 2], torch.linalg.cholesky(C1)).cpu().numpy()

                    rad_c_sq = (2.6 * max(float(self.sigma_sep.item()), 0.45) + 2.0 * math.sqrt(float((C1[0, 0] + C1[1, 1]).item()))) ** 2

                    frame_coal_specs = []
                    frame_u_list = []
                    for m1_idx in range(nm1):
                        if float(areas_m1[m1_idx]) < 0.80 * self.med_area_px:
                            continue
                        step_m1_m2_nll = 0.0
                        if L_coal == 2:
                            m2_idx = mh_info["fwd_bb"][k + 1].get(m1_idx, -1)
                            if m2_idx < 0 or nll_m1_m2_np is None:
                                continue
                            xm_end = z_list[k + 2][m2_idx, :2].cpu().numpy()
                            step_m1_m2_nll = float(nll_m1_m2_np[m1_idx, m2_idx])
                        else:
                            m2_idx = -1
                            xm_end = zm1_np[m1_idx, :2]

                        xm_start = zm1_np[m1_idx, :2]
                        d_in_sq = np.sum((mu_1[:, :2] - xm_start[None, :]) ** 2, axis=1)
                        cand_in = np.where(d_in_sq <= rad_c_sq)[0]
                        if len(cand_in) < 2:
                            continue
                        if len(cand_in) > 5:
                            cand_in = cand_in[np.argsort(d_in_sq[cand_in])[:5]]

                        d_out_sq = np.sum((zt_np[:, :2] - xm_end[None, :]) ** 2, axis=1)
                        cand_out = np.where(d_out_sq <= rad_c_sq * 1.35)[0]
                        if len(cand_out) < 2:
                            continue
                        if len(cand_out) > 5:
                            cand_out = cand_out[np.argsort(d_out_sq[cand_out])[:5]]

                        pairs_m1 = []
                        for a_ii in range(len(cand_in)):
                            for b_ii in range(a_ii + 1, len(cand_in)):
                                i1, i2 = int(cand_in[a_ii]), int(cand_in[b_ii])
                                exp_area = 0.80 * (float(areas_s[i1]) + float(areas_s[i2]))
                                l_area_diff = math.log(max(float(areas_m1[m1_idx]), 1.0) / max(exp_area, 1.0))
                                if l_area_diff < -0.50 or l_area_diff > 0.70:
                                    continue
                                u_c_e = 0.5 * (u_s_np[i1] + u_s_np[i2])
                                u_c_e[0] = math.log(max(exp_area, 1.0) / max(self.med_area_px, 1.0)) / self.std_log_area
                                u_idx = len(frame_u_list)
                                frame_u_list.append(u_c_e)
                                pairs_m1.append((i1, i2, u_idx))
                        if pairs_m1:
                            frame_coal_specs.append((m1_idx, m2_idx, step_m1_m2_nll, cand_out, pairs_m1))

                    if not frame_coal_specs:
                        continue
                    z_frame_coal = self.coord_map(torch.tensor(np.vstack(frame_u_list), dtype=torch.float64, device=C1.device)).cpu().numpy()

                    sd1_k_c = sd1_list[k] if k < len(sd1_list) else None
                    sd1_end_c = sd1_list[k + span_c - 1] if (k + span_c - 1) < len(sd1_list) else None

                    for m1_idx, m2_idx, step_m1_m2_nll, cand_out, pairs_m1 in frame_coal_specs:
                        xm_start = zm1_np[m1_idx, :2]
                        best_for_m = []
                        for i1, i2, u_idx in pairs_m1:
                            mid_pred = 0.5 * (mu_1[i1, :2] + mu_1[i2, :2]) - xm_start
                            nll_mid_pos = 0.5 * float(mid_pred @ inv_var_mid @ mid_pred) + 0.5 * logdet_mid + _GAUSS_POS_CONST

                            dm_coal = (zm1_np[m1_idx, 2:] - z_frame_coal[u_idx]) @ L_coal_m_inv_T
                            d2_m_coal = float(np.sum(dm_coal * dm_coal))
                            nll_mid_morph = (
                                0.5 * (NU_MORPH + MORPH_DIM) * math.log1p(max(d2_m_coal, 0.0) / (NU_MORPH - 2.0))
                                + 0.5 * logdet_coal_m
                                + _STUDENT_T_MORPH_CONST
                            )
                            nll_m1_full6d = nll_mid_pos + nll_mid_morph

                            surv_pair = (
                                max(1e-8, (1.0 - float(p_ex_np[i1])) * math.exp(-hc * float(haz_s[i1])))
                                * max(1e-8, (1.0 - float(p_ex_np[i2])) * math.exp(-hc * float(haz_s[i2])))
                            )
                            fate_pair_nll = -math.log(max(surv_pair, 1e-12)) + float(L_coal) * coal_rate_pen

                            for a_jj in range(len(cand_out)):
                                for b_jj in range(a_jj + 1, len(cand_out)):
                                    j1, j2 = int(cand_out[a_jj]), int(cand_out[b_jj])
                                    c_opt1 = float(nll_c_mat[i1, j1] + nll_c_mat[i2, j2])
                                    c_opt2 = float(nll_c_mat[i1, j2] + nll_c_mat[i2, j1])
                                    if c_opt1 <= c_opt2:
                                        ja, jb, c_trans = j1, j2, c_opt1
                                    else:
                                        ja, jb, c_trans = j2, j1, c_opt2
                                    tot_coal = fate_pair_nll + nll_m1_full6d + step_m1_m2_nll + c_trans
                                    best_for_m.append((tot_coal, i1, i2, ja, jb))

                        best_for_m.sort(key=lambda x: x[0])
                        for tot_coal, i1, i2, ja, jb in best_for_m[:2]:
                            if sd1_k_c is not None and sd1_end_c is not None:
                                base_dual = (
                                    float(sd1_k_c["nondiv_nll"][i1]) + float(sd1_k_c["nondiv_nll"][i2])
                                    + float(sd1_k_c["psi"][m1_idx]) + float(sd1_end_c["psi"][ja]) + float(sd1_end_c["psi"][jb])
                                )
                                if (base_dual - tot_coal) < -6.0:
                                    continue
                            u_i1 = node_id_of[(k, i1)]
                            u_i2 = node_id_of[(k, i2)]
                            u_m1 = node_id_of[(k + 1, m1_idx)]
                            u_ja = node_id_of[(k + span_c, ja)]
                            u_jb = node_id_of[(k + span_c, jb)]
                            r_cov = [out_row[u_i1], out_row[u_i2], in_row[u_m1], out_row[u_m1], in_row[u_ja], in_row[u_jb]]
                            m_chain = [m1_idx]
                            if L_coal == 2:
                                u_m2 = node_id_of[(k + 2, m2_idx)]
                                r_cov.extend([in_row[u_m2], out_row[u_m2]])
                                m_chain.append(m2_idx)
                            _add_var(tot_coal, r_cov, ("coalesce", k, i1, i2, tuple(m_chain), k + span_c, ja, jb))

        # 3) Multi-step `gap` continuation edges (`m = 2..max_gap`)
        for m in range(2, max_gap + 1):
            Am_s, am_s, Cm_s = powers[m]
            Lc_m_s = torch.linalg.cholesky(Cm_s)
            Lc_m_pos = torch.linalg.cholesky(Cm_s[:2, :2])
            hm = float(m) * float(eval_step_h)

            for k in range(T - m):
                zs, zt = z_list[k], z_list[k + m]
                ns, nt = zs.shape[0], zt.shape[0]
                if ns == 0 or nt == 0:
                    continue
                mu_m = zs @ Am_s.T + am_s.unsqueeze(0)
                nll_m_np = split_pos_gauss_morph_t_nll_torch(mu_m, zt, Lc_m_s).cpu().numpy()

                wsp = torch.linalg.solve_triangular(Lc_m_pos, mu_m[:, :2].T, upper=False).T
                wtp = torch.linalg.solve_triangular(Lc_m_pos, zt[:, :2].T, upper=False).T
                d2_pos_m_mah = (wsp.square().sum(dim=1, keepdim=True) + wtp.square().sum(dim=1).unsqueeze(0) - 2.0 * (wsp @ wtp.T)).clamp_min(0.0).cpu().numpy()
                d2_pos_m_raw = ((mu_m[:, :2].unsqueeze(1) - zt[:, :2].unsqueeze(0)).square().sum(dim=-1)).cpu().numpy()

                p_ex_np = p_exit_per_t[k].cpu().numpy()
                haz1_src = int_lam_per_t[k] + int_kap_per_t[k]
                lam_tm, kap_tm = self.hazards(zt[:, 2:])
                haz1_tgt = (lam_tm + kap_tm).cpu().numpy()

                raw_gap_cap = (8.0 + 4.0 * m) * max(1.0, float(eval_step_h))
                for i in range(ns):
                    cand_js = np.where((d2_pos_m_mah[i] <= 20.0) & (d2_pos_m_raw[i] <= raw_gap_cap))[0]
                    if len(cand_js) > 4:
                        cand_js = cand_js[np.argsort(nll_m_np[i, cand_js])[:4]]
                    u_s = node_id_of[(k, i)]
                    for j in cand_js:
                        path_haz_m = 0.5 * (float(m) * float(haz1_src[i]) + hm * float(haz1_tgt[int(j)]))
                        p_gap_out = max(
                            1e-10,
                            (1.0 - float(p_ex_np[i])) * math.exp(-path_haz_m) * (1.0 - self.p_miss) * (self.p_miss ** (m - 1)),
                        )
                        _add_var(-math.log(p_gap_out) + float(nll_m_np[i, int(j)]), [out_row[u_s], in_row[node_id_of[(k + m, int(j))]]], ("gap", k, i, k + m, int(j)))

        # 4) Terminal outgoing fates (`exit`, `apop`) and incoming `entry`
        for k in range(T - 1):
            ns = z_list[k].shape[0]
            p_ex_np = p_exit_per_t[k].cpu().numpy()
            ikap_np = int_kap_per_t[k]
            for i in range(ns):
                u_s = node_id_of[(k, i)]
                _add_var(-math.log(max(float(p_ex_np[i]), 1e-6)), [out_row[u_s]], ("exit", k, i))
                p_apop = max(1e-8, (1.0 - float(p_ex_np[i])) * (1.0 - math.exp(-float(ikap_np[i]))))
                _add_var(-math.log(p_apop), [out_row[u_s]], ("apop", k, i))

            nt = z_list[k + 1].shape[0]
            nll_en_np = nll_entry_per_t[k].cpu().numpy()
            for j in range(nt):
                _add_var(float(nll_en_np[j]), [in_row[node_id_of[(k + 1, j)]]], ("entry", k + 1, j))

        # 5) Short-interval double-division refractory inequalities (`sum_in + sum_out <= 1`)
        n_ineq_rows = 0
        for u, (tu, iu) in enumerate(nodes_list):
            in_vids = div_in_vars_of_node.get(u, [])
            if not in_vids:
                continue
            out_vids_0 = div_out_vars_of_node.get(u, [])
            if out_vids_0:
                r_id = n_eq_rows + n_ineq_rows
                n_ineq_rows += 1
                for v_id in in_vids + out_vids_0:
                    rows_idx.append(r_id)
                    cols_idx.append(v_id)
                    vals_list.append(1.0)
            cur_t, cur_i = tu, iu
            for _step_r in range(2):
                if cur_t >= T - 1 or cur_i not in mh_info["fwd_bb"][cur_t]:
                    break
                cur_i = mh_info["fwd_bb"][cur_t][cur_i]
                cur_t += 1
                u_next = node_id_of[(cur_t, cur_i)]
                out_vids_r = div_out_vars_of_node.get(u_next, [])
                if out_vids_r:
                    r_id = n_eq_rows + n_ineq_rows
                    n_ineq_rows += 1
                    for v_id in in_vids + out_vids_r:
                        rows_idx.append(r_id)
                        cols_idx.append(v_id)
                        vals_list.append(1.0)

        n_tot_rows = n_eq_rows + n_ineq_rows
        n_vars = len(costs)
        A_csc = csc_matrix(
            (np.asarray(vals_list, dtype=np.float64), (np.asarray(rows_idx, dtype=np.int32), np.asarray(cols_idx, dtype=np.int32))),
            shape=(n_tot_rows, n_vars),
        )
        A_csc.sort_indices()
        c_arr = np.asarray(costs, dtype=np.float64)
        lhs = np.ones((n_tot_rows,), dtype=np.float64)
        rhs = np.ones((n_tot_rows,), dtype=np.float64)
        if n_ineq_rows > 0:
            lhs[n_eq_rows:] = -1e12

        lb_v = np.zeros((n_vars,), dtype=np.float64)
        ub_v = np.ones((n_vars,), dtype=np.float64)
        integ = np.ones((n_vars,), dtype=np.uint8)

        highs_res = _highs_wrapper(
            c_arr,
            A_csc.indptr.astype(np.int32),
            A_csc.indices.astype(np.int32),
            A_csc.data.astype(np.float64),
            lhs,
            rhs,
            lb_v,
            ub_v,
            integ,
            {"threads": 1, "output_flag": False, "presolve": True, "time_limit": 30.0, "mip_rel_gap": 8e-3},
        )
        x_raw = highs_res.get("x", None)
        sol = np.asarray(x_raw, dtype=np.float64) if x_raw is not None else None
        if sol is None or sol.size != n_vars:
            lp_res = _highs_wrapper(
                c_arr, A_csc.indptr.astype(np.int32), A_csc.indices.astype(np.int32), A_csc.data.astype(np.float64),
                lhs, rhs, lb_v, ub_v, np.zeros((n_vars,), dtype=np.uint8),
                {"threads": 1, "output_flag": False, "presolve": True},
            )
            x_lp = lp_res.get("x", None)
            ub_reduced = ub_v.copy()
            if x_lp is not None and len(x_lp) == n_vars:
                x_lp_arr = np.asarray(x_lp, dtype=np.float64)
                for vid_chk, m_chk in enumerate(var_meta):
                    if m_chk[0] in ("1to2", "coalesce") and x_lp_arr[vid_chk] < 1e-4:
                        ub_reduced[vid_chk] = 0.0
            highs_res = _highs_wrapper(
                c_arr, A_csc.indptr.astype(np.int32), A_csc.indices.astype(np.int32), A_csc.data.astype(np.float64),
                lhs, rhs, lb_v, ub_reduced, integ,
                {"threads": 1, "output_flag": False, "presolve": True, "time_limit": 25.0, "mip_rel_gap": 1.2e-2},
            )
            x_raw = highs_res.get("x", None)
            sol = np.asarray(x_raw, dtype=np.float64) if x_raw is not None else None
            if (sol is None or sol.size != n_vars) and x_lp is not None and len(x_lp) == n_vars:
                # LP-guided hyperedge rounding followed by totally unimodular network-flow completion
                x_lp_arr = np.asarray(x_lp, dtype=np.float64)
                lb_tu = lb_v.copy()
                ub_tu = ub_v.copy()
                he_cands = []
                for vid_chk, m_chk in enumerate(var_meta):
                    if m_chk[0] in ("1to2", "coalesce"):
                        ub_tu[vid_chk] = 0.0
                        if x_lp_arr[vid_chk] >= 0.42:
                            he_cands.append((float(x_lp_arr[vid_chk]), -float(c_arr[vid_chk]), vid_chk))
                he_cands.sort(reverse=True)
                row_used_sum = np.zeros((n_tot_rows,), dtype=np.float64)
                col_ptrs = A_csc.indptr
                row_inds = A_csc.indices
                for _xlp, _nc, vid_chk in he_cands:
                    r_slice = row_inds[col_ptrs[vid_chk] : col_ptrs[vid_chk + 1]]
                    if np.all(row_used_sum[r_slice] + 1.0 <= rhs[r_slice] + 1e-9):
                        row_used_sum[r_slice] += 1.0
                        lb_tu[vid_chk] = 1.0
                        ub_tu[vid_chk] = 1.0
                tu_res = _highs_wrapper(
                    c_arr, A_csc.indptr.astype(np.int32), A_csc.indices.astype(np.int32), A_csc.data.astype(np.float64),
                    lhs, rhs, lb_tu, ub_tu, np.zeros((n_vars,), dtype=np.uint8),
                    {"threads": 1, "output_flag": False, "presolve": True},
                )
                x_tu = tu_res.get("x", None)
                sol = np.asarray(x_tu, dtype=np.float64) if x_tu is not None else None
        assert sol is not None and sol.size == n_vars, "HiGHS MILP failed to find feasible solution"

        # Tighten via LP-reduced MIP if the initial pass stopped with >2% gap
        mip_gap_val = highs_res.get("mip_gap", 0.0)
        if mip_gap_val is not None and float(mip_gap_val) > 0.02:
            lp_res2 = _highs_wrapper(
                c_arr, A_csc.indptr.astype(np.int32), A_csc.indices.astype(np.int32), A_csc.data.astype(np.float64),
                lhs, rhs, lb_v, ub_v, np.zeros((n_vars,), dtype=np.uint8),
                {"threads": 1, "output_flag": False, "presolve": True},
            )
            x_lp2 = lp_res2.get("x", None)
            if x_lp2 is not None and len(x_lp2) == n_vars:
                x_lp2_arr = np.asarray(x_lp2, dtype=np.float64)
                ub_red2 = ub_v.copy()
                for vid_chk, m_chk in enumerate(var_meta):
                    if m_chk[0] in ("1to2", "coalesce") and x_lp2_arr[vid_chk] < 1e-4:
                        ub_red2[vid_chk] = 0.0
                highs_res2 = _highs_wrapper(
                    c_arr, A_csc.indptr.astype(np.int32), A_csc.indices.astype(np.int32), A_csc.data.astype(np.float64),
                    lhs, rhs, lb_v, ub_red2, integ,
                    {"threads": 1, "output_flag": False, "presolve": True, "time_limit": 45.0, "mip_rel_gap": 1.0e-2},
                )
                x_raw2 = highs_res2.get("x", None)
                if x_raw2 is not None and len(x_raw2) == n_vars:
                    sol = np.asarray(x_raw2, dtype=np.float64)
        selected = [var_meta[vid] for vid, val in enumerate(sol) if val >= 0.5]
        div_no_age_map = {}
        for vid, val in enumerate(sol):
            if val >= 0.5 and var_meta[vid][0] == "1to2":
                m7 = tuple(var_meta[vid][:7])
                div_no_age_map[m7] = float(div_no_age_lo_by_vid.get(vid, 0.0))
        return {
            "selected_vars": selected,
            "node_id_of": node_id_of,
            "nodes_list": nodes_list,
            "A_csc": A_csc,
            "c_arr": c_arr,
            "lhs": lhs,
            "rhs": rhs,
            "var_meta": var_meta,
            "sol": sol,
            "div_no_age_map": div_no_age_map,
        }

    @staticmethod
    def _extract_biological_ages_from_selected(
        obs_frames: List[Dict],
        selected_vars: List[Tuple],
        eval_step_h: float,
    ) -> Dict:
        """Trace preliminary cell histories across continuations, gaps, and coalescences to estimate Stage-1 cycle ages."""
        T = len(obs_frames)
        parent_bio_node: Dict[Tuple[int, int], Tuple[int, int]] = {}
        born_from_mitosis: set = set()
        divided_nodes: set = set()

        for m_info in selected_vars:
            kind = m_info[0]
            if kind == "1to1":
                _, t, i, j = m_info
                parent_bio_node[(t + 1, j)] = (t, i)
            elif kind == "gap":
                _, te, ie, tb, ib = m_info
                parent_bio_node[(tb, ib)] = (te, ie)
            elif kind == "coalesce":
                _, tk, i1, i2, m_chain, tb, ja, jb = m_info
                # Primary cell `i1` traverses `m_chain` -> `ja`; secondary cell `i2` bridges cleanly -> `jb`
                prev_n = (tk, i1)
                for off_m, midx in enumerate(m_chain):
                    cur_m = (tk + 1 + off_m, int(midx))
                    parent_bio_node[cur_m] = prev_n
                    prev_n = cur_m
                parent_bio_node[(tb, ja)] = prev_n
                parent_bio_node[(tb, jb)] = (tk, i2)
            elif kind == "1to2":
                _, tm, im, td1, j1, td2, j2, _th = m_info
                divided_nodes.add((tm, im))
                born_from_mitosis.add((td1, j1))
                born_from_mitosis.add((td2, j2))

        root_of_node: Dict[Tuple[int, int], Tuple[int, int]] = {}
        node_age_map: Dict[Tuple[int, int], Tuple[float, bool]] = {}
        chain_max_t: Dict[Tuple[int, int], int] = {}
        chain_divided: set = set()

        for t in range(T):
            for i in range(obs_frames[t]["K"]):
                nd = (t, i)
                if nd in parent_bio_node and parent_bio_node[nd] in root_of_node:
                    rt = root_of_node[parent_bio_node[nd]]
                else:
                    rt = nd
                root_of_node[nd] = rt
                t_birth = rt[0]
                is_cens = (rt not in born_from_mitosis)
                age_steps = float(t - t_birth) * float(eval_step_h)
                node_age_map[nd] = (age_steps, is_cens)
                chain_max_t[rt] = max(chain_max_t.get(rt, t), t)
                if nd in divided_nodes:
                    chain_divided.add(rt)

        uncens_cycles: List[float] = []
        right_cens_ages: List[float] = []
        for rt, t_end in chain_max_t.items():
            if rt in born_from_mitosis:
                dur_steps = float(t_end - rt[0] + 1) * float(eval_step_h)
                if rt in chain_divided:
                    uncens_cycles.append(dur_steps)
                else:
                    right_cens_ages.append(dur_steps)

        T_km = estimate_kaplan_meier_cycle_steps(
            uncens_cycles, right_cens_ages, total_frames=int(round(T * eval_step_h))
        )
        return {
            "node_age_map": node_age_map,
            "mean_cycle_steps": T_km,
            "n_uncensored_pass1": len(uncens_cycles),
            "n_right_censored_pass1": len(right_cens_ages),
        }


def fit_async_lineage_model(
    obs: Dict,
    em_rounds: int = 8,
    coord_steps_per_round: int = 12,
    drift_steps_per_round: int = 15,
    seed: int = 101,
) -> Tuple[AsynchronousMultiHorizonLineageModel, List[torch.Tensor], Dict]:
    """Fit the Stage-1 continuous-time dynamics model on an unlabeled observation sequence."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    T = obs["T"]
    model = AsynchronousMultiHorizonLineageModel(
        fov_bounds=obs["fov_bounds"],
        std_log_area=obs["std_log_area"],
        med_area_px=obs.get("med_area_px", 400.0),
    ).to(dev)

    x_pos_tensors = [torch.tensor(fd["x_pos"], dtype=torch.float64, device=dev) for fd in obs["frames"]]
    counts = [int(fd["K"]) for fd in obs["frames"]]
    u_non_empty = [torch.tensor(fd["u_morph"], dtype=torch.float64, device=dev) for fd in obs["frames"] if fd["K"] > 0]
    u_all_cat = torch.cat(u_non_empty, dim=0) if u_non_empty else torch.zeros((0, MORPH_DIM), dtype=torch.float64, device=dev)

    with torch.no_grad():
        z_init = model.batch_map_frames(x_pos_tensors, u_all_cat, counts)
        model.refresh_marginal_stats(z_init)

        nn_diffs = []
        for k in range(T - 1):
            if z_init[k].shape[0] > 0 and z_init[k + 1].shape[0] > 0:
                d_pos = torch.cdist(z_init[k][:, :2], z_init[k + 1][:, :2])
                nn_j = d_pos.argmin(dim=1)
                valid = d_pos.min(dim=1).values < 2.5
                if bool(valid.any().item()):
                    nn_diffs.append((z_init[k + 1][nn_j[valid]] - z_init[k][valid]).abs())
        if nn_diffs:
            all_df = torch.cat(nn_diffs, dim=0)
            emp_std = (1.4826 * torch.median(all_df, dim=0).values).clamp(0.12, 1.20)
            model.raw_L_diag.copy_(torch.log(torch.expm1(emp_std)))
            pos_std = float(emp_std[:2].mean().item())
            model.sigma_cm_extra[:2] = max(0.12, 0.42 * pos_std)

    coord_diff_params = [model.raw_L_diag, model.raw_L_tril] + list(model.coord_map.parameters())
    drift_params = [model.B_dissip, model.B_skew, model.b]

    opt_coord = torch.optim.Adam(coord_diff_params, lr=3.5e-3)
    opt_drift = torch.optim.Adam(drift_params, lr=4.5e-3)

    for _em in range(em_rounds):
        with torch.no_grad():
            z_cur = model.batch_map_frames(x_pos_tensors, u_all_cat, counts)
            model.refresh_marginal_stats(z_cur)
            estep = model.e_step_regime_posteriors(z_cur, obs["frames"])

        for _ in range(coord_steps_per_round):
            opt_coord.zero_grad(set_to_none=True)
            l_seq = model.sequence_coordinate_and_diffusion_loss(x_pos_tensors, u_all_cat, counts, estep, device=dev)
            if torch.isfinite(l_seq):
                l_seq.backward()
                torch.nn.utils.clip_grad_norm_(coord_diff_params, 5.0)
                opt_coord.step()

        with torch.no_grad():
            z_for_drift = [z.detach() for z in model.batch_map_frames(x_pos_tensors, u_all_cat, counts)]
            model.refresh_marginal_stats(z_for_drift)
            moments_cache = model.prepare_drift_moments(z_for_drift, estep, max_span=4)

        for _ in range(drift_steps_per_round):
            opt_drift.zero_grad(set_to_none=True)
            l_dyn = model.multi_span_drift_loss_from_moments(moments_cache)
            if torch.isfinite(l_dyn):
                l_dyn.backward()
                torch.nn.utils.clip_grad_norm_(drift_params, 5.0)
                opt_drift.step()

        model.m_step_branching_and_hazards(estep)

    with torch.no_grad():
        z_final = [z.detach() for z in model.batch_map_frames(x_pos_tensors, u_all_cat, counts)]
        model.refresh_marginal_stats(z_final)
        diag = {
            "sigma_sep": round(float(model.sigma_sep.item()), 4),
            "delta_div_res0": round(float(model.delta_div_res[0].item()), 4),
            "beta_axis": round(float(model.beta_axis.item()), 4),
            "b_div": round(float(model.b_div.item()), 4),
        }

    return model, z_final, diag


def extract_reciprocal_overlap_pairs(masks_list: Optional[List[np.ndarray]], obs_frames: List[Dict]) -> List[List[Tuple[int, int]]]:
    """Extract consecutive-frame unique mutual-maximum pixel-overlap pairs `(i, j)` from segmentation masks."""
    T = len(obs_frames)
    if masks_list is None or len(masks_list) != T or T <= 1:
        return [[] for _ in range(max(0, T - 1))]
    out: List[List[Tuple[int, int]]] = []
    prev_flat = None
    old_ids = None
    for t in range(T):
        cur_flat = np.asarray(masks_list[t], dtype=np.int32).ravel()
        cur_ids = np.asarray(obs_frames[t]["orig_ids"], dtype=np.int32)
        if t > 0:
            if len(old_ids) == 0 or len(cur_ids) == 0:
                out.append([])
            else:
                fg = (prev_flat > 0) & (cur_flat > 0)
                if not np.any(fg):
                    out.append([])
                else:
                    dim = int(cur_flat.max()) + 1
                    p_max = int(prev_flat.max()) + 1
                    mat = np.bincount(prev_flat[fg] * dim + cur_flat[fg], minlength=p_max * dim).reshape(p_max, dim)
                    ov = mat[old_ids][:, cur_ids]
                    left = np.arange(len(old_ids))
                    best = ov.argmax(axis=1)
                    mass = ov[left, best]
                    largest = (mass > 0) & (ov.argmax(axis=0)[best] == left)
                    largest &= ((ov == mass[:, None]).sum(axis=1) == 1) & ((ov == ov.max(axis=0)).sum(axis=0)[best] == 1)
                    out.append([(int(i), int(best[i])) for i in left[largest]])
        prev_flat = cur_flat
        old_ids = cur_ids
    return out


class CanonicalLineageTree:
    """Canonical lineage tree collapsing single-child continuation segments."""
    def __init__(self, tracks: List[Tuple[int, int, int, int]]):
        r = {int(i): (int(a), int(b), int(p)) for i, a, b, p in tracks}
        child_cnt = Counter(p for _a, _b, p in r.values() if p in r)
        self.root: Dict[int, int] = {}
        self.kids: Dict[int, List[int]] = defaultdict(list)
        self.begin: Dict[int, int] = {}
        self.end: Dict[int, int] = {}
        for i, (a, b, p) in sorted(r.items(), key=lambda kv: (kv[1][0], kv[0])):
            u = self.root[p] if (p in r and child_cnt[p] == 1) else i
            self.root[i] = u
            if i == u:
                self.begin[u] = a
                if p in r:
                    self.kids[self.root[p]].append(u)
            self.end[u] = b
        self.div: Dict[int, Tuple[int, int]] = {i: (v[0], v[1]) for i, v in self.kids.items() if len(v) == 2}
        self.fam = {i for i, (u, v) in self.div.items() if u in self.div and v in self.div}


def render_selected_vars_to_tracks(
    obs_frames: List[Dict],
    selected_vars: List[Tuple],
    masks_list: Optional[List[np.ndarray]] = None,
    shape_hw: Tuple[int, int] = (512, 512),
    export_masks: bool = True,
) -> Dict:
    """Convert selected hypergraph variables into `tracks`, `node_tid`, `tids`, `decoded_divisions`, and optional `masks`."""
    T = len(obs_frames)
    H, W = shape_hw
    fwd_1to1: List[Dict[int, int]] = [dict() for _ in range(max(0, T - 1))]
    bwd_1to1: List[Dict[int, int]] = [dict() for _ in range(max(0, T - 1))]
    decoded_divisions: List[Dict] = []
    raw_div_tuples: List[Tuple] = []
    daughter_mother: Dict[Tuple[int, int], Tuple[int, int]] = {}
    gap_bwd: Dict[Tuple[int, int], Tuple[int, int]] = {}
    apop_nodes: List[Tuple[int, int]] = []
    n_gapped_div = 0
    n_asym_div = 0
    n_coalesce = 0

    for m_info in selected_vars:
        kind = m_info[0]
        if kind == "1to1":
            _, t, i, j = m_info
            fwd_1to1[t][i] = j
            bwd_1to1[t][j] = i
        elif kind == "1to2":
            _, t_m, i_m, td1, j1, td2, j2, tau_hat_frac = m_info
            daughter_mother[(td1, j1)] = (t_m, i_m)
            daughter_mother[(td2, j2)] = (t_m, i_m)
            raw_div_tuples.append(("1to2", int(t_m), int(i_m), int(td1), int(j1), int(td2), int(j2), float(tau_hat_frac)))
            if td1 != td2:
                n_asym_div += 1
            elif td1 > t_m + 1:
                n_gapped_div += 1
            decoded_divisions.append({
                "t_mother": int(t_m),
                "i_mother": int(i_m),
                "t_daughters": int(min(td1, td2)),
                "td1": int(td1),
                "td2": int(td2),
                "j1": int(j1),
                "j2": int(j2),
                "tau_hat_frac": round(float(tau_hat_frac), 5),
            })
        elif kind == "coalesce":
            _, tk, i1, i2, m_chain, tb, ja, jb = m_info
            n_coalesce += 1
            prev_t, prev_i = tk, i1
            for off_m, midx in enumerate(m_chain):
                cur_t, cur_i = tk + 1 + off_m, int(midx)
                fwd_1to1[prev_t][prev_i] = cur_i
                bwd_1to1[prev_t][cur_i] = prev_i
                prev_t, prev_i = cur_t, cur_i
            fwd_1to1[prev_t][prev_i] = ja
            bwd_1to1[prev_t][ja] = prev_i
            gap_bwd[(tb, jb)] = (tk, i2)
        elif kind == "gap":
            _, t_e, i_e, t_b, i_b = m_info
            gap_bwd[(t_b, i_b)] = (t_e, i_e)
        elif kind == "apop":
            _, t, i = m_info
            apop_nodes.append((int(t), int(i)))

    node_tid: Dict[Tuple[int, int], int] = {}
    track_parent: Dict[int, int] = {}
    track_nodes: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    next_tid = 1

    for t in range(T):
        Kt = obs_frames[t]["K"]
        for idx in range(Kt):
            if t > 0 and idx in bwd_1to1[t - 1]:
                prev_i = bwd_1to1[t - 1][idx]
                if (t - 1, prev_i) in node_tid:
                    tid = node_tid[(t - 1, prev_i)]
                    node_tid[(t, idx)] = tid
                    track_nodes[tid].append((t, idx))
                    continue
            tid = next_tid
            next_tid += 1
            node_tid[(t, idx)] = tid
            track_nodes[tid].append((t, idx))
            if (t, idx) in daughter_mother:
                mt, mi = daughter_mother[(t, idx)]
                track_parent[tid] = node_tid.get((mt, mi), 0)
            elif (t, idx) in gap_bwd:
                gt_t, gt_i = gap_bwd[(t, idx)]
                track_parent[tid] = node_tid.get((gt_t, gt_i), 0)
            else:
                track_parent[tid] = 0

    tids_per_frame = [[int(node_tid[(t, j)]) for j in range(obs_frames[t]["K"])] for t in range(T)]
    tracks_out = []
    for tid, ns_t in sorted(track_nodes.items()):
        ts = [x[0] for x in ns_t]
        tracks_out.append((int(tid), int(min(ts)), int(max(ts)), int(track_parent.get(tid, 0))))

    masks_out: List[np.ndarray] = []
    if export_masks and masks_list is not None:
        masks_out = build_masks_from_tids(obs_frames, masks_list, tids_per_frame, shape_hw)

    return {
        "masks": masks_out,
        "tracks": tracks_out,
        "node_tid": node_tid,
        "tids": tids_per_frame,
        "raw_div_tuples": raw_div_tuples,
        "n_divisions": len(decoded_divisions),
        "n_gapped_divisions": n_gapped_div,
        "n_asym_divisions": n_asym_div,
        "n_coalescences": n_coalesce,
        "n_apoptosis": len(apop_nodes),
        "n_gaps": len(gap_bwd),
        "decoded_divisions": decoded_divisions,
        "decoded_apoptosis": apop_nodes,
    }


def build_masks_from_tids(
    obs_frames: List[Dict],
    masks_list: List[np.ndarray],
    tids_per_frame: List[List[int]],
    shape_hw: Tuple[int, int],
) -> List[np.ndarray]:
    """Relabel segmentation masks by track ID without modifying foreground boundaries."""
    H, W = shape_hw
    masks_out: List[np.ndarray] = []
    for t, tids_t in enumerate(tids_per_frame):
        Kt = obs_frames[t]["K"]
        if Kt == 0:
            masks_out.append(np.zeros((H, W), dtype=np.uint16))
            continue
        m_raw = np.asarray(masks_list[t], dtype=np.int32)
        max_old = int(m_raw.max()) if m_raw.size > 0 else 0
        lut = np.zeros((max_old + 1,), dtype=np.uint16)
        orig_ids = obs_frames[t]["orig_ids"]
        for idx in range(Kt):
            oid = int(orig_ids[idx])
            if 0 < oid <= max_old:
                lut[oid] = np.uint16(tids_t[idx])
        masks_out.append(lut[m_raw])
    return masks_out


@torch.no_grad()
def complete_identity_tu_network_flow(
    model: AsynchronousMultiHorizonLineageModel,
    obs_frames: List[Dict],
    z_list: List[torch.Tensor],
    pass_graph: Dict,
    recip_overlap_pairs: List[List[Tuple[int, int]]],
    eval_step_h: float = 1.0,
) -> List[Tuple]:
    """Reconnect reciprocal-overlap continuations via a totally unimodular network-flow LP with fixed hyperedges."""
    A_csc = pass_graph["A_csc"]
    c_arr = pass_graph["c_arr"]
    lhs = pass_graph["lhs"]
    rhs = pass_graph["rhs"]
    var_meta = list(pass_graph["var_meta"])
    sol = pass_graph["sol"]

    links = {(m[1], m[2], m[3]): vid for vid, m in enumerate(var_meta) if m[0] == "1to1"}
    used_slot_row = {}
    for vid, m in enumerate(var_meta):
        if m[0] in ("exit", "entry"):
            used_slot_row[(m[0], m[1], m[2])] = int(A_csc.indices[A_csc.indptr[vid]])

    A1, a1, C1 = model.equal_step_powers(max_m=2, base_h=float(eval_step_h))[1]
    Ah, ah, _ = model.van_loan_step(0.5 * float(eval_step_h))
    L1 = torch.linalg.cholesky(C1)
    hk = float(eval_step_h)

    new_vars: List[Tuple] = []
    new_prices: List[float] = []
    corr_by_vid: Dict[int, float] = {}

    for t, ov_pairs in enumerate(recip_overlap_pairs):
        if not ov_pairs:
            continue
        src, dst = z_list[t], z_list[t + 1]
        if src.shape[0] == 0 or dst.shape[0] == 0:
            continue
        ilam, ikap = model.integrated_survival_hazards(src, hk, Ah, ah)
        lam_d, kap_d = model.hazards(dst[:, 2:])
        p_ex, _, _ = model.fov_exit_and_entry_density(src, dst, A1, a1, C1)
        mu = src @ A1.T + a1.unsqueeze(0)
        nll = split_pos_gauss_morph_t_nll_torch(mu, dst, L1)
        for i, j in ov_pairs:
            if ("exit", t, i) not in used_slot_row or ("entry", t + 1, j) not in used_slot_row:
                continue
            path_h = 0.5 * (float((ilam[i] + ikap[i]).item()) + hk * float((lam_d[j] + kap_d[j]).item()))
            p_c_out = max(1e-8, (1.0 - float(p_ex[i].item())) * math.exp(-path_h) * (1.0 - model.p_miss))
            base_cost = -math.log(p_c_out) + float(nll[i, j].item())
            dxy = (mu[i, :2] - dst[j, :2]).reshape(2, 1)
            d2 = float(torch.linalg.solve_triangular(L1[:2, :2], dxy, upper=False).square().sum().item())
            vid = links.get((t, i, j))
            if vid is None:
                vid = len(var_meta) + len(new_vars)
                new_vars.append(("1to1", int(t), int(i), int(j)))
                new_prices.append(base_cost)
            corr_by_vid[vid] = 2.0 * math.log1p(0.5 * max(d2, 0.0)) - 0.5 * max(d2, 0.0)

    if new_vars:
        row_indices = [r_id for _, t, i, j in new_vars for r_id in (used_slot_row[("exit", t, i)], used_slot_row[("entry", t + 1, j)])]
        add_csc = csc_matrix(
            (np.ones(len(row_indices), dtype=np.float64), row_indices, np.arange(0, len(row_indices) + 1, 2)),
            shape=(len(lhs), len(new_vars)),
        )
        A_ext = _sp_hstack((A_csc, add_csc), format="csc")
        c_ext = np.r_[c_arr, np.asarray(new_prices, dtype=np.float64)]
        meta_ext = var_meta + new_vars
        frozen = np.r_[np.rint(sol), np.zeros(len(new_vars), dtype=np.float64)]
    else:
        A_ext = A_csc
        c_ext = c_arr.copy()
        meta_ext = var_meta
        frozen = np.rint(sol).copy()

    for vid, dc in corr_by_vid.items():
        c_ext[vid] += dc

    free_mask = np.array([m[0] not in ("1to2", "coalesce") for m in meta_ext], dtype=bool)
    frozen[free_mask] = 0.0
    residual = rhs - (A_ext @ frozen)
    eq_rows = (lhs == rhs)
    avail_vars = np.logical_and(free_mask, np.asarray(A_ext[eq_rows & (residual <= 1e-9)].sum(axis=0)).ravel() == 0)
    sub_mat = A_ext[eq_rows & (residual > 0.5)][:, avail_vars]

    if sub_mat.shape[0] == 0 or sub_mat.shape[1] == 0:
        return [meta_ext[k] for k in np.flatnonzero(np.rint(sol) > 0.5)]

    lp_res = linprog(
        c_ext[avail_vars],
        A_eq=sub_mat,
        b_eq=np.ones(sub_mat.shape[0], dtype=np.float64),
        bounds=(0.0, None),
        method="highs",
    )
    if (not lp_res.success) or np.max(np.abs(lp_res.x - np.rint(lp_res.x))) > 1e-5:
        return [var_meta[k] for k in np.flatnonzero(np.rint(sol) > 0.5)]

    x_full = frozen.copy()
    x_full[avail_vars] = np.rint(lp_res.x)
    return [meta_ext[k] for k in np.flatnonzero(x_full > 0.5)]


class IndependentDaughterModel(AsynchronousMultiHorizonLineageModel):
    """Moment-matched independent-daughter decoding control (Table 2: Indep. Motion)."""

    def build_subframe_branching_quadrature(self, h_val, C_h, extra_daughter2_cov=None):
        nodes = super().build_subframe_branching_quadrature(h_val, C_h, extra_daughter2_cov)
        pos = 0.0
        morph = np.zeros((4, 4), dtype=np.float64)
        for q in nodes:
            w = math.exp(q["log_w"])
            l_plus = np.linalg.inv(q["L_zp_inv_T"]).T
            plus = l_plus @ l_plus.T
            l_minus = np.linalg.inv(q["L_sis_inv_T"]).T
            minus = l_minus @ l_minus.T
            pos += 0.5 * w * (np.trace(plus[:2, :2]) / 2.0 + 2.0 * q["v_q"] + q["w_q"])
            morph += 0.5 * w * (plus[2:, 2:] + minus)
        cov = np.zeros((6, 6), dtype=np.float64)
        cov[:2, :2] = pos * np.eye(2)
        cov[2:, 2:] = morph
        l0 = np.linalg.cholesky(cov)
        l1 = np.linalg.cholesky(morph)
        q0 = 0.5 * (6 * math.log(2.0 * math.pi) + 2.0 * np.log(np.diag(l0)).sum())
        q1 = 0.5 * (4 * math.log(2.0 * math.pi) + 2.0 * np.log(np.diag(l1)).sum())
        return [
            dict(
                nodes=nodes,
                theta=sum(q["theta"] * math.exp(q["log_w"]) for q in nodes),
                v_q=0.0,
                w_q=pos,
                log_w=0.0,
                L_zp_inv_T=np.linalg.inv(l0).T,
                L_sis_inv_T=np.linalg.inv(l1).T,
                const_zp=q0,
                const_sis=q1,
            )
        ]

    def division_common_mode_mean_at_node(self, z_src, qnode):
        fn = super().division_common_mode_mean_at_node
        return sum(math.exp(h["log_w"]) * fn(z_src, h) for h in qnode["nodes"])


def independent_view(model: AsynchronousMultiHorizonLineageModel) -> IndependentDaughterModel:
    """Return a shallow view using the independent daughter law without mutating the fitted model."""
    view = copy(model)
    view.__class__ = IndependentDaughterModel
    view.enable_spindle_dipole = False
    return view


@torch.no_grad()
def decode_stage1_candidate_forest(
    model: AsynchronousMultiHorizonLineageModel,
    z_list: List[torch.Tensor],
    obs: Dict,
    masks_list: Optional[List[np.ndarray]] = None,
    independent_decoding: bool = False,
) -> Dict:
    """Decode the Stage-1 candidate forest and pre-reconnection maturity scale `m`."""
    if independent_decoding:
        model = independent_view(model)
    frames = obs["frames"]
    powers = model.equal_step_powers(4, 1.0)
    mh = model._build_multi_horizon_bethe_consensus(frames, z_list, 1.0, powers)
    first = model._solve_single_pass_milp(frames, z_list, powers, mh, 1.0, 4, age_info=None)
    age = model._extract_biological_ages_from_selected(frames, first["selected_vars"], 1.0)
    final = model._solve_single_pass_milp(frames, z_list, powers, mh, 1.0, 4, age_info=age)
    pre = render_selected_vars_to_tracks(frames, final["selected_vars"], None, (int(obs["H"]), int(obs["W"])), False)
    tree = CanonicalLineageTree(pre["tracks"])
    intervals = [tree.end[c] - tree.end[u] for u, cc in tree.div.items() for c in cc if c in tree.div]
    km = float(age["mean_cycle_steps"])
    scale = float(np.median(intervals)) if len(intervals) >= 6 else max(km, 0.75 * len(frames))
    pairs = extract_reciprocal_overlap_pairs(masks_list, frames)
    flow = complete_identity_tu_network_flow(model, frames, z_list, final, pairs, eval_step_h=1.0)
    rec = render_selected_vars_to_tracks(frames, flow, None, (int(obs["H"]), int(obs["W"])), False)
    return {
        "frames": frames,
        "independent_decoding": independent_decoding,
        "rec": rec,
        "pre": pre,
        "scale": scale,
        "m1": km,
        "pairs": pairs,
        "divmap": final["div_no_age_map"],
    }


def fit_and_build_stage1_forest(
    masks_list: List[np.ndarray],
    raw_frames: List[np.ndarray],
    seed: int = 101,
    em_rounds: int = 8,
    independent_decoding: bool = False,
) -> Dict:
    """Run Stage-1 EM fitting and candidate-forest construction on an unlabeled sequence."""
    obs = extract_video_observations(masks_list, raw_frames)
    model, z_final, diag = fit_async_lineage_model(obs=obs, em_rounds=em_rounds, seed=seed)
    model_cpu = model.cpu()
    z_cpu = [z.detach().cpu() for z in z_final]
    stage1_pkg = decode_stage1_candidate_forest(
        model_cpu, z_cpu, obs, masks_list=masks_list, independent_decoding=independent_decoding
    )
    return {
        "obs": obs,
        "model": model_cpu,
        "z_list": z_cpu,
        "stage1": stage1_pkg,
        "diagnostics": diag,
    }

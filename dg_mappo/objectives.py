import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from config import Config

EPS = 1e-6
TWO_PI_OVER_3 = 2.0 * math.pi / 3.0


def _safe_norm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=dim) + EPS)


def _hull_score_xy(p_p_xy: torch.Tensor, p_e_xy: torch.Tensor, tau_h: float, sigma_h: float) -> torch.Tensor:
    """Smooth half-space horizontal convex-hull containment score S_in (eq:hull_score).

    Args:
        p_p_xy: [..., 3, 2]
        p_e_xy: [..., 2]
    Returns:
        score: [...] in (0, 1)
    """
    v0 = p_p_xy[..., 0, :]
    v1 = p_p_xy[..., 1, :]
    v2 = p_p_xy[..., 2, :]

    # Enforce counter-clockwise ordering via 2D cross product (v1 - v0) x (v2 - v0)
    cross = (v1[..., 0] - v0[..., 0]) * (v2[..., 1] - v0[..., 1]) - (v1[..., 1] - v0[..., 1]) * (v2[..., 0] - v0[..., 0])
    swap = (cross < 0.0).unsqueeze(-1)
    u1 = torch.where(swap, v2, v1)
    u2 = torch.where(swap, v1, v2)

    verts = torch.stack([v0, u1, u2], dim=-2)       # [..., 3, 2]
    next_verts = torch.stack([u1, u2, v0], dim=-2)  # [..., 3, 2]
    edges = next_verts - verts                      # [..., 3, 2]

    # R_{pi/2} e = [-e_y, e_x] (inward normal for CCW triangle)
    normals = torch.stack([-edges[..., 1], edges[..., 0]], dim=-1)
    normals = normals / (_safe_norm(edges, dim=-1).unsqueeze(-1))

    margins = (normals * (p_e_xy.unsqueeze(-2) - verts)).sum(dim=-1)  # [..., 3]
    h_min = -tau_h * torch.logsumexp(-margins / tau_h, dim=-1)
    return torch.sigmoid(h_min / sigma_h)


def compute_step_terms(
    state: torch.Tensor,
    actions: torch.Tensor,
    prev_actions: Optional[torch.Tensor],
    cfg: Config,
) -> Dict[str, torch.Tensor]:
    """Compute per-step encirclement & safety terms matching method.tex eq:d_far - eq:decoupled_diff_objectives.

    Args:
        state:   [..., 4, 9]
        actions: [..., 4, 3]
        prev_actions: [..., 4, 3] or None
    Returns:
        dict of tensors with shape [...]
    """
    device = state.device
    p = state[..., 0:3]      # [..., 4, 3]
    p_p = p[..., :3, :]      # [..., 3, 3]
    p_e = p[..., 3, :]       # [..., 3]

    # 3D Euclidean distances d_i (eq:d_far, eq:radial_loss)
    diff_pe = p_p - p_e.unsqueeze(-2)  # [..., 3, 3]
    d_i = _safe_norm(diff_pe, dim=-1)  # [..., 3]
    max_d = d_i.max(dim=-1).values     # true physical max distance [...]

    if cfg.mean_dist:
        d_far = d_i.mean(dim=-1)
    else:
        d_far = cfg.tau_d * torch.logsumexp(d_i / cfg.tau_d, dim=-1)

    L_r = (d_i - cfg.r0).pow(2).mean(dim=-1)
    L_z = (p_p[..., 2] - p_e[..., 2].unsqueeze(-1)).pow(2).mean(dim=-1)

    # Horizontal angular distribution loss L_alpha (eq:angle_loss)
    dx = diff_pe[..., 0]
    dy = diff_pe[..., 1]
    safe_dx = torch.where((dx.abs() + dy.abs()) < 1e-5, torch.full_like(dx, 1e-5), dx)
    alpha = torch.atan2(dy, safe_dx)  # [..., 3] in (-pi, pi]
    alpha_sorted, _ = torch.sort(alpha, dim=-1)
    da1 = alpha_sorted[..., 1] - alpha_sorted[..., 0]
    da2 = alpha_sorted[..., 2] - alpha_sorted[..., 1]
    da3 = alpha_sorted[..., 0] + 2.0 * math.pi - alpha_sorted[..., 2]
    da = torch.stack([da1, da2, da3], dim=-1)
    L_alpha = (da - TWO_PI_OVER_3).pow(2).mean(dim=-1)

    # Horizontal convex-hull containment score S_in (eq:hull_score)
    S_in = _hull_score_xy(p_p[..., :2], p_e[..., :2], cfg.tau_h, cfg.sigma_h)
    hull_weight = 0.0 if cfg.no_hull else cfg.lambda_h

    # Shared encirclement utility J_cap (eq:j_cap)
    J_cap = -d_far - cfg.lambda_r * L_r - cfg.lambda_z * L_z - cfg.lambda_alpha * L_alpha + hull_weight * S_in

    # Downwash-aware ellipsoidal inter-UAV safety barrier + 3D cage soft bounds (eq:ellipsoid_dist, eq:b_safe)
    w_dw = torch.tensor([1.0, 1.0, cfg.d_min / cfg.d_z_min], dtype=state.dtype, device=device)
    pair_idx = [(0, 1), (0, 2), (1, 2)]
    pair_barriers = []
    pair_ell_dists = []
    for i, j in pair_idx:
        d_ell = _safe_norm((p_p[..., i, :] - p_p[..., j, :]) * w_dw, dim=-1)
        pair_ell_dists.append(d_ell)
        pair_barriers.append(F.softplus((cfg.d_min - d_ell) / cfg.sigma_d).pow(2))
    B_uav = torch.stack(pair_barriers, dim=-1).sum(dim=-1)
    min_ell_dist = torch.stack(pair_ell_dists, dim=-1).min(dim=-1).values

    p_min = torch.tensor(cfg.p_min, dtype=state.dtype, device=device)
    p_max = torch.tensor(cfg.p_max, dtype=state.dtype, device=device)
    B_bound = (
        F.softplus((p_min - p_p) / cfg.sigma_b).pow(2) + F.softplus((p_p - p_max) / cfg.sigma_b).pow(2)
    ).sum(dim=(-1, -2))
    B_safe = B_uav + B_bound

    # Evader inset soft boundary (prevents exploiting cage corners where encirclement is infeasible)
    e_margin = torch.tensor(
        [cfg.evader_margin_xy, cfg.evader_margin_xy, cfg.evader_margin_z], dtype=state.dtype, device=device
    )
    p_e_min = p_min + e_margin
    p_e_max = p_max - e_margin
    B_bound_e = (
        F.softplus((p_e_min - p_e) / cfg.sigma_b).pow(2) + F.softplus((p_e - p_e_max) / cfg.sigma_b).pow(2)
    ).sum(dim=-1)

    # Pursuer control smoothness (eq:b_smooth)
    if prev_actions is None:
        B_smooth = torch.zeros_like(J_cap)
    else:
        a_diff = actions[..., :3, :] - prev_actions[..., :3, :]
        B_smooth = a_diff.pow(2).sum(dim=-1).mean(dim=-1)

    # Asymmetric decoupled objectives (eq:decoupled_diff_objectives)
    J_D = J_cap - cfg.lambda_s * B_safe - cfg.lambda_u * B_smooth
    if cfg.couple_safety:
        # Ablation: w/o Safety Decoupling (evader gets rewarded for pursuer safety violations)
        J_E = -J_D - cfg.lambda_s * B_bound_e
    else:
        J_E = -J_cap - cfg.lambda_s * B_bound_e

    return {
        "J_D": J_D,
        "J_E": J_E,
        "J_cap": J_cap,
        "d_far": d_far,
        "max_d": max_d,
        "L_r": L_r,
        "L_z": L_z,
        "L_alpha": L_alpha,
        "S_in": S_in,
        "B_safe": B_safe,
        "B_smooth": B_smooth,
        "min_ell_dist": min_ell_dist,
    }


def compute_trajectory_objectives(
    states: torch.Tensor,
    actions: torch.Tensor,
    cfg: Config,
) -> Dict[str, torch.Tensor]:
    """Compute trajectory-level objectives over short-horizon rollout tau_{t_0}^{H_g}.

    Args:
        states:  [M, H_g + 1, 4, 9]
        actions: [M, H_g, 4, 3]
    Returns:
        dict of scalar mean tensors across batch M and horizon H_g
    """
    next_states = states[:, 1:, :, :]  # [M, H_g, 4, 9]
    terms = compute_step_terms(next_states, actions, prev_actions=None, cfg=cfg)

    # Exact eq:b_smooth over l = 1..H_g-1
    if actions.shape[1] > 1:
        a_p = actions[:, :, :3, :]
        B_smooth_traj = (a_p[:, 1:] - a_p[:, :-1]).pow(2).sum(dim=-1).mean(dim=(-1, -2))  # [M]
    else:
        B_smooth_traj = torch.zeros(states.shape[0], device=states.device)

    J_cap_traj = terms["J_cap"].mean(dim=1)    # [M]
    B_safe_traj = terms["B_safe"].mean(dim=1)  # [M]

    # Evader inset soft boundary
    p_e = next_states[..., 3, 0:3]
    p_min = torch.tensor(cfg.p_min, dtype=states.dtype, device=states.device)
    p_max = torch.tensor(cfg.p_max, dtype=states.dtype, device=states.device)
    e_margin = torch.tensor(
        [cfg.evader_margin_xy, cfg.evader_margin_xy, cfg.evader_margin_z], dtype=states.dtype, device=states.device
    )
    p_e_min = p_min + e_margin
    p_e_max = p_max - e_margin
    B_bound_e_traj = (
        F.softplus((p_e_min - p_e) / cfg.sigma_b).pow(2) + F.softplus((p_e - p_e_max) / cfg.sigma_b).pow(2)
    ).sum(dim=-1).mean(dim=1)

    J_D_traj = J_cap_traj - cfg.lambda_s * B_safe_traj - cfg.lambda_u * B_smooth_traj
    if cfg.couple_safety:
        J_E_traj = -J_D_traj - cfg.lambda_s * B_bound_e_traj
    else:
        J_E_traj = -J_cap_traj - cfg.lambda_s * B_bound_e_traj

    return {
        "J_D": J_D_traj.mean(),
        "J_E": J_E_traj.mean(),
        "J_cap": J_cap_traj.mean(),
        "d_far": terms["d_far"].mean(),
        "L_r": terms["L_r"].mean(),
        "L_z": terms["L_z"].mean(),
        "L_alpha": terms["L_alpha"].mean(),
        "S_in": terms["S_in"].mean(),
        "B_safe": B_safe_traj.mean(),
        "B_smooth": B_smooth_traj.mean(),
    }

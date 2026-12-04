import math
from typing import Optional, Tuple

import torch

from config import Config
from objectives import box_sdf_2d


class QuadPursuitObsEnv:
    """Vectorized differentiable 3D reduced-order quadrotor 3v1 pursuit-evasion env
    with expanded arena and foam-board square-pillar obstacles (exact Box SDF).

    State tensor shape: [B, 4, 9]
        Agents 0, 1, 2: pursuers (D = {1, 2, 3})
        Agent 3: evader (e)
        Per-agent 9D state: [p_x, p_y, p_z, v_x, v_y, v_z, a_act_x, a_act_y, a_act_z]
    Obstacle tensor shape: [B, M, 4]
        Per-pillar 4D spec: [cx, cy, hx, hy] (axis-aligned vertical rectangular/square pillar)
    """

    BASE_OBS_DIM_P = 33
    BASE_OBS_DIM_E = 30
    BASE_GLOBAL_DIM = 36
    OBS_FEAT_PER_PILLAR = 5   # [rel_cx, rel_cy, hx, hy, sdf]
    CRITIC_FEAT_PER_PILLAR = 5  # [cx_norm, cy_norm, hx_norm, hy_norm, valid_mask]

    def __init__(self, cfg: Config, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

        self.p_min = torch.tensor(cfg.p_min, dtype=torch.float32, device=self.device)
        self.p_max = torch.tensor(cfg.p_max, dtype=torch.float32, device=self.device)
        self.p_center = 0.5 * (self.p_min + self.p_max)
        self.p_half = 0.5 * (self.p_max - self.p_min)

        self.v_max_d = torch.tensor(cfg.v_max_d, dtype=torch.float32, device=self.device)
        self.a_max_d = torch.tensor(cfg.a_max_d, dtype=torch.float32, device=self.device)

        self.eye3 = torch.eye(3, dtype=torch.float32, device=self.device)
        self.tau_a: Optional[torch.Tensor] = None
        self.c_d: Optional[torch.Tensor] = None
        self.obstacles: Optional[torch.Tensor] = None  # [B, M, 4]

        # Dynamic observation dimensions (fixed for any M >= 0 once obs_topk > 0)
        self.obs_dim_p = self.BASE_OBS_DIM_P + cfg.obs_topk * self.OBS_FEAT_PER_PILLAR
        self.obs_dim_e = self.BASE_OBS_DIM_E + cfg.obs_topk * self.OBS_FEAT_PER_PILLAR
        self.global_state_dim = self.BASE_GLOBAL_DIM + cfg.obs_critic_max * self.CRITIC_FEAT_PER_PILLAR

    def sample_dynamics_params(self, batch_size: int, domain_rand: Optional[bool] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        use_dr = self.cfg.domain_rand if domain_rand is None else domain_rand
        if self.cfg.pointmass:
            tau_a = torch.full((batch_size, 4, 1), self.cfg.dt, dtype=torch.float32, device=self.device)
            c_d = torch.zeros((batch_size, 4, 1), dtype=torch.float32, device=self.device)
            return tau_a, c_d

        if use_dr:
            tau_lo, tau_hi, _ = self.cfg.tau_a_range
            cd_lo, cd_hi, _ = self.cfg.c_d_range
            tau_a = torch.empty((batch_size, 4, 1), dtype=torch.float32, device=self.device).uniform_(tau_lo, tau_hi)
            c_d = torch.empty((batch_size, 4, 1), dtype=torch.float32, device=self.device).uniform_(cd_lo, cd_hi)
        else:
            tau_nom = self.cfg.tau_a_range[2]
            cd_nom = self.cfg.c_d_range[2]
            tau_a = torch.full((batch_size, 4, 1), tau_nom, dtype=torch.float32, device=self.device)
            c_d = torch.full((batch_size, 4, 1), cd_nom, dtype=torch.float32, device=self.device)
        return tau_a, c_d

    @torch.no_grad()
    def sample_obstacles(self, batch_size: int, n_obstacles: Optional[int] = None) -> Optional[torch.Tensor]:
        """Generate [B, M, 4] vertical square foam-board pillars [cx, cy, hx, hy] with guaranteed clearance."""
        M = self.cfg.n_obstacles if n_obstacles is None else n_obstacles
        if M <= 0:
            return None

        hx_lo, hx_hi = self.cfg.obs_half_width_range
        hx_nom = 0.5 * (hx_lo + hx_hi)
        half_x = float(self.p_half[0].item())
        half_y = float(self.p_half[1].item())
        cx0 = float(self.p_center[0].item())
        cy0 = float(self.p_center[1].item())

        if self.cfg.fixed_obstacles:
            # Deterministic symmetric layout (ideal for visual comparison & real MoCap replication)
            coords = []
            if M == 4:
                r_x, r_y = 0.40 * half_x, 0.40 * half_y
                coords = [(-r_x, -r_y), (-r_x, r_y), (r_x, -r_y), (r_x, r_y)]
            else:
                rad = 0.45 * min(half_x, half_y)
                for m in range(M):
                    ang = 2.0 * math.pi * m / M + math.pi / 4.0
                    coords.append((rad * math.cos(ang), rad * math.sin(ang)))
            obs_one = torch.tensor(
                [[cx0 + dx, cy0 + dy, hx_nom, hx_nom] for dx, dy in coords],
                dtype=torch.float32,
                device=self.device,
            )
            return obs_one.unsqueeze(0).expand(batch_size, M, 4).clone()

        # Randomized non-overlapping placement across angular sectors
        # Guarantees wide flyable corridors between pillars and walls
        obs = torch.zeros((batch_size, M, 4), dtype=torch.float32, device=self.device)
        wall_margin = 1.6 + hx_hi
        max_r_x = max(half_x - wall_margin, 1.5)
        max_r_y = max(half_y - wall_margin, 1.5)
        min_center_sep = 2.0 * hx_hi + 1.6  # at least 1.6m clear corridor between pillar faces

        # Sample square/slightly-rectangular foam pillars
        half_w = torch.empty((batch_size, M, 1), dtype=torch.float32, device=self.device).uniform_(hx_lo, hx_hi)
        obs[:, :, 2:4] = half_w.expand(batch_size, M, 2)

        base_angles = torch.rand(batch_size, 1, device=self.device) * (2.0 * math.pi)
        sector_step = 2.0 * math.pi / M
        for m in range(M):
            ang = base_angles[:, 0] + m * sector_step + (torch.rand(batch_size, device=self.device) - 0.5) * (0.65 * sector_step)
            rad_frac = torch.empty(batch_size, device=self.device).uniform_(0.35, 0.90)
            cx = cx0 + rad_frac * max_r_x * torch.cos(ang)
            cy = cy0 + rad_frac * max_r_y * torch.sin(ang)
            cand = torch.stack([cx, cy], dim=-1)

            # Vectorized rejection against already-placed pillars
            if m > 0:
                for _ in range(15):
                    prev_c = obs[:, :m, 0:2]  # [B, m, 2]
                    d_prev = torch.norm(cand.unsqueeze(1) - prev_c, dim=-1).min(dim=-1).values
                    bad = d_prev < min_center_sep
                    if not bad.any():
                        break
                    n_bad = int(bad.sum().item())
                    ang_b = torch.rand(n_bad, device=self.device) * (2.0 * math.pi)
                    rad_b = torch.empty(n_bad, device=self.device).uniform_(0.35, 0.95)
                    cand[bad, 0] = cx0 + rad_b * max_r_x * torch.cos(ang_b)
                    cand[bad, 1] = cy0 + rad_b * max_r_y * torch.sin(ang_b)
            obs[:, m, 0:2] = cand
        return obs

    @torch.no_grad()
    def reset(
        self,
        batch_size: int,
        domain_rand: Optional[bool] = None,
        n_obstacles: Optional[int] = None,
    ) -> torch.Tensor:
        """Reset batch of environments with obstacle-free & collision-free 3D initial states."""
        self.tau_a, self.c_d = self.sample_dynamics_params(batch_size, domain_rand=domain_rand)
        self.obstacles = self.sample_obstacles(batch_size, n_obstacles=n_obstacles)

        margin = torch.tensor([1.0, 1.0, 0.4], dtype=torch.float32, device=self.device)
        lo = self.p_min + margin
        hi = self.p_max - margin
        e_lo = self.p_min + torch.tensor(
            [self.cfg.evader_margin_xy + 0.4, self.cfg.evader_margin_xy + 0.4, self.cfg.evader_margin_z + 0.3],
            dtype=torch.float32,
            device=self.device,
        )
        e_hi = self.p_max - torch.tensor(
            [self.cfg.evader_margin_xy + 0.4, self.cfg.evader_margin_xy + 0.4, self.cfg.evader_margin_z + 0.3],
            dtype=torch.float32,
            device=self.device,
        )
        safe_clr = self.cfg.d_obs_min + 0.55

        # 1) Spawn evader safely outside all foam pillars
        e_span = torch.minimum(self.p_half[:2] * 0.45, torch.tensor(3.5, device=self.device))
        p_e = torch.cat(
            [
                self.p_center[:2] + (torch.rand(batch_size, 2, device=self.device) * 2.0 - 1.0) * e_span,
                self.p_center[2:3] + (torch.rand(batch_size, 1, device=self.device) * 2.0 - 1.0) * (self.p_half[2] * 0.4),
            ],
            dim=-1,
        )
        p_e = torch.clamp(p_e, min=e_lo.view(1, 3), max=e_hi.view(1, 3))
        if self.obstacles is not None:
            for _ in range(25):
                sdf_e = box_sdf_2d(p_e[:, :2].unsqueeze(1), self.obstacles)[:, 0, :].min(dim=-1).values
                bad = sdf_e < safe_clr
                if not bad.any():
                    break
                n_bad = int(bad.sum().item())
                p_e[bad, :2] = self.p_center[:2] + (torch.rand(n_bad, 2, device=self.device) * 2.0 - 1.0) * e_span
                p_e[bad] = torch.clamp(p_e[bad], min=e_lo.view(1, 3), max=e_hi.view(1, 3))

        # 2) Spawn 3 pursuers around evader (wider initial radii in expanded arena), clear of pillars & each other
        base_angle = torch.rand(batch_size, 1, device=self.device) * (2.0 * math.pi)
        offsets = torch.tensor([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], device=self.device).unsqueeze(0)
        jitter = (torch.rand(batch_size, 3, device=self.device) - 0.5) * 1.1
        angles = base_angle + offsets + jitter
        r_lo = min(2.0, float(self.p_half[:2].min().item()) * 0.40)
        r_hi = min(3.4, float(self.p_half[:2].min().item()) * 0.65)
        radii = torch.empty(batch_size, 3, device=self.device).uniform_(r_lo, r_hi)

        p_px = p_e[:, 0:1] + radii * torch.cos(angles)
        p_py = p_e[:, 1:2] + radii * torch.sin(angles)
        p_pz = p_e[:, 2:3] + (torch.rand(batch_size, 3, device=self.device) * 2.0 - 1.0) * 0.8
        p_p = torch.stack([p_px, p_py, p_pz], dim=-1)  # [B, 3, 3]
        p_p = torch.clamp(p_p, min=lo.view(1, 1, 3), max=hi.view(1, 1, 3))

        if self.obstacles is not None:
            for i in range(3):
                for _ in range(25):
                    sdf_i = box_sdf_2d(p_p[:, i : i + 1, :2], self.obstacles)[:, 0, :].min(dim=-1).values
                    bad = sdf_i < safe_clr
                    if i > 0:
                        for j in range(i):
                            d_ij = torch.norm(p_p[:, i, :2] - p_p[:, j, :2], dim=-1)
                            bad = bad | (d_ij < 1.2)
                    if not bad.any():
                        break
                    n_bad = int(bad.sum().item())
                    ang_b = torch.rand(n_bad, device=self.device) * (2.0 * math.pi)
                    rad_b = torch.empty(n_bad, device=self.device).uniform_(r_lo, r_hi)
                    p_p[bad, i, 0] = p_e[bad, 0] + rad_b * torch.cos(ang_b)
                    p_p[bad, i, 1] = p_e[bad, 1] + rad_b * torch.sin(ang_b)
                    p_p[bad, i] = torch.clamp(p_p[bad, i], min=lo.view(1, 3), max=hi.view(1, 3))

        pos = torch.cat([p_p, p_e.unsqueeze(1)], dim=1)  # [B, 4, 3]
        vel = torch.zeros_like(pos)
        acc = torch.zeros_like(pos)
        return torch.cat([pos, vel, acc], dim=-1)  # [B, 4, 9]

    def step(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        kappa_e: Optional[float] = None,
        tau_a: Optional[torch.Tensor] = None,
        c_d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Differentiable out-of-place single step transition (eq:quad_step)."""
        dt = self.cfg.dt
        ke = self.cfg.kappa_e_target if kappa_e is None else float(kappa_e)
        tau = self.tau_a if tau_a is None else tau_a
        cd = self.c_d if c_d is None else c_d

        p = state[..., 0:3]
        v = state[..., 3:6]
        a_act = state[..., 6:9]

        ke_vel = max(ke, 1e-4)
        v_max_e = self.v_max_d * ke_vel
        v_max = torch.stack([self.v_max_d, self.v_max_d, self.v_max_d, v_max_e], dim=0).unsqueeze(0)

        if ke == 0.0:
            mask = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=state.dtype, device=state.device).view(1, 4, 1)
            eff_actions = actions * mask
        else:
            eff_actions = actions

        a_act_next = a_act + (dt / tau) * (eff_actions - a_act)
        v_raw = v + (a_act - cd * v) * dt
        v_next = v_max * torch.tanh(v_raw / v_max)
        if ke == 0.0:
            v_next = v_next * mask
            a_act_next = a_act_next * mask
        p_next = p + v * dt

        return torch.cat([p_next, v_next, a_act_next], dim=-1)

    def _encode_local_obstacles(
        self,
        p_xy: torch.Tensor,
        obstacles: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Encode nearest K=cfg.obs_topk foam pillars per agent: [B, 4, K*5].

        Per-pillar features: [(cx-px)/scale, (cy-py)/scale, hx/scale, hy/scale, clamp(sdf,-1,8)/scale].
        If fewer than K obstacles exist, remaining slots are padded with far dummy clearance.
        """
        B, N, _ = p_xy.shape
        K = self.cfg.obs_topk
        if K <= 0:
            return torch.zeros((B, N, 0), dtype=p_xy.dtype, device=p_xy.device)

        scale_xy = self.p_half[:2].view(1, 1, 1, 2)
        scale_s = float(self.p_half[:2].mean().item())

        if obstacles is None or obstacles.shape[1] == 0:
            pad = torch.zeros((B, N, K, 5), dtype=p_xy.dtype, device=p_xy.device)
            pad[..., 4] = 2.0  # large safe clearance
            return pad.reshape(B, N, K * 5)

        M = obstacles.shape[1]
        sdf = box_sdf_2d(p_xy, obstacles)  # [B, 4, M]
        k_use = min(K, M)
        top_sdf, top_idx = torch.topk(sdf, k=k_use, dim=-1, largest=False)  # [B, 4, k_use]

        # Gather pillar [cx, cy, hx, hy] for each agent's nearest k_use pillars
        obs_exp = obstacles.unsqueeze(1).expand(B, N, M, 4)
        idx_exp = top_idx.unsqueeze(-1).expand(B, N, k_use, 4)
        near_obs = torch.gather(obs_exp, dim=2, index=idx_exp)  # [B, 4, k_use, 4]

        rel_c = (near_obs[..., 0:2] - p_xy.unsqueeze(2)) / scale_xy
        half_sz = near_obs[..., 2:4] / scale_xy
        sdf_norm = torch.clamp(top_sdf, min=-1.0, max=scale_s * 2.0).unsqueeze(-1) / scale_s
        feats = torch.cat([rel_c, half_sz, sdf_norm], dim=-1)  # [B, 4, k_use, 5]

        if k_use < K:
            pad = torch.zeros((B, N, K - k_use, 5), dtype=p_xy.dtype, device=p_xy.device)
            pad[..., 4] = 2.0
            feats = torch.cat([feats, pad], dim=2)

        return feats.reshape(B, N, K * 5)

    def _encode_global_obstacles(
        self,
        batch_size: int,
        obstacles: Optional[torch.Tensor],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode global obstacle map for centralized Critic: [B, obs_critic_max * 5]."""
        Cmax = self.cfg.obs_critic_max
        out = torch.zeros((batch_size, Cmax, 5), dtype=dtype, device=self.device)
        if obstacles is None or obstacles.shape[1] == 0:
            return out.reshape(batch_size, Cmax * 5)

        M = min(obstacles.shape[1], Cmax)
        obs_m = obstacles[:, :M, :]
        c_norm = (obs_m[..., 0:2] - self.p_center[:2].view(1, 1, 2)) / self.p_half[:2].view(1, 1, 2)
        h_norm = obs_m[..., 2:4] / self.p_half[:2].view(1, 1, 2)
        out[:, :M, 0:2] = c_norm
        out[:, :M, 2:4] = h_norm
        out[:, :M, 4] = 1.0  # valid pillar flag
        return out.reshape(batch_size, Cmax * 5)

    def get_obs(
        self,
        state: torch.Tensor,
        obstacles: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build decentralized observations (eq:pursuer_obs with local Box SDF) and centralized global state."""
        obs_t = self.obstacles if obstacles is None else obstacles
        B = state.shape[0]
        p = state[..., 0:3]      # [B, 4, 3]
        v = state[..., 3:6]      # [B, 4, 3]
        a_act = state[..., 6:9]  # [B, 4, 3]

        p_scale = self.p_half.view(1, 1, 3)
        v_scale = self.v_max_d.view(1, 1, 3)
        a_scale = self.a_max_d.view(1, 1, 3)

        clr_lo = (p - self.p_min.view(1, 1, 3)) / p_scale
        clr_hi = (self.p_max.view(1, 1, 3) - p) / p_scale
        clr = torch.cat([clr_lo, clr_hi], dim=-1)  # [B, 4, 6]

        obs_local = self._encode_local_obstacles(p[..., :2], obs_t)  # [B, 4, K*5]

        p_e = p[:, 3:4, :]
        v_e = v[:, 3:4, :]

        pursuer_obs_list = []
        teammate_pairs = [(1, 2), (0, 2), (0, 1)]
        for i in range(3):
            j1, j2 = teammate_pairs[i]
            pi = p[:, i, :]
            vi = v[:, i, :]
            ai = a_act[:, i, :]
            z_i = self.eye3[i].unsqueeze(0).expand(B, 3)

            obs_i = torch.cat(
                [
                    vi / self.v_max_d,
                    ai / self.a_max_d,
                    (p_e[:, 0, :] - pi) / self.p_half,
                    (v_e[:, 0, :] - vi) / self.v_max_d,
                    (p[:, j1, :] - pi) / self.p_half,
                    (v[:, j1, :] - vi) / self.v_max_d,
                    (p[:, j2, :] - pi) / self.p_half,
                    (v[:, j2, :] - vi) / self.v_max_d,
                    clr[:, i, :],
                    obs_local[:, i, :],
                    z_i,
                ],
                dim=-1,
            )
            pursuer_obs_list.append(obs_i)
        obs_p = torch.stack(pursuer_obs_list, dim=1)  # [B, 3, obs_dim_p]

        rel_p_e = ((p[:, :3, :] - p_e) / p_scale).reshape(B, 9)
        rel_v_e = ((v[:, :3, :] - v_e) / v_scale).reshape(B, 9)
        obs_e = torch.cat(
            [
                v[:, 3, :] / self.v_max_d,
                a_act[:, 3, :] / self.a_max_d,
                rel_p_e,
                rel_v_e,
                clr[:, 3, :],
                obs_local[:, 3, :],
            ],
            dim=-1,
        )  # [B, obs_dim_e]

        p_norm = (p - self.p_center.view(1, 1, 3)) / p_scale
        v_norm = v / v_scale
        a_norm = a_act / a_scale
        obs_global = self._encode_global_obstacles(B, obs_t, state.dtype)
        global_state = torch.cat([torch.cat([p_norm, v_norm, a_norm], dim=-1).reshape(B, 36), obs_global], dim=-1)

        return obs_p, obs_e, global_state


if __name__ == "__main__":
    from objectives import compute_trajectory_objectives

    cfg = Config()
    env = QuadPursuitObsEnv(cfg, device="cuda")
    s = env.reset(batch_size=8)
    acts = torch.zeros(25, 8, 4, 3, device=env.device, requires_grad=True)
    states = [s]
    for t in range(25):
        s = env.step(s, acts[t])
        states.append(s)
    obs_p, obs_e, gs = env.get_obs(s)
    out = compute_trajectory_objectives(
        torch.stack(states, dim=1),
        acts.transpose(0, 1),
        cfg,
        obstacles=env.obstacles,
    )
    loss = -out["J_D"]
    loss.backward()
    print("device:", env.device)
    print("shapes:", obs_p.shape, obs_e.shape, gs.shape, "obstacles:", env.obstacles.shape)
    print(
        "grad ok:",
        acts.grad is not None,
        "finite:",
        torch.isfinite(acts.grad).all().item(),
        "norm:",
        round(acts.grad.norm().item(), 4),
    )

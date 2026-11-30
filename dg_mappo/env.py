import math
from typing import Optional, Tuple

import torch

from config import Config


class QuadPursuitEnv:
    """Vectorized differentiable 3D reduced-order quadrotor 3v1 pursuit-evasion env.

    State tensor shape: [B, 4, 9]
        Agents 0, 1, 2: pursuers (D = {1, 2, 3})
        Agent 3: evader (e)
        Per-agent 9D state: [p_x, p_y, p_z, v_x, v_y, v_z, a_act_x, a_act_y, a_act_z]
    """

    OBS_DIM_P = 33  # 30D local kinematics/clearance + 3D one-hot identity z_i
    OBS_DIM_E = 30  # 30D local kinematics/clearance
    GLOBAL_STATE_DIM = 36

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
    def reset(self, batch_size: int, domain_rand: Optional[bool] = None) -> torch.Tensor:
        """Reset batch of environments with collision-free 3D initial configurations."""
        self.tau_a, self.c_d = self.sample_dynamics_params(batch_size, domain_rand=domain_rand)

        margin = torch.tensor([0.8, 0.8, 0.4], dtype=torch.float32, device=self.device)
        lo = self.p_min + margin
        hi = self.p_max - margin

        # Evader near cage center
        e_xy = (torch.rand(batch_size, 2, device=self.device) * 2.0 - 1.0) * torch.minimum(
            self.p_half[:2] * 0.35, torch.tensor(1.2, device=self.device)
        )
        e_z = self.p_center[2] + (torch.rand(batch_size, 1, device=self.device) * 2.0 - 1.0) * (self.p_half[2] * 0.35)
        p_e = torch.cat([self.p_center[:2] + e_xy, e_z], dim=-1)  # [B, 3]

        # 3 pursuers placed at randomized angles around evader with safe separation
        base_angle = torch.rand(batch_size, 1, device=self.device) * (2.0 * math.pi)
        offsets = torch.tensor([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], device=self.device).unsqueeze(0)
        jitter = (torch.rand(batch_size, 3, device=self.device) - 0.5) * 1.0
        angles = base_angle + offsets + jitter
        radii = torch.empty(batch_size, 3, device=self.device).uniform_(1.8, 3.0)

        p_px = p_e[:, 0:1] + radii * torch.cos(angles)
        p_py = p_e[:, 1:2] + radii * torch.sin(angles)
        p_pz = p_e[:, 2:3] + (torch.rand(batch_size, 3, device=self.device) * 2.0 - 1.0) * 0.6
        p_p = torch.stack([p_px, p_py, p_pz], dim=-1)  # [B, 3, 3]
        p_p = torch.clamp(p_p, min=lo.view(1, 1, 3), max=hi.view(1, 1, 3))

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

        # Anisotropic velocity bounds: [1, 4, 3]
        ke_vel = max(ke, 1e-4)  # avoid division by 0 when kappa_e == 0
        v_max_e = self.v_max_d * ke_vel
        v_max = torch.stack([self.v_max_d, self.v_max_d, self.v_max_d, v_max_e], dim=0).unsqueeze(0)

        # If kappa_e == 0, freeze evader command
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

    def get_obs(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build decentralized observations (eq:pursuer_obs) and centralized global state."""
        B = state.shape[0]
        p = state[..., 0:3]      # [B, 4, 3]
        v = state[..., 3:6]      # [B, 4, 3]
        a_act = state[..., 6:9]  # [B, 4, 3]

        p_scale = self.p_half.view(1, 1, 3)
        v_scale = self.v_max_d.view(1, 1, 3)
        a_scale = self.a_max_d.view(1, 1, 3)

        # Boundary clearances [p - p_min, p_max - p] normalized by half-size
        clr_lo = (p - self.p_min.view(1, 1, 3)) / p_scale
        clr_hi = (self.p_max.view(1, 1, 3) - p) / p_scale
        clr = torch.cat([clr_lo, clr_hi], dim=-1)  # [B, 4, 6]

        p_e = p[:, 3:4, :]  # [B, 1, 3]
        v_e = v[:, 3:4, :]  # [B, 1, 3]

        # Pursuer observations [B, 3, 33]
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
                    z_i,
                ],
                dim=-1,
            )
            pursuer_obs_list.append(obs_i)
        obs_p = torch.stack(pursuer_obs_list, dim=1)  # [B, 3, 33]

        # Evader observation [B, 30]
        rel_p_e = ((p[:, :3, :] - p_e) / p_scale).reshape(B, 9)
        rel_v_e = ((v[:, :3, :] - v_e) / v_scale).reshape(B, 9)
        obs_e = torch.cat(
            [
                v[:, 3, :] / self.v_max_d,
                a_act[:, 3, :] / self.a_max_d,
                rel_p_e,
                rel_v_e,
                clr[:, 3, :],
            ],
            dim=-1,
        )  # [B, 30]

        # Centralized global state for critics [B, 36]
        p_norm = (p - self.p_center.view(1, 1, 3)) / p_scale
        v_norm = v / v_scale
        a_norm = a_act / a_scale
        global_state = torch.cat([p_norm, v_norm, a_norm], dim=-1).reshape(B, 36)

        return obs_p, obs_e, global_state


if __name__ == "__main__":
    cfg = Config()
    env = QuadPursuitEnv(cfg, device="cuda")
    s = env.reset(batch_size=8)
    acts = torch.zeros(25, 8, 4, 3, device=env.device, requires_grad=True)
    for t in range(25):
        s = env.step(s, acts[t])
    obs_p, obs_e, gs = env.get_obs(s)
    loss = s[:, :3, :3].pow(2).sum()
    loss.backward()
    print("device:", env.device)
    print("shapes:", obs_p.shape, obs_e.shape, gs.shape)
    print(
        "grad ok:",
        acts.grad is not None,
        "finite:",
        torch.isfinite(acts.grad).all().item(),
        "norm:",
        round(acts.grad.norm().item(), 4),
    )

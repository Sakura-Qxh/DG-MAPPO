import argparse
import csv
import json
import os
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import Config
from env import QuadPursuitObsEnv
from networks import CentralizedCritic, SquashedGaussianActor
from objectives import compute_step_terms, compute_trajectory_objectives


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def get_curriculum(it: int, cfg: Config) -> Tuple[int, float, float]:
    """Three-stage curriculum schedule with stronger Stage-1 obstacle-encirclement warmup."""
    frac = (it + 1) / max(cfg.total_iters, 1)
    if frac <= cfg.stage1_frac:
        return 1, 0.0, 0.50 * cfg.lambda_g
    elif frac <= cfg.stage2_frac:
        alpha = (frac - cfg.stage1_frac) / max(cfg.stage2_frac - cfg.stage1_frac, 1e-6)
        kappa_e = 0.12 + alpha * (cfg.kappa_e_target - 0.12)
        lg = (0.50 + 0.35 * alpha) * cfg.lambda_g
        return 2, kappa_e, lg
    else:
        return 3, cfg.kappa_e_target, cfg.lambda_g


@torch.no_grad()
def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns for [T, B] tensors."""
    T, B = rewards.shape
    adv = torch.zeros_like(rewards)
    gae = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(T)):
        next_val = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val - values[t]
        gae = delta + gamma * gae_lambda * gae
        adv[t] = gae
    ret = adv + values
    return adv, ret


@torch.no_grad()
def collect_rollout(
    env: QuadPursuitObsEnv,
    actor_d: SquashedGaussianActor,
    actor_e: SquashedGaussianActor,
    critic_d: CentralizedCritic,
    critic_e: CentralizedCritic,
    cfg: Config,
    kappa_e: float,
) -> Dict[str, torch.Tensor]:
    """Collect full-episode rollout [T, B, ...] with per-episode square foam pillars."""
    T = cfg.episode_len
    B = cfg.batch_size
    dev = env.device

    state = env.reset(B)
    states_buf = torch.zeros((T, B, 4, 9), device=dev)
    obs_p_buf = torch.zeros((T, B, 3, env.obs_dim_p), device=dev)
    obs_e_buf = torch.zeros((T, B, env.obs_dim_e), device=dev)
    gs_buf = torch.zeros((T, B, env.global_state_dim), device=dev)

    u_p_buf = torch.zeros((T, B, 3, 3), device=dev)
    u_e_buf = torch.zeros((T, B, 3), device=dev)
    logp_p_buf = torch.zeros((T, B, 3), device=dev)
    logp_e_buf = torch.zeros((T, B), device=dev)

    rew_d_buf = torch.zeros((T, B), device=dev)
    rew_e_buf = torch.zeros((T, B), device=dev)
    val_d_buf = torch.zeros((T, B), device=dev)
    val_e_buf = torch.zeros((T, B), device=dev)

    prev_actions = None
    metrics_acc = {
        "d_far": 0.0,
        "L_r": 0.0,
        "L_z": 0.0,
        "L_alpha": 0.0,
        "S_in": 0.0,
        "B_safe": 0.0,
        "B_obs": 0.0,
        "min_ell": 1e9,
        "min_obs": 1e9,
    }

    for t in range(T):
        obs_p, obs_e, gs = env.get_obs(state)
        act_p, u_p, logp_p, _ = actor_d.sample(obs_p, scale=1.0, deterministic=False)
        act_e, u_e, logp_e, _ = actor_e.sample(obs_e, scale=kappa_e, deterministic=False)
        actions = torch.cat([act_p, act_e.unsqueeze(1)], dim=1)

        val_d = critic_d(gs)
        val_e = critic_e(gs)
        next_state = env.step(state, actions, kappa_e=kappa_e)

        terms = compute_step_terms(next_state, actions, prev_actions, cfg, obstacles=env.obstacles)

        states_buf[t] = state
        obs_p_buf[t] = obs_p
        obs_e_buf[t] = obs_e
        gs_buf[t] = gs
        u_p_buf[t] = u_p
        u_e_buf[t] = u_e
        logp_p_buf[t] = logp_p
        logp_e_buf[t] = logp_e
        rew_d_buf[t] = terms["J_D"]
        rew_e_buf[t] = terms["J_E"]
        val_d_buf[t] = val_d
        val_e_buf[t] = val_e

        metrics_acc["d_far"] += terms["d_far"].mean().item() / T
        metrics_acc["L_r"] += terms["L_r"].mean().item() / T
        metrics_acc["L_z"] += terms["L_z"].mean().item() / T
        metrics_acc["L_alpha"] += terms["L_alpha"].mean().item() / T
        metrics_acc["S_in"] += terms["S_in"].mean().item() / T
        metrics_acc["B_safe"] += terms["B_safe"].mean().item() / T
        metrics_acc["B_obs"] += terms["B_obs_p"].mean().item() / T
        metrics_acc["min_ell"] = min(metrics_acc["min_ell"], terms["min_ell_dist"].min().item())
        metrics_acc["min_obs"] = min(metrics_acc["min_obs"], terms["min_obs_sdf_p"].min().item())

        prev_actions = actions
        state = next_state

    _, _, last_gs = env.get_obs(state)
    last_val_d = critic_d(last_gs)
    last_val_e = critic_e(last_gs)

    adv_d, ret_d = compute_gae(rew_d_buf, val_d_buf, last_val_d, cfg.gamma, cfg.gae_lambda)
    adv_e, ret_e = compute_gae(rew_e_buf, val_e_buf, last_val_e, cfg.gamma, cfg.gae_lambda)

    return {
        "states": states_buf,
        "obs_p": obs_p_buf,
        "obs_e": obs_e_buf,
        "gs": gs_buf,
        "u_p": u_p_buf,
        "u_e": u_e_buf,
        "logp_p": logp_p_buf,
        "logp_e": logp_e_buf,
        "val_d": val_d_buf,
        "val_e": val_e_buf,
        "adv_d": adv_d,
        "ret_d": ret_d,
        "adv_e": adv_e,
        "ret_e": ret_e,
        "rew_d_mean": rew_d_buf.mean(),
        "rew_e_mean": rew_e_buf.mean(),
        "metrics": metrics_acc,
    }


def diff_short_rollout(
    env: QuadPursuitObsEnv,
    actor_d: SquashedGaussianActor,
    actor_e: SquashedGaussianActor,
    states_buf: torch.Tensor,
    cfg: Config,
    kappa_e: float,
) -> Dict[str, torch.Tensor]:
    """Short-horizon differentiable rollout tau_{t_0}^{H_g} with matched per-anchor obstacles."""
    T, B = states_buf.shape[0], states_buf.shape[1]
    M = min(cfg.anchor_batch, T * B)
    dev = states_buf.device

    t_idx = torch.randint(0, T, (M,), device=dev)
    b_idx = torch.randint(0, B, (M,), device=dev)

    s = states_buf[t_idx, b_idx].detach()
    tau_a = env.tau_a[b_idx]
    c_d = env.c_d[b_idx]
    obs_anchor = env.obstacles[b_idx] if env.obstacles is not None else None

    traj_states = [s]
    traj_actions = []
    for _ in range(cfg.Hg):
        obs_p, obs_e, _ = env.get_obs(s, obstacles=obs_anchor)
        act_p, _, _, _ = actor_d.sample(obs_p, scale=1.0, deterministic=False)
        act_e, _, _, _ = actor_e.sample(obs_e, scale=kappa_e, deterministic=False)
        actions = torch.cat([act_p, act_e.unsqueeze(1)], dim=1)
        s = env.step(s, actions, kappa_e=kappa_e, tau_a=tau_a, c_d=c_d)
        traj_states.append(s)
        traj_actions.append(actions)

    states_seq = torch.stack(traj_states, dim=1)
    actions_seq = torch.stack(traj_actions, dim=1)
    return compute_trajectory_objectives(states_seq, actions_seq, cfg, obstacles=obs_anchor)


def update_pursuer(
    env: QuadPursuitObsEnv,
    actor_d: SquashedGaussianActor,
    actor_e: SquashedGaussianActor,
    critic_d: CentralizedCritic,
    opt_actor_d: torch.optim.Optimizer,
    opt_critic_d: torch.optim.Optimizer,
    buf: Dict[str, torch.Tensor],
    cfg: Config,
    kappa_e: float,
    lambda_g_eff: float,
) -> Dict[str, float]:
    set_requires_grad(actor_d, True)
    set_requires_grad(actor_e, False)

    T, B = buf["gs"].shape[0], buf["gs"].shape[1]
    N = T * B
    obs_p_flat = buf["obs_p"].reshape(N, 3, env.obs_dim_p)
    u_p_flat = buf["u_p"].reshape(N, 3, 3)
    old_logp_flat = buf["logp_p"].reshape(N, 3)
    gs_flat = buf["gs"].reshape(N, env.global_state_dim)
    old_val_flat = buf["val_d"].reshape(N)
    ret_flat = buf["ret_d"].reshape(N)
    adv_flat = buf["adv_d"].reshape(N)
    adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

    mb_size = min(cfg.minibatch_size, N)
    mappo_loss_log = 0.0
    diff_loss_log = 0.0
    v_loss_log = 0.0
    n_steps = 0

    for _ in range(cfg.K_D):
        if not cfg.no_mappo:
            for _ in range(cfg.ppo_epochs):
                perm = torch.randperm(N, device=env.device)
                for start in range(0, N, mb_size):
                    idx = perm[start : start + mb_size]
                    new_logp, ent = actor_d.evaluate_u(obs_p_flat[idx], u_p_flat[idx], scale=1.0)
                    ratio = torch.exp(new_logp - old_logp_flat[idx])
                    adv_b = adv_flat[idx].unsqueeze(-1)
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_b
                    loss_ppo = -(torch.min(surr1, surr2) + cfg.ent_coef * ent).mean()

                    opt_actor_d.zero_grad()
                    loss_ppo.backward()
                    nn.utils.clip_grad_norm_(actor_d.parameters(), cfg.max_grad_norm)
                    opt_actor_d.step()

                    v_pred = critic_d(gs_flat[idx])
                    v_clipped = old_val_flat[idx] + torch.clamp(
                        v_pred - old_val_flat[idx], -cfg.clip_eps, cfg.clip_eps
                    )
                    v_loss = 0.5 * torch.max(
                        (v_pred - ret_flat[idx]).pow(2), (v_clipped - ret_flat[idx]).pow(2)
                    ).mean()
                    opt_critic_d.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(critic_d.parameters(), cfg.max_grad_norm)
                    opt_critic_d.step()

                    mappo_loss_log += loss_ppo.item()
                    v_loss_log += v_loss.item()
                    n_steps += 1

        if lambda_g_eff > 0.0:
            diff_out = diff_short_rollout(env, actor_d, actor_e, buf["states"], cfg, kappa_e)
            loss_diff = -lambda_g_eff * diff_out["J_D"]
            opt_actor_d.zero_grad()
            loss_diff.backward()
            nn.utils.clip_grad_norm_(actor_d.parameters(), cfg.max_grad_norm)
            opt_actor_d.step()
            diff_loss_log += loss_diff.item()

    set_requires_grad(actor_e, True)
    return {
        "loss_ppo_d": mappo_loss_log / max(n_steps, 1),
        "loss_diff_d": diff_loss_log / max(cfg.K_D, 1),
        "loss_v_d": v_loss_log / max(n_steps, 1),
    }


def update_evader(
    env: QuadPursuitObsEnv,
    actor_d: SquashedGaussianActor,
    actor_e: SquashedGaussianActor,
    critic_e: CentralizedCritic,
    opt_actor_e: torch.optim.Optimizer,
    opt_critic_e: torch.optim.Optimizer,
    buf: Dict[str, torch.Tensor],
    cfg: Config,
    kappa_e: float,
    lambda_g_eff: float,
) -> Dict[str, float]:
    if kappa_e <= 0.0:
        return {"loss_ppo_e": 0.0, "loss_diff_e": 0.0, "loss_v_e": 0.0}

    set_requires_grad(actor_d, False)
    set_requires_grad(actor_e, True)

    T, B = buf["gs"].shape[0], buf["gs"].shape[1]
    N = T * B
    obs_e_flat = buf["obs_e"].reshape(N, env.obs_dim_e)
    u_e_flat = buf["u_e"].reshape(N, 3)
    old_logp_flat = buf["logp_e"].reshape(N)
    gs_flat = buf["gs"].reshape(N, env.global_state_dim)
    old_val_flat = buf["val_e"].reshape(N)
    ret_flat = buf["ret_e"].reshape(N)
    adv_flat = buf["adv_e"].reshape(N)
    adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

    mb_size = min(cfg.minibatch_size, N)
    mappo_loss_log = 0.0
    diff_loss_log = 0.0
    v_loss_log = 0.0
    n_steps = 0

    for _ in range(cfg.K_E):
        if not cfg.no_mappo:
            for _ in range(cfg.ppo_epochs):
                perm = torch.randperm(N, device=env.device)
                for start in range(0, N, mb_size):
                    idx = perm[start : start + mb_size]
                    new_logp, ent = actor_e.evaluate_u(obs_e_flat[idx], u_e_flat[idx], scale=kappa_e)
                    ratio = torch.exp(new_logp - old_logp_flat[idx])
                    surr1 = ratio * adv_flat[idx]
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_flat[idx]
                    loss_ppo = -(torch.min(surr1, surr2) + cfg.ent_coef * ent).mean()

                    opt_actor_e.zero_grad()
                    loss_ppo.backward()
                    nn.utils.clip_grad_norm_(actor_e.parameters(), cfg.max_grad_norm)
                    opt_actor_e.step()

                    v_pred = critic_e(gs_flat[idx])
                    v_clipped = old_val_flat[idx] + torch.clamp(
                        v_pred - old_val_flat[idx], -cfg.clip_eps, cfg.clip_eps
                    )
                    v_loss = 0.5 * torch.max(
                        (v_pred - ret_flat[idx]).pow(2), (v_clipped - ret_flat[idx]).pow(2)
                    ).mean()
                    opt_critic_e.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(critic_e.parameters(), cfg.max_grad_norm)
                    opt_critic_e.step()

                    mappo_loss_log += loss_ppo.item()
                    v_loss_log += v_loss.item()
                    n_steps += 1

        if lambda_g_eff > 0.0:
            diff_out = diff_short_rollout(env, actor_d, actor_e, buf["states"], cfg, kappa_e)
            loss_diff = -lambda_g_eff * diff_out["J_E"]
            opt_actor_e.zero_grad()
            loss_diff.backward()
            nn.utils.clip_grad_norm_(actor_e.parameters(), cfg.max_grad_norm)
            opt_actor_e.step()
            diff_loss_log += loss_diff.item()

    set_requires_grad(actor_d, True)
    return {
        "loss_ppo_e": mappo_loss_log / max(n_steps, 1),
        "loss_diff_e": diff_loss_log / max(cfg.K_E, 1),
        "loss_v_e": v_loss_log / max(n_steps, 1),
    }


@torch.no_grad()
def evaluate_policy(
    env: QuadPursuitObsEnv,
    actor_d: SquashedGaussianActor,
    actor_e: SquashedGaussianActor,
    cfg: Config,
    episodes: int = 100,
    eval_seed: int = 2026,
) -> Dict[str, float]:
    """Deterministic evaluation on fixed-seed obstacle test set."""
    rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(env.device) if env.device.type == "cuda" else None
    torch.manual_seed(eval_seed)
    if env.device.type == "cuda":
        torch.cuda.manual_seed(eval_seed)

    state = env.reset(episodes, domain_rand=False)
    prev_actions = None
    T = cfg.episode_len
    d_far_list, lr_list, lz_list, la_list, sin_list, bsmooth_list = [], [], [], [], [], []
    min_ell_ep = torch.full((episodes,), 1e9, device=env.device)
    min_obs_ep = torch.full((episodes,), 1e9, device=env.device)
    captured_steps = torch.zeros(episodes, device=env.device)

    for _ in range(T):
        obs_p, obs_e, _ = env.get_obs(state)
        act_p, _, _, _ = actor_d.sample(obs_p, scale=1.0, deterministic=True)
        act_e, _, _, _ = actor_e.sample(obs_e, scale=cfg.kappa_e_target, deterministic=True)
        actions = torch.cat([act_p, act_e.unsqueeze(1)], dim=1)
        state = env.step(state, actions, kappa_e=cfg.kappa_e_target)

        terms = compute_step_terms(state, actions, prev_actions, cfg, obstacles=env.obstacles)
        d_far_list.append(terms["d_far"].mean().item())
        lr_list.append(terms["L_r"].mean().item())
        lz_list.append(terms["L_z"].mean().item())
        la_list.append(terms["L_alpha"].mean().item())
        sin_list.append(terms["S_in"].mean().item())
        bsmooth_list.append(terms["B_smooth"].mean().item())
        min_ell_ep = torch.minimum(min_ell_ep, terms["min_ell_dist"])
        min_obs_ep = torch.minimum(min_obs_ep, terms["min_obs_sdf_p"])

        is_cap = (terms["max_d"] <= cfg.capture_radius) & (terms["S_in"] >= 0.5)
        captured_steps += is_cap.float()
        prev_actions = actions

    torch.set_rng_state(rng_state)
    if cuda_rng_state is not None:
        torch.cuda.set_rng_state(cuda_rng_state, env.device)

    uav_coll = min_ell_ep < cfg.d_min
    obs_hit = min_obs_ep < 0.18  # physical rotor-tip contact for 235 mm wheelbase
    obs_viol = min_obs_ep < cfg.d_obs_min
    total_coll = uav_coll | obs_hit

    return {
        "eval_capture_rate": float((captured_steps >= int(0.25 * T)).float().mean().item()),
        "eval_d_far": float(np.mean(d_far_list)),
        "eval_L_r": float(np.mean(lr_list)),
        "eval_L_z": float(np.mean(lz_list)),
        "eval_L_alpha": float(np.mean(la_list)),
        "eval_S_in": float(np.mean(sin_list)),
        "eval_min_ell": float(min_ell_ep.mean().item()),
        "eval_min_obs_sdf": float(min_obs_ep.mean().item()),
        "eval_uav_coll_rate": float(uav_coll.float().mean().item()),
        "eval_obs_hit_rate": float(obs_hit.float().mean().item()),
        "eval_obs_viol_rate": float(obs_viol.float().mean().item()),
        "eval_collision_rate": float(total_coll.float().mean().item()),
        "eval_B_smooth": float(np.mean(bsmooth_list)),
    }


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Train DG-MAPPO in expanded 3D arena with square foam-pillar obstacles")
    cfg = Config()
    p.add_argument("--exp_name", type=str, default=cfg.exp_name)
    p.add_argument("--save_dir", type=str, default=cfg.save_dir)
    p.add_argument("--device", type=str, default=cfg.device)
    p.add_argument("--seed", type=int, default=cfg.seed)
    p.add_argument("--total_iters", type=int, default=cfg.total_iters)
    p.add_argument("--batch_size", type=int, default=cfg.batch_size)
    p.add_argument("--episode_len", type=int, default=cfg.episode_len)
    p.add_argument("--n_obstacles", type=int, default=cfg.n_obstacles)
    p.add_argument("--fixed_obstacles", action="store_true")
    p.add_argument("--d_obs_min", type=float, default=cfg.d_obs_min)
    p.add_argument("--Hg", type=int, default=cfg.Hg)
    p.add_argument("--anchor_batch", type=int, default=cfg.anchor_batch)
    p.add_argument("--lambda_g", type=float, default=cfg.lambda_g)
    p.add_argument("--kappa_e", type=float, default=cfg.kappa_e_target)
    p.add_argument("--K_D", type=int, default=cfg.K_D)
    p.add_argument("--K_E", type=int, default=cfg.K_E)
    p.add_argument("--lr_d", type=float, default=cfg.lr_d)
    p.add_argument("--lr_e", type=float, default=cfg.lr_e)
    p.add_argument("--log_interval", type=int, default=cfg.log_interval)
    p.add_argument("--eval_interval", type=int, default=cfg.eval_interval)
    p.add_argument("--eval_episodes", type=int, default=cfg.eval_episodes)
    p.add_argument("--no_mappo", action="store_true")
    p.add_argument("--couple_safety", action="store_true")
    p.add_argument("--no_hull", action="store_true")
    p.add_argument("--mean_dist", action="store_true")
    p.add_argument("--pointmass", action="store_true")
    args = p.parse_args()

    cfg.exp_name = args.exp_name
    cfg.save_dir = args.save_dir
    cfg.device = args.device
    cfg.seed = args.seed
    cfg.total_iters = args.total_iters
    cfg.batch_size = args.batch_size
    cfg.episode_len = args.episode_len
    cfg.n_obstacles = args.n_obstacles
    cfg.fixed_obstacles = args.fixed_obstacles
    cfg.d_obs_min = args.d_obs_min
    cfg.Hg = args.Hg
    cfg.anchor_batch = args.anchor_batch
    cfg.lambda_g = args.lambda_g
    cfg.kappa_e_target = args.kappa_e
    cfg.K_D = args.K_D
    cfg.K_E = args.K_E
    cfg.lr_d = args.lr_d
    cfg.lr_e = args.lr_e
    cfg.log_interval = args.log_interval
    cfg.eval_interval = args.eval_interval
    cfg.eval_episodes = args.eval_episodes
    cfg.no_mappo = args.no_mappo
    cfg.couple_safety = args.couple_safety
    cfg.no_hull = args.no_hull
    cfg.mean_dist = args.mean_dist
    cfg.pointmass = args.pointmass
    return cfg


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)

    run_dir = os.path.join(cfg.save_dir, f"{cfg.exp_name}_seed{cfg.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    env = QuadPursuitObsEnv(cfg, device=cfg.device)
    actor_d = SquashedGaussianActor(env.obs_dim_p, 3, cfg.a_max_d, cfg.actor_hidden).to(env.device)
    actor_e = SquashedGaussianActor(env.obs_dim_e, 3, cfg.a_max_d, cfg.actor_hidden).to(env.device)
    critic_d = CentralizedCritic(env.global_state_dim, cfg.critic_hidden).to(env.device)
    critic_e = CentralizedCritic(env.global_state_dim, cfg.critic_hidden).to(env.device)

    opt_actor_d = torch.optim.Adam(actor_d.parameters(), lr=cfg.lr_d)
    opt_actor_e = torch.optim.Adam(actor_e.parameters(), lr=cfg.lr_e)
    opt_critic_d = torch.optim.Adam(critic_d.parameters(), lr=cfg.lr_v)
    opt_critic_e = torch.optim.Adam(critic_e.parameters(), lr=cfg.lr_v)

    csv_path = os.path.join(run_dir, "metrics.csv")
    fieldnames = [
        "iter", "stage", "kappa_e", "lambda_g", "rew_d", "rew_e",
        "d_far", "L_r", "L_z", "L_alpha", "S_in", "B_safe", "B_obs", "min_ell", "min_obs",
        "loss_ppo_d", "loss_diff_d", "loss_ppo_e", "loss_diff_e",
        "eval_capture_rate", "eval_d_far", "eval_S_in",
        "eval_uav_coll_rate", "eval_obs_hit_rate", "eval_collision_rate", "elapsed_s",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    best_score = -1e9
    t0 = time.time()
    print(
        f"[DG-MAPPO-OBS] Run: {run_dir} | Device: {env.device} | Iters: {cfg.total_iters} | "
        f"B={cfg.batch_size}, T={cfg.episode_len}, Hg={cfg.Hg}, Pillars={cfg.n_obstacles}"
    )

    for it in range(cfg.total_iters):
        stage, kappa_e, lambda_g_eff = get_curriculum(it, cfg)
        buf = collect_rollout(env, actor_d, actor_e, critic_d, critic_e, cfg, kappa_e)

        stats_d = update_pursuer(env, actor_d, actor_e, critic_d, opt_actor_d, opt_critic_d, buf, cfg, kappa_e, lambda_g_eff)
        stats_e = update_evader(env, actor_d, actor_e, critic_e, opt_actor_e, opt_critic_e, buf, cfg, kappa_e, lambda_g_eff)

        eval_res = {}
        if (it + 1) % cfg.eval_interval == 0 or (it + 1) == cfg.total_iters:
            eval_res = evaluate_policy(env, actor_d, actor_e, cfg, episodes=cfg.eval_episodes)
            score = (
                eval_res["eval_capture_rate"]
                + 0.5 * eval_res["eval_S_in"]
                - 2.0 * eval_res["eval_collision_rate"]
                - 0.5 * eval_res["eval_obs_viol_rate"]
            )
            ckpt = {
                "iter": it + 1,
                "cfg": cfg.to_dict(),
                "actor_d": actor_d.state_dict(),
                "actor_e": actor_e.state_dict(),
                "critic_d": critic_d.state_dict(),
                "critic_e": critic_e.state_dict(),
                "eval": eval_res,
            }
            torch.save(ckpt, os.path.join(run_dir, "latest.pt"))
            if stage == 3 and score > best_score:
                best_score = score
                torch.save(ckpt, os.path.join(run_dir, "best.pt"))

        m = buf["metrics"]
        row = {
            "iter": it + 1,
            "stage": stage,
            "kappa_e": round(kappa_e, 3),
            "lambda_g": round(lambda_g_eff, 4),
            "rew_d": round(buf["rew_d_mean"].item(), 4),
            "rew_e": round(buf["rew_e_mean"].item(), 4),
            "d_far": round(m["d_far"], 4),
            "L_r": round(m["L_r"], 4),
            "L_z": round(m["L_z"], 4),
            "L_alpha": round(m["L_alpha"], 4),
            "S_in": round(m["S_in"], 4),
            "B_safe": round(m["B_safe"], 4),
            "B_obs": round(m["B_obs"], 4),
            "min_ell": round(m["min_ell"], 4),
            "min_obs": round(m["min_obs"], 4),
            "loss_ppo_d": round(stats_d["loss_ppo_d"], 5),
            "loss_diff_d": round(stats_d["loss_diff_d"], 5),
            "loss_ppo_e": round(stats_e["loss_ppo_e"], 5),
            "loss_diff_e": round(stats_e["loss_diff_e"], 5),
            "eval_capture_rate": round(eval_res.get("eval_capture_rate", float("nan")), 4),
            "eval_d_far": round(eval_res.get("eval_d_far", float("nan")), 4),
            "eval_S_in": round(eval_res.get("eval_S_in", float("nan")), 4),
            "eval_uav_coll_rate": round(eval_res.get("eval_uav_coll_rate", float("nan")), 4),
            "eval_obs_hit_rate": round(eval_res.get("eval_obs_hit_rate", float("nan")), 4),
            "eval_collision_rate": round(eval_res.get("eval_collision_rate", float("nan")), 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        if (it + 1) % cfg.log_interval == 0 or (it + 1) == cfg.total_iters or eval_res:
            msg = (
                f"Iter {it+1:4d}/{cfg.total_iters} [S{stage} ke={kappa_e:.2f}] | "
                f"rewD={row['rew_d']:+.3f} d_far={row['d_far']:.2f} L_a={row['L_alpha']:.2f} "
                f"S_in={row['S_in']:.2f} B_safe={row['B_safe']:.3f} B_obs={row['B_obs']:.3f}"
            )
            if eval_res:
                msg += (
                    f" || EVAL cap={eval_res['eval_capture_rate']*100:.1f}% "
                    f"d_far={eval_res['eval_d_far']:.2f} S_in={eval_res['eval_S_in']:.2f} "
                    f"coll={eval_res['eval_collision_rate']*100:.1f}% "
                    f"(uav={eval_res['eval_uav_coll_rate']*100:.1f}%, obs={eval_res['eval_obs_hit_rate']*100:.1f}%)"
                )
            print(msg)

    print(f"[DG-MAPPO-OBS] Done in {time.time() - t0:.1f}s. Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()

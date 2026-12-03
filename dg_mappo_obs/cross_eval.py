import argparse
import json
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from config import Config
from env import QuadPursuitObsEnv
from networks import SquashedGaussianActor
from objectives import box_sdf_2d, compute_step_terms


def rule_based_evader_action(
    state: torch.Tensor,
    obstacles: Optional[torch.Tensor],
    cfg: Config,
    t: int,
) -> torch.Tensor:
    """Strong obstacle-aware reactive potential-field + agile jinking evader."""
    p_p = state[:, :3, 0:3]  # [B, 3, 3]
    p_e = state[:, 3, 0:3]   # [B, 3]
    v_e = state[:, 3, 3:6]   # [B, 3]

    # Repulsion from all 3 pursuers
    diff = p_e.unsqueeze(1) - p_p
    dist = torch.norm(diff, dim=-1, keepdim=True).clamp(min=0.25)
    rep_p = (diff / (dist ** 3)).sum(dim=1)

    # Soft wall repulsion inside inset arena
    p_min = torch.tensor(cfg.p_min, device=state.device, dtype=state.dtype)
    p_max = torch.tensor(cfg.p_max, device=state.device, dtype=state.dtype)
    margin = torch.tensor(
        [cfg.evader_margin_xy, cfg.evader_margin_xy, cfg.evader_margin_z],
        device=state.device,
        dtype=state.dtype,
    )
    low = p_min + margin
    high = p_max - margin
    rep_wall = torch.relu(low + 0.8 - p_e) * 4.0 - torch.relu(p_e - (high - 0.8)) * 4.0

    # Repulsion from square foam pillars using Box SDF
    rep_obs = torch.zeros_like(p_e)
    if obstacles is not None and obstacles.shape[1] > 0:
        sdf = box_sdf_2d(p_e[:, :2].unsqueeze(1), obstacles)[:, 0, :]  # [B, M]
        delta_xy = p_e[:, :2].unsqueeze(1) - obstacles[:, :, 0:2]      # [B, M, 2]
        dir_xy = delta_xy / torch.norm(delta_xy, dim=-1, keepdim=True).clamp(min=1e-4)
        mag = torch.relu(cfg.d_obs_min + 0.9 - sdf).pow(2) * 6.0       # [B, M]
        rep_obs[:, :2] = (dir_xy * mag.unsqueeze(-1)).sum(dim=1)

    phase = t * cfg.dt * 2.0
    jink = torch.tensor(
        [np.cos(phase) * 0.7, np.sin(phase * 1.3) * 0.7, np.sin(phase * 0.8) * 0.35],
        device=state.device,
        dtype=state.dtype,
    ).unsqueeze(0)

    des_dir = rep_p + rep_wall + rep_obs + jink - 0.15 * v_e
    a_max = torch.tensor(cfg.a_max_d, device=state.device, dtype=state.dtype) * cfg.kappa_e_target
    norm = torch.norm(des_dir, dim=-1, keepdim=True).clamp(min=1e-6)
    return (des_dir / norm) * a_max


@torch.no_grad()
def eval_pair(
    actor_d: SquashedGaussianActor,
    evader_fn: Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int], torch.Tensor],
    cfg: Config,
    episodes: int = 100,
    seed: int = 2025,
    device: str = "cuda",
    n_obstacles: Optional[int] = None,
) -> Dict[str, float]:
    env = QuadPursuitObsEnv(cfg, device=device)
    torch.manual_seed(seed)
    if env.device.type == "cuda":
        torch.cuda.manual_seed(seed)

    state = env.reset(episodes, domain_rand=False, n_obstacles=n_obstacles)
    T = cfg.episode_len
    prev_actions = None

    max_d_all, la_all, sin_all, bsmooth_all = [], [], [], []
    min_ell_ep = torch.full((episodes,), 1e9, device=env.device)
    min_obs_ep = torch.full((episodes,), 1e9, device=env.device)
    cap_steps = torch.zeros(episodes, device=env.device)

    for t in range(T):
        obs_p, obs_e, _ = env.get_obs(state)
        act_p, _, _, _ = actor_d.sample(obs_p, scale=1.0, deterministic=True)
        act_e = evader_fn(state, obs_e, env.obstacles, t)
        actions = torch.cat([act_p, act_e.unsqueeze(1)], dim=1)
        state = env.step(state, actions, kappa_e=cfg.kappa_e_target)

        terms = compute_step_terms(state, actions, prev_actions, cfg, obstacles=env.obstacles)
        max_d_all.append(terms["max_d"].mean().item())
        la_all.append(terms["L_alpha"].mean().item())
        sin_all.append(terms["S_in"].mean().item())
        bsmooth_all.append(terms["B_smooth"].mean().item())
        min_ell_ep = torch.minimum(min_ell_ep, terms["min_ell_dist"])
        min_obs_ep = torch.minimum(min_obs_ep, terms["min_obs_sdf_p"])
        cap_steps += ((terms["max_d"] <= cfg.capture_radius) & (terms["S_in"] >= 0.5)).float()
        prev_actions = actions

    uav_coll = min_ell_ep < cfg.d_min
    obs_hit = min_obs_ep < 0.18
    total_coll = uav_coll | obs_hit

    return {
        "capture_rate": float((cap_steps >= int(0.25 * T)).float().mean().item()),
        "cap_ratio": float((cap_steps / T).mean().item()),
        "max_d": float(np.mean(max_d_all)),
        "L_alpha": float(np.mean(la_all)),
        "S_in": float(np.mean(sin_all)),
        "min_ell_mean": float(min_ell_ep.mean().item()),
        "min_obs_mean": float(min_obs_ep.mean().item()),
        "uav_coll_rate": float(uav_coll.float().mean().item()),
        "obs_hit_rate": float(obs_hit.float().mean().item()),
        "collision_rate": float(total_coll.float().mean().item()),
        "B_smooth": float(np.mean(bsmooth_all)),
    }


def load_actors(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(**ckpt["cfg"])
    env = QuadPursuitObsEnv(cfg, device=device)
    actor_d = SquashedGaussianActor(env.obs_dim_p, 3, cfg.a_max_d, cfg.actor_hidden).to(env.device)
    actor_e = SquashedGaussianActor(env.obs_dim_e, 3, cfg.a_max_d, cfg.actor_hidden).to(env.device)
    actor_d.load_state_dict(ckpt["actor_d"])
    actor_e.load_state_dict(ckpt["actor_e"])
    actor_d.eval()
    actor_e.eval()
    return actor_d, actor_e, cfg


def main():
    parser = argparse.ArgumentParser(description="Cross-play evaluation for obstacle scenario")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--n_obstacles", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    pursuer_groups: Dict[str, List[str]] = {
        "DG-MAPPO": ["dg_mappo_obs_seed42", "dg_mappo_obs_seed43", "dg_mappo_obs_seed44"],
        "Pure DiffGame": ["pure_diffgame_obs_seed42", "pure_diffgame_obs_seed43", "pure_diffgame_obs_seed44"],
        "Pure MAPPO": ["pure_mappo_obs_seed42", "pure_mappo_obs_seed43", "pure_mappo_obs_seed44"],
        "w/o Decoupling": ["abl_couple_safety_obs_seed42", "abl_couple_safety_obs_seed43", "abl_couple_safety_obs_seed44"],
        "w/o Hull": ["abl_no_hull_obs_seed42", "abl_no_hull_obs_seed43"],
        "Mean Dist": ["abl_mean_dist_obs_seed42", "abl_mean_dist_obs_seed43"],
    }

    evader_specs = {
        "E(DG-MAPPO)": os.path.join(args.results_dir, "dg_mappo_obs_seed42", "best.pt"),
        "E(DiffGame)": os.path.join(args.results_dir, "pure_diffgame_obs_seed42", "best.pt"),
        "E(CoupleSafe)": os.path.join(args.results_dir, "abl_couple_safety_obs_seed42", "best.pt"),
        "E(RuleAgile)": None,
    }

    evaders = {}
    ref_cfg = Config()
    for ename, ckpt_p in evader_specs.items():
        if ckpt_p is None:
            evaders[ename] = lambda s, oe, obs, t: rule_based_evader_action(s, obs, ref_cfg, t)
        elif os.path.exists(ckpt_p):
            _, ae, c = load_actors(ckpt_p, args.device)
            ref_cfg = c
            evaders[ename] = lambda s, oe, obs, t, model=ae, cfg_=c: model.sample(
                oe, scale=cfg_.kappa_e_target, deterministic=True
            )[0]

    all_results = {}
    for pname, run_dirs in pursuer_groups.items():
        valid_ckpts = [
            os.path.join(args.results_dir, rd, "best.pt")
            for rd in run_dirs
            if os.path.exists(os.path.join(args.results_dir, rd, "best.pt"))
        ]
        if not valid_ckpts:
            continue
        all_results[pname] = {}
        print(f"\n=== Pursuer: {pname} ===")
        for ename, efn in evaders.items():
            metrics_list = []
            for ckpt_p in valid_ckpts:
                ad, _, c = load_actors(ckpt_p, args.device)
                m = eval_pair(
                    ad, efn, c,
                    episodes=args.episodes, seed=args.seed, device=args.device, n_obstacles=args.n_obstacles,
                )
                metrics_list.append(m)
            agg = {k: float(np.mean([x[k] for x in metrics_list])) for k in metrics_list[0].keys()}
            all_results[pname][ename] = agg
            print(
                f"  vs {ename:14s} | cap={agg['capture_rate']*100:5.1f}% "
                f"(ratio={agg['cap_ratio']*100:4.1f}%) | max_d={agg['max_d']:.2f} | "
                f"L_a={agg['L_alpha']:.3f} | S_in={agg['S_in']:.3f} | "
                f"coll={agg['collision_rate']*100:4.1f}% (uav={agg['uav_coll_rate']*100:4.1f}%, obs={agg['obs_hit_rate']*100:4.1f}%)"
            )

    suffix = "" if args.n_obstacles is None else f"_nobs{args.n_obstacles}"
    out_path = os.path.join(args.results_dir, f"cross_play_summary{suffix}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved cross-play summary to: {out_path}")


if __name__ == "__main__":
    main()

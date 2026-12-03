import argparse
import json
import os
from typing import Callable, Dict, List

import numpy as np
import torch

from config import Config
from env import QuadPursuitEnv
from networks import SquashedGaussianActor
from objectives import compute_step_terms


def rule_based_evader_action(state: torch.Tensor, cfg: Config, t: int) -> torch.Tensor:
    """Strong reactive potential-field + sinusoidal agile evader (unseen during training)."""
    p_p = state[:, :3, 0:3]  # [B, 3, 3]
    p_e = state[:, 3, 0:3]   # [B, 3]
    v_e = state[:, 3, 3:6]   # [B, 3]

    # Repulsion from all 3 pursuers (inverse-square weighted)
    diff = p_e.unsqueeze(1) - p_p  # [B, 3, 3]
    dist = torch.norm(diff, dim=-1, keepdim=True).clamp(min=0.2)  # [B, 3, 1]
    rep_p = (diff / (dist ** 3)).sum(dim=1)  # [B, 3]

    # Soft centering force inside inset cage boundary
    p_min = torch.tensor(cfg.p_min, device=state.device, dtype=state.dtype)
    p_max = torch.tensor(cfg.p_max, device=state.device, dtype=state.dtype)
    margin = torch.tensor(
        [cfg.evader_margin_xy, cfg.evader_margin_xy, cfg.evader_margin_z],
        device=state.device,
        dtype=state.dtype,
    )
    low = p_min + margin
    high = p_max - margin
    rep_wall = (
        torch.relu(low + 0.6 - p_e) * 4.0
        - torch.relu(p_e - (high - 0.6)) * 4.0
    )

    # Agile sinusoidal jinking maneuver
    phase = t * cfg.dt * 2.2
    jink = torch.tensor(
        [np.cos(phase) * 0.8, np.sin(phase * 1.3) * 0.8, np.sin(phase * 0.9) * 0.4],
        device=state.device,
        dtype=state.dtype,
    ).unsqueeze(0)

    des_dir = rep_p + rep_wall + jink - 0.15 * v_e
    a_max = torch.tensor(cfg.a_max_d, device=state.device, dtype=state.dtype) * cfg.kappa_e_target
    norm = torch.norm(des_dir, dim=-1, keepdim=True).clamp(min=1e-6)
    return (des_dir / norm) * a_max


@torch.no_grad()
def eval_pair(
    actor_d: SquashedGaussianActor,
    evader_fn: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
    cfg: Config,
    episodes: int = 100,
    seed: int = 2025,
    device: str = "cuda",
) -> Dict[str, float]:
    env = QuadPursuitEnv(cfg, device=device)
    torch.manual_seed(seed)
    if env.device.type == "cuda":
        torch.cuda.manual_seed(seed)

    state = env.reset(episodes, domain_rand=False)
    T = cfg.episode_len
    prev_actions = None

    max_d_all, lr_all, lz_all, la_all, sin_all, bsmooth_all = [], [], [], [], [], []
    min_ell_ep = torch.full((episodes,), 1e9, device=env.device)
    cap_steps = torch.zeros(episodes, device=env.device)

    for t in range(T):
        obs_p, obs_e, _ = env.get_obs(state)
        act_p, _, _, _ = actor_d.sample(obs_p, scale=1.0, deterministic=True)
        act_e = evader_fn(state, obs_e, t)
        actions = torch.cat([act_p, act_e.unsqueeze(1)], dim=1)
        state = env.step(state, actions, kappa_e=cfg.kappa_e_target)

        terms = compute_step_terms(state, actions, prev_actions, cfg)
        max_d_all.append(terms["max_d"].mean().item())
        lr_all.append(terms["L_r"].mean().item())
        lz_all.append(terms["L_z"].mean().item())
        la_all.append(terms["L_alpha"].mean().item())
        sin_all.append(terms["S_in"].mean().item())
        bsmooth_all.append(terms["B_smooth"].mean().item())
        min_ell_ep = torch.minimum(min_ell_ep, terms["min_ell_dist"])
        cap_steps += ((terms["max_d"] <= cfg.capture_radius) & (terms["S_in"] >= 0.5)).float()
        prev_actions = actions

    return {
        "capture_rate": float((cap_steps >= int(0.25 * T)).float().mean().item()),
        "cap_ratio": float((cap_steps / T).mean().item()),
        "max_d": float(np.mean(max_d_all)),
        "L_r": float(np.mean(lr_all)),
        "L_z": float(np.mean(lz_all)),
        "L_alpha": float(np.mean(la_all)),
        "S_in": float(np.mean(sin_all)),
        "min_ell_mean": float(min_ell_ep.mean().item()),
        "collision_rate": float((min_ell_ep < cfg.d_min).float().mean().item()),
        "B_smooth": float(np.mean(bsmooth_all)),
    }


def load_actors(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(**ckpt["cfg"])
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    actor_d = SquashedGaussianActor(QuadPursuitEnv.OBS_DIM_P, 3, cfg.a_max_d, cfg.actor_hidden).to(dev)
    actor_e = SquashedGaussianActor(QuadPursuitEnv.OBS_DIM_E, 3, cfg.a_max_d, cfg.actor_hidden).to(dev)
    actor_d.load_state_dict(ckpt["actor_d"])
    actor_e.load_state_dict(ckpt["actor_e"])
    actor_d.eval()
    actor_e.eval()
    return actor_d, actor_e, cfg


def main():
    parser = argparse.ArgumentParser(description="Cross-play evaluation across pursuers and unified evaders")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    pursuer_groups: Dict[str, List[str]] = {
        "DG-MAPPO": ["dg_mappo_3d_seed42", "dg_mappo_3d_seed43", "dg_mappo_3d_seed44"],
        "Pure DiffGame": ["pure_diffgame_3d_seed42", "pure_diffgame_3d_seed43", "pure_diffgame_3d_seed44"],
        "Pure MAPPO": ["pure_mappo_3d_seed42", "pure_mappo_3d_seed43", "pure_mappo_3d_seed44"],
        "w/o Decoupling": ["abl_couple_safety_seed42", "abl_couple_safety_seed43", "abl_couple_safety_seed44"],
        "w/o Hull": ["abl_no_hull_seed42", "abl_no_hull_seed43"],
        "Mean Dist": ["abl_mean_dist_seed42", "abl_mean_dist_seed43"],
    }

    evader_specs = {
        "E(DG-MAPPO)": os.path.join(args.results_dir, "dg_mappo_3d_seed42", "best.pt"),
        "E(DiffGame)": os.path.join(args.results_dir, "pure_diffgame_3d_seed42", "best.pt"),
        "E(CoupleSafe)": os.path.join(args.results_dir, "abl_couple_safety_seed42", "best.pt"),
        "E(RuleAgile)": None,
    }

    # Build evader callables
    evaders = {}
    ref_cfg = None
    for ename, ckpt_p in evader_specs.items():
        if ckpt_p is None:
            evaders[ename] = lambda s, oe, t, c=None: rule_based_evader_action(s, ref_cfg, t)
        else:
            _, ae, c = load_actors(ckpt_p, args.device)
            if ref_cfg is None:
                ref_cfg = c
            evaders[ename] = lambda s, oe, t, model=ae, cfg_=c: model.sample(
                oe, scale=cfg_.kappa_e_target, deterministic=True
            )[0]

    all_results = {}
    for pname, run_dirs in pursuer_groups.items():
        all_results[pname] = {}
        print(f"\n=== Pursuer: {pname} ===")
        for ename, efn in evaders.items():
            metrics_list = []
            for rd in run_dirs:
                ckpt_p = os.path.join(args.results_dir, rd, "best.pt")
                if not os.path.exists(ckpt_p):
                    continue
                ad, _, c = load_actors(ckpt_p, args.device)
                m = eval_pair(ad, efn, c, episodes=args.episodes, seed=args.seed, device=args.device)
                metrics_list.append(m)
            agg = {
                k: float(np.mean([x[k] for x in metrics_list]))
                for k in metrics_list[0].keys()
            }
            all_results[pname][ename] = agg
            print(
                f"  vs {ename:14s} | cap={agg['capture_rate']*100:5.1f}% "
                f"(ratio={agg['cap_ratio']*100:4.1f}%) | max_d={agg['max_d']:.2f} | "
                f"L_a={agg['L_alpha']:.3f} | S_in={agg['S_in']:.3f} | "
                f"ell={agg['min_ell_mean']:.2f} | coll={agg['collision_rate']*100:4.1f}% | "
                f"smooth={agg['B_smooth']:.3f}"
            )

    out_path = os.path.join(args.results_dir, "cross_play_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved cross-play summary to: {out_path}")


if __name__ == "__main__":
    main()

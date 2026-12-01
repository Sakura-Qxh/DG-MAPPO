import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import Config
from env import QuadPursuitEnv
from networks import SquashedGaussianActor
from objectives import compute_step_terms


@torch.no_grad()
def run_eval_and_record(ckpt_path: str, episodes: int, seed: int, device: str) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(**ckpt["cfg"])
    env = QuadPursuitEnv(cfg, device=device)

    actor_d = SquashedGaussianActor(env.OBS_DIM_P, 3, cfg.a_max_d, cfg.actor_hidden).to(env.device)
    actor_e = SquashedGaussianActor(env.OBS_DIM_E, 3, cfg.a_max_d, cfg.actor_hidden).to(env.device)
    actor_d.load_state_dict(ckpt["actor_d"])
    actor_e.load_state_dict(ckpt["actor_e"])
    actor_d.eval()
    actor_e.eval()

    torch.manual_seed(seed)
    if env.device.type == "cuda":
        torch.cuda.manual_seed(seed)

    state = env.reset(episodes, domain_rand=False)
    T = cfg.episode_len
    traj_pos = np.zeros((T + 1, episodes, 4, 3), dtype=np.float32)
    traj_pos[0] = state[..., 0:3].cpu().numpy()

    prev_actions = None
    d_far_all, max_d_all, lr_all, lz_all, la_all, sin_all, bsmooth_all = [], [], [], [], [], [], []
    min_ell_ep = torch.full((episodes,), 1e9, device=env.device)
    cap_steps = torch.zeros(episodes, device=env.device)

    for t in range(T):
        obs_p, obs_e, _ = env.get_obs(state)
        act_p, _, _, _ = actor_d.sample(obs_p, scale=1.0, deterministic=True)
        act_e, _, _, _ = actor_e.sample(obs_e, scale=cfg.kappa_e_target, deterministic=True)
        actions = torch.cat([act_p, act_e.unsqueeze(1)], dim=1)
        state = env.step(state, actions, kappa_e=cfg.kappa_e_target)
        traj_pos[t + 1] = state[..., 0:3].cpu().numpy()

        terms = compute_step_terms(state, actions, prev_actions, cfg)
        d_far_all.append(terms["d_far"].mean().item())
        max_d_all.append(terms["max_d"].mean().item())
        lr_all.append(terms["L_r"].mean().item())
        lz_all.append(terms["L_z"].mean().item())
        la_all.append(terms["L_alpha"].mean().item())
        sin_all.append(terms["S_in"].mean().item())
        bsmooth_all.append(terms["B_smooth"].mean().item())
        min_ell_ep = torch.minimum(min_ell_ep, terms["min_ell_dist"])
        cap_steps += ((terms["max_d"] <= cfg.capture_radius) & (terms["S_in"] >= 0.5)).float()
        prev_actions = actions

    summary = {
        "checkpoint": ckpt_path,
        "episodes": episodes,
        "capture_rate": float((cap_steps >= int(0.25 * T)).float().mean().item()),
        "max_d": float(np.mean(max_d_all)),
        "d_far": float(np.mean(d_far_all)),
        "L_r": float(np.mean(lr_all)),
        "L_z": float(np.mean(lz_all)),
        "L_alpha": float(np.mean(la_all)),
        "S_in": float(np.mean(sin_all)),
        "min_ell_mean": float(min_ell_ep.mean().item()),
        "collision_rate": float((min_ell_ep < cfg.d_min).float().mean().item()),
        "B_smooth": float(np.mean(bsmooth_all)),
    }

    out_dir = os.path.dirname(os.path.abspath(ckpt_path))
    with open(os.path.join(out_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # Plot representative 3D trajectory + XY horizontal encirclement projection
    ep_idx = int(torch.argmax(cap_steps).item())
    pos = traj_pos[:, ep_idx]  # [T+1, 4, 3]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    labels = ["Pursuer 1", "Pursuer 2", "Pursuer 3", "Evader"]

    fig = plt.figure(figsize=(11, 4.6), dpi=150)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    for k in range(4):
        ls = "--" if k == 3 else "-"
        ax3d.plot(pos[:, k, 0], pos[:, k, 1], pos[:, k, 2], ls, color=colors[k], lw=1.6, label=labels[k])
        ax3d.scatter(pos[-1, k, 0], pos[-1, k, 1], pos[-1, k, 2], color=colors[k], s=36)
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title("3D Pursuit-Evasion Trajectory")
    ax3d.legend(fontsize=8)

    ax2d = fig.add_subplot(1, 2, 2)
    for k in range(4):
        ls = "--" if k == 3 else "-"
        ax2d.plot(pos[:, k, 0], pos[:, k, 1], ls, color=colors[k], lw=1.6, label=labels[k])
        ax2d.scatter(pos[-1, k, 0], pos[-1, k, 1], color=colors[k], s=36)
    # Draw final horizontal encirclement triangle
    tri = np.vstack([pos[-1, :3, :2], pos[-1, 0:1, :2]])
    ax2d.plot(tri[:, 0], tri[:, 1], "k:", lw=1.4, label="Final Hull")
    ax2d.set_xlabel("X (m)")
    ax2d.set_ylabel("Y (m)")
    ax2d.set_title("Horizontal Projection (XY)")
    ax2d.set_aspect("equal", adjustable="box")
    ax2d.grid(True, alpha=0.3)
    ax2d.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "trajectory_3d.pdf"))
    plt.savefig(os.path.join(out_dir, "trajectory_3d.png"))
    plt.close(fig)

    # Plot training curves if metrics.csv exists
    csv_path = os.path.join(out_dir, "metrics.csv")
    if os.path.exists(csv_path):
        iters, d_far, s_in, b_safe = [], [], [], []
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                iters.append(int(row["iter"]))
                d_far.append(float(row["d_far"]))
                s_in.append(float(row["S_in"]))
                b_safe.append(float(row["B_safe"]))

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=150)
        axes[0].plot(iters, d_far, color="#1f77b4", lw=1.6)
        axes[0].set_title(r"$\bar{d}_{\mathrm{far}}$ (m)")
        axes[1].plot(iters, s_in, color="#2ca02c", lw=1.6)
        axes[1].set_title(r"Hull Score $S_{\mathrm{in}}$")
        axes[2].plot(iters, b_safe, color="#d62728", lw=1.6)
        axes[2].set_title(r"Safety Barrier $B_{\mathrm{safe}}$")
        for ax in axes:
            ax.set_xlabel("Iteration")
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "training_curves.pdf"))
        plt.savefig(os.path.join(out_dir, "training_curves.png"))
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DG-MAPPO checkpoint and generate plots")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to best.pt or latest.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    run_eval_and_record(args.ckpt, args.episodes, args.seed, args.device)

import argparse
import csv
import json
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch

from config import Config
from env import QuadPursuitObsEnv
from networks import SquashedGaussianActor
from objectives import compute_step_terms


def _draw_pillar_3d(ax, cx: float, cy: float, hx: float, hy: float, z0: float, z1: float) -> None:
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    verts = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
        [(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)],
        [(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
    ]
    poly = Poly3DCollection(verts, facecolors="#9ea7b2", edgecolors="#4a5568", linewidths=0.7, alpha=0.35)
    ax.add_collection3d(poly)


@torch.no_grad()
def run_eval_and_record(
    ckpt_path: str,
    episodes: int,
    seed: int,
    device: str,
    n_obstacles_override: Optional[int] = None,
) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(**ckpt["cfg"])
    env = QuadPursuitObsEnv(cfg, device=device)

    actor_d = SquashedGaussianActor(env.obs_dim_p, 3, cfg.a_max_d, cfg.actor_hidden).to(env.device)
    actor_e = SquashedGaussianActor(env.obs_dim_e, 3, cfg.a_max_d, cfg.actor_hidden).to(env.device)
    actor_d.load_state_dict(ckpt["actor_d"])
    actor_e.load_state_dict(ckpt["actor_e"])
    actor_d.eval()
    actor_e.eval()

    torch.manual_seed(seed)
    if env.device.type == "cuda":
        torch.cuda.manual_seed(seed)

    n_obs = cfg.n_obstacles if n_obstacles_override is None else n_obstacles_override
    state = env.reset(episodes, domain_rand=False, n_obstacles=n_obs)
    obs_np = env.obstacles.cpu().numpy() if env.obstacles is not None else None

    T = cfg.episode_len
    traj_pos = np.zeros((T + 1, episodes, 4, 3), dtype=np.float32)
    traj_pos[0] = state[..., 0:3].cpu().numpy()

    prev_actions = None
    d_far_all, max_d_all, lr_all, lz_all, la_all, sin_all, bsmooth_all = [], [], [], [], [], [], []
    min_ell_ep = torch.full((episodes,), 1e9, device=env.device)
    min_obs_ep = torch.full((episodes,), 1e9, device=env.device)
    cap_steps = torch.zeros(episodes, device=env.device)

    for t in range(T):
        obs_p, obs_e, _ = env.get_obs(state)
        act_p, _, _, _ = actor_d.sample(obs_p, scale=1.0, deterministic=True)
        act_e, _, _, _ = actor_e.sample(obs_e, scale=cfg.kappa_e_target, deterministic=True)
        actions = torch.cat([act_p, act_e.unsqueeze(1)], dim=1)
        state = env.step(state, actions, kappa_e=cfg.kappa_e_target)
        traj_pos[t + 1] = state[..., 0:3].cpu().numpy()

        terms = compute_step_terms(state, actions, prev_actions, cfg, obstacles=env.obstacles)
        d_far_all.append(terms["d_far"].mean().item())
        max_d_all.append(terms["max_d"].mean().item())
        lr_all.append(terms["L_r"].mean().item())
        lz_all.append(terms["L_z"].mean().item())
        la_all.append(terms["L_alpha"].mean().item())
        sin_all.append(terms["S_in"].mean().item())
        bsmooth_all.append(terms["B_smooth"].mean().item())
        min_ell_ep = torch.minimum(min_ell_ep, terms["min_ell_dist"])
        min_obs_ep = torch.minimum(min_obs_ep, terms["min_obs_sdf_p"])
        cap_steps += ((terms["max_d"] <= cfg.capture_radius) & (terms["S_in"] >= 0.5)).float()
        prev_actions = actions

    uav_coll = min_ell_ep < cfg.d_min
    obs_hit = min_obs_ep < 0.18
    obs_viol = min_obs_ep < cfg.d_obs_min
    total_coll = uav_coll | obs_hit

    summary = {
        "checkpoint": ckpt_path,
        "episodes": episodes,
        "n_obstacles": n_obs,
        "capture_rate": float((cap_steps >= int(0.25 * T)).float().mean().item()),
        "max_d": float(np.mean(max_d_all)),
        "d_far": float(np.mean(d_far_all)),
        "L_r": float(np.mean(lr_all)),
        "L_z": float(np.mean(lz_all)),
        "L_alpha": float(np.mean(la_all)),
        "S_in": float(np.mean(sin_all)),
        "min_ell_mean": float(min_ell_ep.mean().item()),
        "min_obs_sdf_mean": float(min_obs_ep.mean().item()),
        "uav_collision_rate": float(uav_coll.float().mean().item()),
        "obs_hit_rate": float(obs_hit.float().mean().item()),
        "obs_viol_rate": float(obs_viol.float().mean().item()),
        "collision_rate": float(total_coll.float().mean().item()),
        "B_smooth": float(np.mean(bsmooth_all)),
    }

    out_dir = os.path.dirname(os.path.abspath(ckpt_path))
    suffix = "" if n_obstacles_override is None else f"_nobs{n_obs}"
    with open(os.path.join(out_dir, f"eval_summary{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # Plot representative 3D trajectory + XY horizontal encirclement with foam-board square pillars
    ep_idx = int(torch.argmax(cap_steps).item())
    pos = traj_pos[:, ep_idx]  # [T+1, 4, 3]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    labels = ["Pursuer 1", "Pursuer 2", "Pursuer 3", "Evader"]

    fig = plt.figure(figsize=(11.5, 4.8), dpi=150)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    if obs_np is not None:
        for m in range(obs_np.shape[1]):
            cx, cy, hx, hy = obs_np[ep_idx, m]
            _draw_pillar_3d(ax3d, cx, cy, hx, hy, 0.0, cfg.p_max[2])
    for k in range(4):
        ls = "--" if k == 3 else "-"
        ax3d.plot(pos[:, k, 0], pos[:, k, 1], pos[:, k, 2], ls, color=colors[k], lw=1.6, label=labels[k])
        ax3d.scatter(pos[-1, k, 0], pos[-1, k, 1], pos[-1, k, 2], color=colors[k], s=36)
    ax3d.set_xlim(cfg.p_min[0], cfg.p_max[0])
    ax3d.set_ylim(cfg.p_min[1], cfg.p_max[1])
    ax3d.set_zlim(0.0, cfg.p_max[2])
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title(f"3D Pursuit-Evasion ({n_obs} Square Pillars)")
    ax3d.legend(fontsize=8)

    ax2d = fig.add_subplot(1, 2, 2)
    if obs_np is not None:
        for m in range(obs_np.shape[1]):
            cx, cy, hx, hy = obs_np[ep_idx, m]
            rect = Rectangle(
                (cx - hx, cy - hy), 2.0 * hx, 2.0 * hy,
                facecolor="#9ea7b2", edgecolor="#2d3748", lw=1.2, alpha=0.65,
                label="Foam Pillar" if m == 0 else None,
            )
            ax2d.add_patch(rect)
            # Dashed safety margin contour around pillar
            margin_rect = Rectangle(
                (cx - hx - cfg.d_obs_min, cy - hy - cfg.d_obs_min),
                2.0 * (hx + cfg.d_obs_min), 2.0 * (hy + cfg.d_obs_min),
                facecolor="none", edgecolor="#718096", lw=0.7, ls=":", alpha=0.6,
            )
            ax2d.add_patch(margin_rect)
    for k in range(4):
        ls = "--" if k == 3 else "-"
        ax2d.plot(pos[:, k, 0], pos[:, k, 1], ls, color=colors[k], lw=1.6, label=labels[k])
        ax2d.scatter(pos[-1, k, 0], pos[-1, k, 1], color=colors[k], s=36)
    tri = np.vstack([pos[-1, :3, :2], pos[-1, 0:1, :2]])
    ax2d.plot(tri[:, 0], tri[:, 1], "k:", lw=1.4, label="Final Hull")
    ax2d.set_xlim(cfg.p_min[0], cfg.p_max[0])
    ax2d.set_ylim(cfg.p_min[1], cfg.p_max[1])
    ax2d.set_xlabel("X (m)")
    ax2d.set_ylabel("Y (m)")
    ax2d.set_title("Horizontal Projection (XY)")
    ax2d.set_aspect("equal", adjustable="box")
    ax2d.grid(True, alpha=0.3)
    ax2d.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"trajectory_3d{suffix}.pdf"))
    plt.savefig(os.path.join(out_dir, f"trajectory_3d{suffix}.png"))
    plt.close(fig)

    # Plot training curves if metrics.csv exists
    csv_path = os.path.join(out_dir, "metrics.csv")
    if os.path.exists(csv_path) and n_obstacles_override is None:
        iters, d_far, s_in, b_safe, b_obs = [], [], [], [], []
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                iters.append(int(row["iter"]))
                d_far.append(float(row["d_far"]))
                s_in.append(float(row["S_in"]))
                b_safe.append(float(row["B_safe"]))
                b_obs.append(float(row["B_obs"]))

        fig2, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=150)
        axes[0].plot(iters, d_far, color="#1f77b4", lw=1.5)
        axes[0].set_title(r"$\bar{d}_{\mathrm{far}}$ (m)")
        axes[0].set_xlabel("Iteration")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(iters, s_in, color="#2ca02c", lw=1.5)
        axes[1].set_title(r"Hull Score $S_{\mathrm{in}}$")
        axes[1].set_xlabel("Iteration")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(iters, b_safe, color="#d62728", lw=1.5, label=r"$B_{\mathrm{safe}}$")
        axes[2].plot(iters, b_obs, color="#ff7f0e", lw=1.2, ls="--", label=r"$B_{\mathrm{obs}}$")
        axes[2].set_title(r"Safety Barrier")
        axes[2].set_xlabel("Iteration")
        axes[2].legend(fontsize=8)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "training_curves.pdf"))
        plt.savefig(os.path.join(out_dir, "training_curves.png"))
        plt.close(fig2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DG-MAPPO-OBS checkpoint and generate figures")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n_obstacles", type=int, default=None, help="Override pillar count for zero-shot generalization")
    args = parser.parse_args()
    run_eval_and_record(args.ckpt, args.episodes, args.seed, args.device, n_obstacles_override=args.n_obstacles)

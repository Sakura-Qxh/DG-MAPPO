from dataclasses import dataclass, asdict
from typing import Tuple


@dataclass
class Config:
    # Experiment & hardware
    exp_name: str = "dg_mappo_3d"
    save_dir: str = "results"
    device: str = "cuda"
    seed: int = 42

    # Simulation & indoor motion-capture cage (default 8m x 8m x 3m)
    dt: float = 0.05
    episode_len: int = 200
    p_min: Tuple[float, float, float] = (-4.0, -4.0, 0.5)
    p_max: Tuple[float, float, float] = (4.0, 4.0, 3.0)
    evader_margin_xy: float = 1.4  # inset evader activity zone so corner encirclement remains feasible
    evader_margin_z: float = 0.2

    # 3D reduced-order quadrotor dynamics (eq:quad_step)
    v_max_d: Tuple[float, float, float] = (3.0, 3.0, 1.5)
    a_max_d: Tuple[float, float, float] = (4.0, 4.0, 2.0)
    kappa_e_target: float = 0.65
    tau_a_range: Tuple[float, float, float] = (0.10, 0.25, 0.15)  # (min, max, nominal)
    c_d_range: Tuple[float, float, float] = (0.05, 0.25, 0.15)    # (min, max, nominal)
    domain_rand: bool = True
    pointmass: bool = False  # If True, degrades to tau_a=dt, c_d=0

    # Encirclement & safety objective parameters (eq:d_far - eq:b_smooth)
    r0: float = 1.2
    tau_d: float = 0.3
    tau_h: float = 0.2
    sigma_h: float = 0.3
    d_min: float = 0.8       # horizontal min inter-UAV safety distance (m)
    d_z_min: float = 2.0     # vertical downwash-aware min safety distance (m)
    sigma_d: float = 0.15
    sigma_b: float = 0.20

    # Objective weights (eq:j_cap, eq:decoupled_diff_objectives)
    lambda_r: float = 0.5
    lambda_z: float = 0.8
    lambda_alpha: float = 1.5
    lambda_h: float = 3.0
    lambda_s: float = 5.0
    lambda_u: float = 0.05

    # Network architecture
    actor_hidden: int = 128
    critic_hidden: int = 256

    # DG-MAPPO training & curriculum
    total_iters: int = 600
    batch_size: int = 128
    Hg: int = 25
    anchor_batch: int = 64
    lambda_g: float = 0.35
    K_D: int = 2
    K_E: int = 1
    ppo_epochs: int = 4
    minibatch_size: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.8
    lr_d: float = 3e-4
    lr_e: float = 3e-4
    lr_v: float = 5e-4
    stage1_frac: float = 0.15
    stage2_frac: float = 0.35

    # Evaluation & logging
    log_interval: int = 10
    eval_interval: int = 50
    save_interval: int = 100
    eval_episodes: int = 100
    capture_radius: float = 1.8

    # Baseline / ablation switches
    no_mappo: bool = False       # Pure DiffGame baseline
    couple_safety: bool = False  # w/o Safety Decoupling ablation
    no_hull: bool = False        # w/o Hull Score S_in ablation
    mean_dist: bool = False      # Replace d_far with mean distance

    def to_dict(self) -> dict:
        return asdict(self)

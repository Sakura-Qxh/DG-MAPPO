import argparse
import os

import torch
import torch.nn as nn

from config import Config
from env import QuadPursuitObsEnv
from networks import SquashedGaussianActor


class DeterministicPursuerWrapper(nn.Module):
    """Lightweight deterministic inference wrapper for ROS2 / PX4 / RK3588 deployment.

    Input:  obs_i [B, obs_dim_p] (33D kinematics/clearance/id + obs_topk*5D local Box SDF)
    Output: a_cmd [B, 3] bounded 3D acceleration command (m/s^2)
    """

    def __init__(self, actor: SquashedGaussianActor):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        mu, _ = self.actor.forward(obs)
        return self.actor.a_max * torch.tanh(mu)


def export_models(ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["cfg"])
    env = QuadPursuitObsEnv(cfg, device="cpu")
    actor = SquashedGaussianActor(env.obs_dim_p, 3, cfg.a_max_d, cfg.actor_hidden)
    actor.load_state_dict(ckpt["actor_d"])
    actor.eval()

    wrapper = DeterministicPursuerWrapper(actor)
    dummy = torch.zeros(1, env.obs_dim_p, dtype=torch.float32)

    out_dir = os.path.dirname(os.path.abspath(ckpt_path))
    ts_path = os.path.join(out_dir, "pursuer_actor_ts.pt")
    traced = torch.jit.trace(wrapper, dummy)
    with open(ts_path, "wb") as f:
        torch.jit.save(traced, f)
    print(f"[Export] Saved TorchScript model: {ts_path} (obs_dim={env.obs_dim_p})")

    onnx_path = os.path.join(out_dir, "pursuer_actor.onnx")
    try:
        with open(onnx_path, "wb") as f:
            torch.onnx.export(
                wrapper,
                dummy,
                f,
                input_names=["obs"],
                output_names=["a_cmd"],
                dynamic_axes={"obs": {0: "batch"}, "a_cmd": {0: "batch"}},
                opset_version=14,
            )
        print(f"[Export] Saved ONNX model: {onnx_path}")
    except Exception as exc:
        print(f"[Export] ONNX export skipped ({exc}). TorchScript model is ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export trained obstacle-aware pursuer Actor")
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()
    export_models(args.ckpt)

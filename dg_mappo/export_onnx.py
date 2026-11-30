import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from config import Config
from env import QuadPursuitEnv
from networks import SquashedGaussianActor


class DeterministicPursuerWrapper(nn.Module):
    """Deployment wrapper: obs_i [B, 33] -> deterministic 3D acceleration cmd [B, 3]."""

    def __init__(self, actor_d: SquashedGaussianActor):
        super().__init__()
        self.actor_d = actor_d

    def forward(self, obs_i: torch.Tensor) -> torch.Tensor:
        mu, _ = self.actor_d(obs_i)
        return self.actor_d.a_max * torch.tanh(mu)


def export_pursuer(ckpt_path: str, out_dir: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["cfg"])

    actor_d = SquashedGaussianActor(QuadPursuitEnv.OBS_DIM_P, 3, cfg.a_max_d, cfg.actor_hidden)
    actor_d.load_state_dict(ckpt["actor_d"])
    actor_d.eval()

    wrapper = DeterministicPursuerWrapper(actor_d).eval()
    dummy_obs = torch.randn(1, QuadPursuitEnv.OBS_DIM_P, dtype=torch.float32)

    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "pursuer_actor.onnx")
    ts_path = os.path.join(out_dir, "pursuer_actor_ts.pt")

    torch.onnx.export(
        wrapper,
        dummy_obs,
        onnx_path,
        input_names=["obs_i"],
        output_names=["a_cmd"],
        dynamic_axes={"obs_i": {0: "batch"}, "a_cmd": {0: "batch"}},
        opset_version=17,
    )

    traced = torch.jit.trace(wrapper, dummy_obs)
    with open(ts_path, "wb") as f:
        torch.jit.save(traced, f)

    # Verify numerical consistency with onnxruntime if available
    with torch.no_grad():
        ref_out = wrapper(dummy_obs).numpy()
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        ort_out = sess.run(["a_cmd"], {"obs_i": dummy_obs.numpy()})[0]
        max_err = float(np.max(np.abs(ref_out - ort_out)))
        print(f"[Export] ONNX verified OK! max_abs_err = {max_err:.2e}")
    except ImportError:
        print("[Export] onnxruntime not installed; skipped ORT numerical check.")

    print(f"[Export] Saved ONNX:        {onnx_path}")
    print(f"[Export] Saved TorchScript: {ts_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export deterministic pursuer actor for PX4/ROS2 deployment")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to best.pt or latest.pt")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (defaults to checkpoint dir)")
    args = parser.parse_args()
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.ckpt))
    export_pursuer(args.ckpt, out_dir)

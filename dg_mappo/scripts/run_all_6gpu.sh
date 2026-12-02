#!/usr/bin/env bash
set -euo pipefail

# Launch full experiment suite across 6x NVIDIA L20 (48GB each) in parallel
mkdir -p logs results

echo "[6-GPU Suite] Launching jobs on GPUs 0..5..."

# GPU 0: DG-MAPPO (Full method, 3 seeds sequentially)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=0 python train.py \
      --exp_name dg_mappo_3d --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.35 \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=0 python eval_plot.py --ckpt "results/dg_mappo_3d_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
  python export_onnx.py --ckpt "results/dg_mappo_3d_seed42/best.pt"
) > logs/gpu0_dg_mappo.log 2>&1 &

# GPU 1: Baseline - Pure MAPPO (lambda_g = 0, 3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=1 python train.py \
      --exp_name pure_mappo_3d --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --lambda_g 0.0 \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=1 python eval_plot.py --ckpt "results/pure_mappo_3d_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu1_pure_mappo.log 2>&1 &

# GPU 2: Baseline - Pure DiffGame (no MAPPO, 3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=2 python train.py \
      --exp_name pure_diffgame_3d --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.50 --no_mappo \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=2 python eval_plot.py --ckpt "results/pure_diffgame_3d_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu2_pure_diffgame.log 2>&1 &

# GPU 3: Ablation - w/o Safety Decoupling (3 seeds)
(
  for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=3 python train.py \
      --exp_name abl_couple_safety --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.35 --couple_safety \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=3 python eval_plot.py --ckpt "results/abl_couple_safety_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu3_couple_safety.log 2>&1 &

# GPU 4: Ablations - w/o Hull Score & Mean Distance
(
  for SEED in 42 43; do
    CUDA_VISIBLE_DEVICES=4 python train.py \
      --exp_name abl_no_hull --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.35 --no_hull \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=4 python eval_plot.py --ckpt "results/abl_no_hull_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
  for SEED in 42 43; do
    CUDA_VISIBLE_DEVICES=4 python train.py \
      --exp_name abl_mean_dist --seed ${SEED} --device cuda \
      --total_iters 1000 --batch_size 256 --Hg 25 --anchor_batch 128 --lambda_g 0.35 --mean_dist \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=4 python eval_plot.py --ckpt "results/abl_mean_dist_seed${SEED}/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu4_hull_meandist.log 2>&1 &

# GPU 5: Sensitivity - Rollout Horizon H_g in {10, 20, 30, 50}
(
  for HG in 10 20 30 50; do
    CUDA_VISIBLE_DEVICES=5 python train.py \
      --exp_name sens_Hg${HG} --seed 42 --device cuda \
      --total_iters 1000 --batch_size 256 --Hg ${HG} --anchor_batch 128 --lambda_g 0.35 \
      --eval_interval 100 --eval_episodes 100
    CUDA_VISIBLE_DEVICES=5 python eval_plot.py --ckpt "results/sens_Hg${HG}_seed42/best.pt" --episodes 100 --device cuda
  done
) > logs/gpu5_sensitivity.log 2>&1 &

echo "[6-GPU Suite] All 6 GPU pipelines started in background."
echo "Monitor progress with: tail -f logs/gpu0_dg_mappo.log"
echo "Check GPU utilization with: watch -n 2 nvidia-smi"
wait
echo "[6-GPU Suite] All jobs finished!"

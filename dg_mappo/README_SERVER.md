# DG-MAPPO 三维四旋翼协同围捕实验包

本代码包严格对应论文 `method.tex` 的 **三维可微降阶四旋翼动力学** 与 **安全解耦 DG-MAPPO 框架**，支持本地 RTX 3050 调试、实验室 6×L20 服务器并行训练，以及面向 PX4 + ROS2 + 室内动捕的 ONNX/TorchScript 导出。

## 1. 本地快速冒烟测试（Windows PowerShell）

```powershell
conda activate dg_mappo
cd d:\论文\科研\课题论文\work_space\dg_mappo

# 1) 验证环境动力学与 25 步梯度反传
python env.py

# 2) 10 秒级训练冒烟测试（小 batch，5 轮）
python train.py --exp_name smoke_test --device cuda --total_iters 5 --batch_size 16 --episode_len 50 --Hg 10 --anchor_batch 16 --eval_interval 5 --eval_episodes 20 --log_interval 1

# 3) 验证评估出图与 ONNX 导出
python eval_plot.py --ckpt results/smoke_test_seed42/best.pt --episodes 20 --device cuda
python export_onnx.py --ckpt results/smoke_test_seed42/best.pt
```

## 2. 上传到 6×L20 服务器并运行

### 方式 A：SCP / SFTP 直接上传
```bash
scp -r d:/论文/科研/课题论文/work_space/dg_mappo user@server_ip:~/dg_mappo
```

### 方式 B：在服务器上配置环境并启动
```bash
cd ~/dg_mappo
conda create -n dg_mappo python=3.10 -y
conda activate dg_mappo
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 修正 Windows 换行符（如需要）并赋予执行权限
sed -i 's/\r$//' scripts/*.sh
chmod +x scripts/*.sh

# 先单卡跑通第一个完整模型
bash scripts/run_single.sh 0 42

# 确认收敛曲线满意后，铺满 6 张 L20 卡并行跑全部主方法/基线/消融/敏感性实验
nohup bash scripts/run_all_6gpu.sh > logs/master.log 2>&1 &
tail -f logs/gpu0_dg_mappo.log
```

## 3. 拉回轻量结果到本机写论文
```bash
scp -r user@server_ip:~/dg_mappo/results d:/论文/科研/课题论文/work_space/dg_mappo/
```

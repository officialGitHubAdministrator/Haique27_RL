# Quadrotor_RL

7 寸四旋翼强化学习训练与模型导出仓库，基于 Isaac Lab 和 RSL-RL（PPO）。
策略按 50 Hz 输出三轴期望角速度与归一化总推力，训练完成后导出 `.onnx` 模型。

本仓库只包含仿真训练、评估和导出脚本；ROS2接口见 [docs/INTERFACE_CONTRACT.md](docs/INTERFACE_CONTRACT.md)。目前仅在仿真中训练和评估，尚未在实机上验证。

## 环境

Python `3.12`。依赖由本地已配置好的 `IsaacLab` 虚拟环境提供，不要在本仓库直接运行 `uv sync`。将本仓库以无依赖方式挂载进 `IsaacLab/.venv`：

```bash
export ISAACLAB_DIR=/path/to/IsaacLab
"${ISAACLAB_DIR}/.venv/bin/python" -m pip install --no-deps -e .
```

## 运行

### 训练

`configs/env/` 下提供了常用预设配置（`baseline.yaml`、`dr.yaml`、`full.yaml`、`rtx5060_smoke.yaml`、`rtx5060_full.yaml`、`rtx4090_full.yaml`）：

```bash
# 使用指定配置无头训练
"${ISAACLAB_DIR}/.venv/bin/python" scripts/train.py \
  --config configs/env/rtx5060_full.yaml \
  --headless \
  --log_dir logs/train_5060_full

# 冒烟脚本（训练 + 评估 + 导出）
ISAACLAB_DIR=/path/to/IsaacLab ./scripts/run_5060_smoke.sh

# 4090 服务器训练脚本（4096 并发 + 评估 + 导出）
ISAACLAB_DIR=/path/to/IsaacLab ./scripts/run_4090_train.sh
```

### 评估与导出

```bash
# 评估 .pt 模型（加 --onnx path/to/policy.onnx 可评估导出模型）
"${ISAACLAB_DIR}/.venv/bin/python" scripts/eval.py \
  --checkpoint logs/train_5060_full/model_2499.pt \
  --mode full --num_envs 64 --headless \
  --output_dir logs/train_5060_full/eval

# 导出单文件 ONNX 并做 PyTorch/ONNXRuntime 输出对比
"${ISAACLAB_DIR}/.venv/bin/python" scripts/export_onnx.py \
  --checkpoint logs/train_5060_full/model_2499.pt \
  --output logs/train_5060_full/policy.onnx \
  --verify
```

### 可视化与测试

```bash
# 3D 交互演示（可换 --onnx path/to/policy.onnx，或加 --target 0 0 1.5 0 启动即锁定手动目标）
"${ISAACLAB_DIR}/.venv/bin/python" scripts/play.py \
  --checkpoint logs/train_5060_full/model_2499.pt --mode full --task_mode moving

# 无头渲染 3D 轨迹视频
"${ISAACLAB_DIR}/.venv/bin/python" scripts/render_video.py \
  --checkpoint logs/train_5060_full/model_2499.pt --mode full --task_mode moving \
  --output logs/train_5060_full/sim_3d.mp4

# 单元测试
OMNI_KIT_ACCEPT_EULA=YES "${ISAACLAB_DIR}/.venv/bin/python" -m pytest tests/ -v
```

`play.py` 参数与交互模式说明：
- `--mode {baseline,dr,full}`（默认 `full`）：环境物理与域随机化模式（`baseline` 标称无随机化、`dr` 物理随机化+延迟、`full` 含观测噪声与风扰）。
- `--task_mode {static,moving,hybrid}`（默认 `moving`）：自动目标生成模式（定点、平滑移动、混合）。
- 运行时可在 **AUTO**（按 `--task_mode` 自动生成目标）与 **MANUAL**（手动固定目标）间随时切换：
  - 窗口内 `Target Control` 面板：拖动 `X / Y / Z / Yaw` 滑块或点击 `Home (0, 0, 1.5)` 自动进入 `MANUAL`，取消 `Manual Override` 或点 `Auto Mode` 切回 `AUTO`。
  - 终端直接输入：`x y z [yaw_deg]`（如 `1.5 -1.0 2.5 90`）、`home` 或 `auto`。

## 目录与文档

```text
Quadrotor_RL/
├── assets/
│   ├── thrust_bench/            # 动力台架标定数据
│   └── urdf/quadrotor.urdf       # 7 寸四旋翼简化 URDF
├── configs/
│   ├── env/                     # 环境与训练预设 YAML
│   └── px4/                     # 飞控与机载对齐参数
├── docs/
│   ├── SPEC.md                  # 项目范围、路线与分层控制说明
│   ├── HARDWARE.md              # 硬件选型与接线记录
│   └── INTERFACE_CONTRACT.md    # 观测、动作、坐标系与 ONNX 接口契约
├── scripts/                     # train / eval / export_onnx / play / render_video
├── src/quadrotor_rl/             # 动力学、Isaac Lab 环境、PPO 配置与数学工具
├── tests/                       # 单元测试
└── tests_e2e/                   # 端到端验收测试
```

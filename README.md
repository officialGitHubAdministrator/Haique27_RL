# Haique27_RL（三层分层解耦强化学习抗扰飞控分支）

基于 **Isaac Lab 3.0 + RSL-RL 5.5.1（PPO）** 的海雀27（Haique27）非端到端**三层分层解耦**强化学习飞行控制系统，目录结构与主仓库 `Haique27_RL` 完全对齐：

1. **外环（100 Hz）**：PX4 风格 $C^1$ 平方根制动位置→速度串级律（Sqrt-P Cascade）+ 无特权 **3D（XY + Z）** 一阶动量速度扰动观测器（3D Velocity DOB，同步抗风与抗电池压降）+ Lee SE(3) 几何姿态环。
2. **中层 RL 抗扰层（100 Hz）**：56 维观测（4 帧 × 12 维 FLU/偏航不变特征 + `K=2` 动作历史）→ 4 维有界 CTBR 残差 `[Δp, Δq, Δr, ΔT]`，结合 **CAPS 时空平滑 + 二阶动作差分 + FLU 左右/前后镜像对称正则** 训练，导出单文件 `policy.onnx`（`188.89 KB`，单线程 CPU 延迟 `0.0105 ms/步`）。
3. **底层安全兜底内环（500 Hz）**：三轴角速度 PID + 硬安全限幅（`±240°/s`、`20%–85%` 推力包线）+ FLU 四电机 X 混控 + 非线性油门-推力与 25 ms 一阶滞后模型。

---

## V3.3 模型输入顺序

Stage 2 和 Stage 3 的 56 维 Actor 输入均为 `[F(t), F(t-1), F(t-2), F(t-3), a(t-2), a(t-1)]`。前 48 维状态按**新到旧**排列，后 8 维动作按**旧到新**排列。复位后复制首个有效状态 4 次，动作历史清零。各段索引与更新规则见[接口契约](docs/INTERFACE_CONTRACT.md)。

## 环境安装

Python `3.12`。复用已配置好的 `IsaacLab/.venv`，以无依赖方式挂载本仓库：

```bash
export ISAACLAB_DIR=/home/fuker/drone_ws/IsaacLab
"${ISAACLAB_DIR}/.venv/bin/python" -m pip install --no-deps -e .
```

---

## 常用运行命令

### 1. Isaac Sim 6.2 3D 交互点到点飞行控制（推荐优先体验）

支持 **3D 绿球鼠标拖动**、**滑块 / 预设点**、**方向键 / IJKL / UO 键盘操控**、**`Smooth / Normal / Sport` 三挡敏捷度切换**、**实时风力 / 4.5 N 推力 / 800°/s² 力矩 / 质量 ±15% 扰动注入** 以及 **实时 `v_peak` & `Settling Time` 计时**：

```bash
OMNI_KIT_ACCEPT_EULA=yes PYTHONPATH=src \
  "${ISAACLAB_DIR}/.venv/bin/python" scripts/play.py \
  --checkpoint logs/train_hierarchical_agile/model_final.pt
```

### 2. 训练（支持 YAML 预设与三阶段课程热启动）

```bash
# 快速冒烟检查（环境 + PPO + ONNX 一致性 + 外环点到点稳停）
OMNI_KIT_ACCEPT_EULA=yes PYTHONPATH=src \
  "${ISAACLAB_DIR}/.venv/bin/python" scripts/train.py --smoke --headless

# 完整三阶段课程训练（Stage 1 基线 -> Stage 2 域随机化抗扰 -> Stage 3 敏捷航点轨迹）
./scripts/run_agile_pipeline.sh logs/my_run

# 或单阶段指定 YAML 预设训练
OMNI_KIT_ACCEPT_EULA=yes PYTHONPATH=src \
  "${ISAACLAB_DIR}/.venv/bin/python" scripts/train.py \
  --config configs/env/full.yaml \
  --init_checkpoint logs/train_hierarchical_agile/model_final.pt \
  --headless --log_dir logs/my_agile_ft
```

### 3. 全量 78 场景评估、ONNX 导出与视频渲染

```bash
# 78 场景全量评估（B1-B4 台架四指标 + F1-F5 自主飞行/OOD）并生成报告
OMNI_KIT_ACCEPT_EULA=yes PYTHONPATH=src \
  "${ISAACLAB_DIR}/.venv/bin/python" scripts/eval.py \
  --checkpoint logs/train_hierarchical_agile/model_final.pt \
  --headless --output_dir logs/eval_run --report

# 导出单文件 ONNX 并验证 PyTorch vs ONNX Runtime 数值一致性 (<1e-5)
PYTHONPATH=src "${ISAACLAB_DIR}/.venv/bin/python" scripts/export_onnx.py \
  --checkpoint logs/train_hierarchical_agile/model_final.pt \
  --output logs/train_hierarchical_agile/policy.onnx --verify

# 无头渲染双机对比 3D 评估视频（MP4）
OMNI_KIT_ACCEPT_EULA=yes PYTHONPATH=src \
  "${ISAACLAB_DIR}/.venv/bin/python" scripts/render_video.py \
  --checkpoint logs/train_hierarchical_agile/model_final.pt

# 运行单元测试
PYTHONPATH=src "${ISAACLAB_DIR}/.venv/bin/python" -m pytest tests/ -v
```

---

## 核心实测结果（`logs/train_hierarchical_agile/`，V3.3 实机 `0.974 kg` + 3D Z-DOB + CAPS + FLU 对称增强）

- **申报书第 9 页 4 项硬指标全部 PASS**（同时提供 Stage 3 敏捷版 `policy.onnx` 与超静音悬停 Stage 2 版 `policy_stage2_quiet_hover.onnx`）：
  - `B1` 悬停角速率三轴最大 RMSE：**`2.30 °/s`**（Stage 2 超静音版 **`1.04 °/s`**，目标 `≤ 5°/s`）
  - `B2` ±20°/s 阶跃稳定时间 / 超调：**`0.225 s / 6.8%`**（Stage 2 版 **`0.130 s / 7.7%`**，目标 `≤ 0.5 s / ≤ 25%`）
  - `B3` 800°/s² 脉冲扰动恢复：**`0.168 s`**（Stage 2 版 **`0.138 s`**，目标 `≤ 1.0 s`，较基线快 `2.1–2.6×`）
  - `B4` 质量 ±15% / 惯量 ±20%：**`0.0%` 失控 / `8.02 °/s`**（Stage 2 版 **`7.89 °/s`**，较基线降 `22–23%`）
- **自主飞行 F1–F5（全部 5 组同时优于基线）**：
  - `F1` 扰动悬停：**`0.035 m`（Z 误差 `0.018 m`**，基线 `0.046 m / 0.024 m`）
  - `F2` 点到点到达率 / 稳态误差 / 速度：**`100.0% (8/8)` / `0.029 m`（Z `0.018 m`） / `0.074 m/s`**（基线 `0.034 m / 0.134 m/s`）
  - `F3` 随机三维航点到达率 / 驻留误差：**`100.0%` / `0.033 m`**（基线 `0.034 m`）
  - `F4` 平滑轨迹 RMSE / 停驻误差：**`0.096 m / 0.043 m`**（基线 `0.113 m / 0.056 m`）
  - `F5` OOD 极限边界（质量 ±20%、惯量 ±25%、30 ms 延迟）：**`0.0%` 失控 / `0.087 m`**（Stage 2 版 **`0.072 m`**；基线 `25%` 失控）

---

## 目录结构

```text
Haique27_RL/
├── assets/
│   ├── thrust_bench/            # 动力台架标定数据说明与 JSON 接入钩子
│   └── urdf/haique27.urdf       # 海雀27 四旋翼 URDF 模型
├── configs/
│   ├── env/                     # baseline / dr / full / rtx5070_agile YAML 预设
│   └── px4/                     # PX4 500 Hz PID 与安全限幅对齐参数
├── docs/
│   ├── SPEC.md                  # 三层分层解耦架构与验收规范
│   ├── HARDWARE.md              # 机架惯量与非线性动力模型参数
│   └── INTERFACE_CONTRACT.md    # 56D 观测 / 4D CTBR 残差 / 坐标系 / ONNX 接口契约
├── logs/train_hierarchical_agile/ # 已验证 Agile V2 权重、ONNX、78 场景报告与图表
├── scripts/                     # train / eval / export_onnx / play / render_video
├── src/haique27_rl/             # dynamics / envs / models / utils 核心源码包
└── tests/                       # 单元测试（dynamics / env invariants / pipeline & ONNX）
```

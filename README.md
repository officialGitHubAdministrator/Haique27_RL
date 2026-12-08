# Haique27_RL（v6.6 Clean + 真实 ABL 抗风端到端飞控发行版）

基于 **Isaac Lab 3.0 + RSL-RL 5.5.1（PPO）** 的海雀27（Haique27，7 寸 6S 高推重比 `TWR = 7.87` 四旋翼）端到端 **4-DoF CTBR（机体三轴角速率 + 归一化总推力）** 强化学习飞行控制仓库，已完成 **v6.6 从零 2800 轮三阶段课程精训**、**真实大气边界层（ABL）主导风+慢变阵风升级** 与 **单文件 Opset 16 ONNX 导出校验**：

1. **观测端（50 Hz）**：**54 维** SE(2)-不变 FLU 观测（4 帧 × 10D `[projected_gravity_b, base_ang_vel_b, ctbr_exec]` 本体交互历史 + 14D 当前任务与无微分动量扰动观测器 `dist_acc_est_b`，Critic 75 维不对称特权观测）；对 `base_lin_vel_b` / `rel_pos_err_b`（`carrot_radius = 4.0 m`）执行轻量一步因果 EMA（`α = 0.65`），姿态与陀螺仪 **零滤波直通**，配平 `EKF2` 真实特征噪声（常值偏置 / OU 慢漂 + 轻白噪）。
2. **策略与动作出口平滑（50 Hz）**：RSL-RL `[256, 256, 128]` ELU MLP 输出全权 4-DoF 物理 CTBR 指令（`max_rate = 3.0 rad/s ≈ 171.89°/s`，三次方实测推力曲线 `T_max = 92.63 N`）；出口叠加一步因果 EMA（`α_rate = 0.65`、`α_thrust = 0.75`），将平滑后 `ctbr_exec` 统一送入 `0–45 ms` 延迟队列、动量 DOB（`ω_c = 1.8 rad/s`）与下一帧观测历史，并由 500 轮起全量覆盖 `0` 延迟到 `45 ms` 延迟以消除零延迟极限环。
3. **底层动力学与飞控映射（200 Hz）**：PX4 v1.14.3 / MicoAir743 对齐的 200 Hz 三轴角速率 PID + FLU 四电机 X 混控 + `20–45 ms` 一阶电机滞后 + Cheeseman–Bennett 地面效应 + ABL 风场模型；机载 ONNX 单文件 `policy.onnx`（`446.43 KB`，单线程 CPU 延迟 `0.0187 ms/步`）。

> 本仓库仅覆盖仿真训练、定量评估与 ONNX 导出；机载 ROS 2 接口契约见 [docs/INTERFACE_CONTRACT.md](docs/INTERFACE_CONTRACT.md)，硬件台架参数见 [docs/HARDWARE.md](docs/HARDWARE.md)。**目前仅在 Isaac Lab 仿真中完成训练与评估，尚未在实机上飞行验证。**

---

## 环境安装

Python `3.12`。依赖由本地配置好的 `IsaacLab` 虚拟环境提供，请勿在仓库内执行 `uv sync`；以无依赖方式挂载本仓库：

```bash
export ISAACLAB_DIR=/path/to/IsaacLab
"${ISAACLAB_DIR}/.venv/bin/python" -m pip install --no-deps -e .
```

---

## 常用运行命令

### 1. Isaac Sim 6.2 3D 交互演示与视频渲染

支持窗口内 `Target Control` 面板（`X / Y / Z / Yaw` 滑块、`Home`、`Auto/Manual` 切换）与终端实时输入指令（`x y z [yaw_deg]`、`home`、`auto`）：

```bash
# 3D 交互演示（可换用 --onnx logs/v6_6_deploy/policy.onnx 或加 --target 0 0 1.5 0 锁定目标）
OMNI_KIT_ACCEPT_EULA=YES \
  "${ISAACLAB_DIR}/.venv/bin/python" scripts/play.py \
  --checkpoint logs/v6_6_deploy/model_final.pt \
  --mode full --task_mode hybrid

# 无头渲染 Isaac Sim 3D RTX 轨迹视频（含 4D 动作条与风扰罗盘 HUD；支持 moving / heavy_wind_4wp）
OMNI_KIT_ACCEPT_EULA=YES \
  "${ISAACLAB_DIR}/.venv/bin/python" scripts/render_video.py \
  --checkpoint logs/v6_6_deploy/model_final.pt \
  --mode full --task_mode heavy_wind_4wp --renderer rtx \
  --output logs/v6_6_deploy/videos/sim_3d_rtx_heavy_wind_4wp.mp4
```

### 2. 训练（支持 RTX 5060 / 4090 与三阶段课程热启动）

`configs/env/` 内置预设：`baseline.yaml`、`dr.yaml`、`full.yaml`、`rtx5060_smoke.yaml`、`rtx5060_full.yaml`、`rtx4090_full.yaml`：

```bash
# 指定 YAML 预设无头训练（单阶段或热启动）
OMNI_KIT_ACCEPT_EULA=YES \
  "${ISAACLAB_DIR}/.venv/bin/python" scripts/train.py \
  --config configs/env/rtx5060_full.yaml \
  --headless --log_dir logs/my_full_run

# 快速冒烟脚本（训练 + 评估 + 导出）
ISAACLAB_DIR=/path/to/IsaacLab ./scripts/run_5060_smoke.sh

# RTX 4090 服务器 4096 并发全量训练脚本
ISAACLAB_DIR=/path/to/IsaacLab ./scripts/run_4090_train.sh
```

### 3. 定量评估、ONNX 导出与单元测试

```bash
# 64 环境多场景定量评估（可换 --onnx logs/v6_6_deploy/policy.onnx 做 ORT 闭环验收）
OMNI_KIT_ACCEPT_EULA=YES \
  "${ISAACLAB_DIR}/.venv/bin/python" scripts/eval.py \
  --checkpoint logs/v6_6_deploy/model_final.pt \
  --mode full --num_envs 64 --headless \
  --output_dir logs/eval_run

# 导出单文件 Opset 16 ONNX 并执行 PyTorch vs ONNXRuntime 数值一致性校验 (<1e-5)
"${ISAACLAB_DIR}/.venv/bin/python" scripts/export_onnx.py \
  --checkpoint logs/v6_6_deploy/model_final.pt \
  --output logs/v6_6_deploy/policy.onnx --verify

# 运行全部单元测试（共 47 项）
OMNI_KIT_ACCEPT_EULA=YES "${ISAACLAB_DIR}/.venv/bin/python" -m pytest tests/ -v
```

---

## 交付模型、视频与消融快速索引（`logs/v6_6_deploy/`）

- **训练权重与机载模型**：
  - PyTorch 训练权重：[logs/v6_6_deploy/model_final.pt](logs/v6_6_deploy/model_final.pt)（`2.7 MB`，三阶段从零 2800 轮）
  - 单文件机载模型：[logs/v6_6_deploy/policy.onnx](logs/v6_6_deploy/policy.onnx)（`446.43 KB`，Opset 16；校验见 [logs/v6_6_deploy/policy.verify.json](logs/v6_6_deploy/policy.verify.json)）
- **RTX 3D 实景渲染视频**：
  - 12 秒悬停 + 随机三维航点：[logs/v6_6_deploy/videos/sim_3d_rtx_hover_wp_12s.mp4](logs/v6_6_deploy/videos/sim_3d_rtx_hover_wp_12s.mp4)（封面 [sim_3d_rtx_hover_wp_12s.png](logs/v6_6_deploy/videos/sim_3d_rtx_hover_wp_12s.png)）
  - 14 秒重度狂风 4 航点 + 4.5 N 推力脉冲：[logs/v6_6_deploy/videos/sim_3d_rtx_heavy_wind_4wp.mp4](logs/v6_6_deploy/videos/sim_3d_rtx_heavy_wind_4wp.mp4)
  - 移动轨迹追踪：[logs/v6_6_deploy/videos/sim_3d_rtx_moving.mp4](logs/v6_6_deploy/videos/sim_3d_rtx_moving.mp4)
- **非对称 Actor-Critic 结构与主要改动（对比 `main` 的 72D / 96D）**：
  - **非对称架构**：`obs_groups = {"actor": ["policy"], "critic": ["critic"]}`，均采用 `[256, 256, 128]` ELU MLP + `EmpiricalNormalization`。
  - **Actor（`54` 维 → `4` 维 CTBR）**：4 帧 × 10D 本体交互历史（`projected_gravity_b` 3 + `base_ang_vel_b` 3 + `ctbr_exec` 4，姿态/角速率零滤波直通）+ 14D 当前特征（因果 EMA 滤波后 `lin_vel_b` 3 与 `rel_pos_err_b` 3 + 偏航 `cos/sin` 2 + `target_vel_b` 3 + 无微分一阶动量 DOB 3）。
  - **Critic（`75` 维 → `1` 维 Value）**：54D 无噪 Actor 特征 + 21D 特权物理真值（`mass/inertia/thrust_gain` 3 + `com_offset` 3 + `motor_tau/action_delay` 2 + `wind_force_b` 3 + `motor_thrusts` 4 + 未截断位置误差 3 + 高度与倾角 `cos/sin` 3）。
- **核心实测与消融结果（见 [完整报告](logs/v6_6_deploy/report.md)）**：
  - **风场控制变量消融（64 环境 30 s）**：旧零均值乱流（`Roll/Pitch Std 5.32°/5.65°`）→ 闭风（`1.57°/1.87°`）→ 0.3 N 微风（`2.37°/2.60°`）→ ABL 真实风（`2.54°/2.72°`；`hover_10s` 为 `2.19°/2.48°`、峰值 `16.66°`、XY 误差 `4.86 cm`）。
  - **全模式零坠机 & 7 m 跃迁**：`baseline` / `full + ABL` / `50 Hz` 强白噪压测 / ONNX 闭环全部 `100%` 存活；`full` 7 m 反向跃迁峰值 `4.098 m/s`、平均过冲 `0.0466 m`、`2.546 s` 到达 `0.25 m`。

---

## 目录结构

```text
Haique27_RL/
├── assets/
│   ├── thrust_bench/            # MT10PRO 动力台架实测推力曲线数据
│   └── urdf/haique27.urdf       # 7 寸四旋翼简化 URDF
├── configs/
│   ├── env/                     # baseline / dr / full / rtx5060_* / rtx4090_full YAML 预设
│   └── px4/                     # MicoAir743 / PX4 v1.14.3 与 50 Hz 机载参数对齐文件
├── docs/
│   ├── HARDWARE.md              # 硬件选型、接线与 MT10PRO 实测标定记录
│   ├── INTERFACE_CONTRACT.md    # v6.6 54D 观测 / 4D CTBR / Action&Obs EMA / DOB / ONNX 契约
│   └── SPEC.md                  # 项目范围、两阶段路线、控制分工与域随机化说明
├── logs/v6_6_deploy/            # 交付权重、ONNX、校验 JSON、评估 CSV、报告、图表与 RTX 视频
├── scripts/                     # train / eval / export_onnx / play / render_video / run_*.sh
├── src/haique27_rl/             # dynamics / envs / utils 核心源码包
├── tests/                       # 单元测试（dynamics / env invariants / pipeline & ONNX）
└── tests_e2e/                   # 端到端集成验收测试（Tier 1–4）
```

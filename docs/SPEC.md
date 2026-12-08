# 系统架构与验收规范（SPEC）

## 1. 非端到端三层分层解耦架构

本分支实现《面向复杂工况的具身智能多旋翼强化学习自主控制系统》中的三层非端到端分层解耦架构：

```text
目标航点/轨迹 (p_ref, v_ref, a_ref, yaw_ref)
   │
   ▼  [Layer 1: 100 Hz 外环几何控制 — src/haique27_rl/dynamics/outer_loop.py]
      • PX4 风格 C^1 Sqrt-P 位置→速度串级制动律（最高 6.0~7.5 m/s，45° 倾角）
      • 无特权一阶动量速度扰动观测器 (Velocity DOB, τ ≈ 0.42 s) 实时估计风阻与常值风
      • Lee SE(3) 几何姿态环 → 标称 (ω_ref, T_ref)
   │
   ▼  [Layer 2: 100 Hz 机载 RL 抗扰残差层 — policy.onnx]
      • 输入: 56 维机载观测（4 帧 × 12D 状态历史 + K=2 × 4D 动作历史，偏航不变）
      • 输出: 4 维有界 CTBR 残差 a ∈ [-1, 1]^4 → Δω ∈ ±(45,45,30)°/s, ΔT ∈ ±35% m_nom·g
   │
   ▼  [Layer 3: 500 Hz 底层飞控安全兜底内环 — src/haique27_rl/dynamics/rate_controller.py]
      • 硬安全门限: |ω_cmd| ≤ 240°/s, T_cmd ∈ [0.20 m_nom·g, 0.85 T_max]
      • 500 Hz 三轴角速度 PID + FLU 四电机 X 混控 + 非线性油门-推力 + 25 ms 电机滞后
```

## 2. 三阶段课程训练路线

| 阶段 | 预设配置 | 内容 | 迭代轮数 |
| :---: | :--- | :--- | :---: |
| Stage 1 | `configs/env/baseline.yaml` | 零风零扰基线悬停 + 点到点 + 台架角速度 | 300 iters (4.92M steps) |
| Stage 2 | `configs/env/dr.yaml` | 质量±15% / 惯量±20% / 推力±10% / 延迟 0–20 ms + 复合风扰与力矩脉冲 | 520 iters (8.52M steps) |
| Stage 3 | `configs/env/full.yaml` | 敏捷 45° Sqrt-P + Velocity DOB + 随机三维航点 + 4.5 m/s 平滑轨迹 + 紧致稳停奖励 | 400 iters (6.55M steps) |

# 接口契约（v6.6）

训练侧 `HaiQueV6`（Isaac Lab 3.0）与机载侧 `DRONE_Workspace` 的数据合同，与机载侧 `haique_interfaces` 消息定义及 `policy_runner_node` 发布语义对齐。

> **跨版本迁移提示（v6 → v6.6）**：
> 机载侧 `DRONE_Workspace`（`policy_runner_node.py` / `DroneObservation.msg`）在实机部署 v6.6 导出模型前，**必须**同步升级为：
> 1. **54 维** SE(2)-不变 FLU 观测向量：`[0..40)` 4 帧本体交互历史 `[t-3, t-2, t-1, t]`（每帧 10D = 零滤波直通的 `projected_gravity_b` + `base_ang_vel_b` + 实际下发 **`ctbr_exec`**） + `[40..54)` 当前 14D 任务与扰动特征，50 Hz；
> 2. **观测端 1 步因果 EMA 轻量平滑**（`obs_ema_alpha = 0.65`）：每个 50 Hz 周期仅对加噪后的 `base_lin_vel_b` 与 `rel_pos_err_b`（萝卜截断 $R_{\max} = \mathbf{4.0\text{ m}}$）更新一次因果 EMA，reset 时用首帧初始化 `ema_state = frame_0`；`projected_gravity_b` 与 `base_ang_vel_b` **不做滤波直通**（$\alpha = 1.0$），消除姿态环路相位滞后；
> 3. **动作出口 1 步因果 EMA 后处理**（`action_ema_alpha_rate = 0.65`、`action_ema_alpha_thrust = 0.75`）：reset/启动时初始化 $\mathbf{u}_{\text{exec}} = [0.0,\; 0.0,\; 0.0,\; \tau_{\text{hover,nom}}]^T$，每个 50 Hz 周期将策略输出 `ctbr_raw` 平滑为 `ctbr_exec`，并将 **`ctbr_exec`** 同时下发给 PX4、写入 54D `action_history` 及输入动量 DOB；
> 4. 延迟相位对齐的**无微分动量扰动观测器（Momentum DOB）**：使用上述平滑后的 `base_lin_vel_b` 与 **`ctbr_exec[:, 3]`**，标称常数保持 $m = 1.20\text{ kg}$、$F_{\max} = 92.63\text{ N}$、$g = 9.80665$、$\tau_m = 0.030\text{ s}$、$d_{\text{clip}} = 10.0\text{ m/s}^2$、$\omega_c = \mathbf{1.8\text{ rad/s}}$，机载部署侧推力滞后输入统一按中位延迟对齐为 $0.5\,(\tau_{t-2} + \tau_{t-3})$；
> 5. **最大角速率限幅保持 `max_rate = 3.0 rad/s`**（PX4 `MC_*RATE_MAX = 171.89 deg/s`）；
> 6. ONNX 输入/输出形状为 `[batch, 54] -> [batch, 4]`（输出为 `ctbr_raw`，由机载侧执行上述 1 行因果 EMA 得到 `ctbr_exec`）；推力保持 `min_thrust <= 0.05` 与标定悬停 `hover_thrust ≈ 0.127`。

---

## 1. 坐标系与四元数

- **世界系**：**ENU**（`+X` 东、`+Y` 北、`+Z` 上）。
- **机体系**：**FLU**（`+X` 前、`+Y` 左、`+Z` 上），用于 Isaac Lab 仿真、ROS 2 `base_link_flu` 及策略观测/动作 I/O。
- **PX4 内部与 `/fmu/*`**：**FRD**（`+X` 前、`+Y` 右、`+Z` 下）。
- **FLU ↔ FRD 角速度变换**：
  $$\boldsymbol{\omega}_{\text{FRD}} = [\omega_x,\; -\omega_y,\; -\omega_z]^T = \operatorname{diag}(1, -1, -1)\,\boldsymbol{\omega}_{\text{FLU}}$$

### 四元数约定（`XYZW` vs `WXYZ`）

- **仿真器（Isaac Lab 3.0.0）与 `haique27_rl.utils.math_utils`**：原生采用 **`(x, y, z, w)`（`XYZW`）** Hamilton 单位四元数（`body -> world`），单位四元数为 `[0, 0, 0, 1]`。
- **ROS 2 `geometry_msgs/Quaternion`**：字段为 `x, y, z, w`（`XYZW` 顺序）。
- **PX4 `VehicleOdometry.q` 与旧版数组序列化**：采用 `[w, x, y, z]`（`WXYZ`）。跨边界必须通过 `quat_xyzw_to_wxyz` / `quat_wxyz_to_xyzw` 或按字段名（`q.x, q.y, q.z, q.w`）显式转换，严禁盲目按数组下标拷贝。
- **策略输入**：v6.1 策略观测 **不直接输入原始四元数 `q`**，而是输入 4 帧机体系本体交互历史（重力投影 `projected_gravity_b` + 角速率 `base_ang_vel_b` + 物理 CTBR 指令）、当前任务相对量与连续偏航误差 $[\cos(\Delta\psi), \sin(\Delta\psi)]$ 及在 FLU 机体系下限幅的扰动加速度估计 `dist_acc_est_b`，严格保证世界系偏航 SE(2) 不变性。

### 机载侧观测安全校验

- `header.frame_id` 必须为 `base_link_flu`；其他值（包括 PX4 的 FRD）判为 `INVALID_OBSERVATION`。
- 姿态四元数按 `1e-2` 容差校验单位模长：各分量有限但模长偏差超过容差时，判为 `INVALID_OBSERVATION`，不送入网络并下发安全动作；任一分量非有限时按 `NONFINITE_OBSERVATION` 处理。
- `header.stamp` 必须是采样时刻，而非发布时刻；`(0, 0)` 表示未打戳，此时 `end_to_end_latency_ms = -1.0`，看门狗退化为仅按到达时刻判超时。
- 到达时刻或 `header.stamp` 年龄超过 `watchdog_timeout_s` 时报 `OBS_TIMEOUT`，并以 20 Hz 下发悬停安全动作。

---

## 2. 54 维 SE(2)-不变 Actor 观测与延迟对齐动量 DOB（50 Hz）

- **策略频率**：**50 Hz**（$dt_{\text{policy}} = 20\text{ ms}$，仿真物理步长 $dt = 5\text{ ms}$ / `200 Hz`，`decimation = 4`）。
- **总维度**：**`54`**（4 帧 10D 本体交互历史 `4 × 10 = 40D` + 当前帧 14D 任务与扰动特征）。

### 2.1 Actor 54 维布局（严格 FLU 机体系、世界 $+Z$ 偏航不变）

| 索引 | 字段 | 维度 | 单位 | 精确定义与噪声语义 |
| :---: | :--- | :---: | :---: | :--- |
| `0..39` | `body_history` | 40 | - | **4 帧本体交互历史**（从旧到新 `[t-3, t-2, t-1, t]`），每帧 10D = `[projected_gravity_b(3), base_ang_vel_b(3), ctbr_exec(4)]`；仅最新帧 `g_b, w_b` 含传感器噪声，`ctbr_exec` 为经动作因果 EMA 平滑后的精确下发值；左移不重复加噪，reset 时用初始 10D 帧填满全部 4 槽 |
| `40..42` | `base_lin_vel_b` | 3 | m/s | FLU 机体系线速度 $[v_x, v_y, v_z]$（加噪后经 $\alpha=0.65$ 因果 EMA 平滑） |
| `43..45` | `rel_pos_err_b` | 3 | m | 萝卜截断（$R_{\max} = \mathbf{4.0\text{ m}}$）的机体系位置误差 $\operatorname{clamp}_{R_{\max}}(R_{wb}^T (p_{\text{target},w} - p_{\text{drone},w}))$（加噪后经 $\alpha=0.65$ 因果 EMA 平滑） |
| `46..47` | `yaw_err_cs` | 2 | 1 | $[\cos(\Delta\psi), \sin(\Delta\psi)]$，$\Delta\psi = \operatorname{wrap}_{[-\pi,\pi]}(\psi_{\text{target}} - \psi_{\text{drone}})$（含噪） |
| `48..50` | `target_vel_b` | 3 | m/s | 机体系目标期望速度 $R_{wb}^T \mathbf{v}_{\text{target},w}$（静态悬停时为 `[0, 0, 0]`，精确无噪） |
| `51..53` | `dist_acc_est_b` | 3 | m/s² | 延迟相位对齐的无微分动量扰动观测器估计的 FLU 机体系外扰加速度 $\hat{\mathbf{d}}_b \in [-10, 10]^3$ |

- **历史槽重置填充规则**：Episode 重置或机载启动首帧时，先初始化 6D 因果 EMA 状态 $\mathbf{e}_0 = [\mathbf{v}_{b,0},\; \Delta\mathbf{p}_{b,0}]$（含 `base_lin_vel_b` 与 `rel_pos_err_b`），再将当前 10D 初始帧 `[projected_gravity_init_b, ang_vel_init_b, 0, 0, 0, tau_hover_nom]`（$\tau_{\text{hover,nom}} \approx 0.1270$）复制填满 `[0..39]` 全部 4 个槽位。

### 2.2 观测端因果 EMA 轻量平滑（50 Hz）

在每个 50 Hz 策略控制步（**严格每步仅更新一次**，重复读取观测保持幂等），仅对当前帧的线速度与相对位置误差（加传感器噪声之后）执行一步一阶因果指数滑动平均（$\alpha = \mathbf{0.65}$）：
$$\mathbf{e}_t = \alpha\,\mathbf{x}_{\text{raw},t} + (1 - \alpha)\,\mathbf{e}_{t-1}, \qquad \mathbf{x} \in \{\text{base\_lin\_vel\_b},\; \text{rel\_pos\_err\_b}\}$$
- `projected_gravity_b` 与 `base_ang_vel_b`（及写入历史槽 `body_history` 最新帧时）**不套用 EMA（$\alpha = 1.0$ 零滞后直通）**，避免引入姿态环路相位滞后；
- `yaw_err_cs`、`target_vel_b`、`dist_acc_est_b` 与 `ctbr_action` 保持原样，不套用该 EMA；
- DOB 输入速度 $\mathbf{v}_{b,\text{input}}$ 取自上述因果 EMA 平滑后的 `base_lin_vel_b`。

### 2.3 延迟相位对齐无微分动量扰动观测器（Momentum DOB）

为保证 **零质量/推力/真实延迟泄漏** 与 **严格世界偏航 SE(2) 不变性**，DOB 仅使用标称常数：
$m_{\text{nom}} = 1.20\text{ kg}$，$F_{\max,\text{nom}} = 92.63\text{ N}$，$g = 9.80665\text{ m/s}^2$，$\tau_{m,\text{nom}} = 0.030\text{ s}$，$\omega_c = \mathbf{1.8\text{ rad/s}}$，$d_{\text{clip}} = 10.0\text{ m/s}^2$。

每个策略控制步 $dt = 0.02\text{ s}$ **仅积分更新一次**（重复读取观测幂等）：

1. **延迟相位对齐推力输入**（严禁读取特权 `action_delay_steps`）：
   - 零延迟仿真（`not enable_action_delay`，仅 `baseline`）：$\tau_{\text{dob}} = u_{t-1,3}$；
   - 含动作延迟与实机部署（`enable_action_delay=True`，`dr` / `full` 及机载侧，中位延迟 $\approx 30\text{ ms}$）：$\tau_{\text{dob}} = 0.5\,(u_{t-2,3} + u_{t-3,3})$。
2. **标称推力一阶滞后估计**：
   $$\alpha_m = 1 - e^{-dt / \tau_{m,\text{nom}}}, \qquad f_{\text{nom}} \leftarrow f_{\text{nom}} + \alpha_m \bigl(F_{\max,\text{nom}} \tau_{\text{dob}} - f_{\text{nom}}\bigr)$$
3. **标称世界系比力 + 重力加速度**：
   $$\mathbf{a}_{\text{model},w} = R_{wb} \begin{bmatrix} 0 \\ 0 \\ f_{\text{nom}} / m_{\text{nom}} \end{bmatrix} + \begin{bmatrix} 0 \\ 0 \\ -g \end{bmatrix}$$
4. **无微分动量滤波器更新**（$\beta = 1 - e^{-\omega_c dt}$，$\mathbf{v}_{w,\text{meas}} = R_{wb} \mathbf{v}_{b,\text{input}}$）：
   $$\mathbf{q}_w \leftarrow (1 - \beta)\mathbf{q}_w + \beta\bigl(\omega_c \mathbf{v}_{w,\text{meas}} + \mathbf{a}_{\text{model},w}\bigr)$$
   $$\hat{\mathbf{d}}_w = \omega_c \mathbf{v}_{w,\text{meas}} - \mathbf{q}_w$$
   $$\hat{\mathbf{d}}_b = \operatorname{clamp}\!\bigl(R_{wb}^T \hat{\mathbf{d}}_w,\; -d_{\text{clip}},\; +d_{\text{clip}}\bigr)$$
   > **SE(2) 不变性硬要求**：限幅 $\operatorname{clamp}$ **必须**在通过 $R_{wb}^T$ 旋转回 FLU 机体系 $\hat{\mathbf{d}}_b$ 之后执行，严禁在世界系直接按轴裁切。
5. **Reset 初始化**：
   $$f_{\text{nom}} = m_{\text{nom}} g, \qquad \mathbf{q}_w = \omega_c \mathbf{v}_{\text{init},w}, \qquad \hat{\mathbf{d}}_b = \mathbf{0}$$

> **Critic 75D 构成（仅训练用）**：54D 无噪版 Actor 特征（含由无噪 `lin_vel_b` 驱动的 `clean` DOB 与 `target_vel_b`） + 21D 剩余特权物理量（`mass_scale`[1] + `inertia_scale`[1] + `thrust_gain`[1] + `com_offset`[3] + `motor_tau`[1] + `action_delay_steps/9`[1] + `wind_force_b`[3] + `motor_thrusts`[4] + `rel_pos_unclipped_b`[3] + `local_z`[1] + `tilt_cs`[2]）。

---

## 3. 4 维 CTBR 动作、物理缩放（`max_rate = 3.0 rad/s`）与推力标定

### 3.1 物理 CTBR 指令顺序（FLU）

| 索引 | 字段 | 单位 | 物理范围与定义（v6.3） |
| :---: | :--- | :--- | :--- |
| `0` | `wx_cmd`（横滚角速率） | rad/s | `[-max_rate, +max_rate]`（v6.3 恢复 **`max_rate = 3.0 rad/s`**，对应 PX4 `171.89 deg/s`） |
| `1` | `wy_cmd`（俯仰角速率） | rad/s | `[-max_rate, +max_rate]`（v6.3 恢复 **`max_rate = 3.0 rad/s`**） |
| `2` | `wz_cmd`（偏航角速率） | rad/s | `[-max_rate, +max_rate]`（v6.3 恢复 **`max_rate = 3.0 rad/s`**） |
| `3` | `thrust_cmd`（归一化总推力 $\tau_{\text{cmd}}$） | 1 | `[0.0, 1.0]`，线性对应 `[0, 92.63 N]`（T-Motor F90 KV1300 + HQProp 70403 @ 6S：`23.16 N` × 4） |

### 3.2 `action_to_ctbr` 与 `ctbr_to_raw_action` 映射定义

- **前向映射 `action_to_ctbr(raw_action, max_rate=3.0, thrust_mapping="cubic")`**：
  1. 逐分量截断：$\tilde{\mathbf{a}} = \operatorname{clamp}(\mathbf{a}, -1.0, +1.0)$。
  2. 角速率指令：$[w_{x,\text{cmd}}, w_{y,\text{cmd}}, w_{z,\text{cmd}}] = \tilde{\mathbf{a}}_{0:3} \cdot \text{max\_rate}$。
  3. 归一化总推力（`"cubic"`）：$u = \operatorname{clamp}((\tilde{a}_3 + 1.0)/2.0, 0.0, 1.0)$，$\tau_{\text{cmd}} = u^3$。
- **逆向映射 `ctbr_to_raw_action(ctbr, max_rate=3.0, thrust_mapping="cubic")`**：
  1. $\tilde{\mathbf{a}}_{0:3} = \operatorname{clamp}(\boldsymbol{\omega}_{\text{cmd}} / \text{max\_rate}, -1.0, +1.0)$。
  2. $u = \tau_{\text{clamped}}^{1/3}$，$\tilde{a}_3 = 2.0\,u - 1.0 \in [-1, 1]$。
- **推力到牛顿映射（无质量泄漏）**：
  $$F_{\text{total,cmd}} = \operatorname{clamp}(\tau_{\text{cmd}}, 0.0, 1.0) \cdot 92.63 \cdot g_{\text{thrust}}$$

### 3.3 动作出口因果 EMA 机载后处理（v6.6，50 Hz）

ONNX 推理节点输出无状态物理期望 `ctbr_raw`（`[wx_raw, wy_raw, wz_raw, thrust_raw]`）后，机载端（与训练环境 `Haique27Env._pre_physics_step` 完全一致）**必须**执行 1 步一阶因果 EMA 后处理得到实际执行值 `ctbr_exec`：

$$\mathbf{u}_{\text{exec},t} = \boldsymbol{\alpha}_a \odot \mathbf{u}_{\text{raw},t} + (1 - \boldsymbol{\alpha}_a) \odot \mathbf{u}_{\text{exec},t-1}, \qquad \boldsymbol{\alpha}_a = [0.65,\; 0.65,\; 0.65,\; 0.75]^T$$

即等价 1 行伪代码（reset / 启动初始化 $\mathbf{u}_{\text{exec}} = [0.0,\; 0.0,\; 0.0,\; \tau_{\text{hover,nom}}]^T$，$\tau_{\text{hover,nom}} = 0.1270$）：

```python
ctbr_exec = alpha_action * ctbr_raw + (1.0 - alpha_action) * ctbr_exec  # alpha_action = [0.65, 0.65, 0.65, 0.75]
```

- **闭环一致性要求**：PX4 下发指令、仿真延迟队列输入、动量 DOB（$\tau_{\text{dob}}$）与下一帧 54D 观测里的 `action_history`（`ctbr_exec`）**必须全部使用平滑后的 `ctbr_exec`**，严禁混用未平滑的 `ctbr_raw`。

### 3.4 悬停推力与 PX4 下发

- 名义悬停归一化推力 $\tau_{\text{hover,nom}} \approx \mathbf{0.1270}$；机载侧推荐 `min_thrust = 0.05`，`hover_thrust = 0.127`，`max_thrust = 1.0`。
- PX4 `VehicleRatesSetpoint`（FRD）：`roll = +wx_cmd`、`pitch = -wy_cmd`、`yaw = -wz_cmd`、`thrust_body = [0.0, 0.0, -tau_cmd]`；`MC_ROLLRATE_MAX = MC_PITCHRATE_MAX = MC_YAWRATE_MAX = 171.89`。

---

## 4. ONNX Opset 16 导出与校验契约

| 项 | 契约值（v6.3） |
| :--- | :--- |
| 文件形式 | **单文件自包含 `.onnx`**（严禁生成外部 `.onnx.data` sidecar；PyTorch 2.11 导出需指定 `dynamo=False`） |
| Opset 版本 | **16**（`opset_import[0].version == 16`） |
| 输入 | `obs`，形状 **`[batch, 54]`**（第 0 维为动态轴 `"batch"`），dtype `float32`（`tensor(float)`） |
| 输出 | `action`，形状 **`[batch, 4]`**（第 0 维为动态轴 `"batch"`），dtype `float32`（`tensor(float)`），物理 CTBR `[wx_cmd, wy_cmd, wz_cmd, thrust_cmd]`，其中 `|w_{x,y,z}| <= 3.0 rad/s`、`thrust in [0, 1]` |
| 图内融合 | `EmpiricalNormalization` 与物理动作缩放/截断（`action_to_ctbr(..., max_rate=3.0)`）必须融合进导出计算图；100 组随机 `(batch, 54)` float32 输入在 `onnxruntime` CPU 下与 PyTorch Actor 最大绝对误差 **`< 1e-5`** |

---

## 5. 变更记录

| 版本 | 日期 | 变更 |
| :---: | :--- | :--- |
| v1–v4 | 2026-11 | 初版至 v4：17 维观测、4 维动作、ONNX opset 16 与机载校验 |
| v5 | 2026-12-01 | 72D = 4×18D SE(2)-不变历史栈、`XYZW <-> WXYZ`、`max_rate=3.0`、`tau_hover ≈ 0.127` |
| v6 | 2026-12-05 | 36D Actor / 57D Critic：无微分动量 DOB（`omega_c=3.5`）+ `target_vel_b` + 4 步 CTBR 历史；`max_rate=2.0` |
| v6.1 | 2026-12-05 | 54D Actor / 75D Critic：4 帧 10D 本体历史 + 延迟对齐 DOB（`omega_c=1.8`）；`max_rate=3.0`、`pos_fine_sigma=0.22` |
| v6.2 | 2026-12-06 | `max_rate=2.5`、平滑 `perp_vel`、双门控阻尼与偏航增强 |
| **v6.3** | **2026-12-06** | 新增观测端因果 EMA 抗噪滤波（`obs_ema_alpha=0.45`，DOB 同步使用滤波后 `lin_vel_b`）；恢复 `max_rate=3.0 rad/s`（`171.89 deg/s`）；拓宽 `vel_track`（`3.2 / sigma=0.80`）与 `hover_gate`（`0.25 / 0.90`）、引入倾角门控偏航与低空安全垫；`play.py` 新增 `/World/TargetMarker/TargetYawArrow` 朝向箭头 |
| **v6.4** | **2026-12-06** | 萝卜视距收紧至 `carrot_radius_m=2.0 m`、`static_speed_cap=3.2 m/s`、`jump_r∈[0.5, 6.5] m` / `wp_xy_radius=4.0 m`；EMA 调整为 `obs_ema_alpha=0.65` 且仅平滑 `base_lin_vel_b` 与 `rel_pos_err_b`（`projected_gravity_b` / `base_ang_vel_b` 零滞后直通）；DOB 带宽提升至 `dob_omega_c=2.8 rad/s`；收紧 `pos_fine`（`10.0 / 0.18`）与 `vel_track`（`3.5 / 0.45`）并降低 `rew_thrust_smooth_mult=2.0` 提升 Z 轴响应 |
| **v6.5** | **2026-12-07** | 保持 `54D / 75D`、`carrot_radius_m=2.0 m` 与 `obs_ema_alpha=0.65`（仅滤 `base_lin_vel_b` & `rel_pos_err_b`）；观测噪声升级为 EKF2 真实特征 `ekf2`（偏置/OU 慢漂 + 轻白噪，保留 `legacy_white` 压力对照）；新增各向异性风扰 `wind_z_scale=0.35`（水平仍为 `0.3~1.5 N`）；DOB 回调至 `dob_omega_c=1.8 rad/s`；平滑/保高优化（`action_smooth=-2.8`、`action_l1=-0.16`、`thrust_smooth_mult=2.8`、新增 `rew_z_hold=-4.0`） |
| **v6.6** | **2026-12-07** | **干净重构版（从零 2800 轮三阶段精训）**：新增动作出口 1 步因果 EMA（`action_ema_alpha_rate=0.65`、`action_ema_alpha_thrust=0.75`，reset 初始化为 `[0, 0, 0, 0.127]`），`ctbr_exec` 统一喂给延迟队列、DOB 与 54D `action_history`；延迟随机范围扩展至 `action_delay_steps_range=[0, 9]`（0–45 ms 含零延迟覆盖）；`ekf2.yaw_bias_std=0.012`；提升机动与刹车定型（`carrot_radius_m=4.0 m`、`static_speed_cap=4.8 m/s`、`rew_vel_track=3.8`、奖励端静态恒减速刹车漏斗 `v_mag=clamp(min(1.8*pos_err, sqrt(6.0*pos_err)), max=4.5)` 全程激活且 Actor `target_vel_b` 保持 `0`；平滑权重回调至 `action_smooth=-2.0`、`thrust_smooth_mult=2.2`、`action_l1=-0.10`）；风场升级为真实大气边界层模型（回合常值随机水平主导风 `wind_mean ∈ [0.4, 1.5] N` + 慢变阵风 `sigma ∈ [0.25, 0.45] N`、`tau ∈ [3.0, 4.0] s`、`wind_z_scale=0.35`） |

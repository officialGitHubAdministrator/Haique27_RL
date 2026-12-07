# 接口契约（v5）

训练侧 `Quadrotor_RL`（Isaac Lab 3.0）与机载侧 `DRONE_Workspace` 的数据合同，与机载侧 `haique_interfaces` 消息定义及 `policy_runner_node` 发布语义对齐。

> **跨仓库迁移提示（v4 → v5）**：
> 机载侧 `DRONE_Workspace`（`policy_runner_node.py` / `DroneObservation.msg`）当前仍为 v4 实现（`OBS_DIM = 17`、`min_thrust = 0.15`、`hover_thrust = 0.58`）。在实机部署 v5 导出模型前，`DRONE_Workspace` **必须**同步升级为：
> 1. 72 维（`4 × 18D`、`80 ms` @ 50 Hz）SE(2)-不变 FLU 观测历史栈；
> 2. 显式按字段名处理 `XYZW` ↔ `WXYZ` 四元数转换；
> 3. 将推力参数调整为 `min_thrust <= 0.05`（推荐 `0.05`）与实测标定值 `hover_thrust ≈ 0.127`。
> 本次 `Quadrotor_RL` 仅更新训练/仿真/导出侧及本契约文档，不修改 `DRONE_Workspace`。

---

## 1. 坐标系与四元数

- **世界系**：**ENU**（`+X` 东、`+Y` 北、`+Z` 上）。
- **机体系**：**FLU**（`+X` 前、`+Y` 左、`+Z` 上），用于 Isaac Lab 仿真、ROS 2 `base_link_flu` 及策略观测/动作 I/O。
- **PX4 内部与 `/fmu/*`**：**FRD**（`+X` 前、`+Y` 右、`+Z` 下）。
- **FLU ↔ FRD 角速度变换**：
  $$\boldsymbol{\omega}_{\text{FRD}} = [\omega_x,\; -\omega_y,\; -\omega_z]^T = \operatorname{diag}(1, -1, -1)\,\boldsymbol{\omega}_{\text{FLU}}$$

### 四元数约定（`XYZW` vs `WXYZ`）

- **仿真器（Isaac Lab 3.0.0）与 `quadrotor_rl.utils.math_utils`**：原生采用 **`(x, y, z, w)`（`XYZW`）** Hamilton 单位四元数（`body -> world`），单位四元数为 `[0, 0, 0, 1]`。
- **ROS 2 `geometry_msgs/Quaternion`**：字段为 `x, y, z, w`（`XYZW` 顺序）。
- **PX4 `VehicleOdometry.q` 与旧版数组序列化**：采用 `[w, x, y, z]`（`WXYZ`）。跨边界必须通过 `quat_xyzw_to_wxyz` / `quat_wxyz_to_xyzw` 或按字段名（`q.x, q.y, q.z, q.w`）显式转换，严禁盲目按数组下标拷贝。
- **策略输入**：v5 策略观测 **不直接输入原始四元数 `q`**，而是输入机体系重力投影 `projected_gravity_b` 与连续偏航误差 `[cos(Δψ), sin(Δψ)]`，从而严格保证世界系偏航 SE(2) 不变性。

### 机载侧观测安全校验（保留 v4 语义）

- `header.frame_id` 必须为 `base_link_flu`；其他值（包括 PX4 的 FRD）判为 `INVALID_OBSERVATION`。
- 姿态四元数按 `1e-2` 容差校验单位模长：各分量有限但模长偏差超过容差时，判为 `INVALID_OBSERVATION`，不送入网络并下发安全动作；任一分量非有限时按 `NONFINITE_OBSERVATION` 处理。
- `header.stamp` 必须是采样时刻，而非发布时刻；`(0, 0)` 表示未打戳，此时 `end_to_end_latency_ms = -1.0`，看门狗退化为仅按到达时刻判超时。
- 到达时刻或 `header.stamp` 年龄超过 `watchdog_timeout_s` 时报 `OBS_TIMEOUT`，并以 20 Hz 下发悬停安全动作。

---

## 2. 72 维 SE(2)-不变观测栈（`4 × 18D`，`80 ms` @ 50 Hz）

- **策略频率**：**50 Hz**（$dt_{\text{policy}} = 20\text{ ms}$，仿真物理步长 $dt = 5\text{ ms}$ / `200 Hz`，`decimation = 4`）。
- **历史栈长度**：连续 **4 帧**（共 **`80 ms`** 窗口），总维度 **`4 × 18 = 72`**。
- **堆叠顺序（严格从旧到新 `[t-3, t-2, t-1, t]`）**：
  - `[0..18)`：`o_{t-3}`（最早帧）
  - `[18..36)`：`o_{t-2}`
  - `[36..54)`：`o_{t-1}`
  - `[54..72)`：`o_t`（最新当前帧）
- **冷启动 / Reset 填充规则**：Episode 重置或机载启动首帧时，将初始观测 `o_0` 复制填满全部 4 个槽位 `[o_0, o_0, o_0, o_0]`。

### 单帧 18 维观测 `o_k` 布局（严格 FLU 机体系、世界 $+Z$ 偏航不变）

| 帧内索引 | 字段 | 维度 | 单位 | 精确数学定义 |
| :---: | :--- | :---: | :--- | :--- |
| `0..2` | `projected_gravity_b` | 3 | 1 | $R_{wb}^T [0, 0, -1]^T$（ENU 单位重力向量旋转至 FLU 机体系；水平悬停为 `[0, 0, -1]`） |
| `3..5` | `base_lin_vel_b` | 3 | m/s | FLU 机体系线速度 $[v_x, v_y, v_z]$ |
| `6..8` | `base_ang_vel_b` | 3 | rad/s | FLU 机体系角速度 $[\omega_x, \omega_y, \omega_z]$ |
| `9..11` | `rel_pos_err_b` | 3 | m | Carrot 范数截断后的 FLU 机体系位置误差（$R_{\max} = 5.0\text{ m}$）：$\Delta p_b = R_{wb}^T (p_{\text{target},w} - p_{\text{drone},w})$，$\Delta p_b \leftarrow \Delta p_b \cdot \min\!\left(1,\; \frac{R_{\max}}{\max(\|\Delta p_b\|_2,\, 10^{-8})}\right)$ |
| `12..13` | `yaw_err_cs` | 2 | 1 | $[\cos(\Delta\psi), \sin(\Delta\psi)]$，其中 $\Delta\psi = \operatorname{wrap}_{[-\pi,\pi]}(\psi_{\text{target}} - \psi_{\text{drone}})$，在 $\pm\pi$ 处连续 |
| `14..17` | `last_action` | 4 | rad/s (×3), 1 | 上一步物理 CTBR 指令 $[w_{x,\text{cmd}}, w_{y,\text{cmd}}, w_{z,\text{cmd}}, \tau_{\text{cmd}}]$（FLU）；重置初值为 $[0, 0, 0, \tau_{\text{hover,nom}}]$（$\approx [0, 0, 0, 0.1270]$） |

> **注**：特权 Critic 观测 `obs["critic"]`（含无噪 72D 状态、目标速度、质量/惯量/推力缩放因子、CoM 偏移、电机时间常数、动作延迟步数、外部风力与实际单电机推力）仅用于仿真训练，不包含在机载/ONNX Actor 契约中。

---

## 3. 4 维 CTBR 动作、物理缩放（`action_to_ctbr` / `ctbr_to_raw_action`）与推力标定

### 3.1 物理 CTBR 指令顺序（FLU）

| 索引 | 字段 | 单位 | 物理范围与定义 |
| :---: | :--- | :--- | :--- |
| `0` | `wx_cmd`（横滚角速率） | rad/s | `[-max_rate, +max_rate]`（默认 `max_rate = 3.0 rad/s`，对应机载 `max_tilt_rate`） |
| `1` | `wy_cmd`（俯仰角速率） | rad/s | `[-max_rate, +max_rate]`（默认 `max_rate = 3.0 rad/s`） |
| `2` | `wz_cmd`（偏航角速率） | rad/s | `[-max_rate, +max_rate]`（默认 `max_rate = 3.0 rad/s`） |
| `3` | `thrust_cmd`（归一化总推力 $\tau_{\text{cmd}}$） | 1 | `[0.0, 1.0]`，线性对应 `[0, 92.63 N]`（T-Motor F90 KV1300 + HQProp 70403 @ 6S：`23.16 N` × 4） |

### 3.2 `action_to_ctbr` 与 `ctbr_to_raw_action` 映射定义

为使 PPO 初始化 $a_3 \sim \mathcal{N}(0, 1)$ 的零动作位于悬停推力附近（避免在 `TWR = 7.87` 下起飞即以 $\sim 4\text{g}$ 冲天），原始策略输出 $\mathbf{a} \in [-1, 1]^4$ 与物理 CTBR 指令 $\mathbf{u}_{\text{ctbr}} = [w_{x,\text{cmd}}, w_{y,\text{cmd}}, w_{z,\text{cmd}}, \tau_{\text{cmd}}]$ 之间采用如下无质量泄漏、无隐藏倾角补偿（无 $1/\cos(\text{tilt})$）的确定性双射映射（实现于 `quadrotor_rl.dynamics.propulsion`）：

- **前向映射 `action_to_ctbr(raw_action, max_rate=3.0, thrust_mapping="cubic")`**：
  1. 先对原始网络输出逐分量截断：$\tilde{\mathbf{a}} = \operatorname{clamp}(\mathbf{a}, -1.0, +1.0)$。
  2. 角速率指令：
     $$[w_{x,\text{cmd}}, w_{y,\text{cmd}}, w_{z,\text{cmd}}] = \tilde{\mathbf{a}}_{0:3} \cdot \text{max\_rate}$$
  3. 归一化总推力指令（默认 `"cubic"`）：
     $$u = \operatorname{clamp}\!\left(\frac{\tilde{a}_3 + 1.0}{2.0},\; 0.0,\; 1.0\right), \qquad \tau_{\text{cmd}} = \begin{cases} u^3 & (\text{cubic，默认}) \\ u^2 & (\text{quadratic}) \\ u & (\text{linear}) \end{cases}$$
  - 关键校验点（`"cubic"`）：
    - $a_3 = -1 \implies \tau_{\text{cmd}} = 0.0$（`0 N`）
    - $a_3 = 0 \implies \tau_{\text{cmd}} = 0.125$（`11.58 N`，`0.984 g`）
    - 名义悬停 $\tau_{\text{hover,nom}} \approx 0.1270 \iff a_3 \approx +0.0054$
    - $a_3 = +1 \implies \tau_{\text{cmd}} = 1.0$（`92.63 N`，`7.87 TWR`）

- **逆向映射 `ctbr_to_raw_action(ctbr, max_rate=3.0, thrust_mapping="cubic")`**：
  1. $\tilde{\mathbf{a}}_{0:3} = \operatorname{clamp}(\boldsymbol{\omega}_{\text{cmd}} / \text{max\_rate}, -1.0, +1.0)$。
  2. $u = \tau_{\text{clamped}}^{1/3}$（`"cubic"`；或 $\tau^{1/2}$ / $\tau$），$\tilde{a}_3 = 2.0\,u - 1.0 \in [-1, 1]$。

- **推力到牛顿映射（无质量泄漏）**：
  $$F_{\text{total,cmd}} = \operatorname{clamp}(\tau_{\text{cmd}}, 0.0, 1.0) \cdot 92.63 \cdot g_{\text{thrust}}$$
  其中仅受电机/电池推力增益 $g_{\text{thrust}} \in [0.82, 1.15]$ 调制，严禁乘以真实质量 `mass` 或除以 $\cos(\text{tilt})$。

### 3.3 `tau_hover ≈ 0.127 < 0.15` 悬停推力标定警告

- 名义起飞全重 $m_{\text{nom}} = 1.20\text{ kg}$，四旋翼总最大推力 $T_{\max} = 92.63\text{ N}$（$\text{TWR} \approx 7.87$）。
- 名义悬停归一化推力：
  $$\tau_{\text{hover,nom}} = \frac{1.20 \times 9.80665}{92.63} \approx \mathbf{0.1270}$$
  在 `[1.05, 1.40] kg` 质量与 `[0.82, 1.15]` 推力域随机化范围内，悬停归一化推力跨越 `~0.097` 至 `~0.181`。
- 训练侧允许 $\tau_{\text{cmd}}$ 覆盖完整 `[0.0, 1.0]`。
- 机载侧旧版 `DRONE_Workspace/policy_runner_node.py` 默认 `min_thrust = 0.15`、`hover_thrust = 0.58`，且启动时强制检查 `min_thrust <= hover_thrust <= max_thrust`。因此部署 v5 模型时，机载侧 **必须** 显式设置 **`min_thrust <= 0.05`**（推荐 `min_thrust = 0.05`，`hover_thrust = 0.127`，`max_thrust = 0.85` 或 `1.0`）。

### 3.4 `PolicyAction.msg` 语义（保留 v4 语义）

- `raw_action`：正常 ONNX 路径为导出图或网络输出；内置控制器（`BASELINE_NO_MODEL` / `BASELINE_FALLBACK`）为限幅前输出；安全兜底路径等于实际下发的安全动作，不含 NaN。
- `inference_latency_ms`：进入观测回调到构造动作消息前的处理耗时（含校验、拼装、推理和限幅）；`end_to_end_latency_ms`：观测 `header.stamp` 到 `publish()` 调用前（不可测量、未来时间戳、超 1000 ms 或看门狗兜底时为 `-1.0`）。
- `SafetyStatus.offboard_enabled` 归 `px4_rates_bridge`；`policy_runner_node` 恒置 `false`。

---

## 4. PX4 Offboard 下发（`/fmu/in/vehicle_rates_setpoint`）

状态反馈来自 `/fmu/out/vehicle_odometry`；控制指令发布至 `/fmu/in/vehicle_rates_setpoint`（`px4_msgs/msg/VehicleRatesSetpoint`），并配套发布 `OffboardControlMode(body_rate=True)`：

| 字段 | 值 | 说明 |
| :--- | :--- | :--- |
| `roll` | $\omega_{x,\text{FRD}} = +\omega_{x,\text{FLU}}$ | rad/s |
| `pitch` | $\omega_{y,\text{FRD}} = -\omega_{y,\text{FLU}}$ | rad/s |
| `yaw` | $\omega_{z,\text{FRD}} = -\omega_{z,\text{FLU}}$ | rad/s |
| `thrust_body` | `[0.0, 0.0, -τ]` | $\tau \in [0, 1]$ 归一化总推力（PX4 FRD 系 Z 轴向下，向上推力为负 Z） |

---

## 5. ONNX Opset 16 导出与校验契约

| 项 | 契约值 |
| :--- | :--- |
| 文件形式 | **单文件自包含 `.onnx`**（严禁生成外部 `.onnx.data` sidecar；PyTorch 2.11 导出需指定 `dynamo=False`） |
| Opset 版本 | **16**（`opset_import[0].version == 16`） |
| 输入 | `obs`，形状 **`[batch, 72]`**（第 0 维为动态轴 `"batch"`），dtype `float32`（`tensor(float)`） |
| 输出 | `action`，形状 **`[batch, 4]`**（第 0 维为动态轴 `"batch"`），dtype `float32`（`tensor(float)`），表示物理 CTBR 指令 `[wx_cmd, wy_cmd, wz_cmd, thrust_cmd]` |
| 图内融合 | 观测归一化（`EmpiricalNormalization`）与物理动作缩放/截断（`action_to_ctbr`）**必须**融合进导出计算图内；100 组随机 `(batch, 72)` float32 输入在 `onnxruntime` CPU 推理下与 PyTorch Actor 最大绝对误差 **`< 1e-5`** |

机载侧加载校验规则（v5 更新自 v4）：
- 输入恰好 1 个、rank 为 2、最后一维 **`last_dim == 72`**、固定 batch 为 1 或动态 batch 维、dtype 为 `tensor(float)`；
- 输出取第 0 个输出、rank 为 1 或 2、最后一维为 `4`、rank 2 时 batch 为 1 或动态维；不匹配抛 `RuntimeError`。
- 形状校验无法发现观测字段或历史帧顺序错误，导出模型必须严格遵守第 2 节 `[t-3, t-2, t-1, t]` 与第 3 节物理缩放约定。

---

## 6. 变更记录

| 版本 | 日期 | 变更 |
| :---: | :--- | :--- |
| v1 | - | 初版：FLU/FRD、四元数、17 维观测、4 维动作、ONNX opset 16 |
| v2 | 2026-11-14 | 删除 `flat_obs`；固定 17 维顺序；增加 `end_to_end_latency_ms`；更新 `last_action` |
| v3 | 2026-11-14 | 明确 `raw_action` 语义；`end_to_end_latency_ms` 上界 1000 ms；安全推力夹紧说明 |
| v4 | 2026-11-15 | 同步机载侧模长容差、`frame_id`/`header.stamp`、`hover_thrust` 启动校验与 ONNX 校验；移除本机绝对路径 |
| v5 | 2026-12-01 | 升级为 `72D = 4×18D`（`80 ms` @ 50 Hz，从旧到新 `[t-3, t-2, t-1, t]`）SE(2)-不变 FLU 观测；采用 Isaac Lab 3.0 原生 `XYZW` 四元数与显式 `XYZW <-> WXYZ` 转换；增加 $R_{\max}=5.0\text{ m}$ carrot 截断与连续 `[cos(Δψ), sin(Δψ)]`；明确 `action_to_ctbr` / `ctbr_to_raw_action` 物理缩放与 `tau_hover ≈ 0.127 < 0.15`（机载 `min_thrust <= 0.05`）标定要求；更新 ONNX 单文件 opset 16 `[batch, 72] -> [batch, 4]` 图内融合及校验规则 |

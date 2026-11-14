# 接口契约（v3）

训练侧 `Haique27_RL` 与机载侧 `/home/wang/桌面/DRONE_Workspace` 的数据合同，与机载侧 `haique_interfaces` 包的消息定义及 `policy_runner_node` 的发布语义一致；两侧同步修改。

## 1. 坐标系与四元数

- FLU：Isaac Lab、ROS 2、策略输入输出，X 前、Y 左、Z 上。
- FRD：PX4 内部与 `/fmu/*`，X 前、Y 右、Z 下。

机体系角速度 FLU→FRD：ω_FRD = [ωx, -ωy, -ωz]^T，矩阵为 diag(1, -1, -1)。

姿态四元数 q = [w, x, y, z]，Hamilton 约定，实部在前，单位长度，body->world。
`geometry_msgs/Quaternion` 的字段定义顺序是 `x, y, z, w`，与数组顺序不同；取值按字段名
拼 `[q.w, q.x, q.y, q.z]`，按下标拷贝会错位。

## 2. 17 维观测

| 索引 | 字段 | 维度 | 单位 | 定义 |
| :--- | :--- | :---: | :--- | :--- |
| 0..3 | q = [w,x,y,z] | 4 | 1 | body->world，单位四元数 |
| 4..6 | v_body = [vx,vy,vz] | 3 | m/s | 机体系线速度，FLU |
| 7..9 | ω_body = [ωx,ωy,ωz] | 3 | rad/s | 机体系角速度，FLU |
| 10..12 | Δp_body = [dx,dy,dz] | 3 | m | 目标点减当前点，机体系 FLU |
| 13..16 | a_prev = [rx,ry,rz,τ] | 4 | rad/s, rad/s, rad/s, 1 | 上一步动作，角速度 FLU，τ 为归一化推力 |

唯一拼装点在机载侧 `policy_runner_node.py` 的一个私有方法内，返回长度 17 的 `tuple[float, ...]`
并断言长度，其他节点不重复拼装；全部物理量在 FLU 机体系下表达。
机载侧 `haique_interfaces` 包的 `DroneObservation.msg` 字段为 header、orientation、body_linear_velocity、
body_angular_velocity、rel_position_error、last_action；不保留 `flat_obs`，不新增
`float32[17]` 冗余字段。字段声明顺序不决定 17 维顺序，以上表为准。

## 3. 4 维动作

| 索引 | 字段 | 单位 | 范围 |
| :---: | :--- | :--- | :--- |
| 0 | roll_rate_cmd | rad/s | ±max_tilt_rate（默认 3.0） |
| 1 | pitch_rate_cmd | rad/s | ±max_tilt_rate |
| 2 | yaw_rate_cmd | rad/s | ±max_tilt_rate |
| 3 | collective_thrust | 1 | [min_thrust, max_thrust]（默认 0.15~0.85） |

机载侧 `haique_interfaces` 包的 `PolicyAction.msg` 字段顺序：header、desired_body_rates（FLU，rad/s）、collective_thrust
（[0,1]）、raw_action、inference_latency_ms（回调内推理耗时，不含通信）、
end_to_end_latency_ms（观测 header.stamp 到 `publish()` 调用前，不含发布耗时）。
`raw_action`：正常 ONNX 路径为网络限幅前输出；内置控制器（`BASELINE_NO_MODEL`/
`BASELINE_FALLBACK`）为控制器限幅前输出；安全兜底路径（非有限观测、非有限动作、
看门狗超时、流水线异常）等于实际下发的安全动作，不含 NaN。
`end_to_end_latency_ms < 0` 表示无法测量：时间戳为 0、相减异常，或结果不在
[0, 1000] ms（含超过 1000 ms 上界）。看门狗安全动作没有对应观测，两个延迟字段均为 -1.0。
`last_action` 取 `[desired_body_rates.x, .y, .z, collective_thrust]`，收到新动作后更新，
初值 `[0,0,0,hover_thrust]`。`hover_thrust` 默认 0.58 无实测依据，真机前按
`tau_hover=m*g/T_max` 重标定（当前硬件约 0.13）。安全动作推力为
`clamp(hover_thrust, min_thrust, max_thrust)`；0.13 低于默认 `min_thrust=0.15`，
实际下发 0.15，真机按 0.13 悬停需同步下调 `min_thrust`。
`SafetyStatus.offboard_enabled` 归机载侧 `px4_rates_bridge`：只有真正向 PX4 发送 setpoint 才为 true，机载侧 `policy_runner_node` 恒置 false。

## 4. PX4 下发

话题 `/fmu/in/vehicle_rates_setpoint`，消息 `px4_msgs/msg/VehicleRatesSetpoint`；
状态反馈来自 `/fmu/out/vehicle_odometry`，取姿态四元数、机体系线速度与角速度。

| 字段 | 值 | 说明 |
| :--- | :--- | :--- |
| roll | ωx,FRD | rad/s |
| pitch | ωy,FRD | rad/s |
| yaw | ωz,FRD | rad/s |
| thrust_body | [0, 0, -τ] | τ∈[0,1] 归一化总推力 |

PX4 的 FRD 系 Z 轴向下，推力向上对应负 Z，`thrust_body` 第三分量为 `-τ`，前两维为 0
（不请求横向力）。Offboard 还需 `OffboardControlMode`（body_rate=true）；失联保护见 HARDWARE.md。

## 5. ONNX 导出

| 项 | 值 |
| :--- | :--- |
| 框架 / opset | PyTorch → ONNX，opset 16 |
| 输入 | `obs`，`[batch, 17]`，float32 |
| 输出 | `action`，`[batch, 4]`，float32 |

加载时校验输入最后一维为 17、输出最后一维为 4，不匹配抛 `RuntimeError`。

## 6. 变更记录

| 版本 | 日期 | 变更 |
| :---: | :--- | :--- |
| v1 | - | 初版：FLU/FRD、四元数、17 维观测、4 维动作、ONNX opset 16 |
| v2 | 2026-11-14 | 删除 `flat_obs`；固定 17 维顺序为 quat/vel/ang/pos_err/last_action；PolicyAction 增加 `end_to_end_latency_ms`；`last_action` 随策略输出更新 |
| v3 | 2026-11-14 | 明确 `raw_action` 在 ONNX/内置控制器/安全兜底下的语义；`end_to_end_latency_ms` 改为到 `publish()` 调用前并增加 1000 ms 上界；安全动作推力按 `[min_thrust, max_thrust]` 夹紧（0.13→0.15） |

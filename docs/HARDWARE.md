# 海雀27（Haique27）硬件与物理模型参数（HARDWARE）

与 `assets/urdf/haique27.urdf` 及 `src/haique27_rl/envs/config.py` 严格一致：

| 参数 | 标称值 | 域随机化范围 | 说明 |
| :--- | :---: | :---: | :--- |
| 标称质量 `mass_nom` | `1.200 kg` | `0.85x – 1.15x`（OOD `±20%`） | 源自 `haique27.urdf` |
| 主惯量 `inertia_nom` | `(0.004102, 0.005349, 0.007406) kg·m²` | `0.80x – 1.20x`（OOD `±25%`） | FLU 三轴 |
| 电机力臂 `motor_lx / ly` | `0.104298 m / 0.104298 m` | 固定 | X 构型四旋翼 |
| 单电机推力范围 | `0.05 N – 7.50 N`（总 `30.0 N`, `T/W=2.55`） | 推力系数 `±10%` | 45° 悬停仅需 55.5% 推力 |
| 非线性推力指数 `γ` | `1.90` | `1.75 – 2.05` | `f = f_min + (f_max - f_min) * u^γ` |
| 电机一阶滞后 `τ_m` | `25 ms` | `20 – 35 ms` | 500 Hz 精确离散更新 |
| 控制链路延迟 | `0 / 10 / 20 ms` | `0–2` 步（OOD `30 ms`） | 整数步队列 |
| 台架标定注入 | `calibration_table_path` | 可选 JSON | 见 `assets/thrust_bench/README.md` |

# Thrust Bench Calibration Data

将实测单电机油门-推力标定表（JSON）放入本目录，并在 `configs/env/*.yaml` 中设置 `powertrain.calibration_table_path` 即可在 `src/haique27_rl/dynamics/rate_controller.py` 中自动覆盖标称非线性曲线 `f = f_min + (f_max - f_min) * u^gamma`。

JSON 示例格式：
```json
{
  "throttle": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
  "thrust_n": [0.05, 0.40, 1.35, 2.85, 4.95, 7.50]
}
```

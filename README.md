# Haique27_RL（海雀27 RL 训练仓库）

海雀27 是 7 寸四旋翼平台。策略在 Isaac Lab 中训练，50 Hz 输出机体系三轴角速度与
归一化总推力，经 ONNX 导出后由机载 ROS 2 节点推理，通过 PX4 Offboard 角速度模式
控制实机。

本仓库只包含仿真训练与模型导出代码。机载 ROS 2 工作区位于
`/home/wang/桌面/DRONE_Workspace`，两侧的数据接口见
[docs/INTERFACE_CONTRACT.md](docs/INTERFACE_CONTRACT.md)。

## 当前仓库状态

训练尚未开始。`envs/`、`models/` 只有 `__init__.py`，`scripts/`、`configs/` 为空，没有可用的
环境、策略、训练脚本或 checkpoint。已实现 `src/haique27_rl/utils/math_utils.py`（FLU/FRD 转换、
四元数归一化）与 `assets/thrust_bench/motor_prop_hq70403_f90.json`（测功台数据）。

`pyproject.toml` 是 Isaac Lab 开发环境清单（`isaaclab-dev`，`packages = []`），且
`[tool.uv.sources]` 指向不存在的 `source/isaaclab`；`uv sync` 会失败，本仓库不要直接执行。
改用 Isaac Lab 的虚拟环境 `/home/wang/IsaacLab/.venv` 并设 `PYTHONPATH=src`，或先补齐
`source/` 与 `haique27_rl` 打包配置。

## 环境要求
| 项 | 版本 / 说明 |
| :--- | :--- |
| 操作系统 | Ubuntu 24.04 LTS (x86_64) |
| Python | 3.12（`.python-version`；`requires-python >=3.12,<3.13`） |
| 包管理 | uv |
| 仿真 | Isaac Lab 3.0（Isaac Sim 6.2） |
| 深度学习 | PyTorch 2.11.0 + CUDA 13.0，Warp 1.17.0，RSL-RL 5.5.1 |

依赖版本以 `pyproject.toml`、`uv.lock` 为准；Isaac Lab 来自宿主机源码 `/home/wang/IsaacLab`。

## 目录结构

```text
Haique27_RL/
├── assets/thrust_bench/       # MT10PRO 测功台数据（HQ70403 + F90 1300KV）
├── configs/                   # env/、px4/，空
├── docs/
│   ├── SPEC.md                # 范围、路线、架构、分工、环境、域随机化、待办
│   ├── HARDWARE.md            # 选型、引脚、供电、推力实测、PX4、遥控通道
│   └── INTERFACE_CONTRACT.md  # 17 维观测、4 维动作、PX4 下发、ONNX
├── scripts/                   # 训练、评估、导出入口，空
├── src/haique27_rl/
│   ├── envs/                  # Isaac Lab 环境，空
│   ├── models/                # 策略网络，空
│   └── utils/math_utils.py    # 已实现的坐标与四元数工具
```

## 文档索引

- [docs/SPEC.md](docs/SPEC.md)：项目范围、两阶段路线、分层控制、团队分工、环境基线、域随机化、待办。
- [docs/HARDWARE.md](docs/HARDWARE.md)：硬件选型、飞控引脚、供电分级、测功台实测、PX4 刷机、遥控通道。
- [docs/INTERFACE_CONTRACT.md](docs/INTERFACE_CONTRACT.md)：坐标系、四元数、17 维观测、4 维动作、PX4 下发、ONNX。

机载工作区 `/home/wang/桌面/DRONE_Workspace` 含 `haique_interfaces` 与
`haique_policy_runner`，其代码与构建产物不在本仓库。

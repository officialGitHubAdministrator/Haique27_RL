# 硬件与飞控
本文合并原硬件架构与 PX4 飞控两份文档，记录选型、接线、
供电、测功台实测、PX4 刷机与遥控通道。数值来源标注为实测（MT10PRO）、厂商标称、
文档记录或计算。

## 1. 硬件选型

| 类别 | 型号 / 规格 | 说明 |
| :--- | :--- | :--- |
| 机架 | GEPRC GEP-Mark4 7 寸碳纤，轴距 295 mm | 臂厚 5 mm；中板可堆叠机载电脑 |
| 电机 | T-Motor F90 1300KV 或 2807 1300KV | 6S、7 寸桨 |
| 桨叶 | HQProp 70403（7×4×3）或 Gemfan 7042 三叶 | PC 材质 |
| 电调 | 55~60 A 四合一 BLHeli_32/AM32 | DShot600，双向 RPM 遥测 |
| 飞控 | MicoAir743 v1.3 | STM32H743VIT6 @480 MHz，BMI088，SPL06，30.5×30.5 mm |
| 定位 | M9N GPS + 磁罗盘 | GPS/北斗/Galileo |
| 电池 | 6S 22.2 V 3000~4000 mAh 100C | 续航约 8~12 min（估算）；容量下限旧文档有 3000/3300 两种 |
| 稳压 | 6S→5V/5A（飞控）、6S→12V/5A（机载电脑） | 独立 DC-DC，磁屏蔽电感 |
| 机载电脑 | Jetson Orin Nano 8GB 或 Orange Pi 5 / RK3588 8GB | 256GB NVMe（SK Hynix PC601）；AX200/AX210 WiFi 6 |

## 2. 飞控引脚与串口

| 端口 | 飞控丝印 | 外设 | 协议 / 波特率 |
| :--- | :--- | :--- | :--- |
| UART1（TELEM1） | TX1/RX1/GND | 机载电脑 | UART 921600，Micro-XRCE-DDS |
| UART3（GPS） | TX3/RX3/SCL/SDA/5V/GND | M9N GPS + 罗盘 | NMEA/U-Blox 115200 + I2C |
| UART6（RC） | RX6/TX6/5V/GND | ELRS 2.4G 接收机 | CRSF 420000 |
| ESC | M1~M4/TLM/BAT | 60 A 四合一电调 | DShot600 + 遥测 |
| POWER IN | VCC(5V)/GND | 5V/5A 稳压模块 | 飞控与接收机供电 |

## 3. 供电分级

| 级别 | 路径 | 负载 | 滤波 / 保护 |
| :--- | :--- | :--- | :--- |
| 动力级 | 电池 XT60 → 60 A 电调 | 4 路电机 | 大电流直连，线径与插头按 60 A 脉冲选 |
| 飞控级 | 6S→5V/5A DC-DC | MicoAir743、ELRS 接收机、GPS | 独立 DC-DC，LC 滤波 |
| 机载电脑级 | 6S→12V/5A 或 5V/5A DC-DC | Jetson / RK3588 | 输入端 1000 µF 低 ESR 电解电容 |

电池满电 25.2 V，截止 21.0 V；域随机化按 25.2→21.6 V 覆盖工作区间。机载电脑不与电调
共用未滤波线路：收油门时反电动势会造成瞬态跌落，需独立 DC-DC 与输入电容。

## 4. 测功台实测

数据：MT10PRO 测功台，2026-10-31，F90 1300KV + HQProp 70403，24.0 V，DShot600；原始 JSON 在 `assets/thrust_bench/motor_prop_hq70403_f90.json`。

| 油门 | 单发推力 (g) | 单发推力 (N) | 单发电流 (A) | 四发总推力 (N) | 推重比 @1.2 kg |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 10% | 120 | 1.18 | 0.8 | 4.71 | 0.40 |
| 20% | 250 | 2.45 | 1.8 | 9.81 | 0.83 |
| 28%（悬停） | 300 | 2.94 | 2.5 | 11.77 | 1.00 |
| 40% | 580 | 5.69 | 5.4 | 22.76 | 1.93 |
| 60% | 1150 | 11.28 | 13.5 | 45.13 | 3.83 |
| 80% | 1780 | 17.46 | 24.2 | 69.85 | 5.93 |
| 100% | 2360 | 23.15 | 36.5 | 92.60 | 7.87 |

- 单发最大推力 2360 g / 23.15 N（100%，36.5 A）；四发 9440 g / 92.60 N。
- AUW 1200 g（估算，含电池与机载电脑），即 11.77 N；TWR = 92.60/11.77 = 7.87。
- 悬停 28.2%：单发 300 g / 2.94 N / 2.5 A，四发 11.77 N。
- 推力拟合（单发，u∈[0,1]）：T(u)=14.28u²+8.84u+0，R²=0.9957（JSON）。

按表中 7 点复算，u=0.28 处拟合值 3.59 N（实测 2.94 N，高约 22%），悬停段建议用表值
或重新拟合；复算 R²≈0.9936，与 JSON 的 0.9957 有差异，系数可能来自更细的原始采样。

## 5. PX4 刷机

1. 从 MicoAir 官方仓库获取 `micoair_h743-v1.14.3.px4`（PX4 v1.14.3 适配）。
2. QGC：USB-C 连接飞控 → Vehicle Setup → Firmware → 勾选 Advanced settings →
   Custom firmware file → 选择固件 → 等待烧录与自动重启。
3. 传感器校准：陀螺仪、加速度计、磁力计、水平校准。
4. 配置 DShot600 与双向 RPM 遥测，核对机型与串口映射。
5. 在 QGC 参数中确认 `COM_OF_LOSS_T`（见第 7 节）。

## 6. 遥控通道

遥控器为 RadioMaster TX12 MKII/Pocket，EdgeTX 2.9+，内置 ELRS 2.4G v3.3.x；不使用无屏
玩具级遥控器（如 T8L）。通道映射在 EdgeTX 模型里一次配好。

| 通道 | 功能 | 物理开关 / 摇杆 | 逻辑 |
| :---: | :--- | :--- | :--- |
| CH1 | 横滚 Roll | 右摇杆左右（Mode 2） | 姿态 / 角速度 |
| CH2 | 俯仰 Pitch | 右摇杆上下（Mode 2） | 姿态 / 角速度 |
| CH3 | 油门 Throttle | 左摇杆上下（Mode 2） | 归一化推力输入 |
| CH4 | 偏航 Yaw | 左摇杆左右（Mode 2） | 偏航角速度 |
| CH5 | 解锁 Arm | 两档开关（SA） | 上拨 Disarmed，下拨 Armed |
| CH6 | 模式切换 | 三档开关（SB） | 上 Stabilized，中 Position，下 Offboard |
| CH7 | 急停 Kill | 两档或自复位（SF/SH） | 最高优先级，拨下切断 4 路电机 |
| CH8 | 一键返航 RTL | 两档开关（SC） | 触发自动返航悬停 |

## 7. Offboard 失联保护

- `COM_OF_LOSS_T = 0.5 s`：超过 500 ms 没有有效 setpoint，PX4 退出 Offboard，降级为
  Position 或 Land。
- Offboard 需要 `OffboardControlMode`（body_rate=true）与 `VehicleRatesSetpoint` 以 50 Hz 同时发送；只发一种会触发失联保护（心跳 >2 Hz 为 PX4 文档要求）。
- 操作手把 CH6 拨出 Offboard 或拨下 CH7，遥控立即接管；旧文档记录接管时间 ≤5 ms，
  实际取决于 ELRS 250 Hz 帧率与 PX4 调度，待实测。
- CH7 切断动力不依赖机载电脑与 ROS 2，是最后的执行路径。

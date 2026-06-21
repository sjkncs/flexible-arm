# Flexible Arm — 高自由度灵活臂具身智能平台

四类机械臂 × 三种训练范式 × 三大应用场景，从零到部署的完整具身智能项目。

## 架构总览

```
flexible-arm/
├── sim/mujoco/              # MuJoCo MJCF 机器人模型
│   ├── hyper_redundant_arm.xml   # 20段蛇形超冗余臂 (40 DOF)
│   ├── anthropomorphic_arm.xml   # 7-DOF 拟人臂 + 夹爪
│   ├── bimanual_system.xml       # 双臂协作系统 (18 DOF)
│   └── soft_robotic_arm.xml      # 6段腱驱动软体臂 (18 肌腱)
├── envs/                    # Gymnasium 环境封装
│   ├── base_env.py               # 统一基类
│   ├── hyper_redundant.py        # 蛇形臂：导航+避碰
│   ├── anthropomorphic.py        # 拟人臂：抓取+放置
│   ├── bimanual.py               # 双臂：协作+传递
│   └── soft_robotic.py           # 软体臂：柔性抓取+力控
├── policies/                # 策略训练
│   ├── rl/                       # 强化学习 (PPO/SAC)
│   ├── il/                       # 模仿学习 (Diffusion/ACT)
│   └── vla/                      # 视觉语言动作 (OpenVLA/Pi0)
├── scenarios/               # 应用场景配置
│   ├── worker/                   # 工业：分拣/工具/管道检测
│   ├── researcher/               # 科研：移液/分拣/显微镜
│   └── doctor/                   # 医疗：器械传递/内窥镜/组织操作
├── utils/                   # 工具模块
│   ├── domain_randomization.py   # 域随机化 (sim→real)
│   ├── system_identification.py  # 系统辨识 (参数匹配)
│   └── visualization.py          # 可视化 (学习曲线/轨迹/GIF)
├── configs/default.yaml     # 默认训练配置
└── scripts/
    ├── quickstart.py        # 一键快速上手
    └── train_all.py         # 全方法×全环境批量实验
```

## 快速开始

```bash
# 1. 安装依赖
pip install mujoco gymnasium stable-baselines3 torch

# 2. 运行快速演示（训练 PPO → 渲染 GIF）
python scripts/quickstart.py

# 3. 单独训练某个臂
python policies/rl/train_sac.py --env AnthropomorphicArm-v0 --total-timesteps 500000

# 4. 批量实验（4种方法 × 4种臂）
python scripts/train_all.py --methods ppo sac diffusion act --envs all
```

## 四类机械臂

| 类型 | 自由度 | 特点 | 适用场景 |
|------|--------|------|----------|
| **超冗余蛇形臂** | 40 DOF (20段×2轴) | 连续体运动，狭小空间穿行 | 管道检测、内窥镜导航 |
| **7-DOF 拟人臂** | 9 DOF (7+夹爪) | 类人结构，桌面操作 | 工业分拣、实验操作 |
| **双臂协作系统** | 18 DOF (2×9) | 双手协同，物体传递 | 复杂装配、手术辅助 |
| **软体腱驱动臂** | 18 肌腱 | 柔顺接触，力安全 | 精密操作、人机交互 |

## 三种训练范式

**强化学习 (RL)**：PPO/SAC，从零学习策略，适合复杂连续动作空间。

**模仿学习 (IL)**：Diffusion Policy / ACT，从示教数据学习，上手快、效果稳定。

**视觉语言动作 (VLA)**：OpenVLA / Pi0，语言指令驱动，跨任务泛化能力强。

## 三大应用场景

**工人 (Worker)**：工厂分拣、工具使用、管道巡检。重点：鲁棒性、效率。

**研究员 (Researcher)**：实验室移液、样品分拣、显微镜载片。重点：精度、可复现。

**医生 (Doctor)**：手术器械传递、内窥镜导航、组织操作。重点：安全性、力约束。

## Sim-to-Real 部署路径

```
仿真训练 → 域随机化 → 系统辨识 → 真机微调 → 安全部署
    ↓           ↓           ↓           ↓          ↓
  MuJoCo    Easy→Hard   CSV轨迹匹配  50-100条   力/速度限制
                                                安全笼+急停
```

详见 `utils/domain_randomization.py` 和 `utils/system_identification.py`。

## 参考文献

- Diffusion Policy (Chi et al., 2023)
- ACT — Action Chunking with Transformers (Zhao et al., 2023)
- OpenVLA (Kim et al., 2024) — 7B VLA model
- Pi0 (Black et al., 2024) — Flow-matching VLA
- LeRobot — Hugging Face Robotics Framework
- Genesis — Ultra-fast parallel simulation

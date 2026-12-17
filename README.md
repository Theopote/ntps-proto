# NTPS 研究原型（M0–M2）

把 NTPS-Net 论文中的思想拆成**可实现、可证伪**的模块，先搭好实验平台和强基线，再逐步加入几何内核。
完整设计见 [`docs/DESIGN.md`](docs/DESIGN.md)。

## 当前进度

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M0 | 2D 弹性碰撞 / 非线性单摆模拟器（像素流 + 真值） | ✅ |
| M1 | 感知层：分割、跟踪、运动学估计 | ✅ |
| M2 | SINDy + 零空间守恒量发现基线 | ✅ |
| M3+ | 离散里奇流 / 自由能 / 手术 / 持续同调 | 接口占位（`ntps/core/interfaces.py`） |

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[plot,dev]"          # 或 pip install -r requirements.txt

pytest -q                              # 约 35 秒，12 个测试
python -m ntps.experiments.m0_demo                         # 渲染帧条带
python -m ntps.experiments.m1_perception_eval              # 跟踪误差
python -m ntps.experiments.m2_sindy_baseline --config configs/m2_baseline.yaml --plot
```

每次实验写入 `runs/<名称>-<时间戳>/`（`config.json`、`metrics.json`、`run.log`、图片）。

## 目录

```
ntps/
  envs/         M0 模拟器（physics2d.py, pendulum.py, render.py）
  perception/   M1 分割 / 跟踪 / 运动学
  symbolic/     M2 通用工具：STLSQ-SINDy、零空间守恒量
  baselines/    M2 任务级基线（NTPS 必须超越它）
  core/         M3+ 接口占位
  eval/         指标与实验日志
  experiments/  可运行的实验入口
configs/  tests/  docs/
```

## 基线实测结果（干净帧，256×256，60 FPS）

| 指标 | 结果 |
|---|---|
| 跟踪 RMSE（碰撞 / 单摆） | 0.009 px / 0.007 px |
| 单摆 `θ̈ = -κ sinθ`：κ 估计（真值 9.806） | 9.8058，支持集恰为 `{sin(th)}` |
| 质量比 m₂/m₁（真值 2.5）：动量法 / 能量法 | 2.5000 / 2.5002 |
| 噪声 σ=0.005 时 | 结果基本不变 |

> ⚠️ 这些结果**不是“涌现”的证据**：基线使用了颜色通道身份、人工设计的候选函数库（含 `sin`）。
> 它的作用是给 NTPS 设定下限——几何内核只有在**去掉这些先验后**仍能达到同等精度，才算有价值。

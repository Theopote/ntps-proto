# NTPS 研究原型（M0–M2）

把 NTPS-Net 论文中的思想拆成**可实现、可证伪**的模块，先搭好实验平台和强基线，再逐步加入几何内核。
完整设计见 [`docs/DESIGN.md`](docs/DESIGN.md)。

## 当前进度

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M0 | 2D 弹性碰撞 / 非线性单摆模拟器（像素流 + 真值） | ✅ |
| M1 | 感知层：分割、跟踪、运动学估计 | ✅ |
| M2 | SINDy + 零空间守恒量发现基线 | ✅ |
| M3 | 局部自由能 + Ollivier-Ricci 曲率 + 离散里奇流 + 手术 | ✅（结果见下） |
| M4+ | 结构学习算子 / 持续同调 / 去先验 / 注意力调度 | 计划中（见 DESIGN §8） |

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[plot,dev]"          # 或 pip install -r requirements.txt

pytest -q                              # 约 50 秒，20 个测试
python -m ntps.experiments.m0_demo                         # 渲染帧条带
python -m ntps.experiments.m1_perception_eval              # 跟踪误差
python -m ntps.experiments.m2_sindy_baseline --config configs/m2_baseline.yaml --plot
python -m ntps.experiments.m3_event_detection --episodes 24 --noise 0.03      # 约 80 秒
python -m ntps.experiments.m3_ricci_flow_surgery --episodes 8 --noise 0.03    # 约 2.5 分钟
```

每次实验写入 `runs/<名称>-<时间戳>/`（`config.json`、`metrics.json`、`run.log`、图片）。

## 目录

```
ntps/
  envs/         M0 模拟器（physics2d.py, pendulum.py, render.py）
  perception/   M1 分割 / 跟踪 / 运动学
  symbolic/     M2 通用工具：STLSQ-SINDy、零空间守恒量
  baselines/    M2 任务级基线（NTPS 必须超越它）
  core/         M3 图 / 曲率 / 里奇流 / 自由能 / GraphManifold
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

## M3 结果摘要（详见 docs/DESIGN.md §8）

| 问题 | 结论 |
|---|---|
| 曲率/自由能能定位碰撞吗？ | 能，但**不优于**二阶差分基线；曲率在噪声下明显变差（σ=0.03：命中 0.79，回合级 AUC 0.29） |
| 里奇流 + 手术能切分区段吗？ | σ=0 时 0 次迭代对照已满分（流无贡献）；σ=0.03 时 “恰 2 段” 0.75 → **1.00**（24 回合，3 批种子一致） |
| 有哪些隐含先验？ | 曲率检测依赖**显式时间相邻边**；去掉后与事件反相关 |

> 这是目前唯一支持“几何内核有附加价值”的证据，但样本小、任务简单（单次碰撞），需要 M0 补充多次碰撞后复核。

> ⚠️ M2 的这些结果**不是“涌现”的证据**：基线使用了颜色通道身份、人工设计的候选函数库（含 `sin`）。
> 它的作用是给 NTPS 设定下限——几何内核只有在**去掉这些先验后**仍能达到同等精度，才算有价值。

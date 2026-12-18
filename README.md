# NTPS 研究原型（M0–M2）

把 NTPS-Net 论文中的思想拆成**可实现、可证伪**的模块，先搭好实验平台和强基线，再逐步加入几何内核。
完整设计见 [`docs/DESIGN.md`](docs/DESIGN.md)。

## 当前进度

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M0 | 2D 弹性碰撞 / 非线性单摆模拟器（像素流 + 真值） | ✅ |
| M1 | 感知层：分割、跟踪、运动学估计 | ✅ |
| M2 | SINDy + 零空间守恒量发现基线 | ✅ |
| M3 | 局部自由能 + Ollivier-Ricci 曲率 + 离散里奇流 + 手术（含多事件复核） | ✅（结论：几何未优于基线，见下） |
| M4 | 成对相互作用律发现：函数库（最优子集 SINDy）vs 非参数径向曲线，库内/库外力律 | ✅（结果见下；**不含几何方法**） |
| M5+ | 结构学习算子 / 持续同调 / 去先验 / 注意力调度 | **暂缓**（DESIGN §12） |

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[plot,dev]"          # 或 pip install -r requirements.txt

pytest -q                              # 约 55 秒，41 个测试
python -m ntps.experiments.m0_demo                         # 渲染帧条带
python -m ntps.experiments.m1_perception_eval              # 跟踪误差
python -m ntps.experiments.m2_sindy_baseline --config configs/m2_baseline.yaml --plot
python -m ntps.experiments.m3_event_detection --episodes 24 --noise 0.03      # 约 80 秒
python -m ntps.experiments.m3_ricci_flow_surgery --episodes 8 --noise 0.03    # 约 2.5 分钟
python -m ntps.experiments.m3_multi_event --mode detect --episodes 40 --controls 20 --noise 0.03   # 多事件，约 3 分钟/批
python -m ntps.experiments.aggregate "runs/m3_multi_detect-*"                  # 聚合 + 95% CI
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

## M3 结果摘要（详见 docs/DESIGN.md §8，原始数据在 docs/results/）

| 问题 | 结论 |
|---|---|
| 曲率能定位事件吗？ | 能，但在所有条件下**显著劣于**二阶差分基线（多事件 σ=0.03、120 回合：召回 0.886 / 0.728 对 1.000） |
| 局部自由能呢？ | 接近但略低于基线（0.965；改用“起始帧”后在新种子上 0.981 对 0.998）；漏检主要是定位偏晚 |
| 里奇流 + 手术优于“不做流”吗？ | 多事件下**否**（F1 0.976 对 0.986）。早先单事件里“恰 2 段 0.75→1.00”的增益未能复现 |
| 有哪些隐含先验？ | 曲率检测依赖**显式时间相邻边** |

> 目前没有稳健证据表明离散里奇几何优于平凡基线。要证明其价值，需要换到基线会失效的任务上检验；结构学习算子（M5）暂缓。
> 首次尝试（软势场 + 阻尼，`SoftScatterEnv`）因“最近接近”不是可局部化的事件而**无结论**，见 DESIGN §8.3。

## M4 结果摘要（成对相互作用律发现，详见 docs/DESIGN.md §8.4）

| 问题 | 结论 |
|---|---|
| 库外力律会让拟合变差吗？ | **范围内不会**：函数库与非参数曲线的径向力误差都只有 0.3%–2%（6 项幂函数库是足够灵活的基底） |
| 失效出现在哪里？ | **外推与形式识别**：库仑（库内）被精确识别为 `d/r³`，外推误差 0.015；高斯（库外）两种方法外推都失败（0.23–0.28），函数库的质量比偏差达 10% |
| 非参数曲线呢？ | 稳健，但向内外推误差约 0.2–0.3 |
| 几何内核有位置吗？ | **未测试**——论文没有给出律发现的几何算法。下一道门槛是“扩展函数库基线”与“势能样条基线”（DESIGN §12） |

> ⚠️ M2 的这些结果**不是“涌现”的证据**：基线使用了颜色通道身份、人工设计的候选函数库（含 `sin`）。
> 它的作用是给 NTPS 设定下限——几何内核只有在**去掉这些先验后**仍能达到同等精度，才算有价值。

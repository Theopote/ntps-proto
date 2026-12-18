"""汇总 m4_pair_law 的逐数据集记录：均值 + 95% bootstrap CI（跨数据集重复）与配对差。

用法：python -m ntps.experiments.aggregate_law "runs/m4_coulomb-*" ["runs/m4_yukawa-*" ...]
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ntps.eval.stats import bootstrap_ci, paired_diff_ci


def load(patterns):
    recs = []
    for pat in patterns:
        for d in sorted(glob.glob(pat)):
            f = Path(d) / "per_episode.jsonl"
            if f.exists():
                recs += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return recs


def fmt(t, nd=3):
    return f"{t[0]:.{nd}f} [{t[1]:.{nd}f}, {t[2]:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    a = ap.parse_args()
    recs = load(a.patterns)
    cells = sorted({(r["law"], r["noise"]) for r in recs})
    for law, noise in cells:
        R = [r for r in recs if r["law"] == law and r["noise"] == noise]
        print(f"\n=== {law}  σ={noise}  数据集重复={len(R)}  参照(只有阻尼)R²={R[0]['ref_drag_r2']:.3f}")
        print(f"{'指标':<14}{'power_subset':<28}{'nonparametric':<28}{'配对差 nonpar − subset'}")
        for met in ("nrmse_in", "nrmse_extrap", "gamma_err", "mass_err", "r2_test"):
            x = np.array([r["m"][f"power_subset.{met}"] for r in R]); y = np.array([r["m"][f"nonparametric.{met}"] for r in R])
            print(f"{met:<14}{fmt(bootstrap_ci(x)):<28}{fmt(bootstrap_ci(y)):<28}{fmt(paired_diff_ci(y, x))}")
        cons = np.mean([r["m"]["power_subset.consistent"] for r in R])
        sup = Counter(tuple(r["support"][0]) for r in R).most_common(3)
        print(f"两物体支持集一致比例（牛顿第三定律自检）: {cons:.2f}   物体1支持集（最常见）: {sup}")


if __name__ == "__main__":
    main()

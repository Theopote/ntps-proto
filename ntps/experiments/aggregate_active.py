"""汇总 m5_active_discovery：各臂各方法的宽范围力曲线 NRMSE（均值/中位数 + 95% CI，跨数据集重复）与配对差。"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ntps.eval.stats import bootstrap_ci, paired_diff_ci

ARMS = ["passive_default", "passive_probe", "active"]
METHODS = ["power_subset", "expanded_subset", "nonparametric", "odd_linear"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    a = ap.parse_args()
    recs = [json.loads(l) for pat in a.patterns for d in sorted(glob.glob(pat))
            for l in (Path(d) / "per_episode.jsonl").read_text().splitlines() if l.strip()]
    for law in sorted({r["law"] for r in recs}):
        R = [r for r in recs if r["law"] == law]
        print(f"\n=== {law}  数据集重复={len(R)}  （宽范围 r∈[0.6,4.0] 的力曲线 NRMSE，越小越好）")
        print("数据实际到达的最小 r（世界单位，中位数）: " + "  ".join(
            f"{a_}={np.median([r['m'][a_ + '.min_r_world'] for r in R]):.2f}" for a_ in ARMS))
        print(f"{'方法':<17}{'passive_default 中位[均值]':<30}{'passive_probe 中位[均值]':<28}{'active 中位[均值]':<26}"
              f"{'probe−default 配对差(中位数差 CI)':<38}{'active−probe 配对差'}")
        for m in METHODS:
            v = {a_: np.array([r["m"][f"{a_}.{m}"] for r in R]) for a_ in ARMS}
            cell = lambda x: f"{np.median(x):.3f} [{x.mean():.3f}]"
            d1 = paired_diff_ci(v["passive_probe"], v["passive_default"])
            d2 = paired_diff_ci(v["active"], v["passive_probe"])
            f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]"
            print(f"{m:<17}{cell(v['passive_default']):<30}{cell(v['passive_probe']):<28}{cell(v['active']):<26}{f(d1):<38}{f(d2)}")


if __name__ == "__main__":
    main()

"""汇总 m6_hidden_source：各 κ 下的定位误差中位数、成功率（误差<0.5）与检测 AUC（均含 95% bootstrap CI，按世界重采样）。"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ntps.eval.stats import auc_ci, bootstrap_ci

METHODS = ["centroid", "triangulation", "profile", "param_oracle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    recs = [json.loads(l) for pat in a.patterns for d in sorted(glob.glob(pat))
            for l in (Path(d) / "per_episode.jsonl").read_text().splitlines() if l.strip()]
    f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]"
    f2 = lambda t: f"{t[0]:.2f} [{t[1]:.2f},{t[2]:.2f}]"
    for noise in sorted({r["noise"] for r in recs}):
        print(f"\n######## 噪声 σ={noise}  成功标准：误差<{a.thr}（世界单位，画面宽 10）")
        print(f"{'κ':<6}{'N世界':<7}" + "".join(f"{m+' 中位误差 | 成功率':<36}" for m in METHODS[1:]) + f"{'检测AUC profile':<22}{'检测AUC oracle'}")
        for k in sorted({r["kappa"] for r in recs if r["noise"] == noise}, reverse=True):
            R = [r for r in recs if r["noise"] == noise and r["kappa"] == k]
            cells = []
            for m in METHODS[1:]:
                e = np.array([r["m"][f"{m}.err"] for r in R])
                cells.append(f"{np.median(e):.3f} | {bootstrap_ci((e < a.thr).astype(float))[0]:.2f} {f2(bootstrap_ci((e < a.thr).astype(float)))[4:]}")
            aucs = [f2(auc_ci([r["m"][f"{m}.dr2"] for r in R], [r["m"][f"{m}.dr2_ctrl"] for r in R])) for m in ("profile", "param_oracle")]
            cen = np.median([r["m"]["centroid.err"] for r in R])
            print(f"{k:<6g}{len(R):<7}" + "".join(f"{c:<36}" for c in cells) + f"{aucs[0]:<22}{aucs[1]}   (质心基线中位误差 {cen:.2f})")


if __name__ == "__main__":
    main()

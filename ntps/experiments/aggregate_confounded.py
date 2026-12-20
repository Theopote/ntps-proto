"""汇总 m6b：各混杂条件下朴素 vs 调整后方法的 误报率/检出率（固定阈值 τ）、AUC、定位误差（含 95% CI，按世界重采样）。"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ntps.eval.stats import auc_ci, bootstrap_ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    recs = [json.loads(l) for pat in a.patterns for d in sorted(glob.glob(pat))
            for l in (Path(d) / "per_episode.jsonl").read_text().splitlines() if l.strip()]
    ci = lambda x: (lambda t: f"{t[0]:.2f} [{t[1]:.2f},{t[2]:.2f}]")(bootstrap_ci(np.asarray(x, float)))
    key = lambda r: (r["kappa"], r["wind"], r["pair"], r.get("wind_period", 0.0), r.get("swirl", 0.0), r.get("aniso", 0.0))
    conds = sorted({key(r) for r in recs}, key=lambda t: (t[3], t[4], t[5], t[1], t[2], -t[0]))
    print(f"固定检测阈值 τ={a.tau}（ΔR²）；定位成功 = 误差<{a.thr}（世界单位）")
    for k, wd, pr, per, sw, an in conds:
        R = [r for r in recs if key(r) == (k, wd, pr, per, sw, an)]
        extra = (f"  时变风周期={per:g}" if per else "") + (f"  切向成对={sw:g}" if sw else "") + (f"  各向异性阻尼={an:g}" if an else "")
        print(f"\n=== κ={k:g}  风={wd:g}  成对={pr:g}{extra}   世界数={len(R)}")
        print(f"{'方法':<10}{'对照误报率@τ':<20}{'有源检出率@τ':<20}{'AUC (95%CI)':<24}{'对照ΔR² 中位/最大':<20}{'定位误差 中位':<12}{'定位成功率'}")
        for m in [m_ for m_ in ("naive", "adjusted", "full") if f"{m_}.dr2" in R[0]["m"]]:
            ctrl = np.array([r["m"][f"{m}.dr2_ctrl"] for r in R]); pos = np.array([r["m"][f"{m}.dr2"] for r in R])
            err = np.array([r["m"][f"{m}.err"] for r in R])
            auc = auc_ci(pos, ctrl)
            print(f"{m:<10}{ci(ctrl > a.tau):<20}{ci(pos > a.tau):<20}{auc[0]:.2f} [{auc[1]:.2f},{auc[2]:.2f}]".ljust(74)
                  + f"{np.median(ctrl):.3f} / {ctrl.max():.3f}".ljust(20) + f"{np.median(err):.3f}".ljust(12) + ci(err < a.thr))
        if wd > 0 and not per and "adjusted.wind_err" in R[0]["m"]:
            we = np.array([r["m"]["adjusted.wind_err"] for r in R])
            print(f"  调整后方法对隐藏风的估计：相对误差 中位 {np.median(we):.3f}，最大 {we.max():.3f}")


if __name__ == "__main__":
    main()

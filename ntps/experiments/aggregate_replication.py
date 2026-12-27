"""汇总 m6d：复现一致性规则（两半 ΔR²>TAU 且 距离<DIST）的误报率/检出率，并与“单份数据 ΔR²>TAU”规则对照。"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ntps.eval.stats import bootstrap_ci

TAU, DIST = 0.02, 0.5


def load(patterns):
    return [json.loads(l) for pat in patterns for d in sorted(glob.glob(pat))
            for l in (Path(d) / "per_episode.jsonl").read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+"); ap.add_argument("--tau", type=float, default=TAU); ap.add_argument("--dist", type=float, default=DIST)
    a = ap.parse_args()
    recs = load(a.patterns)
    ci = lambda x: (lambda t: f"{t[0]*100:3.0f}% [{t[1]*100:.0f},{t[2]*100:.0f}]")(bootstrap_ci(np.asarray(x, float)))
    print(f"规则：两半 ΔR²>{a.tau} 且 距离<{a.dist}；对照单份规则：仅 A 半份 ΔR²>{a.tau}")
    for cond, per in sorted({(r["cond"], r.get("per", 4)) for r in recs}, key=lambda t: (t[1], "matched ABC".find(t[0]))):
        R = [r for r in recs if r["cond"] == cond and r.get("per", 4) == per]
        print(f"\n=== 条件 {cond}  每世界回合数={per}（每半 {per // 2} 个）  世界数={len(R)}")
        print(f"{'方法':<8}{'单份规则 误报率':<18}{'复现规则 误报率':<19}{'复现规则 检出率':<19}{'对照两半距离 中位':<16}{'有源两半距离 中位':<16}{'有源定位成功(A半份)'}")
        for m in ("naive", "nested", "full"):
            g = lambda k, ctrl=False: np.array([r["m"][f"{m}.{k}{'_ctrl' if ctrl else ''}"] for r in R])
            fp_single = g("dr2_A", True) > a.tau
            fp_rep = (g("dr2_A", True) > a.tau) & (g("dr2_B", True) > a.tau) & (g("dist", True) < a.dist)
            tp_rep = (g("dr2_A") > a.tau) & (g("dr2_B") > a.tau) & (g("dist") < a.dist)
            succ = np.array([r["m"][f"{m}.errA"] for r in R]) < a.dist
            print(f"{m:<8}{ci(fp_single):<18}{ci(fp_rep):<19}{ci(tp_rep):<19}{np.median(g('dist', True)):<16.2f}{np.median(g('dist')):<16.2f}{ci(succ)}")


if __name__ == "__main__":
    main()

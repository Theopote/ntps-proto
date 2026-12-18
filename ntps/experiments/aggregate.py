"""聚合多次运行的 per_episode.jsonl，输出均值 + 95% bootstrap CI 与配对显著性。

用法：python -m ntps.experiments.aggregate "runs/m3_multi_detect-*" [--baseline accel]
      python -m ntps.experiments.aggregate "runs/m3_multi_surgery-*" --surgery
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ntps.eval.stats import auc_ci, bootstrap_ci, paired_diff_ci

DETECTORS = ["accel", "free_energy", "free_energy_onset", "ricci_mean", "ricci_min"]


def load(pattern: str):
    recs = []
    for d in sorted(glob.glob(pattern)):
        f = Path(d) / "per_episode.jsonl"
        if f.exists():
            recs += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return recs


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def report_detect(recs, baseline: str, pos_kind: str = "collision", neg_kind: str = "pendulum"):
    C = [r for r in recs if r["kind"] == pos_kind]
    P = [r for r in recs if r["kind"] == neg_kind]
    dets = [k[:-len(".recall")] for k in C[0]["m"] if k.endswith(".recall")]
    print(f"N_{pos_kind}={len(C)}  N_{neg_kind}_control={len(P)}  事件数/回合均值={np.mean([r['n_true'] for r in C]):.2f}")
    print(f"{'检测器':<18}{'召回@K (95%CI)':<26}{'与基线配对差 (95%CI)':<30}{'帧AUC':<8}{'回合AUC 有事件vs对照 (95%CI)'}")
    base = np.array([r["m"][f"{baseline}.recall"] for r in C])
    for d in dets:
        rec = np.array([r["m"][f"{d}.recall"] for r in C])
        diff = "—" if d == baseline else fmt(paired_diff_ci(rec, base))
        fa = np.nanmean([r["m"].get(f"{d}.frame_auc", np.nan) for r in C]) if any(f"{d}.frame_auc" in r["m"] for r in C) else float("nan")
        a = fmt(auc_ci([r["m"][f"{d}.peak_stat"] for r in C], [r["m"][f"{d}.peak_stat"] for r in P])) if P else "n/a"
        print(f"{d:<18}{fmt(bootstrap_ci(rec)):<26}{diff:<30}{fa:<8.3f}{a}")


def report_surgery(recs):
    C = [r for r in recs if r["kind"] == "collision"]
    P = [r for r in recs if r["kind"] == "pendulum"]
    print(f"N_collision={len(C)}  N_pendulum_control={len(P)}")
    print(f"{'迭代':<6}{'规则':<8}{'精确率 (95%CI)':<26}{'召回率 (95%CI)':<26}{'F1':<8}{'单摆误报事件/回合'}")
    keys = sorted({k.rsplit('.', 1)[0] for r in C for k in r["m"] if k.endswith(".tp")},
                  key=lambda s: (int(s.split('.')[0][5:]), s.split('.')[1]))
    out = {}
    for k in keys:
        tp = np.array([r["m"][k + ".tp"] for r in C], float)
        ne = np.array([r["m"][k + ".n_est"] for r in C], float)
        nt = np.array([r["n_true"] for r in C], float)
        # 微平均：对回合做 bootstrap
        def micro(num, den):
            return lambda idx: num[idx].sum() / max(den[idx].sum(), 1e-9)
        rng_idx = np.arange(len(C))
        def ci(num, den):
            rng = np.random.default_rng(0)
            f = micro(num, den)
            b = [f(rng.integers(0, len(C), len(C))) for _ in range(3000)]
            return f(rng_idx), np.quantile(b, 0.025), np.quantile(b, 0.975)
        pr, rc = ci(tp, ne), ci(tp, nt)
        f1 = 2 * pr[0] * rc[0] / max(pr[0] + rc[0], 1e-9)
        fp = np.mean([r["m"][k + ".n_est"] for r in P]) if P else float("nan")
        n, rule = k.split(".")
        print(f"{n[5:]:<6}{rule:<8}{fmt(pr):<26}{fmt(rc):<26}{f1:<8.3f}{fp:.2f}")
        out[k] = {"precision": pr[0], "recall": rc[0], "f1": f1, "pendulum_fp": fp}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--baseline", default="accel")
    ap.add_argument("--surgery", action="store_true")
    ap.add_argument("--pos-kind", default="collision")
    ap.add_argument("--neg-kind", default="pendulum")
    a = ap.parse_args()
    recs = load(a.pattern)
    if not recs:
        raise SystemExit("未找到 per_episode.jsonl")
    report_surgery(recs) if a.surgery else report_detect(recs, a.baseline, a.pos_kind, a.neg_kind)


if __name__ == "__main__":
    main()

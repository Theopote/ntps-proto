from __future__ import annotations

import argparse
from dataclasses import fields

import yaml

from ntps.envs import CONFIGS


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", type=str, default=None, help="YAML 配置（命令行参数优先）")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--noise", type=float, default=None, help="帧高斯噪声标准差 (0-1)")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--out", type=str, default="runs")
    return p


def resolve(args, defaults: dict) -> dict:
    cfg = dict(defaults)
    if args.config:
        cfg.update(yaml.safe_load(open(args.config)) or {})
    for k in ("episodes", "seed", "resolution", "noise"):
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
    return cfg


def env_config(env_name: str, cfg: dict):
    cls = CONFIGS[env_name]
    allowed = {f.name for f in fields(cls)}
    kw = {k: v for k, v in cfg.get(env_name, {}).items() if k in allowed}
    kw["resolution"] = cfg["resolution"]
    kw["noise_std"] = cfg["noise"]
    return cls(**kw)

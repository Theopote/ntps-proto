from ntps.envs.base import Environment
from ntps.envs.physics2d import DiscCollisionConfig, DiscCollisionEnv
from ntps.envs.pendulum import PendulumConfig, PendulumEnv

REGISTRY = {"disc_collision": DiscCollisionEnv, "pendulum": PendulumEnv}
CONFIGS = {"disc_collision": DiscCollisionConfig, "pendulum": PendulumConfig}

__all__ = ["Environment", "DiscCollisionConfig", "DiscCollisionEnv",
           "PendulumConfig", "PendulumEnv", "REGISTRY", "CONFIGS"]

from ntps.envs.base import Environment
from ntps.envs.physics2d import DiscCollisionConfig, DiscCollisionEnv
from ntps.envs.pendulum import PendulumConfig, PendulumEnv
from ntps.envs.softscatter import SoftScatterConfig, SoftScatterEnv, pair_force, radial_force

REGISTRY = {"disc_collision": DiscCollisionEnv, "pendulum": PendulumEnv, "soft_scatter": SoftScatterEnv}
CONFIGS = {"disc_collision": DiscCollisionConfig, "pendulum": PendulumConfig, "soft_scatter": SoftScatterConfig}

__all__ = ["Environment", "DiscCollisionConfig", "DiscCollisionEnv",
           "PendulumConfig", "PendulumEnv", "SoftScatterConfig", "SoftScatterEnv", "REGISTRY", "CONFIGS"]

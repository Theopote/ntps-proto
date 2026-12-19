from ntps.envs.base import Environment
from ntps.envs.physics2d import DiscCollisionConfig, DiscCollisionEnv
from ntps.envs.pendulum import PendulumConfig, PendulumEnv
from ntps.envs.hidden_source import HiddenSourceConfig, HiddenSourceEnv
from ntps.envs.softscatter import SoftScatterConfig, SoftScatterEnv, pair_force, radial_force

REGISTRY = {"disc_collision": DiscCollisionEnv, "pendulum": PendulumEnv, "soft_scatter": SoftScatterEnv, "hidden_source": HiddenSourceEnv}
CONFIGS = {"disc_collision": DiscCollisionConfig, "pendulum": PendulumConfig, "soft_scatter": SoftScatterConfig, "hidden_source": HiddenSourceConfig}

__all__ = ["Environment", "DiscCollisionConfig", "DiscCollisionEnv", "PendulumConfig", "PendulumEnv",
           "SoftScatterConfig", "SoftScatterEnv", "pair_force", "radial_force",
           "HiddenSourceConfig", "HiddenSourceEnv", "REGISTRY", "CONFIGS"]

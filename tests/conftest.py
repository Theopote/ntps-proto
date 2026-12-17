import pytest
from ntps.envs import DiscCollisionEnv, PendulumEnv
from ntps.perception import ColorChannelSegmenter, extract_trajectories


@pytest.fixture(scope="session")
def seg():
    return ColorChannelSegmenter()


@pytest.fixture(scope="session")
def pendulum_trajs(seg):
    env, out = PendulumEnv(), []
    for s in range(8):
        ep = env.rollout(100 + s)
        out.append(extract_trajectories(ep.frames, ep.dt, seg))
    return out, ep.truth


@pytest.fixture(scope="session")
def collision_trajs(seg):
    env, out = DiscCollisionEnv(), []
    for s in range(30):
        ep = env.rollout(200 + s)
        out.append(extract_trajectories(ep.frames, ep.dt, seg))
    return out, ep.truth

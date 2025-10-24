from src.cluster_env import ClusterEnv
from src.utils import load_yaml

def test_env_step():
    env = ClusterEnv(load_yaml("configs/env_small.yml"))
    obs = env.reset()
    for _ in range(5):
        obs, r, done, info = env.step(0)
    assert len(obs) == env.N*2 + 3

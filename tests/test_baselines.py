from src.cluster_env import ClusterEnv
from src.utils import load_yaml
from src.baselines import choose_binpack, choose_spread, choose_least_loaded, choose_cost_aware

def test_baselines_run():
    env = ClusterEnv(load_yaml("configs/env_small.yml"))
    env.reset()
    for fn in [choose_binpack, choose_spread, choose_least_loaded, choose_cost_aware]:
        a = fn(env)
        assert (a is None) or (0 <= a < env.N)

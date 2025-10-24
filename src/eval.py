from __future__ import annotations
import argparse, json, os, glob
import numpy as np
from src.utils import load_yaml, set_seed
from src.cluster_env import ClusterEnv
from src.baselines import choose_binpack, choose_spread, choose_least_loaded, choose_cost_aware
from src.ppo import PPO

def run_policy(env, policy_fn, episodes=5):
    stats = []
    for _ in range(episodes):
        obs = env.reset()
        ep = dict(reward=0.0, slo=0, energy=0.0, cost=0.0, steps=0)
        done = False
        while not done:
            a = policy_fn(env)
            obs, r, done, info = env.step(a)
            ep["reward"] += r; ep["slo"] += info["slo_viol"]; ep["energy"] += info["energy"]; ep["cost"] += info["cost"]; ep["steps"] += 1
        stats.append(ep)
    return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--episodes", type=int, default=10)
    args = ap.parse_args()

    with open(os.path.join(args.run_dir, "cfg.json")) as f:
        cfg = json.load(f)
    env_cfg = load_yaml(cfg["env_config"])
    env = ClusterEnv(env_cfg)

    # Rebuild agent with same dims (weights are in-memory only in this simple example)
    agent = PPO(len(env._obs()), env.N, cfg)

    # define agent policy: greedy on current policy distribution
    def ppo_greedy(env):
        obs = env._obs()
        mask = env.action_mask()
        p = agent._policy(obs, mask)
        return int(np.argmax(p))

    res = {
        "PPO": run_policy(env, ppo_greedy, episodes=args.episodes),
        "Binpack": run_policy(env, choose_binpack, episodes=args.episodes),
        "Spread": run_policy(env, choose_spread, episodes=args.episodes),
        "LeastLoaded": run_policy(env, choose_least_loaded, episodes=args.episodes),
        "CostAware": run_policy(env, choose_cost_aware, episodes=args.episodes),
    }
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()

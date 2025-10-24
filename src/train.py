from __future__ import annotations
import argparse, os, json
import numpy as np
from src.utils import load_yaml, ensure_dir, set_seed, timestamp
from src.cluster_env import ClusterEnv
from src.ppo import PPO

def rollout(env, agent, steps, gamma):
    obs_buf, act_buf, logp_buf, ret_buf, val_buf, adv_buf, done_buf, mask_buf = [], [], [], [], [], [], [], []
    obs = env.reset()
    ep_rewards = 0.0
    rewards, values, dones = [], [], []
    for t in range(steps):
        mask = env.action_mask()
        a, logp, v = agent.act(obs, mask)
        next_obs, r, done, info = env.step(a)
        obs_buf.append(obs); act_buf.append(a); logp_buf.append(logp); val_buf.append(v); done_buf.append(done); mask_buf.append(mask)
        rewards.append(r); values.append(v); ep_rewards += r
        obs = next_obs
        if done:
            obs = env.reset()
    # compute returns/advantages (bootstrap V=0 at trajectory end for simplicity)
    values = np.array(values + [0.0])
    rewards = np.array(rewards)
    dones = np.array([1.0 if d else 0.0 for d in done_buf])
    adv = agent._advantage(rewards, values, dones)
    ret = adv + values[:-1]
    for i in range(len(rewards)):
        ret_buf.append(ret[i]); adv_buf.append(adv[i])
    return obs_buf, act_buf, logp_buf, ret_buf, val_buf, adv_buf, mask_buf, ep_rewards

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/ppo_medium.yml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    env_cfg = load_yaml(cfg["env_config"])
    set_seed(cfg.get("seed", 0))

    env = ClusterEnv(env_cfg)
    obs_dim = len(env._obs())
    act_dim = env.N
    agent = PPO(obs_dim, act_dim, cfg)
    run_dir = os.path.join("runs", f"ppo_{timestamp()}")
    ensure_dir(run_dir)
    with open(os.path.join(run_dir, "cfg.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    total = cfg["total_steps"]
    rollout_steps = cfg["rollout_steps"]
    iters = total // rollout_steps
    reward_hist = []
    for it in range(iters):
        O,A,LP,R,V,ADV,M,ep_r = rollout(env, agent, rollout_steps, cfg["gamma"])
        agent.update(O,A,LP,R,V,ADV,M, iters=cfg["train_iters"], batch=cfg["minibatch_size"])
        reward_hist.append(ep_r / rollout_steps)
        print(f"[iter {it+1}/{iters}] avg_step_reward={reward_hist[-1]:.4f}")
    # save training curve
    with open(os.path.join(run_dir, "rewards.json"), "w") as f:
        json.dump(reward_hist, f)
    print("Saved:", run_dir)

if __name__ == "__main__":
    main()

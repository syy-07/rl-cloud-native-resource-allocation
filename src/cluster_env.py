from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field

@dataclass
class NodeSpec:
    name: str
    cpu: int
    mem: int
    energy_watts_idle: float
    energy_watts_max: float
    cost_per_hour: float

@dataclass
class Pod:
    cpu: int
    mem: int
    ttl: int  # steps to finish
    deadline: int  # SLO deadline in steps
    age: int = 0

@dataclass
class ClusterState:
    nodes: list[NodeSpec]
    alloc_cpu: np.ndarray
    alloc_mem: np.ndarray
    running: list[list[Pod]]
    queue: list[Pod]
    t: int = 0

class ClusterEnv:
    """A minimal K8s-like simulator for scheduling pods onto nodes."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.horizon = cfg.get("horizon", 400)
        nodes_cfg = cfg["cluster"]["nodes"]
        self.nodes = [NodeSpec(**n) for n in nodes_cfg]
        self.N = len(self.nodes)
        self.arrival_rate = cfg["workload"]["arrival_rate"]
        self.cpu_mean = cfg["workload"]["cpu_demand_mean"]
        self.mem_mean = cfg["workload"]["mem_demand_mean"]
        self.deadline_steps = cfg["workload"]["slo_deadline_steps"]
        rwd = cfg["reward"]
        self.w_slo, self.w_util, self.w_energy, self.w_cost = rwd["w_slo"], rwd["w_util"], rwd["w_energy"], rwd["w_cost"]
        self.reset()

    def reset(self):
        self.state = ClusterState(
            nodes=self.nodes,
            alloc_cpu=np.zeros(self.N, dtype=float),
            alloc_mem=np.zeros(self.N, dtype=float),
            running=[[] for _ in range(self.N)],
            queue=[],
            t=0
        )
        return self._obs()

    def _obs(self):
        # Observation: per-node utilization + next pod demand (or zeros)
        util_cpu = self.state.alloc_cpu / np.array([n.cpu for n in self.nodes])
        util_mem = self.state.alloc_mem / np.array([n.mem for n in self.nodes])
        next_pod = self.state.queue[0] if self.state.queue else Pod(0,0,0,0)
        return np.concatenate([util_cpu, util_mem, np.array([next_pod.cpu, next_pod.mem, next_pod.deadline])])

    def _costs(self):
        # Energy ~ linear with utilization; cost per hour -> per step assume 1 step = 1 second for demo
        util = self.state.alloc_cpu / np.array([n.cpu for n in self.nodes])
        watts = np.array([n.energy_watts_idle for n in self.nodes]) + util * (np.array([n.energy_watts_max for n in self.nodes]) - np.array([n.energy_watts_idle for n in self.nodes]))
        energy = watts.sum() * (1.0/3600.0)  # Wh per step (1s)
        cost = np.array([n.cost_per_hour for n in self.nodes]).sum() / 3600.0
        avg_util = util.mean()
        return energy, cost, avg_util

    def _step_running(self):
        completed = 0
        slo_viol = 0
        for i in range(self.N):
            still = []
            for p in self.state.running[i]:
                p.ttl -= 1
                p.age += 1
                if p.ttl <= 0:
                    self.state.alloc_cpu[i] -= p.cpu
                    self.state.alloc_mem[i] -= p.mem
                    completed += 1
                else:
                    still.append(p)
                    if p.age > p.deadline:
                        slo_viol += 1
            self.state.running[i] = still
        return completed, slo_viol

    def _arrivals(self):
        # Poisson arrivals
        lam = self.arrival_rate
        k = np.random.poisson(lam)
        for _ in range(k):
            cpu = max(1, int(np.random.exponential(self.cpu_mean)))
            mem = max(1, int(np.random.exponential(self.mem_mean)))
            ttl = max(1, int(np.random.exponential(8)))
            pod = Pod(cpu=cpu, mem=mem, ttl=ttl, deadline=self.deadline_steps)
            self.state.queue.append(pod)

    def action_mask(self):
        # which nodes can fit the next pod (or all False if no pod)
        if not self.state.queue:
            return np.ones(self.N, dtype=bool)
        p = self.state.queue[0]
        can = []
        for i, n in enumerate(self.nodes):
            can_cpu = self.state.alloc_cpu[i] + p.cpu <= n.cpu
            can_mem = self.state.alloc_mem[i] + p.mem <= n.mem
            can.append(can_cpu and can_mem)
        return np.array(can, dtype=bool)

    def step(self, action: int | None):
        # 1) arrivals
        self._arrivals()
        reward = 0.0
        info = {}
        # 2) schedule one pod if available
        if self.state.queue and action is not None:
            mask = self.action_mask()
            if not mask[action]:
                # invalid action -> penalty
                reward -= 1.0
            else:
                p = self.state.queue.pop(0)
                self.state.alloc_cpu[action] += p.cpu
                self.state.alloc_mem[action] += p.mem
                self.state.running[action].append(p)

        # 3) advance running
        completed, slo_viol = self._step_running()
        energy, cost, avg_util = self._costs()

        # Reward
        reward += self.w_slo * slo_viol + self.w_util * avg_util + self.w_energy * energy + self.w_cost * cost

        self.state.t += 1
        done = self.state.t >= self.horizon
        obs = self._obs()
        info.update(dict(completed=completed, slo_viol=slo_viol, energy=energy, cost=cost, util=avg_util))
        return obs, reward, done, info

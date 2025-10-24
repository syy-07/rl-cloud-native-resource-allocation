import numpy as np

def choose_binpack(env):
    mask = env.action_mask()
    if not env.state.queue:
        return None
    p = env.state.queue[0]
    util = env.state.alloc_cpu / np.array([n.cpu for n in env.nodes])
    # place on most utilized node that fits (binpack)
    util_masked = util.copy()
    util_masked[~mask] = -1e9
    return int(np.argmax(util_masked))

def choose_spread(env):
    mask = env.action_mask()
    util = env.state.alloc_cpu / np.array([n.cpu for n in env.nodes])
    util_masked = util.copy()
    util_masked[~mask] = 1e9
    return int(np.argmin(util_masked))

def choose_least_loaded(env):
    mask = env.action_mask()
    load = env.state.alloc_cpu + env.state.alloc_mem
    load[~mask] = 1e18
    return int(np.argmin(load))

def choose_cost_aware(env):
    mask = env.action_mask()
    costs = np.array([n.cost_per_hour for n in env.nodes])
    costs[~mask] = 1e9
    return int(np.argmin(costs))

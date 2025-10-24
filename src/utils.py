from __future__ import annotations
import os, json, random, math, time
import numpy as np

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)

def moving_average(x, k=10):
    if len(x) == 0: return np.array([])
    k = max(1, k)
    s = np.cumsum(np.insert(x, 0, 0))
    return (s[k:] - s[:-k]) / float(k)

def masked_argmax(q, mask):
    q = np.array(q)
    mask = np.array(mask, dtype=bool)
    q[~mask] = -1e9
    return int(np.argmax(q))

def load_yaml(path):
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def timestamp():
    return time.strftime("%Y%m%d_%H%M%S")

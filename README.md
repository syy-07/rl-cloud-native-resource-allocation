# RL for Dynamic Resource Allocation in Cloud‑Native Distributed Systems

**Short description**: Reference implementation of a reinforcement learning (PPO) scheduler for cloud‑native clusters (Kubernetes‑style), with a simulator, baselines (heuristics), reproducible experiments, and evaluation tooling.

<p align="center">
<em>Train an RL agent to place pods on heterogeneous nodes under bursty demand, SLOs, and cost constraints.</em>
</p>

---

## Highlights
- **Custom Cluster Simulator**: CPU/memory, node heterogeneity, queueing, preemption, energy & cost models.
- **RL Agent (PPO)** with Generalized Advantage Estimation, entropy regularization, and masking for invalid actions.
- **Heuristic Baselines**: binpack, spread, least-loaded, cost‑aware.
- **Multi‑Objective Rewards**: SLO violations, utilization, energy, and dollar cost.
- **Reproducible**: Configs, seeds, and experiment registry.
- **CI Ready**: Pytest, lint, type checks.
- **Containers & Helm**: Dockerfile and example Helm chart for sim service.

## Quick Start
```bash
# 1) Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) Train PPO
python src/train.py --config configs/ppo_medium.yml

# 3) Evaluate against baselines
python src/eval.py --run_dir runs/ppo_medium_001

# 4) Plot results
python src/plot.py --run_dir runs/ppo_medium_001
```

## Repo Structure
```
.
├── configs/                 # YAML configs for env, training, eval
├── docs/                    # Design docs & research notes
├── examples/                # Minimal scripts & notebooks
├── helm/                    # Demo Helm chart (sim as a service)
├── src/                     # Core source (env, agent, baselines, utils)
├── tests/                   # Pytests for key modules
├── scripts/                 # Convenience shell scripts
├── .github/workflows/       # CI pipeline
├── runs/                    # Saved runs (metadata, logs)
└── LICENSE, CITATION.cff, CONTRIBUTING.md, SECURITY.md
```

## Citation
See [`CITATION.cff`](CITATION.cff).

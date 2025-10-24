from __future__ import annotations
import argparse, json, os
import matplotlib.pyplot as plt
from src.utils import moving_average

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True)
    args = ap.parse_args()
    with open(os.path.join(args.run_dir, "rewards.json")) as f:
        y = json.load(f)
    x = list(range(len(y)))
    ym = moving_average(y, 10)
    plt.figure()
    plt.plot(x, y, label="reward/step")
    if len(ym) > 0:
        plt.plot(range(len(ym)), ym, label="moving avg (k=10)")
    plt.xlabel("iteration")
    plt.ylabel("avg reward per step")
    plt.legend()
    out = os.path.join(args.run_dir, "training_curve.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("Saved", out)

if __name__ == "__main__":
    main()

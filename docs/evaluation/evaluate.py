"""Collect the results of experiments/compare.py into docs/src/data/results.json.

    python experiments/compare.py train --agent ppo
    python experiments/compare.py train --agent dqn
    python experiments/compare.py test
    python docs/evaluation/evaluate.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "experiments" / "results"
OUT = ROOT / "docs" / "src" / "data" / "results.json"


def rounded(values, digits=2):
    return [round(float(v), digits) for v in values]


result = {"training": {}, "test": {}}
rewards, accuracies = [], []
for name in ("ppo", "dqn"):
    log = json.loads((IN / f"train_{name}.json").read_text())
    acc = [e["val_acc"] for e in log]
    reward = [e["reward"] for e in log]
    rewards += reward
    accuracies += acc
    result["training"][name] = {
        "accuracy": rounded(acc), "reward": rounded(reward, 3),
        "peak_lr": [float(f"{max(e['learning_rate']):.3g}") for e in log],
        "first15": round(float(np.mean(acc[:15])), 1), "last15": round(float(np.mean(acc[-15:])), 1),
    }

rewards, accuracies = np.array(rewards), np.array(accuracies)
good, failed = accuracies >= 70, accuracies < 15
result["reward"] = {
    "good_runs": int(good.sum()), "good_mean": round(float(rewards[good].mean()), 2),
    "failed_runs": int(failed.sum()), "failed_mean": round(float(rewards[failed].mean()), 2),
}

for name in ("constant", "steplr", "cosine", "plateau", "random", "dqn", "ppo"):
    runs = json.loads((IN / "test" / f"{name}.json").read_text())
    acc = np.array([r["test_acc"] for r in runs])
    result["test"][name] = {
        "accuracy": rounded(acc), "mean": round(float(acc.mean()), 2), "std": round(float(acc.std(ddof=1)), 2),
        "learning_rate": [[float(f"{v:.3g}") for v in r["learning_rate"]] for r in runs],
        "epochs": round(float(np.mean([len(r["learning_rate"]) for r in runs])), 1),
        "best_val": round(float(np.mean([max(r["val_acc"]) for r in runs])), 2),
        "reward": rounded([sum(r["reward"]) for r in runs]) if runs[0].get("reward") else None,
    }

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
print(json.dumps(result["reward"]))
for name, row in result["test"].items():
    print(f"{name:9} {row['mean']:6.2f} ± {row['std']:.2f}  best val {row['best_val']:.2f}  epochs {row['epochs']}")

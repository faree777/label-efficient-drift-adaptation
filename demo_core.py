"""Keeping an intrusion classifier alive under drift on a fixed label budget.

Every strategy is run live by experiment.run_strategy.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import demo_kit
import experiment as ex

TITLE = "When the measurement decides the answer"

INTRO = """A deployed intrusion classifier decays because the attacker adapts.
You can buy the detection back with fresh labels, but labels cost analyst time,
so the real question is which **retraining policy** gets the most out of a
fixed budget.

**Run it, then change the budget.** Watch the ranking flip depending on whether
you score by raw F1 or by F1 gained per label spent."""

NOTE = """The published run uses a 120-tree forest and 3000 flows per
period. Fewer trees and fewer flows run faster here and leave the ranking
intact — turn them up to reproduce the figures exactly."""

STRATS = ["static", "periodic", "drift", "uncertainty"]
LABELS = {
    "static": "never retrain",
    "periodic": "retrain every period, spend the whole budget",
    "drift": "retrain only when PSI fires, bank the saved budget",
    "uncertainty": "PSI trigger + label the least-confident flows",
}

EXPLAIN = r"""**What the experiment does.** It simulates periods of network
traffic in which the attacker steadily adapts, then runs four retraining
policies over the same traffic on the same label budget and scores what each
one caught.

**The left panel** is one line per policy: detection quality (F1), period by
period, as drift grows. `static` is the control — never retrained — so you are
watching a deployed model decay in real time.

**The right panel** is the same four runs as cost against benefit: labels spent
on the x-axis, mean F1 on the y-axis. Up and to the left is more detection per
unit of analyst time.

**In the table**, the last column is the one that matters: F1 gained per
thousand labels, against the static baseline.

**What to try.** At a large budget `periodic` wins on raw F1. Drop the budget
to 100 and look again — the ranking flips, because the drift-triggered policies
stop spending labels on periods where nothing changed. **Same run, same
numbers, opposite conclusion. That is the project's finding.**"""

CONTROLS = [
    {"id": "budget", "label": "Label budget per period", "type": "slider",
     "min": 50, "max": 1500, "step": 50, "value": 300},
    {"id": "periods", "label": "Periods to simulate", "type": "slider",
     "min": 4, "max": 14, "step": 1, "value": 6},
    {"id": "n_per", "label": "Flows per period", "type": "slider",
     "min": 600, "max": 3000, "step": 200, "value": 800},
    {"id": "psi", "label": "PSI drift threshold", "type": "slider",
     "min": 0.02, "max": 0.40, "step": 0.01, "value": 0.12},
    {"id": "seed", "label": "Random seed", "type": "slider",
     "min": 0, "max": 50, "step": 1, "value": 7},
    {"id": "trees", "label": "Forest size (published run: 120)",
     "type": "slider", "min": 20, "max": 120, "step": 20, "value": 40},
]

ACTIONS = [{"id": "run", "label": "Run all four strategies", "primary": True}]


def _smaller_forest(k):
    """The experiment's own classifier with a shrunk ensemble.

    Pyodide is single-threaded, so the published 120-tree forest refitted once
    per period is slow in a browser. The size is a control rather than a quiet
    edit, and n_jobs is dropped because there are no worker threads to use.
    """
    from sklearn.ensemble import RandomForestClassifier

    def fit(X, y):
        return RandomForestClassifier(n_estimators=int(k), max_depth=12,
                                      random_state=0).fit(X, y)
    return fit


def run(budget, periods, n_per, psi, seed, trees=120):
    plt.close("all")
    budget, periods = int(budget), int(periods)
    n_per, seed = int(n_per), int(seed)

    original_fit = ex.fit
    ex.fit = _smaller_forest(trees)
    try:
        rows = [ex.run_strategy(s, 0 if s == "static" else budget,
                                n_periods=periods, n_per=n_per,
                                psi_thresh=psi, seed=seed) for s in STRATS]
    finally:
        ex.fit = original_fit

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    xs = range(1, periods + 1)
    for r in rows:
        ax[0].plot(xs, r["f1_trace"], marker="o", lw=1.8, label=r["strategy"])
    ax[0].set_xlabel("period (drift grows with t)")
    ax[0].set_ylabel("F1 on that period's traffic")
    ax[0].set_title("Detection quality as the attacker adapts")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)

    used = [r["labels_used"] for r in rows]
    f1s = [r["mean_f1"] for r in rows]
    ax[1].scatter(used, f1s, s=80, zorder=3)
    ax[1].set_xlabel("labels spent over the whole run")
    ax[1].set_ylabel("mean F1")
    ax[1].set_title("What each label bought")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    # drift and uncertainty often spend exactly the same budget, so the two
    # labels land on the same point unless they are placed around each other
    demo_kit.label_points(ax[1], used, f1s, [r["strategy"] for r in rows])

    base = rows[0]
    md = ["| strategy | what it does | mean F1 | final F1 | labels | retrains "
          "| F1 per 1k labels |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        gain = r["mean_f1"] - base["mean_f1"]
        per_k = ("—" if r["labels_used"] == 0
                 else f"{1000 * gain / r['labels_used']:+.4f}")
        md.append(f"| **{r['strategy']}** | {LABELS[r['strategy']]} | "
                  f"{r['mean_f1']:.4f} | {r['final_f1']:.4f} | "
                  f"{r['labels_used']:,} | {r['retrains']} | {per_k} |")

    best_f1 = max(rows, key=lambda r: r["mean_f1"])
    eff = [r for r in rows if r["labels_used"] > 0]
    best_eff = max(eff, key=lambda r: (r["mean_f1"] - base["mean_f1"])
                   / r["labels_used"])
    if best_f1["strategy"] != best_eff["strategy"]:
        md.append(f"\n**The measurement decides the answer.** By mean F1 the "
                  f"winner is **{best_f1['strategy']}**; by F1 gained per "
                  f"label it is **{best_eff['strategy']}**. Same run, same "
                  f"numbers, different conclusion — which is the whole "
                  f"point of this project.")
    else:
        md.append(f"\nAt this budget **{best_f1['strategy']}** wins on both "
                  f"measurements. Try a smaller budget: the two rankings come "
                  f"apart when labels are scarce.")
    return "\n".join(md), fig


def call(action, v):
    return run(v["budget"], v["periods"], v["n_per"], v["psi"], v["seed"],
               v["trees"])

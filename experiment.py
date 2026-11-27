"""
Label-Efficient Drift Adaptation for Network Intrusion Detection

THE PROBLEM
-----------
An intrusion detector trained today degrades tomorrow: traffic mix changes,
services are added, attackers adapt. This is CONCEPT DRIFT, and the standard
answer -- "retrain periodically" -- ignores the real constraint, which is not
compute but LABELS. Labelling network flows requires a security analyst.

THE QUESTION
------------
Given a fixed analyst budget of L labels per period, what is the best way to
spend them? This experiment compares:

  1. static        -- never retrain (the deployed baseline)
  2. periodic      -- retrain every period on random labelled samples
  3. drift-triggered -- retrain ONLY when drift is detected, spending the saved
                        budget on larger samples when it does fire
  4. uncertainty   -- drift-triggered + label the samples the model is least
                      sure about (active learning)

CONTRIBUTION
------------
The comparison is on a LABEL budget axis, not an accuracy-vs-time axis, which is
what an SOC actually optimises. It also measures the drift detector's own cost:
false triggers waste the budget they were meant to save.

Runtime ~50 s, CPU, no download.
"""

import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(21)
OUT = os.path.dirname(os.path.abspath(__file__))
FEATS = ["duration", "src_bytes", "dst_bytes", "pkt_rate", "n_conn",
         "err_rate", "srv_div", "entropy"]


# ---------------------------------------------------------------------------
# Synthetic network flows. Attack families drift over time: their feature
# signature moves (attacker adaptation) and the mix changes (new campaigns).
# ---------------------------------------------------------------------------
def make_period(n, t, drift_rate=1.0, rng=None):
    RNG = rng if rng is not None else globals()['RNG']
    """t = period index. Larger t = more drift from the training distribution."""
    shift = drift_rate * t

    n_atk = int(n * (0.22 + 0.02 * np.sin(t)))
    n_ben = n - n_atk

    ben = np.column_stack([
        RNG.lognormal(1.0, 0.8, n_ben),
        RNG.lognormal(5.5, 1.0, n_ben),
        RNG.lognormal(5.0, 1.2, n_ben),
        RNG.normal(20, 6, n_ben),
        RNG.poisson(4, n_ben),
        RNG.beta(1, 20, n_ben),
        RNG.poisson(3, n_ben),
        RNG.normal(3.2, 0.5, n_ben),
    ])
    # benign traffic also drifts slowly (new services)
    ben[:, 3] += 1.2 * shift
    ben[:, 6] += 0.35 * shift

    atk = np.column_stack([
        RNG.lognormal(0.2, 0.6, n_atk),
        RNG.lognormal(3.2, 0.9, n_atk),
        RNG.lognormal(2.0, 1.0, n_atk),
        RNG.normal(70, 14, n_atk),
        RNG.poisson(26, n_atk),
        RNG.beta(5, 3, n_atk),
        RNG.poisson(13, n_atk),
        RNG.normal(5.1, 0.7, n_atk),
    ])
    # ATTACKER ADAPTATION: signatures migrate toward benign ranges
    atk[:, 3] -= 7.0 * shift
    atk[:, 4] = np.maximum(atk[:, 4] - 3.2 * shift, 0)
    atk[:, 7] -= 0.30 * shift
    atk[:, 5] = np.clip(atk[:, 5] - 0.07 * shift, 0, 1)

    X = np.vstack([ben, atk])
    y = np.r_[np.zeros(n_ben), np.ones(n_atk)]
    idx = RNG.permutation(len(y))
    return X[idx], y[idx].astype(int)


def f1(y, p):
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    if tp == 0:
        return 0.0
    pr, rc = tp / (tp + fp), tp / (tp + fn)
    return float(2 * pr * rc / (pr + rc))


# ---------------------------------------------------------------------------
# Drift detection on UNLABELLED data: population stability index
# ---------------------------------------------------------------------------
def psi(ref, cur, bins=10):
    out = 0.0
    for j in range(ref.shape[1]):
        q = np.quantile(ref[:, j], np.linspace(0, 1, bins + 1))
        q[0], q[-1] = -np.inf, np.inf
        a = np.histogram(ref[:, j], bins=q)[0] / len(ref)
        b = np.histogram(cur[:, j], bins=q)[0] / len(cur)
        a, b = np.maximum(a, 1e-6), np.maximum(b, 1e-6)
        out += float(np.sum((b - a) * np.log(b / a)))
    return out / ref.shape[1]


def fit(X, y):
    return RandomForestClassifier(n_estimators=120, max_depth=12,
                                  random_state=0, n_jobs=-1).fit(X, y)


def calibrate_psi(n_per=3000, reps=12, seed=99):
    """
    Calibrate the drift threshold from NO-DRIFT runs instead of hand-setting it.
    Two samples from the same distribution still give PSI > 0 by chance; the
    95th percentile of that null distribution is the smallest value that is
    evidence of drift rather than sampling noise.
    """
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        a, _ = make_period(n_per, 0, rng=rng)
        b, _ = make_period(n_per, 0, rng=rng)
        vals.append(psi(a, b))
    return float(np.percentile(vals, 95)), vals


def run_strategy(strategy, budget, n_periods=10, n_per=3000, psi_thresh=0.12,
                 seed=None):
    RNG = np.random.default_rng(seed) if seed is not None else globals()['RNG']
    def make_period(n, t, drift_rate=1.0):
        return globals()['make_period'](n, t, drift_rate, RNG)
    X0, y0 = make_period(n_per, 0)
    model = fit(X0, y0)
    ref = X0.copy()
    pool_X, pool_y = X0.copy(), y0.copy()

    labels_used = 0
    retrains = 0
    scores = []
    saved = 0

    for t in range(1, n_periods + 1):
        Xt, yt = make_period(n_per, t)
        scores.append(f1(yt, model.predict(Xt)))

        if strategy == "static":
            continue

        do_retrain = True
        spend = budget
        if strategy in ("drift", "uncertainty"):
            d = psi(ref, Xt)
            do_retrain = d > psi_thresh
            if not do_retrain:
                saved += budget
                continue
            spend = min(budget + saved, budget * 3)   # reinvest saved budget
            saved = 0

        if strategy == "uncertainty":
            p = model.predict_proba(Xt)[:, 1]
            unc = np.abs(p - 0.5)
            sel = np.argsort(unc)[:spend]             # least-confident flows
        else:
            sel = RNG.choice(len(yt), min(spend, len(yt)), replace=False)

        labels_used += len(sel)
        retrains += 1
        pool_X = np.vstack([pool_X, Xt[sel]])
        pool_y = np.r_[pool_y, yt[sel]]
        keep = min(len(pool_y), 12000)
        ii = RNG.choice(len(pool_y), keep, replace=False)
        pool_X, pool_y = pool_X[ii], pool_y[ii]
        model = fit(pool_X, pool_y)
        ref = Xt.copy()

    return {"strategy": strategy, "budget": budget,
            "mean_f1": float(np.mean(scores)), "final_f1": float(scores[-1]),
            "labels_used": labels_used, "retrains": retrains,
            "f1_trace": scores}


def main():
    print("=" * 78)
    print("Label-Efficient Drift Adaptation for Network Intrusion Detection")
    print("=" * 78)

    print("\n[1/3] Quantifying the drift problem (static model) ...")
    st = run_strategy("static", 0)
    print("      period :  " + "".join("{:>7d}".format(i) for i in range(1, 11)))
    print("      F1     :  " + "".join("{:>7.3f}".format(v) for v in st["f1_trace"]))
    print(f"\n      F1 falls {st['f1_trace'][0]:.3f} -> {st['f1_trace'][-1]:.3f} "
          f"({(1-st['f1_trace'][-1]/max(st['f1_trace'][0],1e-9))*100:.1f}% degradation)")

    print("")
    print("[1b] Calibrating the drift threshold from NO-DRIFT runs ...")
    psi_t, null_vals = calibrate_psi()
    print("      PSI null distribution: median {:.4f}, max {:.4f}".format(
        float(np.median(null_vals)), float(np.max(null_vals))))
    print("      calibrated threshold (95th pct of null) = {:.4f}".format(psi_t))
    print("      (previously hand-set to 0.12)")
    print("\n[2/3] Strategies across analyst label budgets ...")
    budgets = [50, 100, 200, 400]
    SEEDS = [11, 22, 33, 44, 55]
    rows = []
    print("      averaged over {} seeds; +/- is a 95% confidence interval".format(len(SEEDS)))
    print("      {:>12} {:>8} {:>22} {:>10} {:>10}".format("strategy", "budget", "mean F1 (95% CI)", "labels", "retrains"))
    for b in budgets:
        for stg in ["periodic", "drift", "uncertainty"]:
            reps = [run_strategy(stg, b, psi_thresh=psi_t, seed=sd) for sd in SEEDS]
            vals = [r["mean_f1"] for r in reps]
            m = float(np.mean(vals))
            ci = float(1.96 * np.std(vals, ddof=1) / np.sqrt(len(SEEDS)))
            agg = dict(reps[0])
            agg.update({"mean_f1": m, "ci95": ci,
                        "labels_used": int(np.mean([r["labels_used"] for r in reps])),
                        "retrains": float(np.mean([r["retrains"] for r in reps])),
                        "final_f1": float(np.mean([r["final_f1"] for r in reps])),
                        "f1_trace": list(np.mean([r["f1_trace"] for r in reps], axis=0))})
            rows.append(agg)
            print("      {:>12} {:>8} {:>15.4f} +/-{:.4f} {:>10} {:>10.1f}".format(stg, b, m, ci, agg["labels_used"], agg["retrains"]))
    st_reps = [run_strategy("static", 0, seed=sd) for sd in SEEDS]
    st = dict(st_reps[0])
    st.update({"mean_f1": float(np.mean([r["mean_f1"] for r in st_reps])),
               "f1_trace": list(np.mean([r["f1_trace"] for r in st_reps], axis=0))})
    rows.append(st)

    print("\n[3/3] Label efficiency: F1 gained per 100 labels spent ...")
    print("      {:>12} {:>9} {:>18}".format("strategy", "budget", "F1 per 100 labels"))
    for r in rows:
        if r["labels_used"] == 0:
            continue
        gain = (r["mean_f1"] - st["mean_f1"]) / (r["labels_used"] / 100.0)
        r["f1_per_100_labels"] = float(gain)
        print("      {:>12} {:>9} {:>18.5f}".format(
            r["strategy"], r["budget"], gain))

    best = max((r for r in rows if r["labels_used"] > 0),
               key=lambda r: r["f1_per_100_labels"])
    print(f"\n      Most label-efficient: {best['strategy']} at budget "
          f"{best['budget']}  ({best['f1_per_100_labels']:.5f} F1 per 100 labels)")

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"static": st, "strategies": rows}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(range(1, 11), st["f1_trace"], marker="o", label="static")
    for s in ["periodic", "drift", "uncertainty"]:
        r = [x for x in rows if x["strategy"] == s and x["budget"] == 200][0]
        ax[0].plot(range(1, 11), r["f1_trace"], marker="s", label=f"{s} (b=200)")
    ax[0].set_xlabel("period")
    ax[0].set_ylabel("F1 on attack class")
    ax[0].set_title("Detector decay under drift")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    for s in ["periodic", "drift", "uncertainty"]:
        rs = [x for x in rows if x["strategy"] == s]
        ax[1].plot([x["labels_used"] for x in rs], [x["mean_f1"] for x in rs],
                   marker="o", label=s)
    ax[1].set_xlabel("total analyst labels spent")
    ax[1].set_ylabel("mean F1")
    ax[1].set_title("Label efficiency")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_drift.png"), dpi=140)
    print("\nDone. Wrote results.json and figure_drift.png")


if __name__ == "__main__":
    main()

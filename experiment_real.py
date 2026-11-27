"""
Label-Efficient Drift Adaptation for IDS -- REAL DATA (KDD Cup 99)
and a direct test of NetGuard's critique of uncertainty sampling.

WHY THIS VERSION EXISTS
-----------------------
`experiment.py` uses a synthetic generator with a drift knob. Two objections:
  1. I built the drift.
  2. A literature check found NetGuard (2025), which argues uncertainty sampling
     is WEAK under class imbalance because "minority class samples are often
     misclassified with high confidence and thus not selected for labeling."
     My synthetic setup had a 22% attack rate -- nowhere near the regime where
     that critique bites.

This version uses real traffic and a real drift mechanism, and is designed
specifically to test whether NetGuard's objection holds here.

REAL DRIFT, NOT SIMULATED
-------------------------
KDD Cup 99 contains 23 attack families. Period 0 trains on a few of them; each
later period INTRODUCES NEW ATTACK FAMILIES the model has never seen. That is
genuine concept drift -- novel attack classes arriving over time, which is the
actual failure mode an SOC faces.

Severe natural imbalance is preserved (some families have <100 instances in
494,021 records), which is exactly the regime NetGuard says breaks uncertainty
sampling.

Runtime ~4 min CPU. Downloads KDD Cup 99 once (~18 MB, cached by sklearn).
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_kddcup99
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
OUT = os.path.dirname(os.path.abspath(__file__))

# attack families introduced per period -- real concept drift
SCHEDULE = [
    ["smurf", "neptune"],                      # period 0: known at training
    ["satan", "ipsweep"],                      # new recon attacks
    ["portsweep", "nmap"],                     # more recon
    ["teardrop", "pod"],                       # new DoS variants
    ["warezclient", "guess_passwd"],           # rare R2L -- severe imbalance
    ["back", "land"],                          # further DoS
]


# KDD's three genuinely nominal columns.
#
# `fetch_kddcup99(as_frame=True)` returns EVERY column as object dtype,
# including the numeric ones. A `dtype == object` test therefore classes
# `src_bytes` (3,300 distinct values), `dst_bytes` (10,725) and `duration`
# (2,495) as categorical, and one-hot encoding them produced **19,404
# columns** -- which is where the "~12 GiB" that forced the per-class cap
# came from. It also meant the classifier was learning from indicators of
# exact byte counts rather than from numeric magnitudes.
#
# With only these three encoded, the feature space is ~118 columns and the
# full 494,021 rows cost about 230 MB, so the cap is no longer needed to make
# the experiment fit in memory.
CATEGORICAL = ["protocol_type", "service", "flag"]


def load_kdd(max_per_class=None, seed=0):
    """Load KDD Cup 99 (10% sample).

    `max_per_class=None` keeps the TRUE class proportions, which is what
    NetGuard's claim is about: smurf 280,790 against land 21, a ratio of
    13,371:1 over the families this experiment uses. Passing an integer caps
    each class, flattening the imbalance to roughly 286:1 -- useful as a
    deliberately easier comparison regime, not as the realistic one.
    """
    d = fetch_kddcup99(percent10=True, as_frame=True)
    X = d.data.copy()

    # Strip ONLY the trailing period. The original used .strip("b'."), which
    # strips a CHARACTER SET from both ends, so 'back.' became 'ack' and
    # 'buffer_overflow.' became 'uffer_overflow'. Every family whose name
    # starts with "b" was silently renamed, which meant SCHEDULE's "back"
    # matched zero rows and period 5 introduced only one family.
    lab = (d.target.astype(str)
           .str.replace(r"\.$", "", regex=True)
           .str.strip().to_numpy())

    if max_per_class is not None:
        rng = np.random.default_rng(seed)
        keep = []
        for c in np.unique(lab):
            idx = np.where(lab == c)[0]
            keep.append(rng.choice(idx, min(len(idx), max_per_class),
                                   replace=False))
        keep = np.sort(np.concatenate(keep))
        X, lab = X.iloc[keep], lab[keep]

    for c in CATEGORICAL:
        X[c] = X[c].astype(str).str.strip()
    num_cols = [c for c in X.columns if c not in CATEGORICAL]
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X[num_cols] = X[num_cols].fillna(0.0)

    X = pd.get_dummies(X, columns=CATEGORICAL, drop_first=True)
    X = X.astype(np.float32).to_numpy()
    X = StandardScaler().fit_transform(X).astype(np.float32)
    return X, lab


def f1(y, p):
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    if tp == 0:
        return 0.0
    pr, rc = tp / (tp + fp), tp / (tp + fn)
    return float(2 * pr * rc / (pr + rc))


def recall_on(y, p, mask):
    """Recall restricted to a subset (e.g. the newly introduced families)."""
    m = mask & (y == 1)
    if m.sum() == 0:
        return float("nan")
    return float((p[m] == 1).mean())


def build_periods(X, lab, rng, n_normal=4000, n_attack=1500, realistic=False):
    """
    Each period: normal traffic + the attack families known by then.

    `realistic=False` gives every known family an EQUAL share of the attack
    budget. That is convenient but it erases the natural imbalance, and the
    imbalance is precisely what NetGuard's critique is about.

    `realistic=True` samples each family in proportion to its true frequency in
    the capture, so rare families stay rare (land: 21 instances, guess_passwd:
    53) while floods dominate. This is the regime where uncertainty sampling is
    claimed to fail.
    """
    norm_idx = np.where(lab == "normal")[0]
    periods = []
    seen = []
    for t, fams in enumerate(SCHEDULE):
        seen = seen + fams
        pick_n = rng.choice(norm_idx, min(n_normal, len(norm_idx)), replace=False)
        atk_idx = []
        new_mask_parts = []
        avail = {f: np.where(lab == f)[0] for f in seen}
        avail = {f: v for f, v in avail.items() if len(v) > 0}
        if realistic:
            tot = sum(len(v) for v in avail.values())
            quota = {f: max(int(round(n_attack * len(v) / max(tot, 1))), 1)
                     for f, v in avail.items()}
        else:
            quota = {f: n_attack // max(len(avail), 1) for f in avail}
        for f, fi in avail.items():
            take = rng.choice(fi, min(quota[f], len(fi)), replace=False)
            atk_idx.append(take)
            new_mask_parts.append(np.full(len(take), f in fams))
        atk_idx = np.concatenate(atk_idx)
        is_new = np.concatenate(new_mask_parts)

        idx = np.concatenate([pick_n, atk_idx])
        y = np.r_[np.zeros(len(pick_n)), np.ones(len(atk_idx))].astype(int)
        newm = np.r_[np.zeros(len(pick_n), bool), is_new]
        order = rng.permutation(len(idx))
        periods.append((X[idx][order], y[order], newm[order], list(fams)))
    return periods


def fit(X, y):
    # n_jobs=1 deliberately. With n_jobs=-1, sklearn's joblib workers emit
    # warnings that the parent process's warnings.filterwarnings("ignore")
    # cannot reach, so the log fills with noise that would have to be
    # suppressed globally -- and a global suppression would also hide real
    # warnings from everything else. Training sets here are ~5,500 rows, so
    # single-threaded costs little and keeps the log honest.
    return RandomForestClassifier(n_estimators=80, max_depth=16,
                                  random_state=0, n_jobs=1).fit(X, y)


def run(strategy, periods, budget, rng):
    X0, y0, _, _ = periods[0]
    model = fit(X0, y0)
    pool_X, pool_y = X0.copy(), y0.copy()
    scores, new_rec, labels_used = [], [], 0

    for t in range(1, len(periods)):
        Xt, yt, newm, fams = periods[t]
        pred = model.predict(Xt)
        scores.append(f1(yt, pred))
        new_rec.append(recall_on(yt, pred, newm))

        if strategy == "static":
            continue
        if strategy == "uncertainty":
            p = model.predict_proba(Xt)[:, 1]
            sel = np.argsort(np.abs(p - 0.5))[:budget]
        else:                                   # random / periodic
            sel = rng.choice(len(yt), min(budget, len(yt)), replace=False)

        labels_used += len(sel)
        pool_X = np.vstack([pool_X, Xt[sel]])
        pool_y = np.r_[pool_y, yt[sel]]
        model = fit(pool_X, pool_y)

    return {"strategy": strategy, "budget": budget,
            "mean_f1": float(np.nanmean(scores)),
            "f1_trace": scores,
            "new_family_recall": float(np.nanmean(new_rec)),
            "new_recall_trace": new_rec,
            "labels_used": labels_used}


def main():
    print("=" * 78)
    print("IDS drift adaptation on REAL traffic (KDD Cup 99)")
    print("=" * 78)

    print("\n[1/4] Loading KDD Cup 99 ...")
    # TWO pools. The capped one flattens the imbalance to ~286:1 and is the
    # deliberately easier comparison regime; the uncapped one keeps the true
    # 13,371:1 and is the regime NetGuard's claim actually concerns.
    X, lab = load_kdd(max_per_class=6000)
    Xf, labf = load_kdd(max_per_class=None)
    print(f"      capped pool   : {X.shape[0]:,} rows, {X.shape[1]} features")
    print(f"      UNCAPPED pool : {Xf.shape[0]:,} rows, {Xf.shape[1]} features")
    _c = pd.Series(labf).value_counts()
    _used = [f for f in sum(SCHEDULE, []) if f in _c.index]
    if _used:
        _mx, _mn = _c[_used].max(), _c[_used].min()
        print(f"      true imbalance over the families used: "
              f"{_mx:,} : {_mn} = {_mx/_mn:,.0f}:1")
    fam_counts = pd.Series(lab).value_counts()
    print("      (capped pool used for the equal-share arm below)")
    print(f"      {fam_counts.size} classes; severe natural imbalance:")
    print(f"        largest : {fam_counts.index[0]} = {fam_counts.iloc[0]:,}")
    rare = [f for f in sum(SCHEDULE, []) if f in fam_counts.index]
    smalls = sorted([(f, int(fam_counts[f])) for f in rare], key=lambda z: z[1])[:4]
    print("        rarest used: " + ", ".join(f"{f}={c}" for f, c in smalls))
    imb = fam_counts.iloc[0] / max(min(c for _, c in smalls), 1)
    print(f"        imbalance ratio (largest : rarest used) = {imb:,.0f} : 1")

    print("\n[2/4] Building periods -- each introduces NEW attack families ...")
    rng = np.random.default_rng(0)
    periods = build_periods(X, lab, rng)
    for t, (_, y, _, fams) in enumerate(periods):
        print(f"      period {t}: +{', '.join(fams):<28} "
              f"attack rate {y.mean():.3f}")

    print("\n[3/4] Strategies (3 seeds) ...")
    SEEDS = [0, 1, 2, 3, 4, 5]
    budgets = [100, 300]
    rows = []
    print("      {:>12} {:>8} {:>20} {:>24} {:>9}".format(
        "strategy", "budget", "mean F1 (95% CI)", "NEW-family recall (CI)", "labels"))
    for b in budgets:
        for stg in ["periodic", "uncertainty"]:
            reps = []
            for sd in SEEDS:
                r_ = np.random.default_rng(sd)
                reps.append(run(stg, build_periods(X, lab, r_), b, r_))
            f1s = [r["mean_f1"] for r in reps]
            nrs = [r["new_family_recall"] for r in reps]
            ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(len(v))
            agg = {"strategy": stg, "budget": b,
                   "mean_f1": float(np.mean(f1s)), "f1_ci": float(ci(f1s)),
                   "new_family_recall": float(np.mean(nrs)),
                   "new_recall_ci": float(ci(nrs)),
                   "labels_used": reps[0]["labels_used"],
                   "f1_trace": list(np.mean([r["f1_trace"] for r in reps], axis=0)),
                   "new_recall_trace": list(np.nanmean(
                       [r["new_recall_trace"] for r in reps], axis=0))}
            rows.append(agg)
            print("      {:>12} {:>8} {:>13.4f} +/-{:.4f} {:>17.4f} +/-{:.4f} {:>9,}".format(
                stg, b, agg["mean_f1"], agg["f1_ci"],
                agg["new_family_recall"], agg["new_recall_ci"], agg["labels_used"]))

    st_reps = [run("static", build_periods(X, lab, np.random.default_rng(sd)), 0,
                   np.random.default_rng(sd)) for sd in SEEDS]
    st = {"strategy": "static", "budget": 0,
          "mean_f1": float(np.mean([r["mean_f1"] for r in st_reps])),
          "new_family_recall": float(np.mean([r["new_family_recall"] for r in st_reps])),
          "labels_used": 0,
          "f1_trace": list(np.mean([r["f1_trace"] for r in st_reps], axis=0)),
          "new_recall_trace": list(np.nanmean(
              [r["new_recall_trace"] for r in st_reps], axis=0))}
    rows.append(st)
    print("      {:>12} {:>8} {:>13.4f} {:>24.4f} {:>9}".format(
        "static", 0, st["mean_f1"], st["new_family_recall"], 0))

    print("")
    print("[3b] NetGuard's actual regime: REALISTIC family proportions")
    print("     Rare families stay rare instead of getting an equal share,")
    print("     and this arm now draws from the UNCAPPED pool, so the true")
    print("     13,371:1 imbalance is present rather than a flattened 286:1.")
    rows_real = []
    for b in budgets:
        for stg in ["periodic", "uncertainty"]:
            reps = []
            for sd in SEEDS:
                r_ = np.random.default_rng(sd)
                reps.append(run(stg, build_periods(Xf, labf, r_, realistic=True),
                                b, r_))
            f1s = [r["mean_f1"] for r in reps]
            nrs = [r["new_family_recall"] for r in reps]
            ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(len(v))
            rows_real.append({"strategy": stg, "budget": b,
                              "mean_f1": float(np.mean(f1s)), "f1_ci": float(ci(f1s)),
                              "new_family_recall": float(np.mean(nrs)),
                              "new_recall_ci": float(ci(nrs))})
    print("      {:>12} {:>8} {:>20} {:>24}".format(
        "strategy", "budget", "mean F1 (95% CI)", "NEW-family recall (CI)"))
    for r in rows_real:
        print("      {:>12} {:>8} {:>13.4f} +/-{:.4f} {:>17.4f} +/-{:.4f}".format(
            r["strategy"], r["budget"], r["mean_f1"], r["f1_ci"],
            r["new_family_recall"], r["new_recall_ci"]))

    print("")
    print("      Does the critique hold once proportions are realistic?")
    print("      A verdict must respect the error bars: comparing point")
    print("      estimates while ignoring overlapping CIs overstates the result.")
    for b in budgets:
        u = [r for r in rows_real if r["strategy"] == "uncertainty" and r["budget"] == b][0]
        p = [r for r in rows_real if r["strategy"] == "periodic" and r["budget"] == b][0]
        # new-family recall: the metric the critique is actually about
        lo_u, hi_p = u["new_family_recall"] - u["new_recall_ci"], \
                     p["new_family_recall"] + p["new_recall_ci"]
        hi_u, lo_p = u["new_family_recall"] + u["new_recall_ci"], \
                     p["new_family_recall"] - p["new_recall_ci"]
        if lo_u > hi_p:
            v = "uncertainty BETTER (CIs disjoint) -> contradicts NetGuard"
        elif hi_u < lo_p:
            v = "uncertainty WORSE (CIs disjoint) -> supports NetGuard"
        else:
            v = "INCONCLUSIVE (CIs overlap)"
        print("      budget {:>4} new-family recall: {:.4f}+/-{:.4f} vs {:.4f}+/-{:.4f}".format(
            b, u["new_family_recall"], u["new_recall_ci"],
            p["new_family_recall"], p["new_recall_ci"]))
        print("                   -> {}".format(v))
        # overall F1, where the separation is much cleaner
        f_lo, f_hi = u["mean_f1"] - u["f1_ci"], p["mean_f1"] + p["f1_ci"]
        fv = "disjoint" if f_lo > f_hi else "overlapping"
        print("      budget {:>4} mean F1          : {:.4f}+/-{:.4f} vs {:.4f}+/-{:.4f}  ({})".format(
            b, u["mean_f1"], u["f1_ci"], p["mean_f1"], p["f1_ci"], fv))

    print("")
    print("[4/4] Testing NetGuard's critique directly")
    print("      NetGuard (2025): uncertainty sampling misses minority classes")
    print("      because they are 'misclassified with high confidence'.")
    for b in budgets:
        u = [r for r in rows if r["strategy"] == "uncertainty" and r["budget"] == b][0]
        p = [r for r in rows if r["strategy"] == "periodic" and r["budget"] == b][0]
        # CI-aware: a direction is only claimed when the intervals are disjoint.
        lo_u = u["new_family_recall"] - u["new_recall_ci"]
        hi_p = p["new_family_recall"] + p["new_recall_ci"]
        hi_u = u["new_family_recall"] + u["new_recall_ci"]
        lo_p = p["new_family_recall"] - p["new_recall_ci"]
        if lo_u > hi_p:
            verdict = "uncertainty BETTER (CIs disjoint) -> contradicts NetGuard"
        elif hi_u < lo_p:
            verdict = "uncertainty WORSE (CIs disjoint) -> supports NetGuard"
        else:
            verdict = "INCONCLUSIVE (CIs overlap)"
        print(f"      budget {b:>4}: new-family recall  uncertainty {u['new_family_recall']:.4f} "
              f"vs random {p['new_family_recall']:.4f}  ->  {verdict}")

    with open(os.path.join(OUT, "results_real.json"), "w") as f:
        json.dump({"dataset": "KDD Cup 99 (10% subset, sklearn)",
                   "schedule": SCHEDULE, "rows": rows, "rows_realistic": rows_real}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    per = range(1, len(SCHEDULE))
    ax[0].plot(per, st["f1_trace"], marker="o", label="static")
    for stg in ["periodic", "uncertainty"]:
        r = [x for x in rows if x["strategy"] == stg and x["budget"] == 300][0]
        ax[0].plot(per, r["f1_trace"], marker="s", label=f"{stg} (b=300)")
    ax[0].set_xlabel("period (each adds new attack families)")
    ax[0].set_ylabel("F1 on attack class")
    ax[0].set_title("KDD Cup 99: real concept drift")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    ax[1].plot(per, st["new_recall_trace"], marker="o", label="static")
    for stg in ["periodic", "uncertainty"]:
        r = [x for x in rows if x["strategy"] == stg and x["budget"] == 300][0]
        ax[1].plot(per, r["new_recall_trace"], marker="s", label=stg)
    ax[1].set_xlabel("period")
    ax[1].set_ylabel("recall on NEWLY introduced families")
    ax[1].set_title("Detecting attacks never seen before")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_real_drift.png"), dpi=140)
    print("\nDone. Wrote results_real.json and figure_real_drift.png")


if __name__ == "__main__":
    main()

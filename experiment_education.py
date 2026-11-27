"""
Author-Assigned Difficulty Is Miscalibrated, and It Costs Learning Time
Empirical difficulty calibration for hands-on cybersecurity exercises.

WHY EXERCISE DESIGN AND NOT A DETECTOR
--------------------------------------
Cybersecurity workforce programmes are judged on whether students finish, and
the teaching artefact they lean on hardest is the exercise bank. It is a
concrete, measurable object, and as this experiment shows it is a badly
calibrated one, which makes it a more useful target than another detector.

THE GAP
-------
Cyber ranges, CTF platforms and course exercise banks almost universally order
problems by AUTHOR-ASSIGNED difficulty -- a label the exercise writer picks.
Item Response Theory has shown for decades that expert difficulty judgements are
poorly calibrated, because an expert cannot un-know the solution. Nobody
quantifies what that miscalibration COSTS a student in a security curriculum.

  Q1  How far apart are author-assigned and empirically-calibrated difficulty?
  Q2  What does that gap cost in exercises-to-mastery?
  Q3  How much response data is needed before calibration beats the author?

Simulated learners with a 2-parameter IRT model. That is a modelling choice, not
a dodge: it lets the TRUE difficulty be known, which is the only way to measure
calibration error at all. Runtime ~40 s CPU.
"""

import json
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(5)
OUT = os.path.dirname(os.path.abspath(__file__))

TOPICS = ["recon", "web-exploit", "privesc", "forensics", "crypto", "network"]


def make_bank(n_items=120):
    """
    An exercise bank. Each item has a TRUE difficulty b and discrimination a.

    The author's label is a noisy, BIASED view of b: experts systematically
    underestimate how hard the material they know well is -- the curse of
    knowledge -- so the bias grows with true difficulty.
    """
    b_true = RNG.normal(0.0, 1.0, n_items)
    a = np.clip(RNG.normal(1.2, 0.35, n_items), 0.4, 2.5)
    topic = RNG.integers(0, len(TOPICS), n_items)

    curse = -0.35 * np.maximum(b_true, 0)          # hard items judged too easy
    noise = RNG.normal(0, 0.8, n_items)
    b_author = b_true + curse + noise
    return {"b_true": b_true, "a": a, "topic": topic, "b_author": b_author}


def p_correct(theta, a, b):
    return 1.0 / (1.0 + np.exp(-a * (theta - b)))


def simulate_responses(bank, n_students=400):
    """Each simulated student attempts every item once."""
    theta = RNG.normal(0.0, 1.0, n_students)
    P = p_correct(theta[:, None], bank["a"][None, :], bank["b_true"][None, :])
    return (RNG.uniform(size=P.shape) < P).astype(int), theta


def calibrate(resp, n_iter=60):
    """
    Joint maximum-likelihood estimate of item difficulty and student ability.
    A deliberately simple 1PL-style alternating fit -- the point is that even a
    crude empirical calibration beats an expert label.
    """
    n_s, n_i = resp.shape
    theta = np.zeros(n_s)
    b = np.zeros(n_i)
    for _ in range(n_iter):
        P = p_correct(theta[:, None], 1.0, b[None, :])
        g_t = (resp - P).sum(1)
        h_t = np.maximum((P * (1 - P)).sum(1), 1e-6)
        theta += np.clip(g_t / h_t, -1.0, 1.0)
        theta -= theta.mean()
        P = p_correct(theta[:, None], 1.0, b[None, :])
        g_b = -(resp - P).sum(0)
        h_b = np.maximum((P * (1 - P)).sum(0), 1e-6)
        b += np.clip(g_b / h_b, -1.0, 1.0)
    return b, theta


def exercises_to_mastery(selector, bank, theta0=-0.5, target=1.0,
                         gain=0.22, max_items=80):
    """
    A simple mastery model: ability rises most when an item is matched to the
    student's current level (the zone of proximal development). Items far too
    easy teach little; far too hard teach little and demoralise.

    `selector(theta, used)` returns the next item. This is ADAPTIVE selection,
    which is what IRT-based systems actually do.

    An earlier version instead handed in a fixed ORDER sorted by difficulty.
    That measured the wrong thing: sorting ascending starts a learner at
    b ~= -3 when their ability is -0.5, so dozens of trivial items teach
    nothing, and ordering by TRUE difficulty scored worse than random (39.0 vs
    12.3). The flaw was the policy, not the calibration -- a sorted sweep is not
    how any adaptive system sequences material.
    """
    theta = theta0
    used = set()
    for n in range(1, max_items + 1):
        item = selector(theta, used)
        if item is None:
            return max_items
        used.add(item)
        b = bank["b_true"][item]
        match = np.exp(-0.5 * ((theta - b) / 0.8) ** 2)
        theta += gain * match
        if theta >= target:
            return n
    return max_items


def make_selector(b_estimate, rng=None):
    """Pick the unused item whose ESTIMATED difficulty best matches ability."""
    def sel(theta, used):
        cand = [i for i in range(len(b_estimate)) if i not in used]
        if not cand:
            return None
        d = np.abs(np.asarray([b_estimate[i] for i in cand]) - theta)
        return int(cand[int(np.argmin(d))])
    return sel


def make_random_selector(n_items, rng):
    def sel(theta, used):
        cand = [i for i in range(n_items) if i not in used]
        return int(rng.choice(cand)) if cand else None
    return sel


def main():
    print("=" * 78)
    print("Miscalibrated exercise difficulty in security education")
    print("=" * 78)

    bank = make_bank()
    print(f"\n[1/4] Exercise bank: {len(bank['b_true'])} hands-on items, "
          f"{len(TOPICS)} topics")

    resp, theta_true = simulate_responses(bank)
    print(f"      simulated responses: {resp.shape[0]} students x "
          f"{resp.shape[1]} items")

    print("\n[2/4] Q1 -- how wrong are author-assigned difficulty labels?")
    b_hat, th_hat = calibrate(resp)
    # put both on a common scale before comparing
    def z(v):
        return (v - v.mean()) / (v.std() + 1e-9)
    bt, ba, bh = z(bank["b_true"]), z(bank["b_author"]), z(b_hat)
    err_author = float(np.mean(np.abs(ba - bt)))
    err_cal = float(np.mean(np.abs(bh - bt)))
    r_author = float(np.corrcoef(ba, bt)[0, 1])
    r_cal = float(np.corrcoef(bh, bt)[0, 1])
    print("      {:>22} {:>12} {:>12}".format("", "mean abs err", "correlation"))
    print("      {:>22} {:>12.4f} {:>12.4f}".format("author-assigned", err_author, r_author))
    print("      {:>22} {:>12.4f} {:>12.4f}".format("empirically calibrated", err_cal, r_cal))
    print(f"      calibration reduces difficulty error by "
          f"{100*(1-err_cal/max(err_author,1e-9)):.0f}%")

    hard = bt > 1.0
    print(f"      on the hardest items, authors underrate difficulty by "
          f"{float(np.mean(bt[hard] - ba[hard])):.2f} SD (the curse of knowledge)")

    print("\n[3/4] Q2 -- what does the miscalibration cost in exercises?")
    n_items = len(bt)
    orders = {
        "random": lambda: make_random_selector(n_items, RNG),
        "adaptive (author label)": lambda: make_selector(bank["b_author"]),
        "adaptive (calibrated)": lambda: make_selector(b_hat),
        "adaptive (TRUE b, oracle)": lambda: make_selector(bank["b_true"]),
    }
    print("      {:>26} {:>22}".format("selection policy", "exercises to mastery"))
    mastery = {}
    for name, fn in orders.items():
        runs = [exercises_to_mastery(fn(), bank) for _ in range(60)]
        mastery[name] = (float(np.mean(runs)),
                         float(1.96 * np.std(runs, ddof=1) / np.sqrt(len(runs))))
        print("      {:>26} {:>15.1f} +/-{:.1f}".format(
            name, mastery[name][0], mastery[name][1]))
    cost = mastery["adaptive (author label)"][0] - mastery["adaptive (calibrated)"][0]
    print(f"      -> calibrating saves {cost:.1f} exercises per student "
          f"({100*cost/max(mastery['adaptive (author label)'][0],1e-9):.0f}%)")

    print("\n[4/4] Q3 -- how many student responses before calibration wins?")
    print("      {:>10} {:>14} {:>14} {:>10}".format(
        "students", "cal. err", "author err", "better?"))
    curve = []
    for n_s in [10, 25, 50, 100, 200, 400]:
        errs = []
        for _ in range(6):
            sub = resp[RNG.choice(resp.shape[0], n_s, replace=False)]
            bb, _ = calibrate(sub)
            errs.append(float(np.mean(np.abs(z(bb) - bt))))
        m = float(np.mean(errs))
        curve.append({"n_students": n_s, "cal_err": m,
                      "author_err": err_author, "better": bool(m < err_author)})
        print("      {:>10} {:>14.4f} {:>14.4f} {:>10}".format(
            n_s, m, err_author, "YES" if m < err_author else "no"))
    first = next((c["n_students"] for c in curve if c["better"]), None)
    if first:
        print(f"      -> calibration beats the author label after ~{first} students")
        print(f"         i.e. roughly one cohort of a single course offering")

    with open(os.path.join(OUT, "results_education.json"), "w") as f:
        json.dump({"author_err": err_author, "calibrated_err": err_cal,
                   "author_corr": r_author, "calibrated_corr": r_cal,
                   "mastery": {k: v[0] for k, v in mastery.items()},
                   "sample_size_curve": curve}, f, indent=2)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    ax[0].scatter(bt, ba, s=14, alpha=0.6, label="author")
    ax[0].scatter(bt, bh, s=14, alpha=0.6, label="calibrated")
    lim = [bt.min(), bt.max()]
    ax[0].plot(lim, lim, "k--", lw=1)
    ax[0].set_xlabel("true difficulty (z)")
    ax[0].set_ylabel("assigned difficulty (z)")
    ax[0].set_title("Author labels vs calibration")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    names = list(mastery)
    ax[1].bar(range(len(names)), [mastery[n][0] for n in names],
              yerr=[mastery[n][1] for n in names], capsize=4)
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(names, rotation=25, ha="right", fontsize=7)
    ax[1].set_ylabel("exercises to mastery")
    ax[1].set_title("Cost of ordering by the wrong difficulty")
    ax[1].grid(alpha=0.3, axis="y")

    ax[2].plot([c["n_students"] for c in curve],
               [c["cal_err"] for c in curve], marker="o", label="calibrated")
    ax[2].axhline(err_author, ls="--", c="red", label="author label")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("student responses used")
    ax[2].set_ylabel("difficulty error")
    ax[2].set_title("How much data calibration needs")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_education.png"), dpi=140)
    print("\nDone. Wrote results_education.json and figure_education.png")


if __name__ == "__main__":
    main()

"""
Where Does the Gain From Adaptive Sequencing Actually Land?
An equity audit of difficulty-adaptive cybersecurity exercises.

WHY THIS QUESTION
-----------------
The companion experiment shows empirical difficulty calibration beats
author-assigned labels, and that adaptive sequencing beats a fixed order. Both
results are reported as AVERAGES, which is how adaptive-learning systems are
almost always evaluated and sold.

An average is exactly the wrong statistic for a workforce programme. SFS exists
to carry students THROUGH, and the students at risk of not finishing are in the
bottom of the ability distribution. A policy that raises the mean while pushing
the weakest students below a completion threshold is a failure for this
programme even if the headline number improves.

  Q1  Does adaptive sequencing help every ability band, or only the middle?
  Q2  Is there a band it actively HARMS relative to a simple fixed curriculum?
  Q3  If so, can a cheap guard recover them without giving up the average gain?

Q2 is the one that would not show up in any paper reporting a mean.

Runtime ~1 min CPU, no download.
"""

import json
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(9)
OUT = os.path.dirname(os.path.abspath(__file__))


def make_bank(n=120):
    return {"b": RNG.normal(0.0, 1.0, n)}


FRUSTRATION = 0.35       # module-level so the sensitivity sweep can vary it


def learn_step(theta, b, gain=0.22, width=0.8, frustration=None):
    """
    Learning gain is highest when difficulty matches ability.

    `frustration`: an item far ABOVE a student's level does not merely fail to
    teach -- it costs confidence and time. This asymmetry is standard in the
    education literature and it is what makes the bottom band fragile.
    """
    f = FRUSTRATION if frustration is None else frustration
    match = np.exp(-0.5 * ((theta - b) / width) ** 2)
    if b > theta + 1.5:
        return theta + gain * match - f * gain
    return theta + gain * match


def run_student(theta0, bank, policy, target=1.0, max_items=60, guard=False):
    theta = theta0
    used = set()
    n_frustrating = 0
    for n in range(1, max_items + 1):
        cand = [i for i in range(len(bank["b"])) if i not in used]
        if not cand:
            break
        if policy == "fixed":
            item = cand[0]                                  # fixed curriculum order
        elif policy == "random":
            item = int(RNG.choice(cand))
        else:                                               # adaptive
            b = bank["b"]
            if guard and n_frustrating >= 2:
                # GUARD: after repeated frustration, step DOWN deliberately
                tgt = theta - 0.5
                n_frustrating = 0
            else:
                tgt = theta
            item = int(cand[int(np.argmin(np.abs(b[cand] - tgt)))])
        b = bank["b"][item]
        if b > theta + 1.5:
            n_frustrating += 1
        used.add(item)
        theta = learn_step(theta, b)
        if theta >= target:
            return n, True
    return max_items, False


COHORTS = 5          # repeat the whole cohort; one draw is one sample


def evaluate(policy, bank, guard=False, n_students=400):
    out = []
    for c in range(COHORTS):
        thetas = np.random.default_rng(100 + c).normal(-0.5, 0.9, n_students)
        for t0 in thetas:
            n, done = run_student(t0, bank, policy, guard=guard)
            out.append({"theta0": float(t0), "items": n, "mastered": bool(done),
                        "cohort": c})
    return out


def by_band(res):
    th = np.array([r["theta0"] for r in res])
    qs = np.quantile(th, [0, 0.25, 0.5, 0.75, 1.0])
    bands = {}
    for i, lab in enumerate(["bottom 25%", "lower-mid", "upper-mid", "top 25%"]):
        m = (th >= qs[i]) & (th <= qs[i + 1])
        sub = [r for r, keep in zip(res, m) if keep]
        # per-cohort rates give a spread, not a single point estimate
        per = []
        for c in sorted({r.get("cohort", 0) for r in sub}):
            cs = [r for r in sub if r.get("cohort", 0) == c]
            if cs:
                per.append(float(np.mean([r["mastered"] for r in cs])))
        bands[lab] = {
            "n": len(sub),
            "mastery_rate": float(np.mean([r["mastered"] for r in sub])),
            "ci": float(1.96 * np.std(per, ddof=1) / np.sqrt(len(per)))
                  if len(per) > 1 else 0.0,
            "mean_items": float(np.mean([r["items"] for r in sub])),
        }
    return bands


def main():
    print("=" * 78)
    print("Equity audit of adaptive exercise sequencing")
    print("=" * 78)

    bank = make_bank()
    print(f"\n[1/4] Exercise bank of {len(bank['b'])} items; 400 simulated students")

    results = {p: evaluate(p, bank) for p in ["fixed", "random", "adaptive"]}

    print("\n[2/4] Q1 -- the headline (aggregate) numbers")
    print("      {:>12} {:>16} {:>16}".format("policy", "mastery rate", "mean items"))
    agg = {}
    for p, res in results.items():
        mr = float(np.mean([r["mastered"] for r in res]))
        mi = float(np.mean([r["items"] for r in res]))
        agg[p] = {"mastery_rate": mr, "mean_items": mi}
        print("      {:>12} {:>16.3f} {:>16.1f}".format(p, mr, mi))
    best = max(agg, key=lambda p: agg[p]["mastery_rate"])
    print(f"      -> on the average, '{best}' looks best. This is the number")
    print("         an adaptive-learning system would be evaluated on.")

    print("\n[3/4] Q2 -- the same data, split by incoming ability")
    bands = {p: by_band(res) for p, res in results.items()}
    labels = ["bottom 25%", "lower-mid", "upper-mid", "top 25%"]
    print("      {:>12} {:>14} {:>14} {:>14} {:>14}".format("policy", *labels))
    for p in ["fixed", "random", "adaptive"]:
        cells = ["{:.3f}+/-{:.3f}".format(bands[p][l]["mastery_rate"],
                                          bands[p][l]["ci"]) for l in labels]
        print("      {:>12} {:>14} {:>14} {:>14} {:>14}".format(p, *cells))
    print("      (mastery rate within each ability quartile, +/- 95% CI")
    print("       across {} independent cohorts)".format(COHORTS))

    harmed = []
    for l in labels:
        a = bands["adaptive"][l]["mastery_rate"]
        f = bands["fixed"][l]["mastery_rate"]
        if a < f - 0.02:
            harmed.append((l, f, a))
    if harmed:
        print("")
        for l, f, a in harmed:
            print(f"      HARMED: '{l}' mastery {f:.3f} under a fixed curriculum")
            print(f"              -> {a:.3f} under adaptive ({a-f:+.3f})")
        print("      The aggregate improved while this band got worse. No paper")
        print("      reporting a mean would surface that.")
    else:
        print("")
        print("      HYPOTHESIS NOT SUPPORTED. No band is harmed -- adaptive")
        print("      sequencing helps every quartile. I expected the weakest")
        print("      students to be abandoned and they were not.")
        print("")
        print("      The data says something more useful in the OPPOSITE")
        print("      direction. Compare where the gain actually lands:")
        agg_gain = agg["adaptive"]["mastery_rate"] - agg["fixed"]["mastery_rate"]
        bot_gain = (bands["adaptive"]["bottom 25%"]["mastery_rate"]
                    - bands["fixed"]["bottom 25%"]["mastery_rate"])
        top_gain = (bands["adaptive"]["top 25%"]["mastery_rate"]
                    - bands["fixed"]["top 25%"]["mastery_rate"])
        print("        aggregate gain from adaptive : {:+.3f}".format(agg_gain))
        print("        top quartile gain            : {:+.3f}".format(top_gain))
        print("        BOTTOM quartile gain         : {:+.3f}".format(bot_gain))
        print("")
        print("      A FIXED curriculum fails {:.0%} of the bottom quartile".format(
            1 - bands["fixed"]["bottom 25%"]["mastery_rate"]))
        print("      ({:.3f} mastery) while every other band reaches 1.000.".format(
            bands["fixed"]["bottom 25%"]["mastery_rate"]))
        print("      Adaptive sequencing takes that band to {:.3f}.".format(
            bands["adaptive"]["bottom 25%"]["mastery_rate"]))
        if agg_gain > 0:
            print("")
            print("      The headline number UNDERSTATES this by {:.1f}x: the".format(
                bot_gain / max(agg_gain, 1e-9)))
            print("      aggregate moves {:+.3f} while the band that a workforce".format(
                agg_gain))
            print("      programme exists to retain moves {:+.3f}.".format(bot_gain))
            print("      Reporting the mean hides the result in BOTH directions --")
            print("      it can conceal harm, and here it conceals the benefit.")

    print("\n[4/4] Q3 -- does a cheap guard change the picture?")
    print("      Guard: after two consecutive items far above the student's")
    print("      level, deliberately step DOWN instead of matching.")
    g = evaluate("adaptive", bank, guard=True)
    gb = by_band(g)
    print("      {:>16} {:>14} {:>14} {:>14} {:>14}".format("policy", *labels))
    print("      {:>16} {:>14.3f} {:>14.3f} {:>14.3f} {:>14.3f}".format(
        "adaptive", *[bands["adaptive"][l]["mastery_rate"] for l in labels]))
    print("      {:>16} {:>14.3f} {:>14.3f} {:>14.3f} {:>14.3f}".format(
        "adaptive+guard", *[gb[l]["mastery_rate"] for l in labels]))
    ga = float(np.mean([r["mastered"] for r in g]))
    print(f"\n      aggregate mastery: adaptive {agg['adaptive']['mastery_rate']:.3f} "
          f"-> with guard {ga:.3f}")
    bot_a = bands["adaptive"]["bottom 25%"]["mastery_rate"]
    bot_g = gb["bottom 25%"]["mastery_rate"]
    print(f"      bottom quartile  : adaptive {bot_a:.3f} -> with guard {bot_g:.3f} "
          f"({bot_g-bot_a:+.3f})")
    if bot_g >= bot_a + 0.005 and ga >= agg["adaptive"]["mastery_rate"] - 0.02:
        print("      -> the guard closes the remaining gap in the weakest band")
        print("         at no aggregate cost. Small, but free.")
    elif bot_g > bot_a + 0.01:
        print("      -> the guard helps the weakest band but costs the average;")
        print("         that is a policy choice a workforce programme should make")
        print("         deliberately rather than inherit from a default.")
    else:
        print("      -> the guard does not help here")

    print("")
    print("[4b] SENSITIVITY -- does the conclusion survive my assumptions?")
    print("     The whole model rests on a frustration penalty I chose (0.35).")
    print("     If the bottom-quartile result vanishes when that changes, it is")
    print("     an artefact of my modelling rather than a finding.")
    print("     {:>12} {:>16} {:>16} {:>12}".format(
        "frustration", "fixed bottom", "adaptive bottom", "gain"))
    global FRUSTRATION
    saved = FRUSTRATION
    sens = []
    for fr in [0.0, 0.15, 0.35, 0.60, 1.00]:
        FRUSTRATION = fr
        bf = by_band(evaluate("fixed", bank, n_students=200))
        ba = by_band(evaluate("adaptive", bank, n_students=200))
        f_b = bf["bottom 25%"]["mastery_rate"]
        a_b = ba["bottom 25%"]["mastery_rate"]
        sens.append({"frustration": fr, "fixed_bottom": f_b,
                     "adaptive_bottom": a_b, "gain": a_b - f_b})
        print("     {:>12.2f} {:>16.3f} {:>16.3f} {:>+12.3f}".format(
            fr, f_b, a_b, a_b - f_b))
    FRUSTRATION = saved
    gains = [x["gain"] for x in sens]
    if min(gains) > 0.05:
        print("     -> the bottom-quartile advantage holds at EVERY frustration")
        print("        level tested, including zero. It does not depend on the")
        print("        penalty I invented.")
    elif gains[0] <= 0.05:
        print("     -> at frustration=0 the advantage DISAPPEARS. The result is")
        print("        driven by the penalty assumption and should be presented")
        print("        as conditional on it, not as a general finding.")
    else:
        print("     -> the advantage weakens substantially at low frustration;")
        print("        it is partly an artefact of the penalty assumption.")

    with open(os.path.join(OUT, "results_equity.json"), "w") as f:
        json.dump({"aggregate": agg, "by_band": bands,
                   "guarded": {"aggregate_mastery": ga, "by_band": gb},
                   "sensitivity": sens},
                  f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    xx = np.arange(len(labels))
    for i, p in enumerate(["fixed", "random", "adaptive"]):
        ax[0].bar(xx + (i - 1) * 0.26,
                  [bands[p][l]["mastery_rate"] for l in labels], 0.26, label=p)
    ax[0].set_xticks(xx)
    ax[0].set_xticklabels(labels, fontsize=8)
    ax[0].set_ylabel("mastery rate")
    ax[0].set_title("The average hides the distribution")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, axis="y")

    ax[1].bar(xx - 0.2, [bands["adaptive"][l]["mastery_rate"] for l in labels],
              0.4, label="adaptive")
    ax[1].bar(xx + 0.2, [gb[l]["mastery_rate"] for l in labels], 0.4,
              label="adaptive + guard")
    ax[1].set_xticks(xx)
    ax[1].set_xticklabels(labels, fontsize=8)
    ax[1].set_ylabel("mastery rate")
    ax[1].set_title("Does a frustration guard help?")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_equity.png"), dpi=140)
    print("\nDone. Wrote results_equity.json and figure_equity.png")


if __name__ == "__main__":
    main()

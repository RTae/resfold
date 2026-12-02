"""Compare sample tails and top-ranked scores with the seed as the independent unit.

Samples of one seed share a trunk. Bootstrap seeds for paired differences and permute
per-seed shares, never treat a seed's samples as independent replicates.
Disjoint all-sample inputs and reporting options: benchmarks/accuracy/README.md.
"""

import argparse
import csv
import random
import statistics
from collections import defaultdict

PROGRAMS = ("official AF3", "StreamFold", "StreamFold recompute")


def paired(differences, draws=20000, seed=0):
    """``(mean, lo, hi)`` of the paired differences ``{seed: difference}`` of one target, two programs on the same
    seeds: their mean and the middle 95% of ``draws`` means of a bootstrap over the seeds. The draws follow
    ``verdict.bootstrap`` (``benchmarks/accuracy/verdict.py:66-75``), unrounded."""
    xs = [differences[s] for s in sorted(differences)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(draws))
    lo, hi = interval(means)
    return statistics.fmean(xs), lo, hi


def paired_targets(differences, draws=20000, seed=0):
    """``(mean, lo, hi)`` of the mean over targets of each target's mean paired difference, ``{target: {seed:
    difference}}``. Each draw resamples the seeds inside each target, so the targets stay fixed."""
    groups = [[by_seed[s] for s in sorted(by_seed)] for _, by_seed in sorted(differences.items())]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(sum(rng.choice(xs) for _ in xs) / len(xs) for xs in groups)
                   for _ in range(draws))
    lo, hi = interval(means)
    return statistics.fmean(statistics.fmean(xs) for xs in groups), lo, hi


def load(paths):
    """``{target: {program: {seed: (TM-scores, top-ranked TM-score)}}}``. A seed read twice stops."""
    data = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        by_key = defaultdict(lambda: ([], None))
        for row in csv.DictReader(open(path)):
            if row["seed"] == "mean":
                continue
            key = (row["target"], row["program"], int(row["seed"]))
            tms, top = by_key[key]
            tms.append(float(row["tm_score"]))
            if row.get("top_ranked") == "True":
                top = float(row["tm_score"])
            by_key[key] = (tms, top)
        for (target, program, seed), value in by_key.items():
            if seed in data[target][program]:
                raise SystemExit(f"{target} {program} seed {seed} appears in more than one file")
            data[target][program][seed] = value
    return data


def share(seeds, low):
    tms = [t for tm, _ in seeds for t in tm]
    return sum(t < low for t in tms) / len(tms)


def interval(values):
    """The middle 95% of sorted ``values``."""
    return values[int(0.025 * len(values))], values[int(0.975 * len(values))]


def compare(off, sf, low, draws, rng):
    """``sf`` minus ``off``, two lists of ``(TM-scores, top-ranked TM-score)`` per seed in seed order.

    Returns the difference of the share below ``low`` with its 95% interval and permutation p, and the difference
    of the top-ranked mean with its 95% interval. ``rng`` draws the bootstrap first and then the permutations, so a
    caller that shares one generator over several targets gets the intervals that :func:`main` prints."""
    diff_share = share(sf, low) - share(off, low)
    diff_top = statistics.mean(t for _, t in sf) - statistics.mean(t for _, t in off)
    shares, tops = [], []
    for _ in range(draws):
        o = [rng.choice(off) for _ in off]
        s = [rng.choice(sf) for _ in sf]
        shares.append(share(s, low) - share(o, low))
        tops.append(statistics.mean(t for _, t in s) - statistics.mean(t for _, t in o))
    shares.sort()
    tops.sort()

    fractions = [sum(t < low for t in tm) / len(tm) for tm, _ in off + sf]
    observed = (statistics.mean(fractions[len(off):]) - statistics.mean(fractions[:len(off)]))
    extreme = 0
    for _ in range(draws):
        rng.shuffle(fractions)
        d = statistics.mean(fractions[len(off):]) - statistics.mean(fractions[:len(off)])
        extreme += abs(d) >= abs(observed) - 1e-12
    return dict(share=diff_share, share_interval=interval(shares), p=extreme / draws, top=diff_top,
                top_interval=interval(tops))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="+", help="accuracy_all_samples.csv files, with disjoint seeds")
    parser.add_argument("--low", type=float, default=0.75, help="TM-score below which a sample is in the lower group")
    parser.add_argument("--tail", type=float, default=0.6, help="TM-score below which a sample is in the tail")
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0, help="seed of the bootstrap and the permutations")
    parser.add_argument("--program", default="StreamFold", choices=PROGRAMS[1:],
                        help="the StreamFold program to compare with official AF3")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    for target, programs in sorted(load(args.csv).items()):
        print(f"== {target}")
        per = {}
        for program in PROGRAMS:
            if program not in programs:
                continue
            seeds = [programs[program][s] for s in sorted(programs[program])]
            tms = [t for tm, _ in seeds for t in tm]
            tops = [top for _, top in seeds if top is not None]
            per[program] = seeds
            low = sum(t < args.low for t in tms)
            print(f"{program:13s} seeds {len(seeds):3d}  samples {len(tms):4d}  below {args.low}: {low} "
                  f"({low / len(tms):.3f})  below {args.tail}: {sum(t < args.tail for t in tms)}  "
                  f"top-ranked mean {statistics.mean(tops):.4f} median {statistics.median(tops):.4f} "
                  f"min {min(tops):.4f} max {max(tops):.4f}")
        if "official AF3" not in per or args.program not in per:
            continue
        r = compare(per["official AF3"], per[args.program], args.low, args.draws, rng)
        lo, hi = r["share_interval"]
        print(f"{args.program} minus official, share below {args.low}: {r['share']:+.3f}, 95% interval over seeds "
              f"[{lo:+.3f}, {hi:+.3f}], permutation p = {r['p']:.3f}")
        lo, hi = r["top_interval"]
        print(f"{args.program} minus official, top-ranked mean: {r['top']:+.4f}, 95% interval over seeds "
              f"[{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()

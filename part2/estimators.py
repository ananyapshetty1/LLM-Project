"""Fact-paired summaries and inference for binary answer outcomes."""
from math import comb, fsum, sqrt
from statistics import NormalDist

Z = NormalDist().inv_cdf(0.975)


def wilson(k, n, z=Z):
    if not n:
        return None, None
    p = k / n
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return max(0., center - radius), min(1., center + radius)


def summarize(values):
    n = len(values)
    k = sum(values)
    low, high = wilson(k, n)
    return dict(n=n, count=k, rate=k / n if n else None, ci_low=low, ci_high=high)


def exact_binomial_bounds(k, n, tail):
    """Invert binomial tails to obtain a Clopper–Pearson interval."""
    def root(last_count, target):
        lo, hi = 0., 1.
        for _ in range(45):
            p = (lo + hi) / 2
            cdf = fsum(comb(n, j) * p ** j * (1 - p) ** (n - j)
                       for j in range(last_count + 1))
            if cdf > target:
                lo = p
            else:
                hi = p
        return (lo + hi) / 2

    return (root(k - 1, 1 - tail) if k else 0.,
            root(k, tail) if k < n else 1.)


def paired(left, right):
    """Exact two-sided McNemar test and conservative paired-difference interval."""
    if len(left) != len(right) or not left:
        raise ValueError("Paired inputs must have equal nonzero length.")
    n = len(left)
    gain = sum(a and not b for a, b in zip(left, right))
    loss = sum(b and not a for a, b in zip(left, right))
    discordant = gain + loss
    p = min(1., 2 * sum(comb(discordant, k) for k in range(min(gain, loss) + 1))
            / (2 ** discordant))
    # Bonferroni subtraction of two 97.5% exact marginal intervals gives
    # at least 95% joint coverage for the paired rate difference.
    g_low, g_high = exact_binomial_bounds(gain, n, 0.0125)
    l_low, l_high = exact_binomial_bounds(loss, n, 0.0125)
    return dict(n=n, left_only=gain, right_only=loss, difference=(gain - loss) / n,
                ci_low=g_low - l_high, ci_high=g_high - l_low, p=p)


def holm(rows):
    running = 0.
    for index, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        running = max(running, min(1., (len(rows) - index) * row["p"]))
        row["p_holm"] = running

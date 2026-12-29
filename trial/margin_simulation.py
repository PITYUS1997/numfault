"""How many distinct faults and how large a margin does the final comparison need? A simulation, no AI.

Each fault has its own chance of being caught, so repeated runs on it agree more often than independent ones would.
Rates come from the pilot: about 2 of 12 when simply asked; 3 of 7 to 8 of 12 with a guide.
Success = higher share in both packages, pooled difference at least the margin, and the lower end of a 90%
interval (resampling faults) above zero.
"""
import numpy as np

rng = np.random.default_rng(20261229)
RUNS, TRIALS, BOOT = 3, 2000, 400


def success(n, base, gain, margin, spread=1.0):
    """Share of simulated studies, with n faults split over two packages, that meet the rule."""
    p0 = rng.beta(base * spread, (1 - base) * spread, (TRIALS, n))
    lift = gain / (1 - base)                     # the guide catches this share of what was missed before
    p1 = p0 + (1 - p0) * (rng.random((TRIALS, n)) < lift)
    d = (rng.binomial(RUNS, p1) - rng.binomial(RUNS, p0)) / RUNS
    half = n // 2
    ok = (d[:, :half].mean(1) > 0) & (d[:, half:].mean(1) > 0) & (d.mean(1) >= margin)
    pick = rng.integers(0, n, (BOOT, n))
    low = np.quantile(d[:, pick].mean(2), 0.05, axis=1)
    return (ok & (low > 0)).mean()


if __name__ == "__main__":
    print("faults margin | success if no effect | +15 points | +30 points | +50 points")
    for n in (10, 16, 20, 24, 30, 40):
        for m in (0.10, 0.15, 0.20):
            r = [success(n, 0.2, g, m) for g in (0, 0.15, 0.30, 0.50)]
            print(f"{n:6} {m:6.2f} | " + " | ".join(f"{x:6.1%}" for x in r))

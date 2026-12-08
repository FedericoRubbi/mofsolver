# fit_budget.py
"""Memory budget of edge-budget batching: least squares of the peak memory against the sum of squared numbers of
atoms, from the lines "step sumN2 peak_GiB" a run writes with MOFSOLVER_MEMPROF=<file>; the first five steps are
skipped.

    python scripts/python/diagnostics/fit_budget.py <memprof file> <target GiB>
"""

import sys

import numpy as np

WARM_UP_STEPS = 5


def main() -> None:
    steps = np.loadtxt(sys.argv[1], ndmin=2)[WARM_UP_STEPS:]  # [S, 3+]
    cost, peak = steps[:, 1], steps[:, 2]  # [S]
    slope, intercept = np.polyfit(cost, peak, 1)
    budget = int((float(sys.argv[2]) - intercept) / slope)
    residual = peak - (intercept + slope * cost)  # [S]
    print(
        f"fit peak = {intercept:.2f} + {slope * 1e5:.3f}e-5 * sumN2 GiB over {len(cost)} steps (max residual "
        f"{residual.max():.2f} GiB), max sumN2 seen {int(cost.max())} -> budget {budget}",
        file=sys.stderr,
    )
    print(budget)


if __name__ == "__main__":
    main()

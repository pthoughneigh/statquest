"""Intervals around a fitted line: how far the estimates can be trusted.

Step 2.2a. `slope_interval` gives the confidence interval for the slope.
`__main__` checks it against statsmodels on synthetic data and on CY-Bench maize
for Romania, and counts how often it holds the true slope over 10,000 synthetic
samples: 95.21%. On CY-Bench the regions of one year share their errors, so the
interval there is narrower than it should be.
"""

import statsmodels.api as sm
from scipy import stats

from statquest.phase0_foundation.load_cybench import load_cybench
from statquest.phase2_linear_models.data_generator import generate_yields
from statquest.phase2_linear_models.least_squares import (
    fit_linear_regression,
    predict_line,
    se_a,
)


def slope_interval(
    slope: float,
    se: float,
    n: int,
    level: float = 0.95,
) -> tuple[float, float]:
    """Return the confidence interval for the slope, a ± t*·SE(a).

    t* is the Student's t quantile at (1 + level)/2 with n − 2 degrees of
    freedom. Over repeated samples, a share `level` of such intervals holds the
    true slope, provided the errors are independent, normal and evenly spread.
    """

    df = n - 2
    if df <= 0:
        raise ValueError("At least three observations are required.")

    t_critical = stats.t.ppf((1 + level) / 2, df)
    margin = t_critical * se

    return float(slope - margin), float(slope + margin)


if __name__ == "__main__":
    import numpy as np

    # Toy data
    x = np.repeat([1, 2, 3, 4, 5], 3)
    yields = generate_yields(x, 2, 1, 1, 42)

    a_hat, b_hat = fit_linear_regression(x, yields)
    y_pred = predict_line(x, a_hat, b_hat)
    sea = se_a(x, yields, y_pred)

    custom_interval = slope_interval(a_hat, sea, len(x))

    X = sm.add_constant(x)
    results = sm.OLS(yields, X).fit()
    statsmodels_interval = results.conf_int()[1]

    np.testing.assert_allclose(custom_interval, statsmodels_interval)

    # CY Bench
    cybench_df = load_cybench()

    x_bench = cybench_df["cwb_sum"].to_numpy()
    y_bench = cybench_df["yield"].to_numpy()

    slope, intercept = fit_linear_regression(x_bench, y_bench)
    y_pred_bench = predict_line(x_bench, slope, intercept)
    sea_bench = se_a(x_bench, y_bench, y_pred_bench)

    custom_interval_bench = slope_interval(slope, sea_bench, len(x_bench))

    print(custom_interval_bench)

    years = cybench_df["harvest_year"].to_numpy()
    clustered = sm.OLS(y_bench, X).fit(
        cov_type="cluster", cov_kwds={"groups": years}, use_t=True
    )
    print(clustered.conf_int()[1])

    X = sm.add_constant(x_bench)
    results_bench = sm.OLS(y_bench, X).fit()
    statsmodels_interval_bench = results_bench.conf_int()[1]

    np.testing.assert_allclose(custom_interval_bench, statsmodels_interval_bench)

    # Toy data
    interval_hit = 0
    for seed in range(10000):
        yields = generate_yields(x, 2, 1, 1, seed)
        a_hat, b_hat = fit_linear_regression(x, yields)
        y_pred = predict_line(x, a_hat, b_hat)
        sea = se_a(x, yields, y_pred)

        custom_interval = slope_interval(a_hat, sea, len(x))

        if custom_interval[0] <= 2 <= custom_interval[1]:
            interval_hit += 1

    print(f"Slope 2 in intervals: {interval_hit / 10000:.2%}")

    # CY Bench

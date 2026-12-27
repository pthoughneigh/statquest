"""Intervals around a fitted line: how far the estimates can be trusted.

Step 2.2a. `slope_interval` is the confidence interval for the slope,
`line_interval` the one for the average y at a chosen x, and
`prediction_interval` the range for a single new y there.

`__main__` checks all three against statsmodels. On synthetic data 95.21% of
10,000 slope intervals hold the true slope. On CY-Bench maize for Romania the
regions of one year share their errors, so the slope interval is too narrow; the
prediction interval holds 767 of the 820 yields, and nearly all the misses come
from 2007 and 2017–2019.
"""

import statsmodels.api as sm
import numpy as np
from scipy import stats

from statquest.phase0_foundation.load_cybench import load_cybench
from statquest.phase2_linear_models.data_generator import generate_yields
from statquest.phase2_linear_models.least_squares import (
    fit_linear_regression,
    predict_line,
    se_a, noise_std,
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

def line_interval(
    x0: float | np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    level: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the confidence interval for the line's height at x0: ŷ0 ± t*·s·√h0.

    h0 = 1/n + (x0 − x̄)² / Σ(x_j − x̄)², so the interval is narrowest at the mean
    of x. It is about the average y at x0, not about a single observation.
    """
    a, b = fit_linear_regression(x, y)
    y_pred = predict_line(x, a, b)
    s = noise_std(y, y_pred)

    y0 = a * x0 + b

    h0 = 1 / len(x) + (np.square(x0 - x.mean()) / np.sum(np.square(x - x.mean())))
    se_line = s * np.sqrt(h0)

    df = len(x) - 2
    if df <= 0:
        raise ValueError("At least three observations are required.")

    t_critical = stats.t.ppf((1 + level) / 2, df)
    margin = t_critical * se_line

    return y0 - margin, y0 + margin

def prediction_interval(
    x0: float | np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    level: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the interval for one new y at x0: ŷ0 ± t*·s·√(1 + h0).

    The 1 is the scatter of a single observation around the line, h0 the line's
    own uncertainty, as in `line_interval`. More data shrink h0, never the 1.
    """
    a, b = fit_linear_regression(x, y)
    y_pred = predict_line(x, a, b)
    s = noise_std(y, y_pred)

    y0 = a * x0 + b

    h0 = 1 / len(x) + (np.square(x0 - x.mean()) / np.sum(np.square(x - x.mean())))
    se_line = s * np.sqrt(1+h0)

    df = len(x) - 2
    if df <= 0:
        raise ValueError("At least three observations are required.")

    t_critical = stats.t.ppf((1 + level) / 2, df)
    margin = t_critical * se_line

    return y0 - margin, y0 + margin

if __name__ == "__main__":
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

    print("(CY Bench) Custom interval: ")
    print(custom_interval_bench)

    X = sm.add_constant(x_bench)
    results_bench = sm.OLS(y_bench, X).fit()
    statsmodels_interval_bench = results_bench.conf_int()[1]

    np.testing.assert_allclose(custom_interval_bench, statsmodels_interval_bench)

    years = cybench_df["harvest_year"].to_numpy()
    clustered = sm.OLS(y_bench, X).fit(
        cov_type="cluster", cov_kwds={"groups": years}, use_t=True
    )
    print("\n(CY Bench) Clustered interval: ")
    print(clustered.conf_int()[1])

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

    print(f"\nSlope 2 in intervals: {interval_hit / 10000:.2%}")


    # Line confidence interval
    print("Line confidence interval: ")
    print(line_interval(-250.0, x_bench, y_bench))

    x0 = np.array([-600.0, -250.0, 0.0])
    lower, upper = line_interval(x0, x_bench, y_bench)

    frame = results_bench.get_prediction(sm.add_constant(x0)).summary_frame(alpha=0.05)

    np.testing.assert_allclose(lower, frame["mean_ci_lower"])
    np.testing.assert_allclose(upper, frame["mean_ci_upper"])


    # Prediction confidence interval

    x0 = np.array([-600.0, -250.0, 0.0])
    lower, upper = prediction_interval(x0, x_bench, y_bench)

    frame.insert(0, "values", x0)

    print("\nPrediction confidence interval for 3 values:")
    print(frame)

    np.testing.assert_allclose(lower, frame["obs_ci_lower"])
    np.testing.assert_allclose(upper, frame["obs_ci_upper"])

    interval_pairs = np.column_stack(
        prediction_interval(x_bench, x_bench, y_bench)
    )

    inside = (
            (interval_pairs[:, 0] <= y_bench)
            & (y_bench <= interval_pairs[:, 1])
    )

    below_lower_bench = y_bench < interval_pairs[:, 0]
    above_upper_bench = y_bench > interval_pairs[:, 1]

    print("(CY Bench) Yields inside intervals: ", inside.sum())
    print("(CY Bench) Yields below lower bound: ", below_lower_bench.sum())
    print("(CY Bench) Yields above upper bound: ", above_upper_bench.sum())
    print("\nYears below lower bound: ")
    print(cybench_df[below_lower_bench]['harvest_year'].unique())
    print("Years above upper bound: ")
    print(cybench_df[above_upper_bench]['harvest_year'].unique())
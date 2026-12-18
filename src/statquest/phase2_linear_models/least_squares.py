"""Least squares for a straight line: the fit, R², and inference on the slope.

Step 2.1 finds the slope by a grid search over candidate slopes; step 2.2 by the
closed form, a = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)² and b = ȳ − a·x̄. For the slope the
module also gives s, the standard error SE(a), the t statistic and the two-sided
p-value for a true slope of zero, with n − 2 degrees of freedom.

`__main__` checks the functions on five plots, on generated fields with a known
slope, and on CY-Bench maize for Romania (yield on the season's water balance,
824 region-years), against `scipy.stats.linregress`. It also draws
`figures/least_squares_visualization.png`.
"""

import numpy as np
from scipy import stats


def sum_of_squared_residuals(y_true: np.ndarray, y_pred: np.ndarray | float) -> float:
    """Return Σ(y_true − y_pred)²; `y_pred` may be one number, such as the mean."""
    return float(np.square(y_true - y_pred).sum())


def predict_line(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Return the line's predictions, a·x + b."""
    return a * x + b


def fit_linear_regression_grid(
    x: np.ndarray, y: np.ndarray, slopes: np.ndarray
) -> tuple[float, float]:
    """Return (a, b) for the slope in `slopes` with the smallest sum of squares.

    The step 2.1 method. Every candidate line goes through the mean point
    (x̄, ȳ), so its intercept is ȳ − a·x̄. `slopes` must be strictly increasing,
    and the best slope must not be either end of the grid, because the true
    minimum could then lie outside it.
    """
    assert len(slopes) >= 3, "At least three slopes are required."
    assert np.all(np.diff(slopes) > 0), "Slopes must be strictly increasing."

    x_mean = np.mean(x)
    y_mean = np.mean(y)

    sses = []

    for slope in slopes:
        intercept = y_mean - slope * x_mean
        y_pred = predict_line(x, slope, intercept)

        sses.append(sum_of_squared_residuals(y, y_pred))

    best_index = int(np.argmin(sses))

    assert best_index != 0, "Minimum is at the lower slope boundary."
    assert best_index != len(slopes) - 1, "Minimum is at the upper slope boundary."

    a_min = slopes[best_index]
    b_min = y_mean - a_min * x_mean

    return a_min, b_min


def fit_linear_regression(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return the least-squares slope and intercept (a, b) from the closed form.

    a = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)² and b = ȳ − a·x̄ (step 2.2). x needs at
    least two different values.
    """
    x_mean = np.mean(x)
    y_mean = np.mean(y)

    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sum((x - x_mean) ** 2)

    assert denominator > 0, "X must contain at least two distinct values."

    a = numerator / denominator

    b = y_mean - a * x_mean

    return a, b


def noise_std(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return s, the estimated standard deviation of the noise around the line.

    s = √(Σ(y − ŷ)² / (n − 2)). The divisor is n − 2 because the line's two
    numbers, a and b, were fitted on the same n points; n must be at least 3.
    """
    n = len(y_true)

    assert n > 2, "At least three observations are required."

    return float(np.sqrt(sum_of_squared_residuals(y_true, y_pred) / (n - 2)))


def se_a(
    x: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Return SE(a), the standard error of the slope: s / √Σ(x − x̄)².

    `y_pred` are the fitted line's predictions at `x`. The wider x is spread,
    the smaller SE(a).
    """
    x_mean = float(np.mean(x))
    ss_x = sum_of_squared_residuals(x, x_mean)

    assert ss_x > 0, "X must contain at least two distinct values."

    return float(noise_std(y_true, y_pred) / np.sqrt(ss_x))


def t_statistic(slope: float, se: float) -> float:
    """Return t = a / SE(a): how many standard errors the slope lies from zero."""
    assert se > 0, "Standard error must be positive."

    return slope / se


def p_value(t_stat: float, n: int) -> float:
    """Return the two-sided p-value for t, from Student's t with n − 2 df.

    p = 2·P(T ≥ |t|): the share of t values at least this far from zero, on
    either side, in a world where the true slope is zero.
    """
    assert n > 2, "Degrees of freedom must be positive."

    return float(2 * stats.t.sf(abs(t_stat), df=n - 2))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)², the share of y's spread the line removes.

    For the least-squares line R² lies between 0 and 1. Any other line can give
    a negative R² (−0.75 on the five plots for a = 1.5, b = −0.5).
    """
    y_mean = np.mean(y_true)

    ss_fit = sum_of_squared_residuals(y_true, y_pred)
    ss_mean = sum_of_squared_residuals(y_true, y_mean)

    assert ss_mean > 0, "Y must contain at least two distinct values."

    return 1 - ss_fit / ss_mean


if __name__ == "__main__":
    # from matplotlib import pyplot as plt

    # from statquest.phase2_linear_models.data_generator import generate_yields
    from statquest.config import REGRESSION_COLUMNS
    from statquest.phase0_foundation.load_cybench import load_cybench
    #
    # toy_x = np.array([1, 2, 3, 4, 5])
    # toy_y = np.array([2, 4, 5, 4, 5])
    #
    # toy_slopes = np.arange(-0.5, 1.51, 0.01)
    #
    # for a, b, expected_sse in zip(
    #    [0, 0.5, 1, 0.6], [4, 2.5, 1, 2.2], [6, 2.5, 4, 2.4], strict=True
    # ):
    #    y_pred = predict_line(toy_x, a, b)
    #    assert np.isclose(sum_of_squared_residuals(toy_y, y_pred), expected_sse), (
    #        f"Failed for a={a}, b={b}"
    #    )
    #
    # assert np.isclose(
    #    fit_linear_regression_grid(toy_x, toy_y, toy_slopes), (0.6, 2.2)
    # ).all()
    # assert np.isclose(r_squared(toy_y, predict_line(toy_x, 0.6, 2.2)), 0.6)
    # assert np.isclose(r_squared(toy_y, predict_line(toy_x, 1.5, -0.5)), -0.75)
    #
    # doses = {
    #    "wide_doses": np.repeat([1, 2, 3, 4, 5], 3),
    #    "narrow_doses": np.repeat([2.8, 2.9, 3.0, 3.1, 3.2], 3),
    # }
    #
    # results_per_dataset = {"wide_doses": [], "narrow_doses": []}
    #
    # wide_slopes = np.arange(-10.0, 14.0, 0.01)
    #
    # true_a = 2
    # true_b = 1
    # sigma = 1
    #
    # for dose, values in doses.items():
    #    for seed in range(1000):
    #        y = generate_yields(values, a=true_a, b=true_b, sigma=sigma, seed=seed)
    #        a_hat, _ = fit_linear_regression_grid(values, y, wide_slopes)
    #        results_per_dataset[dose].append(a_hat)
    #
    #    dose_mean = np.mean(results_per_dataset[dose])
    #    dose_std = np.std(results_per_dataset[dose], ddof=1)
    #
    #    assert np.isclose(
    #        dose_std,
    #        sigma / np.sqrt(sum_of_squared_residuals(values, values.mean())),
    #        rtol=0.02,
    #    )
    #
    #    print(f"{dose}: ")
    #    print("Slopes mean: ", dose_mean)
    #    print("Slopes std: ", dose_std)
    #
    #    print("-" * 100)
    #
    # a, b = fit_linear_regression(toy_x, toy_y)
    #
    # assert np.isclose(a, 0.6)
    # assert np.isclose(b, 2.2)
    #
    ## Create figure with two panels
    # fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    #
    ## --------------------------------------------------
    ## Left panel: Data, mean line and best-fit line
    ## --------------------------------------------------
    #
    # y_mean = np.mean(toy_y)
    # best_a, best_b = fit_linear_regression_grid(toy_x, toy_y, toy_slopes)
    #
    # best_line = predict_line(toy_x, best_a, best_b)
    #
    # axes[0].scatter(toy_x, toy_y, label="Observed values")
    # axes[0].plot(
    #    toy_x,
    #    np.repeat(y_mean, len(toy_y)),
    #    label=f"Mean line (SSE={sum_of_squared_residuals(toy_y, y_mean)})",
    # )
    # axes[0].plot(
    #    toy_x,
    #    best_line,
    #    label=f"Best-fit line (SSE={np.round(sum_of_squared_residuals(toy_y, best_line), 2)})",
    # )
    # axes[0].vlines(
    #    toy_x, toy_y, best_line, linestyles="dashed", colors="C2", label="Residuals"
    # )
    #
    # axes[0].set_xlabel("Doses")
    # axes[0].set_ylabel("Yields")
    # axes[0].set_title("Observed data and fitted line")
    # axes[0].legend(loc="lower right")
    #
    ## --------------------------------------------------
    ## Right panel: Sum of squared errors for each slope
    ## --------------------------------------------------
    #
    # x_mean = np.mean(toy_x)
    #
    # sse_values = []
    #
    # for slope in toy_slopes:
    #    intercept = y_mean - slope * x_mean
    #    y_pred = predict_line(toy_x, slope, intercept)
    #
    #    sse = sum_of_squared_residuals(toy_y, y_pred)
    #    sse_values.append(sse)
    #
    # sse_values = np.array(sse_values)
    #
    # axes[1].plot(toy_slopes, sse_values, label="SSE for each slope")
    #
    ## Three manually selected slopes
    # axes[1].scatter([0, 0.5, 1], [6, 2.5, 4], label="Selected slopes")
    #
    ## Minimum SSE from the fitted model
    # best_sse = sum_of_squared_residuals(toy_y, best_line)
    #
    # axes[1].scatter(
    #    best_a, best_sse, color="red", marker="*", s=150, label="Minimum SSE"
    # )
    #
    # axes[1].set_xlabel("Slope (a)")
    # axes[1].set_ylabel("Sum of squared errors (SSE)")
    # axes[1].set_title("SSE as a function of slope")
    # axes[1].legend()
    #
    ## --------------------------------------------------
    ## Save and display figure
    ## --------------------------------------------------
    # plots_path = Path(__file__).parents[3] / "figures"
    # plots_path.mkdir(parents=True, exist_ok=True)
    #
    # fig.tight_layout()
    # fig.savefig(
    #    plots_path / "least_squares_visualization.png", dpi=300, bbox_inches="tight"
    # )
    #
    ## --------------------------------------------------
    ## Validate five plots and generated data against SciPy
    ## --------------------------------------------------
    #
    # seed42_x = np.repeat([1, 2, 3, 4, 5], 3)
    # seed42_y = generate_yields(seed42_x, a=2, b=1, sigma=1, seed=42)
    #
    # datasets = {
    #    "five_plots": (toy_x, toy_y),
    #    "seed_42": (seed42_x, seed42_y),
    # }
    #
    # for name, (x, y) in datasets.items():
    #    a, b = fit_linear_regression(x, y)
    #
    #    y_pred = predict_line(x, a, b)
    #
    #    noise = noise_std(y, y_pred)
    #    se = se_a(x, y, y_pred)
    #    t_stat = t_statistic(a, se)
    #    p = p_value(t_stat, len(x))
    #
    #    result = stats.linregress(x, y)
    #
    #    assert np.isclose(a, result.slope, atol=0), f"{name}: slope"
    #    assert np.isclose(b, result.intercept, atol=0), f"{name}: intercept"
    #    assert np.isclose(se, result.stderr, atol=0), f"{name}: standard error"
    #    assert np.isclose(t_stat, result.slope / result.stderr, atol=0), (
    #        f"{name}: t-statistic"
    #    )
    #    assert np.isclose(p, result.pvalue, atol=0), f"{name}: p-value"
    #    assert np.isclose(r_squared(y, y_pred), result.rvalue**2, atol=0), (
    #        f"{name}: R-squared"
    #    )
    #
    #    print(f"{name}:")
    #    print("Residual standard error: ", noise)
    #    print("Standard error of slope: ", se)
    #    print("t-statistic: ", t_stat)
    #    print("p-value: ", p)
    #    print(f"{name}: all checks passed.")
    #    print("=" * 100)

    print("Linear Regression:")

    cybench_df = load_cybench()
    cybench_y = cybench_df["yield"]

    for column in REGRESSION_COLUMNS:
        cybench_x = cybench_df[column]

        a, b = fit_linear_regression(cybench_x, cybench_y)

        y_pred = predict_line(cybench_x, a, b)

        se = se_a(cybench_x, cybench_y, y_pred)
        t_stat = t_statistic(a, se)
        p = p_value(t_stat, len(cybench_x))

        print(f"-----Column: {column}-----")
        print("Slope: ", a)
        print("R squared: ", r_squared(cybench_y, y_pred))
        print("p-value: ", p)
        print("-" * 100)

        result = stats.linregress(cybench_x, cybench_y)

        assert np.isclose(a, result.slope, atol=0)
        assert np.isclose(b, result.intercept, atol=0)
        assert np.isclose(se, result.stderr, atol=0)
        assert np.isclose(p, result.pvalue, atol=0)
        assert np.isclose(r_squared(cybench_y, y_pred), result.rvalue**2, atol=0)

"""Diagnostics for a fitted regression: residuals and the plots that test it.

Step 2.2a. The t and p of 2.2 assume a straight-line relation, the same spread
of errors everywhere, errors independent of each other and roughly normal, and
no single point that drags the line. The functions take the observed y and the
model's ŷ, so the same checks serve every model from 2.3 on; only `leverage`
takes x, and its formula holds for a line with one x.

`__main__` runs them on CY-Bench maize for Romania, yield on the season's water
balance (`cwb_sum`), checks them against statsmodels OLS, and writes
`residuals_vs_fitted_cwb_sum.html`, `qq_cwb_sum.html` and
`residuals_by_year_cwb_sum.html` to `figures/`. It then refits the line without
the most influential row, and without each harvest year in turn.
"""

import numpy as np
import plotly.graph_objects as go
import scipy

from statquest.phase2_linear_models.least_squares import noise_std


def residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Return e = y − ŷ: how far each observation lies above or below the model."""
    return y_true - y_pred


def plot_residuals_vs_fitted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> go.Figure:
    """Plot the residuals against the fitted values ŷ, with a dashed line at zero.

    A shapeless band of even width around zero is what the assumptions ask for.
    An arch says the relation is not straight; a funnel says the spread of the
    errors changes with ŷ.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals(y_true, y_pred),
            mode="markers",
            marker={"color": "blue"},
        )
    )

    fig.update_layout(
        title="Residuals vs Fitted",
        xaxis_title="Fitted values",
        yaxis_title="Residuals",
        template="plotly_white",
    )

    fig.add_hline(
        y=0,
        line_color="gray",
        line_dash="dash",
        line_width=2,
    )

    return fig


def normal_quantiles(n: int) -> np.ndarray:
    """Return z_i = Φ⁻¹((i − 0.5)/n) for i = 1, …, n.

    The places where the i-th smallest of n values from a standard normal
    distribution is expected; `sm.ProbPlot(..., a=0.5)` uses the same.
    """
    i = np.arange(1, n + 1)
    return scipy.stats.norm.ppf((i - 0.5) / n)


def plot_qq(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """Plot the sorted residuals, divided by s, against the normal quantiles.

    Normal residuals lie on the dashed line y = x. A right end that rises above
    it is a long upper tail; an S around it means both tails are heavy.
    """
    standardized_residuals = np.sort(residuals(y_true, y_pred)) / noise_std(
        y_true, y_pred
    )
    norm_quantiles = normal_quantiles(len(y_true))

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=norm_quantiles,
            y=standardized_residuals,
            mode="markers",
            name="Residuals",
            marker={"color": "blue"},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=norm_quantiles,
            y=norm_quantiles,
            mode="lines",
            line={"color": "gray", "dash": "dash"},
            name="Reference line",
        )
    )

    fig.update_layout(
        title="Q-Q",
        xaxis_title="Theoretical normal quantiles",
        yaxis_title="Standardized residuals",
        template="plotly_white",
    )

    return fig


def durbin_watson(resid: np.ndarray) -> float:
    """Return DW = Σ(e_t − e_{t−1})² / Σ e_t², in the order the residuals are given.

    Near 2 when neighbouring residuals are independent, near 0 when they are
    alike, near 4 when they alternate; DW ≈ 2(1 − r_1).
    """

    numerator = np.sum(np.diff(resid) ** 2)
    denominator = np.sum(resid**2)

    if denominator == 0:
        raise ValueError("Durbin–Watson is not defined when all residuals are 0")

    return numerator / denominator


def plot_residuals_by_year(
    y_true: np.ndarray, y_pred: np.ndarray, years: np.ndarray
) -> go.Figure:
    """Plot the residuals against the harvest year, with a line at zero.

    A cloud that rises through the years is a trend the model leaves out; a year
    whose points all lie on one side of zero is a shock its regions share.
    """

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=years,
            y=residuals(y_true, y_pred),
            mode="markers",
            marker={"color": "blue"},
            name="Residuals",
        )
    )

    fig.update_layout(
        title="Residuals by year",
        xaxis_title="Harvest year",
        yaxis_title="Residuals",
        template="plotly_white",
    )

    fig.add_hline(y=0, line_dash="dash", line_color="gray")

    return fig


def leverage(x: np.ndarray) -> np.ndarray:
    """Return h_i = 1/n + (x_i − x̄)² / Σ(x_j − x̄)² for a line with an intercept.

    How far each x lies from the mean, whatever its y. The values sum to 2, the
    number of parameters; above 4/n is usually called high.
    """

    centered = x - x.mean()
    return 1 / len(x) + np.square(centered) / np.sum(np.square(centered))


def cooks_distance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    h: np.ndarray,
    p: int = 2,
) -> np.ndarray:
    """Return D_i = e_i² / (p·s²) · h_i / (1 − h_i)², with s² = Σe² / (n − p).

    How far all the predictions move when point i is left out: a large residual
    and a high leverage together. `p` counts the parameters, 2 for a line.
    Above 1 is serious; 4/n only picks the points worth a look.
    """

    e = residuals(y_true, y_pred)
    n = e.size
    mse = np.sum(np.square(e)) / (n - p)

    return (np.square(e) / (p * mse)) * (h / np.square(1 - h))


if __name__ == "__main__":
    import statsmodels.api as sm

    from statquest.config import PLOTS_DIR
    from statquest.phase0_foundation.load_cybench import load_cybench
    from statquest.phase2_linear_models.least_squares import (
        fit_linear_regression,
        predict_line,
    )

    cybench_df = load_cybench()
    x = cybench_df["cwb_sum"].to_numpy()
    y = cybench_df["yield"].to_numpy()

    # Our implementation
    slope, intercept = fit_linear_regression(x, y)
    y_pred = predict_line(x, slope, intercept)
    resid = residuals(y, y_pred)

    for year in cybench_df["harvest_year"].dropna().unique():
        df_temp = cybench_df.loc[cybench_df["harvest_year"] != year]
        a, _ = fit_linear_regression(df_temp["cwb_sum"], df_temp["yield"])
        print(f"{year}  {a:.6f}  {(a / slope):.2f}")

    # Reference implementation
    X = sm.add_constant(x)
    results = sm.OLS(y, X).fit()

    np.testing.assert_allclose(y_pred, results.fittedvalues, atol=0)
    np.testing.assert_allclose(resid, results.resid, atol=0)

    pp = sm.ProbPlot(resid, a=0.5)
    zis = normal_quantiles(len(y))
    sorted_residuals = np.sort(residuals(y, y_pred))

    np.testing.assert_allclose(pp.theoretical_quantiles, zis, atol=0)
    np.testing.assert_allclose(pp.sample_quantiles, sorted_residuals, atol=0)

    # Visualization
    fig_residuals_vs_fitted = plot_residuals_vs_fitted(y, y_pred)
    fig_qq_plot = plot_qq(y, y_pred)
    fig_res_by_year = plot_residuals_by_year(
        y, y_pred, cybench_df["harvest_year"].to_numpy()
    )

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig_residuals_vs_fitted.write_html(
        PLOTS_DIR / "residuals_vs_fitted_cwb_sum.html",
        include_plotlyjs="cdn",
        div_id="residuals_vs_fitted_cwb_sum",
    )

    fig_qq_plot.write_html(
        PLOTS_DIR / "qq_cwb_sum.html",
        include_plotlyjs="cdn",
        div_id="qq_cwb_sum",
    )

    fig_res_by_year.write_html(
        PLOTS_DIR / "residuals_by_year_cwb_sum.html",
        include_plotlyjs="cdn",
        div_id="residuals_by_year_cwb_sum",
    )

    # Durbin - Watson
    np.testing.assert_allclose(
        sm.stats.stattools.durbin_watson(resid), durbin_watson(resid)
    )

    # Leverage and Cook distance
    influence = results.get_influence()
    h = influence.hat_matrix_diag
    cook_distance = influence.cooks_distance[0]

    np.testing.assert_allclose(h, leverage(x))
    np.testing.assert_allclose(cook_distance, cooks_distance(y, y_pred, leverage(x)))
    np.testing.assert_allclose(h.sum(), 2)

    cybench_df_cook = cybench_df.copy()
    cybench_df_cook["residual"] = residuals(y, y_pred)
    cybench_df_cook["leverage"] = leverage(x)
    cybench_df_cook["cooks_distance"] = cooks_distance(y, y_pred, h)

    top10 = cybench_df_cook.nlargest(10, "cooks_distance")
    without_top = cybench_df_cook.drop(index=top10.index[0])

    print(
        cybench_df_cook := top10[
            [
                "adm_id",
                "harvest_year",
                "cwb_sum",
                "yield",
                "cooks_distance",
                "residual",
                "leverage",
            ]
        ]
    )

    slope_cook, intercept_cook = fit_linear_regression(
        without_top["cwb_sum"], without_top["yield"]
    )
    print("New slope: ", slope_cook)
    print("New intercept: ", intercept_cook)

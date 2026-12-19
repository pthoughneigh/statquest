"""Diagnostics for a fitted regression: residuals and the plots that test it.

Step 2.2a. The t and p of 2.2 assume a straight-line relation, the same spread
of errors everywhere, errors independent of each other and roughly normal, and
no single point that drags the line. The functions take the observed y and the
model's ŷ, not x, so the same checks serve every model from 2.3 on.

`__main__` runs them on CY-Bench maize for Romania, yield on the season's water
balance (`cwb_sum`), checks them against statsmodels OLS, and writes
`figures/residuals_vs_fitted_cwb_sum.html`.
"""

import numpy as np
import plotly.graph_objects as go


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

    # Reference implementation
    X = sm.add_constant(x)
    results = sm.OLS(y, X).fit()

    np.testing.assert_allclose(y_pred, results.fittedvalues, atol=0)
    np.testing.assert_allclose(resid, results.resid, atol=0)

    # Visualization
    fig = plot_residuals_vs_fitted(y, y_pred)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig.write_html(
        PLOTS_DIR / "residuals_vs_fitted_cwb_sum.html", include_plotlyjs="cdn"
    )

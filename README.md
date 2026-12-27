# StatQuest, by hand

Statistics and machine learning from the StatQuest YouTube course by Josh Starmer, implemented step by step in NumPy and pandas: first on one plant-disease dataset, then, from phase 2, on synthetic data where the right answer is known in advance and on real maize yields. scikit-learn, scipy and statsmodels check my results, and take over where writing it by hand would only cost time.

Work in progress: the latest step is 2.2a, diagnostics and intervals for simple linear regression.

## Data

[Soybean (Large)](https://archive.ics.uci.edu/dataset/90/soybean+large) from the UCI Machine Learning Repository: 307 plants, 35 categorical attributes (most of them symptoms, the rest describing the season and the field; some nominal, some ordinal) and 19 diseases, with missing values.

From phase 2 on, synthetic yields from `phase2_linear_models/data_generator.py`: a line chosen in advance plus normal noise, so the true slope is known before any method runs.

From step 2.2 on, [CY-Bench](https://zenodo.org/records/17279151) v1.10, a crop-yield benchmark, for maize in Romania: yields per region (t/ha) from 1998 to 2020, daily AgERA5 weather from 2001, and a crop calendar with the start and end of the growing season. `phase0_foundation/load_cybench.py` sums the daily weather over each region's season and joins it to the yields: 820 region-years, 42 regions (41 counties and Bucharest), 2001 to 2020. Four Bucharest rows with a harvest area of 0 ha, where no maize was grown, are left out.

## Progress

| Step | Topic | Code |
| --- | --- | --- |
| 0.2–0.4 | Loading the data, attribute types, missing values | `phase0_foundation/load_soyabeans.py` |
| 0.5 | Linear algebra in NumPy | no code |
| 1.2 | Distances: Hamming, Euclidean, Manhattan, Gower | `phase1_evaluation/distances.py` |
| 1.3 | k-nearest neighbours against a majority-class baseline | `phase1_evaluation/knn.py`, `baseline.py` |
| 1.4–1.5 | Confusion matrix; precision, recall, specificity, F1; averaging across classes | `phase1_evaluation/metrics.py` |
| 1.6 | ROC curves and AUC | `phase1_evaluation/metrics.py` |
| 1.7 | Train/test, k-fold, stratified k-fold, leave-one-group-out and temporal splits | `phase1_evaluation/splits.py` |
| 1.8 | Bias and variance: training vs. validation error by k | `phase1_evaluation/bias_variance.py` |
| 2.1 | Least squares: residuals, sums of squares, R², a grid search over slopes, a data generator with a known answer | `phase2_linear_models/least_squares.py`, `data_generator.py` |
| 2.1a | The p-value from zero: a world where the dose does nothing, z, degrees of freedom and Student's t | no code |
| 2.2 | Simple linear regression: the closed form for slope and intercept, the slope's standard error, t and p, all checked against `scipy.stats.linregress`; CY-Bench maize yields for Romania regressed on four seasonal weather variables | `phase2_linear_models/least_squares.py`, `phase0_foundation/load_cybench.py` |
| 2.2a | Diagnostics and intervals: residual plots, Q-Q plot, Durbin–Watson, leverage and Cook's distance; the confidence interval for the slope and for the line, and the prediction interval, all checked against statsmodels | `phase2_linear_models/diagnostics.py`, `intervals.py` |

## Results so far

Leave-one-out kNN with k = 5 on the 266 plants without missing values (15 diseases), as measured in step 1.6:

| Distance | Accuracy | Macro precision | Macro recall | Macro F1 | Macro AUC |
| --- | --- | --- | --- | --- | --- |
| Gower | 0.8985 | 0.9364 | 0.9233 | 0.9261 | 0.9845 |
| Manhattan | 0.8684 | 0.9213 | 0.8800 | 0.8868 | 0.9900 |
| Hamming | 0.8609 | 0.8992 | 0.8658 | 0.8708 | 0.9910 |
| Euclidean | 0.8383 | 0.8766 | 0.8292 | 0.8374 | 0.9769 |

Always guessing the most common disease scores 0.1504 accuracy on the same plants. Gower leads on every measure except macro AUC; that gap comes from two plants that got no vote for their own class. Gower is also the only one of the four distances that can run on all 307 plants, missing values included.

![Training vs. validation error by k](figures/gower_knn_error_by_k.png)

*Training vs. 10-fold stratified cross-validation error for k = 1 to 50 (step 1.8).*

![ROC curves for two diseases](figures/gower_knn_per_class_roc.png)

*ROC curves for brown-spot and frog-eye-leaf-spot, with the kNN operating point marked (step 1.6).*

![Least squares on five plots](figures/least_squares_visualization.png)

*Five plots with the mean line, the best line and its residuals, and the sum of squares for every slope (step 2.1). On a thousand generated fields the grid search finds the true slope 2 on average, with a spread of 0.184 that matches σ/√Σ(x − x̄)².*

Maize in Romania, 820 region-years (step 2.2): the yield regressed on each of four seasonal weather variables, one at a time.

| x, over the growing season | Slope | p | R² |
| --- | --- | --- | --- |
| Water balance, precipitation minus evapotranspiration (sum, mm) | +0.090 t/ha per 100 mm | 0.0028 | 0.0109 |
| Precipitation (sum, mm) | +0.100 t/ha per 100 mm | 0.022 | 0.0064 |
| Daily maximum temperature (mean, °C) | −0.026 t/ha per °C | 0.43 | 0.0008 |
| Solar radiation (sum) | −0.025 t/ha per 100 MJ/m² | 0.32 | 0.0012 |

The water balance explains the most of the four, and still only 1.1% of the spread in yields. With 820 region-years even a weak slope gets a small p-value: for one x, t² = (n − 2)·R²/(1 − R²). The slopes for temperature and radiation cannot be told apart from zero.

How far the water-balance line can be trusted (step 2.2a):

- **The regions of one year move together.** Durbin–Watson is 0.99, where independent errors give about 2, and the year means alone explain 68% of the variance of the residuals. In 2007 and 2012 every region lies below the line, in 2018 every region above it.
- **No single region-year drags the line, but whole years do.** Leaving out the most influential row changes the slope by 6%. Without 2012 the slope falls to 42% of its value, without 2007 to 49%, and without 2018 it rises by half.
- **The usual interval for the slope is too narrow.** It runs from 0.03 to 0.15 t/ha per 100 mm if the 820 rows count as independent, and from −0.11 to 0.29 with each year treated as one group, so this model alone cannot show that the water balance matters.
- **One region's yield is far less certain than the average.** At a water balance of −250 mm the average yield lies between 3.9 and 4.1 t/ha, a single region's between 1.0 and 7.0. Such prediction intervals hold 767 of the 820 yields (93.5%), but 50 of the 53 misses come from 2007 and 2017–2019.

On synthetic data with independent errors, 95.21% of 10,000 intervals for the slope hold the true one, as a 95% interval should.

## Running it

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Download `soybean-large.data` from the [UCI page](https://archive.ics.uci.edu/dataset/90/soybean+large) and save it as `data/raw/soybeans/soybean-large.data` (the `data/` folder is not tracked). For the maize data, download `cybench-data.zip` (v1.10, 6.2 GB) from [Zenodo](https://zenodo.org/records/17279151) and extract only the `maize/RO` folder, nine files named `<variable>_maize_RO.csv`, into `data/raw/cy_bench/RO`. Then run any step as a module:

```bash
uv run python -m statquest.phase0_foundation.load_soyabeans
uv run python -m statquest.phase0_foundation.load_cybench
uv run python -m statquest.phase1_evaluation.distances
uv run python -m statquest.phase1_evaluation.baseline
uv run python -m statquest.phase1_evaluation.knn
uv run python -m statquest.phase1_evaluation.bias_variance
uv run python -m statquest.phase2_linear_models.data_generator
uv run python -m statquest.phase2_linear_models.least_squares
uv run python -m statquest.phase2_linear_models.diagnostics
uv run python -m statquest.phase2_linear_models.intervals
```

Plots are written to `figures/`.

## Project structure

```
statquest/
├── data/raw/                 # soybeans/ and cy_bench/RO/ go here (not tracked)
├── figures/                  # plots written by the scripts
└── src/statquest/
    ├── config.py             # data and figure paths, shared column lists
    ├── phase0_foundation/
    │   ├── load_cybench.py
    │   └── load_soyabeans.py
    ├── phase1_evaluation/
    │   ├── baseline.py
    │   ├── bias_variance.py
    │   ├── distances.py
    │   ├── knn.py
    │   ├── metrics.py
    │   └── splits.py
    └── phase2_linear_models/
        ├── data_generator.py
        ├── diagnostics.py
        ├── intervals.py
        └── least_squares.py
```
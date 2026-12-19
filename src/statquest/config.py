"""Paths to the data and the figures, and column lists shared between steps."""

from pathlib import Path

# Data Directory
DATA_DIR = Path(__file__).parents[2] / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

# Soyabeans Data
SOYBEANS_DIR = RAW_DATA_DIR / "soybeans"
SOYBEANS_DATA = SOYBEANS_DIR / "soybean-large.data"

# CY Bench Directory
CY_BENCH_DIR = RAW_DATA_DIR / "cy_bench"
CY_BENCH_RO_DIR = CY_BENCH_DIR / "RO"

# Figures directory
PLOTS_DIR = Path(__file__).parents[2] / "figures"

# Linear regression columns
REGRESSION_COLUMNS = ["cwb_sum", "prec_sum", "tmax_mean", "rad_sum"]

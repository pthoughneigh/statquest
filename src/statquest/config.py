from pathlib import Path

DATA_DIR = Path(__file__).parents[2] / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CY_BENCH_DIR = RAW_DATA_DIR / "cy_bench"
CY_BENCH_RO_DIR = CY_BENCH_DIR / "RO"

REGRESSION_COLUMNS = ["cwb_sum", "prec_sum", "tmax_mean", "rad_sum"]

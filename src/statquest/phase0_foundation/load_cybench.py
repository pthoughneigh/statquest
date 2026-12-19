"""Load CY-Bench maize data for Romania: yields joined with the season's weather.

CY-Bench v1.10 (Zenodo record 17279151), the `maize/RO` folder, read from
`CY_BENCH_RO_DIR`. Three of its files are used: yields per region and harvest
year, daily AgERA5 weather per region, and the crop calendar with the start
(`sos`) and end (`eos`) of the growing season as days of the year.

The daily weather is reduced to one row per region and year over the growing
season and joined to the yields: 820 region-years, 42 regions (41 counties and
Bucharest), 2001 to 2020. The 122 yields of 1998 to 2000 have no weather and
drop out of the join. Four rows of Bucharest (RO321: 2016, 2018, 2019 and
2020) have a harvest area of 0 ha: no maize was grown, so their yield of 0 is
not a measurement, and they are dropped before the join.
"""

from pathlib import Path

import pandas as pd

from statquest.config import CY_BENCH_RO_DIR

METEO_PATH = CY_BENCH_RO_DIR / "meteo_maize_RO.csv"
CROP_CALENDAR_PATH = CY_BENCH_RO_DIR / "crop_calendar_maize_RO.csv"
YIELD_PATH = CY_BENCH_RO_DIR / "yield_maize_RO.csv"


def _load_csv(path: Path) -> pd.DataFrame:
    """Read one CY-Bench CSV with pandas' defaults; the files have no missing values."""
    return pd.read_csv(path)


def _seasonal_weather(meteo: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Sum or average the daily weather over each region's growing season.

    Returns one row per region (`adm_id`) and year (`harvest_year`) with
    `cwb_sum` (climatic water balance, precipitation minus reference
    evapotranspiration, mm), `prec_sum` (precipitation, mm), `tmax_mean` (mean
    daily maximum temperature, °C) and `rad_sum` (solar radiation, J/m²).
    Every season lies inside one calendar year (days 113 to 307), so the
    calendar year of its days is the harvest year.
    """
    meteo = meteo.copy()

    meteo_dates = pd.to_datetime(meteo["date"], format="%Y%m%d")

    meteo["harvest_year"] = meteo_dates.dt.year
    meteo["day_of_year"] = meteo_dates.dt.dayofyear

    meteo_calendar_df = meteo.merge(
        calendar,
        how="inner",
        on="adm_id",
        validate="many_to_one",
    )

    # Growing season: the whole days d with sos <= d <= eos, i.e. from
    # ceil(sos) to floor(eos). sos and eos are decimal days of the year from an
    # averaged crop calendar; day_of_year is the ordinal day, 1 = 1 January.
    # RO111 (sos 116.168, eos 302.056): days 117 to 302, 27 April to 29 October
    # in 2001, 186 days. Days are counted by number, not by date, so in a leap
    # year the season falls one calendar day earlier (2004: 26 April to 28 October).
    growing_season_mask = meteo_calendar_df["day_of_year"].between(
        meteo_calendar_df["sos"],
        meteo_calendar_df["eos"],
        inclusive="both",
    )

    seasonal_meteo_df = meteo_calendar_df.loc[growing_season_mask]

    return seasonal_meteo_df.groupby(
        by=["adm_id", "harvest_year"],
        as_index=False,
    ).agg(
        cwb_sum=("cwb", "sum"),
        prec_sum=("prec", "sum"),
        tmax_mean=("tmax", "mean"),
        rad_sum=("rad", "sum"),
    )


def load_cybench() -> pd.DataFrame:
    """Return the 820 region-years: the seasonal weather joined to the yields.

    Yield rows with a harvest area of 0 ha are dropped first. The join is inner
    on `adm_id` and `harvest_year`, so only region-years with both weather and a
    yield remain. Columns: `adm_id`, `harvest_year`, the four seasonal columns
    of `_seasonal_weather`, and the yield file's columns, among them `yield`
    (t/ha), `harvest_area` (ha) and `production` (t). `production` is `yield`
    times `harvest_area`, so it is never a predictor of yield.
    """
    meteo_df = _load_csv(METEO_PATH)
    crop_calendar_df = _load_csv(CROP_CALENDAR_PATH)
    yields_df = _load_csv(YIELD_PATH)
    yields_df = yields_df[yields_df["harvest_area"] > 0]

    aggregated_meteo_df = _seasonal_weather(
        meteo_df,
        crop_calendar_df,
    )

    return aggregated_meteo_df.merge(
        yields_df,
        how="inner",
        on=["adm_id", "harvest_year"],
        validate="one_to_one",
    )


if __name__ == "__main__":
    pd.set_option("display.max_columns", None)

    yield_df = _load_csv(YIELD_PATH)
    cybench_df = load_cybench()

    print(f"Original yield records: {len(yield_df)}")
    print(f"Merged dataset records: {len(cybench_df)}")

    print(
        f"Year range: "
        f"{cybench_df['harvest_year'].min()} - "
        f"{cybench_df['harvest_year'].max()}"
    )

    print(f"Number of regions: {cybench_df['adm_id'].nunique()}")

    print(
        "Rows in yield file with years 1998-2000: ",
        yield_df["harvest_year"].between(1998, 2000).sum(),
    )

    print(cybench_df.head())

## **Usage Example**

Here is the granular, step-by-step guide to executing the end-to-end pipeline for **"Weekend Crypto Volatility and Monday Market Risk"** (Ebadollahyvahed and Umeorah, 2026). The example generates the six input structures synthetically, reads the study configuration from `config.yaml`, validates everything with the pipeline's own gates, and executes the study through the top-level orchestrator `run_task_19`.

**Assumptions.**

1. **A single notebook.** All callables of Tasks 1 to 28 are defined in one Jupyter notebook, `weekend_crypto_volatility_and_monday_market_risk_draft.ipynb`, and are in scope; there is no folder of `.py` modules to import. Run the notebook's cells first, then the cells below.
2. **How the orchestrator finds the callables.** `run_task_19` builds a callable contract and resolves every stage callable by its module path, `task_responses.task_N:<name>`, through `importlib.import_module`. The registry cell that follows the notebook's imports cell registers an in-memory `task_responses` package that serves each `task_N` module from the notebook's own Task N cell, so no `.py` files are needed. Run the notebook's cells in order before calling the orchestrator.
3. **Network access.** Stage 3 of the pipeline acquires the six OHLC feeds and the VIX with `yfinance` and the two spot-ETF flow tables from Farside Investors. The estimates are therefore computed from the vendor data; the synthetic frames below enter wherever a stage binds `frames` (Stage 1 validation, the Stage 6 reference tables, Stages 9 and 15), and they let you check every input contract offline.
4. **Runtime.** `run_task_19` runs all sixteen stages three times, once per variance estimator, including the walk-forward machine-learning benchmark. Steps 1 to 3 below run offline in under a minute; Step 4 is a long run.
5. **`config.yaml`** is in the working directory. It is a leaf-for-leaf copy of `STUDY_CONFIG`.

### **Step 1: Synthetic Data Generation (the six input structures)**

The study consumes six `pd.DataFrame` structures: `df_ohlc`, `df_vix`, `df_etf_flows`, `df_sessions`, `df_holidays` and `df_events`. The generators below reproduce their declared schemas exactly and the calendar facts on which the identification rests.

**Methodology:**

1.  **Calendars.** Crypto bars exist on every calendar day; the S&P 500, gold futures and IEF trade on NYSE sessions only. The NYSE calendar is built by rule (New Year, Martin Luther King Jr. Day, Washington's Birthday, Good Friday, Memorial Day, Juneteenth from 2022, Independence Day, Labor Day, Thanksgiving, Christmas, with weekend observance) plus the two National Days of Mourning of 2018 and 2025. Early closes are flagged as short sessions, not closures.
2.  **Holiday roles.** A Monday full-day closure is a `MAIN_SAMPLE_DROP`; its first subsequent trading day is a `PLACEBO_REOPENING`. From 11 January 2024 the calendar yields exactly the eleven dropped Mondays the study expects.
3.  **Prices.** Log prices follow a random walk whose variance follows a GARCH(1,1) recursion, $\sigma_{t}^{2}=w+a\varepsilon_{t-1}^{2}+b\sigma_{t-1}^{2}$ with $a=0.08$ and $b=0.90$, so the series show volatility clustering; daily volatilities match the Table 1 magnitudes (3.5 percent for Bitcoin, 0.43 percent for IEF). Crypto and S&P 500 bars open at the previous close, which the Task 6 bar-cut verification requires; gold futures and IEF carry small overnight gaps. Highs and lows extend the open-close body, so every bar satisfies the OHLC dominance identities.
4.  **Adjusted close.** `adj_close` equals `close` for five assets and diverges by about 2 percent for IEF, as the study's assertions expect.
5.  **VIX, flows, sessions, events.** The log VIX is a mean-reverting AR(1) around $\ln 18$ with zero volume; fund flows are heavy-tailed (Student $t$ with 3 degrees of freedom) from each class's first trading day (11 January 2024 for Bitcoin funds, 23 July 2024 for Ether funds); the session table holds one half-open row per daylight-saving regime; the event table holds the dated institutional events, with month-precision events marked as interpretive only.
6.  **Generator.** NumPy's seeded `Generator` replaces Faker: every value here is numerical or calendar-based, and a seed makes the frames reproducible.

```python
# Import the typing names used in the signatures.
from typing import Any

# Import NumPy for the seeded random generator and the price arithmetic.
import numpy as np
# Import pandas for the frames.
import pandas as pd

# Fix the seed so that every synthetic frame is reproducible.
SEED: int = 20260611
# Fix the acquisition window that Task 3 freezes (2017-09-01 to 2026-06-30).
WINDOW_START: pd.Timestamp = pd.Timestamp("2017-09-01")
# Fix the last date of the acquisition window.
WINDOW_END: pd.Timestamp = pd.Timestamp("2026-06-30")
# Declare the three cryptocurrency tickers, which trade on every calendar day.
CRYPTO: tuple[str, ...] = ("BTC-USD", "ETH-USD", "XRP-USD")
# Declare the three traditional tickers, which trade on NYSE sessions only.
TRADITIONAL: tuple[str, ...] = ("^GSPC", "GC=F", "IEF")
# Declare a plausible starting price per ticker in September 2017.
START_PRICE: dict[str, float] = {
    "BTC-USD": 4700.0, "ETH-USD": 390.0, "XRP-USD": 0.25,
    "^GSPC": 2470.0, "GC=F": 1320.0, "IEF": 107.0,
}
# Declare a plausible daily return volatility per ticker (Table 1 magnitudes).
DAILY_VOL: dict[str, float] = {
    "BTC-USD": 0.035, "ETH-USD": 0.045, "XRP-USD": 0.056,
    "^GSPC": 0.012, "GC=F": 0.011, "IEF": 0.0043,
}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    """
    Return the n-th given weekday of a month (n = -1 gives the last one).

    Parameters
    ----------
    year, month : int
        The calendar month.
    weekday : int
        Monday is 0 and Sunday is 6.
    n : int
        The occurrence, counted from 1, or -1 for the last occurrence.

    Returns
    -------
    pd.Timestamp
        The requested date.
    """
    # Enumerate the days of the month.
    days = pd.date_range(f"{year}-{month:02d}-01", periods=31, freq="D")
    # Keep the days of the month that fall on the weekday.
    hits = [d for d in days if d.month == month and d.dayofweek == weekday]
    # Return the requested occurrence.
    return hits[n] if n < 0 else hits[n - 1]


def _easter(year: int) -> pd.Timestamp:
    """
    Return Western Easter Sunday by the anonymous Gregorian algorithm.

    Parameters
    ----------
    year : int
        The year.

    Returns
    -------
    pd.Timestamp
        Easter Sunday of that year.
    """
    # Compute the golden number and the century terms.
    a, b, c = year % 19, year // 100, year % 100
    # Compute the leap-year corrections.
    d, e = b // 4, b % 4
    # Compute the moon-orbit correction.
    g = (8 * b + 13) // 25
    # Compute the epact.
    h = (19 * a + b - d - g + 15) % 30
    # Compute the weekday corrections.
    i, k = c // 4, c % 4
    # Compute the days to the following Sunday.
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    # Compute the month correction.
    m = (a + 11 * h + 19 * l_) // 433
    # Compute the month and the day.
    month = (h + l_ - 7 * m + 90) // 25
    # Compute the day of the month.
    day = (h + l_ - 7 * m + 33 * month + 19) % 32
    # Return the date.
    return pd.Timestamp(year=year, month=month, day=day)


def _observed(day: pd.Timestamp) -> pd.Timestamp:
    """
    Move a fixed-date holiday to its NYSE observed weekday.

    Parameters
    ----------
    day : pd.Timestamp
        The nominal holiday date.

    Returns
    -------
    pd.Timestamp
        Friday for a Saturday holiday, Monday for a Sunday holiday.
    """
    # Saturday holidays are observed on the preceding Friday.
    if day.dayofweek == 5:
        # Return the Friday.
        return day - pd.Timedelta(days=1)
    # Sunday holidays are observed on the following Monday.
    if day.dayofweek == 6:
        # Return the Monday.
        return day + pd.Timedelta(days=1)
    # Weekday holidays are observed on the day itself.
    return day


def nyse_calendar_records(
    start: pd.Timestamp, end: pd.Timestamp
) -> list[tuple[pd.Timestamp, str, bool, bool]]:
    """
    Build the NYSE full-day closures and early closes inside a window.

    Parameters
    ----------
    start, end : pd.Timestamp
        The inclusive window.

    Returns
    -------
    list of tuple
        ``(date, holiday_name, closed_full_day, short_session)`` records,
        sorted by date.

    Raises
    ------
    ValueError
        If the window is inverted.
    """
    # Refuse an inverted window.
    if start > end:
        # Name both bounds.
        raise ValueError(f"inverted window: {start} > {end}")
    # Collect the records.
    records: list[tuple[pd.Timestamp, str, bool, bool]] = []
    # Walk every year the window touches.
    for year in range(start.year, end.year + 1):
        # The rule-based full-day closures of the year.
        closures = [
            (_observed(pd.Timestamp(year, 1, 1)), "New Year's Day"),
            (_nth_weekday(year, 1, 0, 3), "Martin Luther King Jr. Day"),
            (_nth_weekday(year, 2, 0, 3), "Washington's Birthday"),
            (_easter(year) - pd.Timedelta(days=2), "Good Friday"),
            (_nth_weekday(year, 5, 0, -1), "Memorial Day"),
            (_observed(pd.Timestamp(year, 7, 4)), "Independence Day"),
            (_nth_weekday(year, 9, 0, 1), "Labor Day"),
            (_nth_weekday(year, 11, 3, 4), "Thanksgiving Day"),
            (_observed(pd.Timestamp(year, 12, 25)), "Christmas Day"),
        ]
        # Juneteenth is an NYSE holiday from 2022 onward.
        if year >= 2022:
            # Add it with its observed date.
            closures.append(
                (_observed(pd.Timestamp(year, 6, 19)), "Juneteenth")
            )
        # Keep only weekday closures (a Saturday New Year is not moved).
        records += [
            (d, n, True, False) for d, n in closures if d.dayofweek < 5
        ]
        # The early closes: 3 July, the day after Thanksgiving, 24 December.
        early = [
            (pd.Timestamp(year, 7, 3), "Independence Day eve (early close)"),
            (_nth_weekday(year, 11, 3, 4) + pd.Timedelta(days=1),
             "Day after Thanksgiving (early close)"),
            (pd.Timestamp(year, 12, 24), "Christmas Eve (early close)"),
        ]
        # Keep the weekday early closes that are not full closures.
        full = {d for d, _, _, _ in records}
        # Append them as short sessions.
        records += [
            (d, n, False, True) for d, n in early
            if d.dayofweek < 5 and d not in full
        ]
    # Add the two ad hoc National Days of Mourning in the window.
    records += [
        (pd.Timestamp("2018-12-05"),
         "National Day of Mourning (G. H. W. Bush)", True, False),
        (pd.Timestamp("2025-01-09"), "National Day of Mourning (J. Carter)",
         True, False),
    ]
    # Keep the records inside the window, sorted by date.
    return sorted(r for r in records if start <= r[0] <= end)


def generate_df_holidays(
    start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """
    Generate ``df_holidays`` with the main-sample drops and placebo rows.

    A Monday full-day closure is a ``MAIN_SAMPLE_DROP``; the first
    subsequent trading day is added as a ``PLACEBO_REOPENING`` row.

    Parameters
    ----------
    start, end : pd.Timestamp
        The inclusive window.

    Returns
    -------
    pd.DataFrame
        The six declared columns, sorted by date.
    """
    # Build the calendar records.
    base = nyse_calendar_records(start, end)
    # The full-day closure dates.
    closed = {d for d, _, c, _ in base if c}
    # Collect the rows.
    rows: list[dict[str, Any]] = []
    # Walk the calendar records.
    for day, name, full, short in base:
        # A Monday full-day closure leaves the main weekend tests.
        role = "MAIN_SAMPLE_DROP" if full and day.dayofweek == 0 else None
        # Record the closure or early close.
        rows.append({"date": day, "holiday_name": name,
                     "closed_full_day": full, "short_session": short,
                     "is_monday": day.dayofweek == 0, "sample_role": role})
        # Map a dropped Monday to its first subsequent trading day.
        if role is not None:
            # Step forward to the next weekday that is not closed.
            target = day + pd.Timedelta(days=1)
            # Skip weekends and closures.
            while target.dayofweek >= 5 or target in closed:
                # Advance one day.
                target += pd.Timedelta(days=1)
            # Record the placebo reopening.
            rows.append({"date": target,
                         "holiday_name": f"Placebo reopening after {name}",
                         "closed_full_day": False, "short_session": False,
                         "is_monday": target.dayofweek == 0,
                         "sample_role": "PLACEBO_REOPENING"})
    # Assemble the frame.
    frame = pd.DataFrame(rows).sort_values("date", kind="stable")
    # Cast the date column.
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    # Cast the name column.
    frame["holiday_name"] = frame["holiday_name"].astype("string")
    # Cast the role column to the declared two-level category.
    frame["sample_role"] = pd.Categorical(
        frame["sample_role"],
        categories=["MAIN_SAMPLE_DROP", "PLACEBO_REOPENING"], ordered=True)
    # Return the frame with a clean index.
    return frame.reset_index(drop=True)


def generate_df_ohlc(
    rng: np.random.Generator, holidays: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate the long six-asset daily OHLC panel.

    Prices follow a log random walk whose volatility follows a GARCH(1,1)
    recursion, so the series show volatility clustering. Crypto bars and
    the S&P 500 bars open at the previous close; Task 6's S&P 500
    overnight-gap check expects a genuine gap, so on these frames it
    records a failure and the run continues. Gold futures and IEF carry a
    small overnight gap. High and low extend the open-close body by a random range.

    Parameters
    ----------
    rng : np.random.Generator
        The seeded generator.
    holidays : pd.DataFrame
        ``df_holidays``; its full-day closures are removed from the
        traditional calendar.

    Returns
    -------
    pd.DataFrame
        One row per (asset, date) with the declared columns.

    Raises
    ------
    ValueError
        If ``holidays`` lacks ``date`` or ``closed_full_day``.
    """
    # Require the two holiday columns.
    if not {"date", "closed_full_day"} <= set(holidays.columns):
        # Name the requirement.
        raise ValueError("holidays must carry 'date' and 'closed_full_day'")
    # The full-day closures.
    closed = set(holidays.loc[holidays["closed_full_day"], "date"])
    # Every calendar day of the window (crypto calendar).
    calendar_days = pd.date_range(WINDOW_START, WINDOW_END, freq="D")
    # The NYSE sessions: weekdays that are not full-day closures.
    sessions = pd.DatetimeIndex(
        [d for d in calendar_days if d.dayofweek < 5 and d not in closed])
    # The ingestion stamp shared by every row (naive, UTC wall clock).
    ingest = pd.Timestamp("2026-07-01 09:00")
    # Collect one frame per asset.
    frames: list[pd.DataFrame] = []
    # Walk the six assets.
    for asset in CRYPTO + TRADITIONAL:
        # The asset's own calendar.
        dates = calendar_days if asset in CRYPTO else sessions
        # The number of bars.
        n = len(dates)
        # The long-run daily variance.
        omega_bar = DAILY_VOL[asset] ** 2
        # GARCH(1,1): sigma2_t = w + a * eps2_{t-1} + b * sigma2_{t-1}.
        a, b = 0.08, 0.90
        # The intercept that delivers the long-run variance.
        w = omega_bar * (1.0 - a - b)
        # Standard normal shocks.
        z = rng.standard_normal(n)
        # The conditional variances.
        sigma2 = np.empty(n)
        # The open-to-close log returns.
        ret = np.empty(n)
        # Start at the long-run variance.
        sigma2[0] = omega_bar
        # Run the recursion.
        for t in range(n):
            # Update the variance from the previous shock.
            if t > 0:
                # Apply the GARCH(1,1) recursion.
                sigma2[t] = w + a * ret[t - 1] ** 2 + b * sigma2[t - 1]
            # Draw the return.
            ret[t] = np.sqrt(sigma2[t]) * z[t]
        # Overnight gaps: zero for crypto and the index, small otherwise.
        gap_scale = 0.0 if asset in CRYPTO + ("^GSPC",) else 0.2
        # The overnight log gaps.
        gap = gap_scale * np.sqrt(sigma2) * rng.standard_normal(n)
        # The log closes.
        log_close = np.log(START_PRICE[asset]) + np.cumsum(gap + ret)
        # The log opens: the previous close plus the gap.
        log_open = np.concatenate(([np.log(START_PRICE[asset])],
                                   log_close[:-1])) + gap
        # The within-bar extension beyond the body (Parkinson-scaled).
        ext = np.abs(rng.standard_normal((2, n))) * np.sqrt(sigma2) * 0.5
        # The high extends above the higher of open and close.
        high = np.exp(np.maximum(log_open, log_close) + ext[0])
        # The low extends below the lower of open and close.
        low = np.exp(np.minimum(log_open, log_close) - ext[1])
        # The open and close prices.
        open_, close = np.exp(log_open), np.exp(log_close)
        # IEF's adjusted close drifts with distributions (about 2 percent).
        adj = close * (1.0 + np.linspace(-0.02, 0.0, n)) if asset == "IEF" \
            else close.copy()
        # Assemble the asset's frame.
        frames.append(pd.DataFrame({
            "asset": asset, "date": dates,
            "dow": dates.strftime("%a"),
            "calendar": "calendar_day" if asset in CRYPTO
            else "trading_session",
            "open": open_, "high": high, "low": low, "close": close,
            "adj_close": adj,
            "volume": rng.integers(10**6, 10**9, n).astype("int64")
            if asset != "^GSPC" else rng.integers(10**9, 6 * 10**9, n),
            "source_file": f"raw/{asset}.csv", "ingest_ts": ingest,
        }))
    # Stack the six assets in long format.
    panel = pd.concat(frames, ignore_index=True)
    # Record the two OHLC dominance assertions.
    panel["high_ge_oc"] = panel["high"] >= panel[["open", "close"]].max(axis=1)
    # Record the lower dominance assertion.
    panel["low_le_oc"] = panel["low"] <= panel[["open", "close"]].min(axis=1)
    # Every row starts as retained.
    panel["row_status"] = "KEPT"
    # Cast the categorical columns.
    for column in ("asset", "dow", "calendar", "row_status"):
        # Cast to category.
        panel[column] = panel[column].astype("category")
    # Cast the provenance string.
    panel["source_file"] = panel["source_file"].astype("string")
    # Cast the volume to int64.
    panel["volume"] = panel["volume"].astype("int64")
    # Return the panel.
    return panel


def generate_df_vix(
    rng: np.random.Generator, ohlc: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate ``df_vix`` on the S&P 500 sessions.

    The log VIX follows a mean-reverting AR(1) around ln(18), so levels
    stay in the 10 to 80 band; the volume is identically zero.

    Parameters
    ----------
    rng : np.random.Generator
        The seeded generator.
    ohlc : pd.DataFrame
        ``df_ohlc``, whose ``^GSPC`` dates define the sessions.

    Returns
    -------
    pd.DataFrame
        One row per session with the declared columns.
    """
    # The S&P 500 sessions.
    dates = pd.DatetimeIndex(ohlc.loc[ohlc["asset"] == "^GSPC", "date"])
    # The number of sessions.
    n = len(dates)
    # The AR(1) log level.
    x = np.empty(n)
    # Start at the long-run mean.
    x[0] = np.log(18.0)
    # Run the recursion.
    for t in range(1, n):
        # Mean-revert towards ln(18) with persistence 0.97.
        x[t] = np.log(18.0) + 0.97 * (x[t - 1] - np.log(18.0)) \
            + 0.07 * rng.standard_normal()
    # The closing level.
    close = np.clip(np.exp(x), 9.0, 85.0)
    # The opening level, near the close.
    open_ = close * np.exp(0.02 * rng.standard_normal(n))
    # Assemble the frame.
    return pd.DataFrame({
        "date": dates, "close": close, "open": open_,
        "high": np.maximum(open_, close) * 1.03,
        "low": np.minimum(open_, close) * 0.97,
        "adj_close": close, "volume": np.zeros(n, dtype="int64"),
        "is_friday": dates.dayofweek == 4,
        "fallback_source_date": pd.NaT,
    })


def generate_df_etf_flows(rng: np.random.Generator) -> pd.DataFrame:
    """
    Generate ``df_etf_flows``: signed daily net flows per spot fund.

    Bitcoin funds start on 2024-01-11 and Ether funds on 2024-07-23. Flows
    are in USD millions, heavy-tailed (Student t with 3 degrees of
    freedom); GBTC carries the persistent early outflows.

    Parameters
    ----------
    rng : np.random.Generator
        The seeded generator.

    Returns
    -------
    pd.DataFrame
        Indexed by ``date`` and ``asset_class``, with one flat
        ``fund_flows__<TICKER>`` column per fund plus the aggregates.
    """
    # The fund rosters per class.
    rosters = {
        "BTC": ("IBIT", "FBTC", "ARKB", "BITB", "BTCO", "EZBC", "BRRR",
                "HODL", "BTCW", "GBTC", "DEFI"),
        "ETH": ("ETHA", "FETH", "ETHW", "CETH", "ETHV", "QETH", "EZET",
                "TETH", "ETH", "BITW"),
    }
    # The first trading day of each class.
    starts = {"BTC": "2024-01-11", "ETH": "2024-07-23"}
    # Collect the per-class frames.
    parts: list[pd.DataFrame] = []
    # Walk the two classes.
    for cls, funds in rosters.items():
        # Weekday dates from the class start to the window end.
        dates = pd.bdate_range(starts[cls], WINDOW_END)
        # Heavy-tailed flows, scaled per fund.
        flows = rng.standard_t(3, (len(dates), len(funds))) * 40.0
        # The converted trusts carry persistent outflows.
        for j, fund in enumerate(funds):
            # GBTC and ETHE-like trusts drift negative.
            if fund in ("GBTC", "ETH"):
                # Shift the mean down.
                flows[:, j] -= 60.0
        # The per-fund columns.
        frame = pd.DataFrame(
            flows, columns=[f"fund_flows__{f}" for f in funds])
        # The signed vendor total.
        frame["TOTAL"] = flows.sum(axis=1)
        # The signed aggregate equals the total.
        frame["signed_aggregate"] = frame["TOTAL"]
        # The adopted unsigned magnitude.
        frame["abs_aggregate"] = frame["TOTAL"].abs()
        # The sensitivity reading: sum of absolute fund flows.
        frame["abs_per_fund_sum"] = np.abs(flows).sum(axis=1)
        # The keys.
        frame.insert(0, "asset_class", cls)
        # The date key.
        frame.insert(0, "date", dates)
        # Keep the class.
        parts.append(frame)
    # Stack the classes.
    out = pd.concat(parts, ignore_index=True)
    # Cast the class key.
    out["asset_class"] = out["asset_class"].astype("category")
    # Index on the two keys, keeping them as columns.
    return out.set_index(["date", "asset_class"], drop=False)


def generate_df_sessions() -> pd.DataFrame:
    """
    Generate ``df_sessions``: one row per US daylight-saving regime.

    Intervals are half open, ``[effective_from, effective_to)``, and run
    from the second Sunday of March to the first Sunday of November.

    Returns
    -------
    pd.DataFrame
        The six declared columns.
    """
    # Collect the regime boundaries.
    bounds: list[tuple[pd.Timestamp, int]] = []
    # Walk the years around the window.
    for year in range(WINDOW_START.year, WINDOW_END.year + 1):
        # Daylight saving starts on the second Sunday of March.
        bounds.append((_nth_weekday(year, 3, 6, 2), 1))
        # Standard time resumes on the first Sunday of November.
        bounds.append((_nth_weekday(year, 11, 6, 1), 0))
    # Start in the regime in force at the window start.
    edges = [(pd.Timestamp(WINDOW_START.year, 1, 1), 0)] + bounds
    # Close the last interval after the window.
    edges.append((pd.Timestamp(WINDOW_END.year + 1, 1, 1), -1))
    # Collect the rows.
    rows: list[dict[str, Any]] = []
    # Walk consecutive boundaries.
    for (lo, dst), (hi, _) in zip(edges[:-1], edges[1:]):
        # Record the regime.
        rows.append({
            "effective_from": lo, "effective_to": hi,
            "us_equity_open_utc": "13:30" if dst else "14:30",
            "us_equity_close_utc": "20:00" if dst else "21:00",
            "dst_active": dst, "crypto_bar_close_utc": "00:00",
        })
    # Assemble the frame.
    frame = pd.DataFrame(rows)
    # Cast the flag.
    frame["dst_active"] = frame["dst_active"].astype("int8")
    # Cast the string columns.
    for column in ("us_equity_open_utc", "us_equity_close_utc",
                   "crypto_bar_close_utc"):
        # Cast to string.
        frame[column] = frame[column].astype("string")
    # Return the frame.
    return frame


def generate_df_events() -> pd.DataFrame:
    """
    Generate ``df_events``: the study's dated institutional events.

    Returns
    -------
    pd.DataFrame
        The six declared columns; month-precision events are markers only.
    """
    # The events attested in the manuscript.
    rows = [
        ("2024-01-11", "day", ["BTC-USD"], "US spot-Bitcoin funds begin "
         "trading", "SAMPLE_SPLIT_BOUNDARY", "§4.1"),
        ("2024-07-23", "day", ["ETH-USD"], "US spot-Ether funds begin "
         "trading", "QUASI_CONTROL_MARKER", "§1"),
        ("2025-11", "month", ["XRP-USD"], "First US spot-XRP fund",
         "CONTRAST_MARKER", "§4.1"),
        ("2023-10", "month", ["BTC-USD"], "Anticipation of spot-Bitcoin "
         "fund approval; estimated break", "INTERPRETIVE", "§5.1"),
        ("2020-02-20", "day", list(CRYPTO + TRADITIONAL), "COVID-Recovery "
         "sub-period begins", "SUB_PERIOD_BOUNDARY", "§5.1"),
    ]
    # Assemble the frame.
    frame = pd.DataFrame(rows, columns=["event_date", "date_precision",
                                        "asset_scope", "description",
                                        "role", "source_section"])
    # Cast the categorical columns.
    for column in ("date_precision", "role"):
        # Cast to category.
        frame[column] = frame[column].astype("category")
    # Cast the string columns.
    for column in ("event_date", "description", "source_section"):
        # Cast to string.
        frame[column] = frame[column].astype("string")
    # Return the frame.
    return frame


# Create the seeded generator.
rng = np.random.default_rng(SEED)
# Generate the holiday calendar first: the traditional sessions depend on it.
df_holidays = generate_df_holidays(WINDOW_START, WINDOW_END)
# Generate the OHLC panel on the two calendars.
df_ohlc = generate_df_ohlc(rng, df_holidays)
# Generate the VIX on the S&P 500 sessions.
df_vix = generate_df_vix(rng, df_ohlc)
# Generate the spot-fund flows.
df_etf_flows = generate_df_etf_flows(rng)
# Generate the daylight-saving session table.
df_sessions = generate_df_sessions()
# Generate the event table.
df_events = generate_df_events()
# Collect the six frames under their declared structure names.
frames: dict[str, pd.DataFrame] = {
    "df_ohlc": df_ohlc, "df_vix": df_vix, "df_etf_flows": df_etf_flows,
    "df_sessions": df_sessions, "df_holidays": df_holidays,
    "df_events": df_events,
}
# Report the shapes.
for name, frame in frames.items():
    # Print the structure name and its shape.
    print(f"{name:>13}: {frame.shape}")
# Check the post-ETF Monday-closure count against the declared eleven.
n_drop = int(((df_holidays["sample_role"] == "MAIN_SAMPLE_DROP")
              & (df_holidays["date"] >= "2024-01-11")).sum())
# Print the count.
print("post-ETF Monday closures:", n_drop)
```

Output of the run:

```text
      df_ohlc: (16323, 15)
       df_vix: (2216, 9)
 df_etf_flows: (1150, 27)
  df_sessions: (21, 6)
  df_holidays: (152, 6)
    df_events: (5, 6)
post-ETF Monday closures: 11
```

### **Step 2: Loading the Configuration (`config.yaml`)**

The configuration file holds every parameter the orchestrator consumes: the estimator definitions of equations (3.1) to (3.3), the cleaning cascade, $\epsilon=10^{-12}$ of equation (3.4), the HAR windows, the factor construction of equations (3.7) and (3.8), the Newey–West truncation $q=5$ of equation (3.17), and the settings of every robustness, forecasting and connectedness exercise.

**Methodology:**

1.  **File access.** Check that `config.yaml` exists in the working directory.
2.  **Parsing.** `yaml.safe_load` builds plain Python objects. Exponent floats are stored as `1.0e-08`, which YAML 1.1 reads as a float.
3.  **Verification.** Require a mapping that carries the blocks the orchestrator reads first.

```python
# Import the path type.
from pathlib import Path
# Import the typing names used in the signature.
from typing import Any

# Import PyYAML to parse the configuration file.
import yaml


def load_study_configuration(filepath: str = "config.yaml") -> dict[str, Any]:
    """
    Load the study configuration from ``config.yaml`` into a dictionary.

    Purpose:
        Read the parameters that ``run_task_19`` consumes. ``config.yaml``
        is a leaf-for-leaf copy of ``STUDY_CONFIG``, so the dictionary
        returned here is the configuration the pipeline expects.

    Inputs:
        filepath (str): Path of the YAML file. Default is ``"config.yaml"``
        in the working directory.

    Processes:
        1. Check that the file exists.
        2. Parse it with ``yaml.safe_load``, which builds plain Python
           objects only (no arbitrary code).
        3. Check that the result is a mapping carrying the blocks the
           orchestrator reads first.

    Outputs:
        dict[str, Any]: The configuration dictionary.

    Raises:
        FileNotFoundError: If the file is absent.
        ValueError: If the file does not parse to a mapping, or misses a
        required block.
    """
    # Resolve the path.
    path = Path(filepath)
    # Refuse a missing file.
    if not path.is_file():
        # Name the path that was searched.
        raise FileNotFoundError(
            f"configuration file not found: {path.resolve()}")
    # Parse the YAML document; exponent floats are written as 1.0e-08.
    try:
        # Read and parse in UTF-8.
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    # Convert a parse error into a clear message.
    except yaml.YAMLError as exc:
        # Keep the parser's diagnosis.
        raise ValueError(f"config.yaml does not parse: {exc}") from exc
    # Require a mapping at the top level.
    if not isinstance(loaded, dict):
        # Name the type found.
        raise ValueError(
            "config.yaml must hold a mapping, "
            f"got {type(loaded).__name__}")
    # The blocks that the orchestrator and Stage 1 read first.
    required = ("meta", "raw_input_schemas", "variance_estimation",
                "sample_construction", "factors", "inference_hac")
    # Find the missing blocks.
    missing = [key for key in required if key not in loaded]
    # Refuse an incomplete configuration.
    if missing:
        # Name the missing blocks.
        raise ValueError(f"config.yaml lacks the blocks {missing}")
    # Return the dictionary.
    return loaded


# Load the configuration from the working directory.
config = load_study_configuration("config.yaml")
# Confirm the three canonical estimators that run_task_19 requires.
print("primary estimator:", config["variance_estimation"]["primary_estimator"])
# Print the robustness estimators.
print("robustness estimators:",
      config["variance_estimation"]["robustness_estimators"])
# Print the log-transform safeguard of equation 3.4.
print("epsilon:", config["log_transform"]["epsilon"])
```

Output of the run:

```text
primary estimator: GARMAN_KLASS
robustness estimators: ['PARKINSON', 'ROGERS_SATCHELL']
epsilon: 1e-12
```

### **Step 3: Pre-flight Validation and the Caller-Supplied Inputs**

Two checks run before the long execution. First, the six frames go through `validate_frames_task_1`, the callable that Stage 1 of the orchestrator runs: it checks every declared column's dtype and domain and the binding rules (for example, that every date column is timezone-naive). Second, the Task 19 contract declares three keys that no pipeline callable produces and the caller must supply in `upstream`:

- `raw_path`: one raw vendor file, whose SHA-256 checksum Stage 2 records;
- `feeds`: the nine acquired feeds (six OHLC tickers, `^VIX`, `FARSIDE_BTC_FLOWS` and `FARSIDE_ETH_FLOWS`), each on a `DatetimeIndex`, from which Stage 3 builds the acquisition manifest;
- `vendor_vintage_label`: the vendor vintage recorded beside the retrieval timestamp.

**Methodology:**

1.  **Schema validation.** Stop with every rejection statement if any column or binding fails.
2.  **Raw store.** Write each ticker and the VIX to `study_run/raw/` as CSV.
3.  **Feeds.** Reshape each ticker to the vendor's wide shape and each flow class to its signed `TOTAL`.
4.  **Manifest check.** Build the nine-row acquisition manifest with `build_acquisition_manifest_task_3`, which refuses duplicate dates, a naive timestamp or a feed reaching past the declared sample end.

```python
# Import the path type.
from pathlib import Path
# Import the typing names used in the signatures.
from typing import Any, Mapping

# Import pandas for the frames.
import pandas as pd


def preflight_validate_frames(
    frames: Mapping[str, pd.DataFrame], config: Mapping[str, Any]
) -> pd.DataFrame:
    """
    Validate the six frames with the pipeline's own Stage 1 validator.

    Purpose:
        Stage 1 of ``run_task_19`` calls ``validate_frames_task_1``. Running
        it first shows any schema defect before the long run starts.

    Inputs:
        frames (Mapping[str, pd.DataFrame]): The six structures keyed by
        name. They are not mutated.
        config (Mapping[str, Any]): The study configuration.

    Processes:
        1. Call ``validate_frames_task_1`` (defined in the Task 1 cell).
        2. Stop on a failed verdict, listing the rejection statements.

    Outputs:
        pd.DataFrame: The per-column validation report.

    Raises:
        TypeError: If ``frames`` is not a mapping of DataFrames.
        RuntimeError: If any column or binding fails.
    """
    # Require a mapping of DataFrames.
    if not isinstance(frames, Mapping) or not all(
            isinstance(v, pd.DataFrame) for v in frames.values()):
        # Name the requirement.
        raise TypeError("frames must map structure names to DataFrames")
    # Run the Stage 1 validator on deep copies (it never mutates its input).
    result = validate_frames_task_1(frames, config)
    # Stop on a failed verdict.
    if not result["ok"]:
        # List every rejection statement.
        raise RuntimeError("frame validation failed:\n"
                           + "\n".join(result["failures"]))
    # Return the report.
    return result["report"]


def build_upstream_inputs(
    frames: Mapping[str, pd.DataFrame], raw_dir: str | Path
) -> dict[str, Any]:
    """
    Build the three keys that no pipeline callable produces.

    Purpose:
        The Task 19 contract declares ``raw_path``, ``feeds`` and
        ``vendor_vintage_label`` as caller-supplied. They are passed in
        ``upstream``, which ``run_task_19`` overlays on its artefact store.

    Inputs:
        frames (Mapping[str, pd.DataFrame]): The six structures.
        raw_dir (str | Path): Directory receiving the raw vendor files.

    Processes:
        1. Write each OHLC ticker and the VIX to ``raw_dir`` as CSV, the
           frozen raw store whose checksum Stage 2 records.
        2. Build the nine feeds: six OHLC tickers, ``^VIX`` and the two
           Farside totals, each on a DatetimeIndex.
        3. Compose the vendor vintage label.

    Outputs:
        dict[str, Any]: ``raw_path``, ``feeds`` and
        ``vendor_vintage_label``.

    Raises:
        KeyError: If ``df_ohlc``, ``df_vix`` or ``df_etf_flows`` is absent.
    """
    # Require the three source frames.
    for key in ("df_ohlc", "df_vix", "df_etf_flows"):
        # Refuse an absent frame.
        if key not in frames:
            # Name the missing frame.
            raise KeyError(f"frames lacks {key!r}")
    # Create the raw directory.
    raw = Path(raw_dir)
    # Create it with its parents.
    raw.mkdir(parents=True, exist_ok=True)
    # Collect the nine feeds.
    feeds: dict[str, pd.DataFrame] = {}
    # The vendor-shaped price columns.
    columns = ["open", "high", "low", "close", "adj_close", "volume"]
    # Walk the six OHLC tickers.
    for asset, part in frames["df_ohlc"].groupby("asset", observed=True):
        # The vendor shape: one wide frame per ticker on a DatetimeIndex.
        index = pd.DatetimeIndex(part["date"], name="date")
        # Select the vendor columns on that index.
        wide = part.set_index(index)[columns]
        # Keep the feed under its ticker.
        feeds[str(asset)] = wide
        # Write the raw file.
        wide.to_csv(raw / f"{str(asset).replace('^', '')}.csv")
    # The VIX feed on its DatetimeIndex.
    vix = frames["df_vix"]
    # Keep it under the VIX ticker.
    feeds["^VIX"] = vix.set_index(pd.DatetimeIndex(vix["date"], name="date"))[
        ["open", "high", "low", "close", "adj_close", "volume"]]
    # Write the raw VIX file.
    feeds["^VIX"].to_csv(raw / "VIX.csv")
    # The flow frame.
    flows = frames["df_etf_flows"].reset_index(drop=True)
    # Walk the two fund classes.
    for cls in ("BTC", "ETH"):
        # The class's signed vendor totals.
        part = flows.loc[flows["asset_class"] == cls, ["date", "TOTAL"]]
        # Keep the total on a DatetimeIndex.
        feeds[f"FARSIDE_{cls}_FLOWS"] = part.set_index(
            pd.DatetimeIndex(part["date"], name="date"))[["TOTAL"]]
    # Return the three caller-supplied keys.
    return {
        "raw_path": str(raw / "GSPC.csv"),
        "feeds": feeds,
        "vendor_vintage_label": "synthetic-yfinance-shape-2026-07-01",
    }


# Validate the synthetic frames with the Stage 1 validator.
report = preflight_validate_frames(frames, config)
# Print the number of schema columns checked and their statuses.
print(report["status"].value_counts().to_dict())
# Build the caller-supplied inputs.
upstream = build_upstream_inputs(frames, Path("study_run") / "raw")
# Check the nine feeds with Task 3's manifest builder before the long run.
manifest = build_acquisition_manifest_task_3(
    feeds=upstream["feeds"],
    retrieval_ts=pd.Timestamp("2026-07-01 09:00", tz="UTC"),
    vendor_vintage_label=upstream["vendor_vintage_label"],
    config=config,
)
# Print the manifest rows.
print(manifest[["first_date", "last_date", "n_rows", "n_duplicate_dates"]])
```

Output of the run: all 49 declared schema columns pass, and the manifest holds the nine feeds.

```text
{'PASS': 49}
                  first_date  last_date  n_rows  n_duplicate_dates
feed_name
BTC-USD           2017-09-01 2026-06-30    3225                  0
ETH-USD           2017-09-01 2026-06-30    3225                  0
GC=F              2017-09-01 2026-06-30    2216                  0
IEF               2017-09-01 2026-06-30    2216                  0
XRP-USD           2017-09-01 2026-06-30    3225                  0
^GSPC             2017-09-01 2026-06-30    2216                  0
^VIX              2017-09-01 2026-06-30    2216                  0
FARSIDE_BTC_FLOWS 2024-01-11 2026-06-30     644                  0
FARSIDE_ETH_FLOWS 2024-07-23 2026-06-30     506                  0
```

### **Step 4: Executing the Pipeline (`run_task_19`)**

With the frames, the configuration and the upstream record in memory, the top-level orchestrator runs the whole study. Its parameters and their defaults:

| Parameter | Default | Role |
|---|---|---|
| `config` | required | The study configuration; its `variance_estimation` block must declare all three estimators. |
| `output_root` | required | Receives the contract, the stage artefacts and one results namespace per estimator. |
| `frames` | `None` | The six ingested structures keyed by name. |
| `upstream` | `None` | Overlaid on the artefact store; carries `raw_path`, `feeds` and `vendor_vintage_label`. |
| `estimator` | `"GARMAN_KLASS"` | The bundle returned at the top level; all three estimators run regardless. |
| `sensitivity_flags` | `None` | Overrides of the seven sensitivity flags, applied to all three runs; unset flags take their configured primaries. |
| `stage_ids` | `None` | All sixteen stages; a strict subset is refused. |

**Methodology:**

1.  **Contract.** The orchestrator builds the callable contract once, resolves every implementation in topological order and writes it beneath `output_root/contract`.
2.  **Three invocations.** `orchestrate_task_19` runs Stages 1 to 16 for Garman–Klass, Parkinson and Rogers–Satchell; the estimator is the only input that changes between them.
3.  **Gates.** A gate that detects a construction defect raises `PipelineGateError`, naming the stage and callable. Three gates compare the run with figures that only the paper's vendor data can reproduce: the bar-cut consistency check (Stage 6), the $\rho(W,F)$ and $\sigma_W$ bands (Stage 8) and the published Monday counts (Stage 9). These are record-only: a mismatch is written to the assertions store, listed under `recorded_gate_failures` in the stage record and reported with a `UserWarning`, and the run continues. The Table 1 comparison is recorded the same way.
4.  **Outputs.** The leading Garman–Klass bundle (`tables`, `figures`, `assertions`, `audit`, `ledger`, `namespace`, `estimator`, `sensitivity_flags`, `header`) plus `contract`, `bundles`, `namespaces` and `estimators`.

```python
# Import the path type.
from pathlib import Path
# Import the typing names used in the signature.
from typing import Any, Mapping

# Import pandas for the frames.
import pandas as pd


def execute_weekend_crypto_study(
    config: Mapping[str, Any],
    frames: Mapping[str, pd.DataFrame],
    upstream: Mapping[str, Any],
    output_root: str | Path = "study_run/results",
) -> dict[str, Any]:
    """
    Run the full study through ``run_task_19`` and return its bundle.

    Purpose:
        Execute the sixteen stages once per variance estimator
        (Garman-Klass, Parkinson, Rogers-Satchell) and return the leading
        Garman-Klass bundle with the other two under ``bundles``.

    Inputs:
        config (Mapping[str, Any]): The study configuration.
        frames (Mapping[str, pd.DataFrame]): The six ingested structures.
        upstream (Mapping[str, Any]): ``raw_path``, ``feeds`` and
        ``vendor_vintage_label``.
        output_root (str | Path): Directory for the contract, the stage
        artefacts and the three results namespaces.

    Processes:
        1. Check the arguments.
        2. Call ``run_task_19`` with the default estimator, no flag
           overrides and all sixteen stages.
        3. Report a gate failure with the stage that raised it.

    Outputs:
        dict[str, Any]: The leading bundle plus ``contract``, ``bundles``,
        ``namespaces`` and ``estimators``.

    Raises:
        TypeError: If an argument has the wrong type.
        PipelineGateError: Re-raised from the orchestrator when a stage
        gate fails.
    """
    # Require mappings for the configuration and the upstream record.
    if not isinstance(config, Mapping) or not isinstance(upstream, Mapping):
        # Name the requirement.
        raise TypeError("config and upstream must be mappings")
    # Require the three caller-supplied keys.
    missing = {"raw_path", "feeds", "vendor_vintage_label"} - set(upstream)
    # Refuse an incomplete upstream record.
    if missing:
        # Name the missing keys.
        raise TypeError(f"upstream lacks {sorted(missing)}")
    # Run the study; a construction defect raises PipelineGateError, a published-figure mismatch is recorded.
    try:
        # Invoke the top-level orchestrator.
        return run_task_19(
            config=config,
            output_root=output_root,
            frames=frames,
            upstream=upstream,
            estimator="GARMAN_KLASS",
            sensitivity_flags=None,
            stage_ids=None,
        )
    # Report the failed gate before re-raising it.
    except PipelineGateError as exc:
        # Print the gate message, which names the stage and the callable.
        print(f"Pipeline stopped at a gate: {exc}")
        # Re-raise so that no partial bundle is mistaken for a result.
        raise


# Execute the study (long-running; Stage 3 downloads the vendor feeds).
study = execute_weekend_crypto_study(config, frames, upstream)
# The contract summary: digest, callable count and topological order.
print("callables in the contract:", study["contract"]["n_callables"])
# The three namespaces, one per estimator.
for estimator, namespace in study["namespaces"].items():
    # Print the estimator and its namespace.
    print(f"{estimator:>16}: {namespace}")
# The leading bundle's tables: every DataFrame the stages produced.
tables = study["tables"]
# Print the table names.
print(sorted(tables))
# The audit block: stages run, delivery routes and the merge trail.
print(study["audit"]["stages"])
# The assertion store of the leading run.
print(study["assertions"])
```

### **Step 5: Tasks 20 to 28 and Table A1 (`run_study_extensions_task_19`)**

The sixteen stages stop at the Diebold–Mariano evaluation. The robustness panel, the VIX regimes, the weekday and holiday placebos, the ETF-flow mechanism, the machine-learning benchmark, connectedness, Appendix A (Table A1 included) and the verification suite run through `run_study_extensions_task_19`. It reads the in-memory artefact store that `orchestrate_task_19` attaches to each bundle under `store`, so it takes the three bundles of Step 4 as they are:

| Parameter | Default | Role |
|---|---|---|
| `bundles` | required | The three bundles keyed by estimator: `study["bundles"]`. |
| `output_root` | required | Each task writes beneath its own sub-directory. |
| `replicate_bundle` | required | An independent second Garman–Klass run, which Task 28's determinism check compares with the first. |
| `config` | `None` | The study configuration; `None` loads the repository's `config.yaml`. |
| `ml_grid_search` | `False` | Whether Task 24 runs the grid's cross-validation (slow); without it the grid is written with a null loss. |

**Methodology:**

1.  **Primary-estimator analyses.** Task 21 (VIX regimes, Eq. 3.18), Task 22 (Tuesday and Wednesday specifications and the holiday placebo), Task 23 (the ETF-flow interaction, Eq. 3.13, with two-sided $t(T-k)$ p-values), Table 4 (Task 16's orthogonalised regression), Table 6 (Task 18), Task 24 (the machine-learning horse race on the Stage 15 forecasts) and Task 25 (the generalised variance decomposition and rolling connectedness) run on the Garman–Klass store.
2.  **Appendix A.** Task 20's Friday-VIX, influence-removal and date-clustered Appendix panel run on each estimator's own pair sample. Task 27 then computes Table A1 (the correlations of each alternative log-variance series with Garman–Klass and the zero counts) and assembles Tables A2 to A4. It audits that every estimator-dependent object of the Parkinson and Rogers–Satchell runs was recomputed rather than reused. The configuration forbids pooled statistics, so the descriptive break row of Table A4 is the asset with the largest per-asset sup-Wald. That rule is labelled `LARGEST_PER_ASSET_SUP_W_DESCRIPTIVE_NOT_A_TEST`, and every per-asset row is written to `break_forecast_per_asset.json`.
3.  **Table 7.** Every row is derived from computed numbers. A criterion that every unit meets is `PASS`; one that only some units meet is `PASS_WITH_CAVEAT`; one that no unit meets is `NA`, and its text says so. The endogenous-break row carries `FAILS_UNDER_SENSITIVITY`, as Task 20 requires, and its text states whether the break months differ across the three estimators. The counts and thresholds behind every flag are written to `table_7_criteria.json`.
4.  **Task 28.** The identities, the counts, the determinism comparison (the two Garman–Klass runs' tables, with the `retrieval_ts` acquisition clock of `vintage` left out because both runs read the same frozen inputs, which the feeds' `sha256_checksum` values pin), the three invariance checks and the prohibition checks run against the observed value of every declared verification target. A comparison with a published value is recorded, not enforced.

```python
# Re-run the primary estimator independently, for Task 28's determinism check.
replicate = orchestrate_task_19(
    "GARMAN_KLASS",
    None,
    output_root="study_run/replicate",
    config=config,
    frames=frames,
    upstream=upstream,
)
# Run Tasks 20 to 28 and Table A1 on the three bundles of Step 4.
extensions = run_study_extensions_task_19(
    study["bundles"],
    output_root="study_run/extensions",
    replicate_bundle=replicate,
    config=config,
    ml_grid_search=False,
)
# Table A1: correlations with Garman-Klass and the pre-cleaning zero counts.
print(extensions["table_a1"])
# Table 7: the eleven robustness rows and their flags.
print(extensions["task_20"]["table_7_robustness"][["check_id", "flag", "result"]])
# Task 28: whether every binding assertion passed.
print(extensions["task_28"]["all_passed"])
```

`run_full_study_task_19(output_root=..., config=None, frames=..., upstream=...)` performs Steps 4 and 5 in one call: the three estimator runs beneath `output_root/runs`, the replicate beneath `output_root/replicate` and the extensions beneath `output_root/extensions`.

### **Summary of the Execution Flow**

1.  **Data generation:** six synthetic structures are built on the two calendars, with eleven post-ETF Monday closures, OHLC dominance on every bar and open-equals-previous-close bars for crypto and the S&P 500.
2.  **Configuration:** `config.yaml` is read into `config`, a leaf-for-leaf copy of `STUDY_CONFIG`.
3.  **Pre-flight:** Stage 1's validator passes all 49 schema columns, and Task 3's manifest builder accepts the nine caller-supplied feeds.
4.  **Stages 1–3:** input validation and the decision ledger; the reproducibility manifest, raw-file checksum and merge trail; acquisition of the vendor feeds and the acquisition manifest.
5.  **Stages 4–6:** OHLC integrity gates; the range estimators (3.1) to (3.3), the cleaning cascade and $v_{i,t}=\ln(RV_{i,t}+\epsilon)$; sessions, bar-cut verification, holidays and events.
6.  **Stages 7–9:** the HAR cascade (3.5) and (3.6) with the no-look-ahead audit and Table 1; the factors $W_t$ and $F_t$ of (3.7) and (3.8) with their band gates; the frozen Monday samples.
7.  **Stages 10–12:** the augmented regression (3.9) in its joint, weekend-only and Friday-only forms; Newey–West inference (3.17) with two-sided coefficient p-values, and the one-sided contrast (3.10); the magnitude $\Delta=\exp(\hat{\gamma}\sigma_{W})-1$ of (3.14) and the incremental $R^2$.
8.  **Stages 13–14:** sub-period and rolling-panel emergence; the sup-Wald break date (3.11), with a Newey–West Wald statistic at every candidate and each traditional asset searched separately, and the common versus coin-specific decomposition (3.12).
9.  **Stages 15–16:** the walk-forward forecasts and their QLIKE (3.15) and Diebold–Mariano (3.16) evaluation.
10. **Three estimators:** the sixteen stages run once each for Garman–Klass, Parkinson and Rogers–Satchell, in separate namespaces, and the Garman–Klass bundle is returned at the top level.
11. **Extensions:** Tasks 20 to 25, Table 4, Table 6, Appendix A (Table A1 included) and Task 28's verification run on the three bundles through `run_study_extensions_task_19`.

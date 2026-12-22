"""HistData's real clock (found 22 Dec 2026, round 56). Its 1-minute files are NOT on New York time all year: they switch
to summer time on the EUROPEAN dates, so they are London time minus 5 hours. In the ~4 weeks a year when the US and EU
clocks differ (mid / late March, last week of October) every candle was read 1 hour too early: the 9:30 open sat at 8:30.
Proof: the busiest minute (9:30 / 8:30 news), the Friday close, and Binance's BTC (true UTC) against the S&P."""
import pandas as pd

NY = "America/New_York"
FIRST_UK = pd.Timestamp("2019-01-01")      # the 2010-2018 files switch on the American dates, 2019 on the European ones


def to_ny(naive):
    """HistData's timestamps (no zone) -> true New York time (NaT where the hour does not exist / is ambiguous)."""
    raw = pd.DatetimeIndex(naive)
    uk = (raw + pd.Timedelta(hours=5)).tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").tz_convert(NY)
    if len(raw) == 0 or raw.max() >= FIRST_UK and raw.min() >= FIRST_UK:
        return uk
    us = raw.tz_localize(NY, ambiguous="NaT", nonexistent="NaT")      # files up to 2018: plain New York time (round 59)
    return pd.DatetimeIndex(us.where(raw < FIRST_UK, uk))


def repair(df):
    """A pickle built the old way (HistData's label read as New York time) -> the right clock."""
    d = df.copy()
    d.index = to_ny(d.index.tz_localize(None))
    d = d[d.index.notna()].sort_index()
    return d[~d.index.duplicated()]

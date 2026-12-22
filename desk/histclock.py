"""HistData's real clock (found 22 Dec 2026, round 56). Its 1-minute files are NOT on New York time all year: they switch
to summer time on the EUROPEAN dates, so they are London time minus 5 hours. In the ~4 weeks a year when the US and EU
clocks differ (mid / late March, last week of October) every candle was read 1 hour too early: the 9:30 open sat at 8:30.
Proof: the busiest minute (9:30 / 8:30 news), the Friday close, and Binance's BTC (true UTC) against the S&P."""
import pandas as pd

NY = "America/New_York"


def to_ny(naive):
    """HistData's timestamps (no zone) -> true New York time (NaT where the hour does not exist / is ambiguous)."""
    ix = pd.DatetimeIndex(naive) + pd.Timedelta(hours=5)
    return ix.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").tz_convert(NY)


def repair(df):
    """A pickle built the old way (HistData's label read as New York time) -> the right clock."""
    d = df.copy()
    d.index = to_ny(d.index.tz_localize(None))
    d = d[d.index.notna()].sort_index()
    return d[~d.index.duplicated()]

"""weekly_check: parse the bot's broker lines and judge a week (no network)."""
import pandas as pd

from desk import weekly_check as w

LOG = """\
2026-11-19T14:46:45.1Z [IG] BUY Session Momentum at 27 651.5 | IG demo: OPENED: bought 0.2 US Tech 100 (EUR 0.2 a point) on IG demo.
2026-11-19T15:01:34.1Z [IG] SHORT overnight sweep at 27 606.9 | IG demo: OPENED: sold short 0.2 US Tech 100 (EUR 0.2 a point) on IG demo.
2026-11-19T15:31:32.1Z [IG] -EUR 52.38 (about) | Session Momentum stop hit | IG demo: Result about -EUR 52.38 (-261.9 points).
2026-11-19T15:31:32.1Z [IG] +EUR 73.90 (about) | overnight sweep target hit | IG demo: Result about +EUR 73.90 (+369.5 points).
2026-11-19T15:46:32.1Z [IG] BUY overnight sweep at 27 062.8 | IG demo: OPENED: bought 0.2 US Tech 100 (EUR 0.2 a point) on IG demo.
2026-11-19T17:01:29.1Z [IG] -EUR 22.76 (about) | overnight sweep stop hit | IG demo: Result about -EUR 22.76 (-113.8 points).
2026-11-19T22:01:00.1Z [IG] -EUR 38.16 (-0.38%) today | IG demo: Day result -EUR 38.16 (-0.38%).
2026-11-19T15:01:34.1Z [CAP] SHORT overnight sweep at 27 621.4 | Capital.com demo (dry run): OPENED: x
"""


def test_parse_and_judge():
    ev = w.parse(LOG)
    assert [e["kind"] for e in ev] == ["open", "open", "close", "close", "open", "close", "day"]
    t = w.trades(ev)
    assert list(t.pts) == [-261.9, 369.5, -113.8] and set(t.broker) == {"IG demo"}
    bot = pd.DataFrame(dict(date=["2026-11-19"] * 2, strat=["P", "S"], side=[1, -1], pts=[-328.4, 368.0]))
    bot["n"] = bot.groupby(["date", "strat"]).cumcount()
    txt = w.check(t, bot, ev, set(), "2026-11-16")
    assert "EXTRA" in txt and "NOT CLEAN" in txt          # the second sweep
    txt = w.check(t.iloc[:2], bot, ev, set(), "2026-11-16")
    assert "-> CLEAN" in txt                               # SM gap 66 < 100, sweep +1.5


def test_week_without_finished_trades_does_not_crash():
    """1 Dec 2026: a week with only an open trade left `done` empty; an empty list then picked columns -> crash."""
    ev = w.parse(LOG)
    t = w.trades(w.parse(LOG.splitlines()[0] + "\n"))     # one open trade, no close
    bot = pd.DataFrame(dict(date=["2026-11-19"], strat=["P"], side=[1], pts=[-328.4]))
    bot["n"] = 0
    txt = w.check(t, bot, ev, set(), "2026-11-16")
    assert "IG demo" in txt


def test_fetch_reads_fast_runner_matrix_logs(monkeypatch):
    """Since 27 Nov the orders are in the fast runner's 8 part jobs; the check must read them (30 Nov looked MISSED)."""
    import io
    import zipfile

    line = ("2026-11-30T14:35:18.9674052Z [IG] BUY Session Momentum at 26 988.2 | IG demo: OPENED: "
            "bought 0.2 US Tech 100 (EUR 0.2 a point) on IG demo.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("0_part (5).txt", "noise\n")
        z.writestr("3_part (3).txt", line + "\n")
        z.writestr("part (3)/2_bot.txt", line + "\n")     # the same line per step: kept once

    class R:
        def __init__(self, js=None, content=b""):
            self.status_code, self.content, self._js = 200, content, js

        def json(self):
            return self._js

    def get(url, **kw):
        if url.endswith("/actions/runs"):
            return R(js=dict(workflow_runs=[dict(id=1, name="fast runner"), dict(id=2, name="paper flux")]))
        assert url.endswith("/runs/1/logs")
        return R(content=buf.getvalue())

    monkeypatch.setattr(w.requests, "get", get)
    ev = w.fetch("2026-11-30")
    assert len(ev) == 1 and ev[0]["kind"] == "open" and ev[0]["broker"] == "IG demo"

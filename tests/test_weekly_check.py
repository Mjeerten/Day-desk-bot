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
    """Since 27 Nov the orders are in the fast runner's 8 part jobs; the check reads every finished part, also while the
    run is still going (the evening check runs before the fast runner ends)."""
    import io
    import zipfile
    line = ("2026-11-30T14:35:18.9674052Z [IG] BUY Session Momentum at 26 988.2 | IG demo: OPENED: "
            "bought 0.2 US Tech 100 (EUR 0.2 a point) on IG demo.")
    line2 = "2026-11-30T22:01:00.1Z [IG] -EUR 38.16 (-0.38%) today | IG demo: Day result -EUR 38.16 (-0.38%)."

    class R:
        def __init__(self, js=None, content=b""):
            self.status_code, self.content, self._js = 200, content, js

        def json(self):
            return self._js

    def get(url, **kw):
        if url.endswith("/actions/runs"):
            return R(js=dict(workflow_runs=[dict(id=1, name="fast runner", status="in_progress"),
                                            dict(id=2, name="paper flux"), dict(id=3, name="day bot")]))
        if url.endswith("/runs/3/logs"):                  # a finished run: one zip
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("0_bot.txt", line2 + "\n")
                z.writestr("bot/2_step.txt", line2 + "\n")
            return R(content=buf.getvalue())
        if url.endswith("/runs/1/jobs"):
            return R(js=dict(jobs=[dict(id=11, status="completed"), dict(id=12, status="in_progress")]))
        assert url.endswith("/jobs/11/logs"), url
        return R(content=(f"noise\n{line}\n{line}\n").encode())   # the same line twice: kept once

    monkeypatch.setattr(w.requests, "get", get)
    ev = w.fetch("2026-11-30")
    assert [e["kind"] for e in ev] == ["open", "day"] and ev[0]["broker"] == "IG demo" and not w.MISSING


DEC1 = """\
2026-12-01T15:00:22.1Z [IG] BUY noise band at 27 341.6 | FTMO: OPENED: bought 0.12 US Tech 100 (EUR 0.12 a point) on FTMO.
2026-12-01T15:00:22.2Z [ctrader] S2612011000: target 27339.3 already reached at 27337.62
2026-12-01T15:06:00.1Z [IG] -EUR 5.50 (about) | noise band stop hit | FTMO: Result about -EUR 5.50 (-45.8 points).
2026-12-01T15:00:22.3Z [CAP] BUY noise band at 27 337.1 | Capital.com demo: OPENED: bought 0.036 US Tech 100 (EUR 0.036 a point) on Capital.com demo.
2026-12-01T15:00:22.4Z [CAP] Capital.com demo: problem: Automatic orders skipped this run: RuntimeError('HTTP 400 takeprofit')
2026-12-01T15:05:22.0Z [capital] S2612011000: target 27337.8 already reached at 27261.7
2026-12-01T15:05:22.1Z [CAP] Capital.com demo: noise band skipped: Price 27263.5 is already at its stop 27294.6 (N2612011000).
2026-12-01T22:01:00.1Z [IG] -EUR 5.50 (-0.06%) today | FTMO: Day result -EUR 5.50 (-0.06%).
2026-12-01T22:01:00.2Z [CAP] -EUR 1.60 (-0.17%) today | Capital.com demo: Day result -EUR 1.60 (-0.17%).
"""


def test_correct_skip_is_not_missed_and_explained_bug_is_cleared():
    """1 Dec 2026: FTMO skipped the sweep (target already reached) = correct; Capital.com lost its noise band trade by
    a bot bug (fixed) and wrote a problem line: explained in demo_explained.txt."""
    ev = w.parse(DEC1)
    assert [e["kind"] for e in ev].count("skip") == 3
    t = w.trades(ev)
    bot = pd.DataFrame(dict(date=["2026-12-01"] * 2, strat=["N", "S"], side=[1, -1], pts=[-84.0, 37.0]))
    bot["n"] = bot.groupby(["date", "strat"]).cumcount()
    txt = w.check(t, bot, ev, set(), "2026-11-30")
    ftmo = txt.split("=== FTMO")[1]
    assert "skipped: price already past target" in ftmo and "-> CLEAN" in ftmo
    cap = txt.split("=== Capital.com demo")[1].split("===")[0]
    assert "NOT CLEAN: 1 problem lines" in cap and "MISSED" not in cap
    bot2 = pd.concat([bot, pd.DataFrame(dict(date=["2026-12-02"], strat=["I"], side=[1], pts=[0.0], n=[0]))])
    cap = w.check(t, bot2, ev, set(), "2026-11-30").split("=== Capital.com demo")[1].split("===")[0]
    assert "OPEN on the broker, bot closed it" in cap            # the trade the bot lost, from the next day on
    ok = {("2026-12-01", "Capital.com demo", "N"), ("2026-12-01", "Capital.com demo", "-")}
    cap = w.check(t, bot2, ev, ok, "2026-11-30").split("=== Capital.com demo")[1].split("===")[0]
    assert "problem lines" not in cap and "LEFT" not in cap and "2026-12-01 N" in cap
    assert "2026-12-01 N  broker    +  -    bot   -84.0  gap explained" in cap


def test_lost_close_does_not_shift_every_later_pair():
    """Capital.com 1-18 Dec 2026: the 1 Dec noise trade's close never reached the logs, so every later noise close was
    paired with the open before it (gaps of 180-490 points). A same-day strategy only pairs with that day's open."""
    ev = [dict(kind="open", utc="2026-12-01T15:00:00", side=1, strat="N", price=100.0, broker="X"),
          dict(kind="open", utc="2026-12-03T15:00:00", side=1, strat="N", price=200.0, broker="X"),
          dict(kind="close", utc="2026-12-03T18:00:00", strat="N", how="stop hit", broker="X", eur=-1.0, pts=-70.0),
          dict(kind="open", utc="2026-12-07T15:00:00", side=1, strat="I", price=300.0, broker="X"),
          dict(kind="close", utc="2026-12-08T15:00:00", strat="I", how="CLOSED", broker="X", eur=2.0, pts=20.0)]
    t = w.trades(ev).set_index("date")
    assert t.loc["2026-12-01", "how"] == "no close logged"
    assert t.loc["2026-12-03", "entry"] == 200.0 and t.loc["2026-12-03", "pts"] == -70.0
    assert t.loc["2026-12-07", "pts"] == 20.0                # IBS is held overnight: still paired


def test_problem_line_counts_only_for_its_own_broker():
    labels = ("IG demo:", "Capital.com demo:", "Capital.com REAL:", "FTMO")
    assert w._owner("[ig] P2612080935: stop move to 26421.8 refused: HTTP 500", labels) == "IG demo"
    assert w._owner("[IG] FTMO: order refused: x", labels) == "FTMO"
    assert w._owner("Traceback (most recent call last):", labels) is None


def test_paper_only_sweep_is_not_missed():
    """From 23 Dec 2026 the bot's sweep has no broker trade: not MISSED; before that day it still is."""
    ev = w.parse(LOG)
    t = w.trades(ev)
    for day, missed in (("2026-12-23", False), ("2026-12-22", True)):
        x = t[t.strat == "P"].assign(date=day)
        bot = pd.DataFrame(dict(date=[day] * 2, strat=["P", "S"], side=[1, -1], pts=[-328.4, 368.0]))
        bot["n"] = 0
        assert ("MISSED" in str(w.check(x, bot, ev))) == missed


def test_ftmo_messages_are_in_dollars(capsys, monkeypatch):
    """The FTMO account is in dollars: the message says USD and the check still reads it."""
    from desk import autotrade as at
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    at.notify("-EUR 1.02 | noise band CLOSED | FTMO 10k", "Result -EUR 1.02 (-8.5 points).\nSold")
    at.notify("-EUR 1.02 | noise band CLOSED | IG demo", "Result -EUR 1.02 (-8.5 points).\nSold")
    ln = [x for x in capsys.readouterr().out.splitlines() if "Result" in x]
    assert "-USD 1.02 | noise band CLOSED | FTMO 10k" in ln[0] and "EUR" not in ln[0] and "-EUR 1.02" in ln[1]
    ev = w.parse("\n".join("2026-12-23T15:01:34.1Z " + x for x in ln))
    assert [(e["kind"], e["broker"], e["eur"]) for e in ev] == [("close", "FTMO 10k", -1.02), ("close", "IG demo", -1.02)]

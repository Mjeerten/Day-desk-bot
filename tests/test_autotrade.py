import datetime as dt
import pandas as pd
import pytest

from desk import autotrade as at
from desk import bot

NY = "America/New_York"


@pytest.fixture(autouse=True)
def sweep_orders_on(monkeypatch, request):
    """The sweep's order handling stays tested although it is paper only since 22 Dec 2026."""
    if request.node.name != "test_sweep_is_paper_only":
        monkeypatch.setattr(at, "PAPER_ONLY", ())


class FakeIG:
    min_size = 0.01
    book = {}
    calls = []

    def __init__(self):
        pass

    def login(self):
        return {"accountInfo": {"balance": 10000, "profitLoss": 0}}

    def market(self, epic):
        return {"snapshot": {"bid": 28300.0, "offer": 28301.0, "marketStatus": "TRADEABLE"},
                "dealingRules": {"minDealSize": {"value": FakeIG.min_size}, "minNormalStopOrLimitDistance": {"value": 4}}}

    def positions(self):
        return [{"market": {"epic": at.EPIC}, "position": dict(p)} for p in self.book.values()]

    def open(self, epic, direction, size, level, stop, limit, ref):
        d = f"D{len(self.calls)}"
        self.calls.append(("open", direction, size, stop, limit, ref))
        self.book[d] = {"dealId": d, "size": size, "level": 28301.0, "stopLevel": stop, "limitLevel": limit,
                        "dealReference": ref}
        return {"dealStatus": "ACCEPTED", "level": 28301.0, "dealId": d}

    def close(self, deal, direction, size, level, ref):
        self.calls.append(("close", deal, direction, size))
        self.book.pop(deal)
        return {"dealStatus": "ACCEPTED", "level": 28350.0}

    def update_stop(self, deal, stop, limit):
        self.calls.append(("stop", deal, stop))
        self.book[deal]["stopLevel"] = stop


@pytest.fixture
def ig(monkeypatch, tmp_path):
    import desk.ig
    FakeIG.book, FakeIG.calls = {}, []
    monkeypatch.setattr(desk.ig, "IG", FakeIG)
    monkeypatch.setattr(at, "STATE", str(tmp_path / "ig-{mode}.json"))
    monkeypatch.setattr(at, "notify", lambda *a: None)
    monkeypatch.setattr(at, "_today", lambda: dt.date(2026, 11, 4))   # the tests' day, not the real date
    for k in ("IG_API_KEY", "IG_USERNAME", "IG_PASSWORD", "IG_ACCOUNT_ID"):
        monkeypatch.setenv(k, "x")
    monkeypatch.setenv("AUTO_TRADE", "demo")
    at.enabled = True
    return FakeIG


def t(hm, day="2026-11-04"):
    return pd.Timestamp(f"{day} {hm}", tz=NY)


def test_open_then_close_noise_with_levels_shifted(ig):
    w = dict(ref="N2611041030", side=1, entry=28000.0, t_in=t("10:30"), stop=28000 * 0.997, target=None)
    at.want("N", [w], 28010.0)                      # IG mid 28300.5 vs index 28010 -> shift +290.5
    at.flush(1000, t("10:36"))
    op = ig.calls[0]
    assert op[0] == "open" and op[1] == "BUY" and op[2] == 0.03          # EUR 1,000 / 28,301 -> 0.03 contracts
    assert op[3] == round(28000 * 0.997 + 290.5, 1) and op[4] is None
    at.want("N", [w], 28010.0)                      # same signal next run: nothing new
    at.flush(1000, t("10:51"))
    assert len(ig.calls) == 1
    at.want("N", [], 28050.0)                       # bot says the trade is over -> close
    at.flush(1000, t("11:06"))
    assert ig.calls[-1][:3] == ("close", "D0", "SELL")


def test_too_late_and_other_strategies_untouched(ig):
    at.want("S", [dict(ref="S2611040945", side=-1, entry=28000.0, t_in=t("09:45"), stop=28040.0, target=27900.0)], 28000.0)
    at.flush(1000, t("10:31"))                       # 46 min late (limit 30): never opened
    assert ig.calls == []
    at.want("I", [dict(ref="I2611031545", side=1, entry=28000.0, t_in=t("15:45", "2026-11-03"), stop=None, target=None)],
            28000.0)
    at.flush(1000, t("15:52", "2026-11-03"))
    assert ig.calls[0][0] == "open"
    at.want("N", [], 28000.0)                        # a run that only evaluated the noise band leaves IBS alone
    at.flush(1000, t("10:00"))
    assert len(ig.calls) == 1


def test_trailing_stop_moves(ig):
    w = dict(ref="P2611040935", side=-1, entry=28000.0, t_in=t("09:35"), stop=28336.0, target=None)
    at.want("P", [w], 28000.0)
    at.flush(1000, t("09:46"))
    at.want("P", [dict(w, stop=28200.0)], 27900.0)
    at.flush(1000, t("10:01"))
    assert ig.calls[-1][0] == "stop" and ig.calls[-1][2] == round(28200.0 + 300.5, 1)



def test_trailed_stop_past_the_price_closes_instead(ig):
    """18 Nov 2026: FTMO / Capital refused a short's trailed stop below their ask; the bot's stop is hit -> close."""
    w = dict(ref="P2611040935", side=-1, entry=28000.0, t_in=t("09:35"), stop=28336.0, target=None)
    at.want("P", [w], 28000.0)
    at.flush(1000, t("09:46"))
    at.want("P", [dict(w, stop=27990.0)], 27980.0)   # shift +300.5 -> stop 28290.5, below the offer 28301
    at.flush(1000, t("10:01"))
    assert ig.calls[-1][:3] == ("close", "D0", "BUY")
    assert at.load("demo")["trades"]["P2611040935"]["status"] == "closed"


def test_refused_stop_move_does_not_block_new_orders(ig, monkeypatch):
    w = dict(ref="P2611040935", side=-1, entry=28000.0, t_in=t("09:35"), stop=28336.0, target=None)
    at.want("P", [w], 28000.0)
    at.flush(1000, t("09:46"))

    def refuse(self, deal, stop, limit):
        raise RuntimeError("TRADING_BAD_STOPS")
    monkeypatch.setattr(FakeIG, "update_stop", refuse)
    at.want("P", [dict(w, stop=28200.0)], 27900.0)
    at.want("N", [dict(ref="N2611041000", side=1, entry=28000.0, t_in=t("10:00"), stop=27916.0, target=None)], 28000.0)
    at.flush(1000, t("10:01"))
    assert ig.calls[-1][0] == "open" and ig.calls[-1][1] == "BUY"

def test_second_sweep_same_day_not_opened(ig):
    """19 Nov 2026: the recomputed day turned the 10:00 short sweep (closed) into a 'first' long at 10:45."""
    at.want("S", [dict(ref="S2611041000", side=-1, entry=28000.0, t_in=t("10:00"), stop=28040.0, target=27900.0)], 28000.0)
    at.flush(1000, t("10:01"))
    at.want("S", [], 27950.0)
    at.flush(1000, t("10:31"))
    n = len([c for c in ig.calls if c[0] == "open"])
    at.want("S", [dict(ref="S2611041045", side=1, entry=27900.0, t_in=t("10:45"), stop=27860.0, target=28000.0)], 27900.0)
    at.flush(1000, t("10:46"))
    assert len([c for c in ig.calls if c[0] == "open"]) == n
    assert at.load("demo")["trades"]["S2611041045"]["status"] == "second_today"


def test_dry_mode_sends_nothing(ig, monkeypatch):
    monkeypatch.setenv("AUTO_TRADE", "dry")
    at.want("N", [dict(ref="N1", side=1, entry=28000.0, t_in=t("10:30"), stop=27916.0, target=None)], 28000.0)
    at.flush(1000, t("10:31"))
    assert ig.calls == []


def test_wants_from_events():
    ts = pd.Timestamp("2026-11-04 10:15", tz=NY)
    ev = [dict(kind="noise_entry", ts=ts, px=28000.0), dict(kind="sweep_entry", ts=ts, px=28000.0,
          trade=dict(side=-1, entry=28000.0, stop=28040.0, target=27900.0)),
          dict(kind="sweep_stop", ts=ts + pd.Timedelta(minutes=30), px=28040.0, trade={})]
    n, s, i = bot.wants(ev, ([], None), ts.date())
    assert n[0]["ref"] == "N2611041030" and n[0]["stop"] == pytest.approx(27916.0) and s == [] and i == []
    held = (pd.Timestamp("2026-11-03").date(), 27950.0)
    assert bot.wants([], ([], held), ts.date())[2][0]["ref"] == "I2611031545"
    assert bot.wants([], ([dict(kind="ibs_exit")], held), ts.date())[2] == []


def test_ig_minimum_bigger_than_plan_still_trades(ig, monkeypatch):
    """IG demo minimum 0.2 contracts (~EUR 5,700) > EUR 1,000 plan: trade the minimum, record the scale."""
    monkeypatch.setattr(FakeIG, "min_size", 0.2)
    w = dict(ref="P2611040935", side=-1, entry=28417.0, t_in=t("09:35"), stop=28758.0, target=None)
    at.want("P", [w], 28417.0)
    at.flush(1000, t("09:46"))
    op = ig.calls[0]
    assert op[0] == "open" and op[1] == "SELL" and op[2] == 0.2
    tr = at.load("demo")["trades"]["P2611040935"]
    assert tr["status"] == "open" and 0.17 < tr["scale"] < 0.18


def test_wrong_side_of_market_retries_once_at_fresh_price(ig, monkeypatch):
    real, seen = FakeIG.open, []

    def jumpy(self, epic, direction, size, level, stop, limit, ref):
        seen.append(level)
        if len(seen) == 1:                          # price ran past the limit while the order travelled
            return {"dealStatus": "REJECTED", "reason": "LIMIT_ORDER_WRONG_SIDE_OF_MARKET"}
        return real(self, epic, direction, size, level, stop, limit, ref)

    monkeypatch.setattr(FakeIG, "open", jumpy)
    w = dict(ref="N2611061000", side=1, entry=28000.0, t_in=t("10:00", "2026-11-06"), stop=28000 * 0.997, target=None)
    at.want("N", [w], 28000.0)
    at.flush(1000, t("10:01", "2026-11-06"))
    assert len(seen) == 2 and ig.calls[0][0] == "open"
    assert at.load("demo")["trades"]["N2611061000"]["status"] == "open"


def test_steady_shift_uses_the_median_not_one_snapshot():
    """25 Nov 2026: broker 25,393 vs a minute-old index close 25,326 moved every level 67 points; the median of the
    broker's recent (broker - index) samples keeps the shift at the real ~3 points (round 50)."""
    from desk import autotrade as at
    st = {"offsets": [2.0, -1.0, 4.0, 3.0, 1.0] * 10}
    at.index_now(25326.0)
    try:
        sh = at.steady_shift(st, 25393.0, 25326.0)          # index-scale strategy (N / S / I / O)
        assert abs(sh - 2.0) < 1e-9
        assert len(st["offsets"]) == 51 and st["offsets"][-1] == 67.0   # this run's sample is kept, once
        at.steady_shift(st, 25393.0, 25326.0)
        assert len(st["offsets"]) == 51
        # futures-scale strategy (Session Momentum): scale = index + basis 59 -> shift = median - 59
        assert abs(at.steady_shift(st, 25393.0, 25385.0) - (2.0 - 59.0)) < 1e-9
    finally:
        at.index_now(None)


def test_steady_shift_without_fresh_index_stays_the_old_way():
    from desk import autotrade as at
    at.index_now(None)
    assert at.steady_shift({}, 25393.0, 25326.0) == 67.0
    assert at.steady_shift({}, 25393.0, None) is None


def test_steady_shift_keeps_only_the_last_samples():
    from desk import autotrade as at
    st = {"offsets": list(range(200))}
    at.index_now(100.0)
    try:
        at.steady_shift(st, 105.0, 100.0)
        assert len(st["offsets"]) == at.OFF_N and st["offsets"][-1] == 5.0
    finally:
        at.index_now(None)


def test_refused_order_keeps_the_trade_opened_before_it(ig, monkeypatch):
    """1 Dec 2026: Capital.com refused the sweep's target (too close) after the noise band had opened in the same run;
    the error skipped saving the state, so the bot lost the noise band trade. Now: the open trade is kept, the refused
    target counts as reached (no problem message, no retry)."""
    real = FakeIG.open

    def picky(self, epic, direction, size, level, stop, limit, ref):
        if direction == "SELL":
            raise RuntimeError('Capital.com POST /positions: HTTP 400 {"errorCode":"error.invalid.takeprofit.maxvalue: 1"}')
        return real(self, epic, direction, size, level, stop, limit, ref)

    monkeypatch.setattr(FakeIG, "open", picky)
    said = []
    monkeypatch.setattr(at, "notify", lambda *a, **k: said.append(a))
    n = dict(ref="N2612011000", side=1, entry=28000.0, t_in=t("10:00", "2026-12-01"), stop=28000 * 0.997, target=None)
    s = dict(ref="S2612011000", side=-1, entry=28000.0, t_in=t("10:00", "2026-12-01"), stop=28040.0, target=27960.0)
    at.want("N", [n], 28000.0)
    at.want("S", [s], 28000.0)
    at.flush(1000, t("10:00", "2026-12-01"))
    tr = at.load("demo")["trades"]
    assert tr["N2612011000"]["status"] == "open"
    assert tr["S2612011000"]["status"] == "skipped_target_passed"
    assert not any("problem" in str(a[0]) for a in said)


def test_retry_skips_when_target_now_reached(ig, monkeypatch):
    """1 Dec 2026: IG's sweep short was retried at a fresh quote 8 points from its target (risk 47): skip instead."""
    seen = []
    real_market = FakeIG.market

    def moving(self, epic):
        d = real_market(self, epic)
        b = 28292.0 if seen else 28300.0             # the price runs toward the target while the order travels
        d["snapshot"].update(bid=b, offer=b + 1)
        return d

    def jumpy(self, epic, direction, size, level, stop, limit, ref):
        seen.append(level)
        return {"dealStatus": "REJECTED", "reason": "LIMIT_ORDER_WRONG_SIDE_OF_MARKET"}

    monkeypatch.setattr(FakeIG, "market", moving)
    monkeypatch.setattr(FakeIG, "open", jumpy)
    w = dict(ref="S2612011000", side=-1, entry=28300.0, t_in=t("10:00", "2026-12-01"), stop=28340.0, target=28290.0)
    at.want("S", [w], 28300.5)
    at.flush(1000, t("10:00", "2026-12-01"))
    assert len(seen) == 1                            # first try only: the retry quote is 2 points from the target
    assert at.load("demo")["trades"]["S2612011000"]["status"] == "skipped_target_passed"


def test_second_sweep_not_opened_after_broker_stop(ig):
    """3 Dec 2026: the 11:00 short sweep was closed by the broker's stop (status closed_by_ig); the recomputed day later
    showed a 'first' sweep at 13:45 and it was opened too."""
    w = dict(ref="S2611041100", side=-1, entry=28000.0, t_in=t("11:00"), stop=28040.0, target=27900.0)
    at.want("S", [w], 28000.0)
    at.flush(1000, t("11:01"))
    ig.book.clear()                                   # the broker's stop closed it
    at.want("S", [w], 28040.0)
    at.flush(1000, t("11:06"))
    assert at.load("demo")["trades"]["S2611041100"]["status"] == "closed_by_ig"
    n = len([c for c in ig.calls if c[0] == "open"])
    at.want("S", [dict(ref="S2611041345", side=-1, entry=28000.0, t_in=t("13:45"), stop=28060.0, target=27840.0)], 28000.0)
    at.flush(1000, t("13:46"))
    assert len([c for c in ig.calls if c[0] == "open"]) == n
    assert at.load("demo")["trades"]["S2611041345"]["status"] == "second_today"


def test_ibs_size_multiple_scales_the_order(ig):
    """Round 53b: an IBS want with x = 2 orders twice the stake (here above IG's minimum)."""
    at.want("I", [dict(ref="I2611041545", side=1, entry=28000.0, t_in=t("15:45"), stop=None, target=None, x=2.0)], 28000.0)
    at.flush(20000, t("15:46"))
    o = [c for c in ig.calls if c[0] == "open"][-1]
    st = at.load("demo")["trades"]["I2611041545"]
    assert abs(o[2] * 28300 - 40000) < 28300 * 0.1 and st["scale"] > 0.9


def test_bell_guard_closes_day_trades_when_the_bot_had_no_data(ig):
    """No Yahoo candles at 16:00 (or a crash): the run still closes noise / sweep / SM / OB, never IBS."""
    w = dict(ref="N2611041030", side=1, entry=28000.0, t_in=t("10:30"), stop=28000 * 0.997, target=None)
    i = dict(ref="I2611041545", side=1, entry=28000.0, t_in=t("15:45"), stop=None, target=None)
    at.want("N", [w], 28010.0)
    at.flush(1000, t("10:36"))
    at.want("N", [w], 28010.0)
    at.want("I", [i], 28010.0)
    at.flush(1000, t("15:46"))
    assert [c[0] for c in ig.calls] == ["open", "open"]
    at.flush(1000, t("16:05"))                      # too early for the guard: nothing
    assert len(ig.calls) == 2
    at.flush(1000, t("16:16"))                      # no wants at all this run (no data): the guard closes the noise trade
    assert ig.calls[-1][:2] == ("close", "D0") and len(ig.calls) == 3


def test_sweep_is_paper_only(ig, monkeypatch):
    """22 Dec 2026 (round 59): no new sweep order; the noise band still trades; an open sweep is still closed."""
    w = dict(ref="S2611040945", side=1, entry=28000.0, t_in=t("09:45"), stop=27900.0, target=28400.0)
    at.want("S", [w], 28000.0)
    at.want("N", [dict(ref="N2611040945", side=1, entry=28000.0, t_in=t("09:45"), stop=27916.0, target=None)], 28000.0)
    at.flush(1000, t("09:46"))
    assert [c[5].split("-")[0] for c in ig.calls if c[0] == "open"] == ["N2611040945"]
    with monkeypatch.context() as m:                       # one opened before the change
        m.setattr(at, "PAPER_ONLY", ())
        at.want("S", [w], 28000.0)
        at.flush(1000, t("09:47"))
    n = len(ig.calls)
    at.want("S", [], 28000.0)
    at.flush(1000, t("10:01"))
    assert [c[0] for c in ig.calls[n:]] == ["close"]

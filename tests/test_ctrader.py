"""cTrader / FTMO broker client (desk/ctrader.py) against a fake cTrader server, and autotrade's 'ctrader' broker."""
import json

import pandas as pd
import pytest

from desk import autotrade, ctrader
from desk.ctrader import PT, P5


class FakeWS:
    """Answers the JSON messages like cTrader's Open API (only the fields the client reads)."""

    def __init__(self, accounts, positions=None, spots=True, reject=False):
        self.out, self.sent = [], []
        self.accounts, self.pos, self.spots, self.reject = accounts, positions or [], spots, reject

    def send(self, raw):
        m = json.loads(raw)
        self.sent.append(m)
        pt, p, mid = m["payloadType"], m["payload"], m["clientMsgId"]
        r = lambda t, pl: self.out.append(json.dumps({"clientMsgId": mid, "payloadType": t, "payload": pl}))
        if pt == PT["app_auth"]:
            r(PT["app_auth_res"], {})
        elif pt == PT["accounts"]:
            r(PT["accounts_res"], {"ctidTraderAccount": self.accounts})
        elif pt == PT["acc_auth"]:
            r(PT["acc_auth_res"], {})
        elif pt == PT["trader"]:
            r(PT["trader_res"], {"trader": {"balance": 1000000, "moneyDigits": 2}})
        elif pt == PT["pnl"]:
            r(PT["pnl_res"], {"positionUnrealizedPnL": [{"netUnrealizedPnL": -2550}], "moneyDigits": 2})
        elif pt == PT["symbols"]:
            r(PT["symbols_res"], {"symbol": [{"symbolId": 275, "symbolName": "US100.cash"}, {"symbolId": 4, "symbolName": "USDJPY"}]})
        elif pt == PT["symbol_by_id"]:
            r(PT["symbol_by_id_res"], {"symbol": [{"symbolId": 275, "digits": 2, "minVolume": 1, "stepVolume": 1,
                                                   "slDistance": 0, "distanceSetIn": 1}]})
        elif pt == PT["sub_spots"]:
            r(PT["sub_spots_res"], {})
            if self.spots:
                self.out.append(json.dumps({"payloadType": PT["spot"], "payload": {"symbolId": 275, "bid": 2714080 * 1000,
                                                                                   "ask": 2714480 * 1000}}))
        elif pt == PT["trendbars"]:
            r(PT["trendbars_res"], {"trendbar": [{"low": 2700000000, "deltaClose": 50000}]})
        elif pt == PT["reconcile"]:
            r(PT["reconcile_res"], {"position": self.pos})
        elif pt in (PT["new_order"], PT["close_pos"]):
            if self.reject:
                r(PT["order_error"], {"errorCode": "NOT_ENOUGH_MONEY", "description": "x"})
            else:
                r(PT["execution"], {"executionType": 2})
                r(PT["execution"], {"executionType": 3, "deal": {"executionPrice": 27145.1},
                                    "position": {"positionId": 777, "price": 27145.1}})

    def recv(self):
        if not self.out:
            raise ctrader.websocket.WebSocketTimeoutException("no data")
        return self.out.pop(0)

    def settimeout(self, t):
        pass

    def close(self):
        pass


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k in ("CTRADER_CLIENT_ID", "CTRADER_CLIENT_SECRET", "CTRADER_ACCESS_TOKEN", "CTRADER_REFRESH_TOKEN"):
        monkeypatch.setenv(k, "x")
    monkeypatch.setattr(ctrader, "TOKEN_FILE", str(tmp_path / "tok.json"))
    return monkeypatch


def fake(env, **kw):
    ws = FakeWS(**kw)
    env.setattr(ctrader.websocket, "create_connection", lambda url, timeout=20: ws)
    return ws


def test_refuses_a_real_money_account(env):
    fake(env, accounts=[{"ctidTraderAccountId": 1, "isLive": True, "brokerTitleShort": "IC Markets"}])
    with pytest.raises(RuntimeError, match="refusing"):
        ctrader.FTMO().login()


def test_login_market_positions_open(env):
    ws = fake(env, accounts=[{"ctidTraderAccountId": 9592, "isLive": True, "brokerTitleShort": "FTMO Platform"}],
              positions=[{"positionId": 55, "price": 27000.0, "stopLoss": 26900.0,
                          "tradeData": {"symbolId": 275, "volume": 12, "tradeSide": 1, "label": "N2611171000"}}])
    f = ctrader.FTMO()
    info = f.login()["accountInfo"]
    assert info == {"balance": 10000.0, "profitLoss": -25.5}
    mk = f.market("US100.cash")
    assert mk["snapshot"] == {"bid": 27140.8, "offer": 27144.8, "marketStatus": "TRADEABLE"}
    assert mk["dealingRules"]["minDealSize"]["value"] == 0.01
    p = f.positions()[0]
    assert p["market"]["epic"] == "US100.cash"
    assert p["position"]["dealId"] == "55" and p["position"]["size"] == 0.12
    assert p["position"]["dealReference"] == "N2611171000"
    c = f.open("US100.cash", "BUY", 0.12, 27144.8 + 5, 27060.0, 27400.0, "N2611171000-12345")
    assert c == {"dealStatus": "ACCEPTED", "level": 27145.1, "dealId": "777"}
    o = ws.sent[-1]["payload"]
    assert o["volume"] == 12 and o["tradeSide"] == 1 and o["label"] == "N2611171000"
    assert o["relativeStopLoss"] == round(84.8 * P5) and o["relativeTakeProfit"] == round(255.2 * P5)


def test_closed_market_uses_last_close_and_rejects_are_reported(env):
    fake(env, accounts=[{"ctidTraderAccountId": 3, "isLive": False, "brokerTitleShort": "Spotware"}], spots=False,
         reject=True)
    f = ctrader.FTMO()
    f.login()
    mk = f.market("US100.cash")
    assert mk["snapshot"]["marketStatus"] == "CLOSED" and mk["snapshot"]["bid"] == 27000.5
    c = f.open("US100.cash", "SELL", 0.05, 27000.0, None, None, "S1")
    assert c["dealStatus"] == "REJECTED" and "NOT_ENOUGH_MONEY" in c["reason"]


def test_autotrade_ctrader_dry_sizes_off_the_start_balance(env, tmp_path):
    fake(env, accounts=[{"ctidTraderAccountId": 9592, "isLive": True, "brokerTitleShort": "FTMO Platform"}])
    env.setattr(autotrade, "CT_STATE", str(tmp_path / "ct-{mode}.json"))
    env.setattr(autotrade, "_wants", {})
    now = pd.Timestamp("2026-11-18 10:05", tz="America/New_York")
    autotrade.want("N", [dict(ref="N2611181000", side=1, entry=25000.0, t_in=now - pd.Timedelta(minutes=5),
                              stop=24925.0, target=None)], scale_px=25010.0)
    autotrade._flush("dry", 1000.0, now, "ctrader")
    st = autotrade.load("dry", "ctrader")
    t = st["trades"]["N2611181000"]
    # stake 0.33 x 10,000 - 25.50 open result = 3,291.6 -> 0.12 contracts at 27,144.8
    assert st["start_balance"] == pytest.approx(9974.5)
    assert t["status"] == "open" and t["size"] == 0.12 and t["deal"] is None
    assert t["stop"] == pytest.approx(24925.0 + 27142.8 - 25010.0, abs=0.1)


class YenWS(FakeWS):
    """USD/JPY on FTMO: 3 digits, minimum and step 1,000 dollars (volume in cents)."""

    def send(self, raw):
        m = json.loads(raw)
        pt, mid = m["payloadType"], m["clientMsgId"]
        r = lambda t, pl: self.out.append(json.dumps({"clientMsgId": mid, "payloadType": t, "payload": pl}))
        if pt == PT["symbol_by_id"]:
            self.sent.append(m)
            return r(PT["symbol_by_id_res"], {"symbol": [{"symbolId": 4, "digits": 3, "minVolume": 100000,
                                                          "stepVolume": 100000, "slDistance": 0, "distanceSetIn": 1}]})
        if pt == PT["sub_spots"]:
            self.sent.append(m)
            r(PT["sub_spots_res"], {})
            return self.out.append(json.dumps({"payloadType": PT["spot"], "payload": {"symbolId": 4, "bid": 15510000,
                                                                                      "ask": 15512000}}))
        if pt == PT["new_order"]:
            self.sent.append(m)
            r(PT["execution"], {"executionType": 3, "deal": {"executionPrice": 155.12},
                                "position": {"positionId": 88, "price": 155.12}})
            self.pos = [{"positionId": 88, "price": 155.12, "tradeData": {"symbolId": 4, "volume": m["payload"]["volume"],
                                                                          "tradeSide": 1, "label": m["payload"]["label"]}}]
            return
        return super().send(raw)


def test_yen_week_on_ftmo(env, tmp_path):
    from desk import yen_week as yw
    ws = YenWS(accounts=[{"ctidTraderAccountId": 9592, "isLive": True, "brokerTitleShort": "FTMO Platform"}])
    env.setattr(ctrader.websocket, "create_connection", lambda url, timeout=20: ws)
    env.setattr(autotrade, "CT_STATE", str(tmp_path / "ct-{mode}.json"))
    sent = []
    env.setattr(autotrade, "notify", lambda title, body, quiet=False, tags=(), prio=3: sent.append(title))
    for k in ("IG_API_KEY", "CAPITAL_API_KEY"):
        env.delenv(k, raising=False)
    env.setenv("CTRADER_TRADE", "demo")
    env.delenv("YEN_TRADE", raising=False)
    yw.run(1000, pd.Timestamp("2026-11-16 02:16", tz="America/New_York"))
    o = [m for m in ws.sent if m["payloadType"] == PT["new_order"]][0]["payload"]
    # 1 x (0.33 x 9,974.50 start balance), a dollar account = USD 3,292 -> 3,000 (steps of 1,000); volume in cents; no stop
    assert o["symbolId"] == 4 and o["tradeSide"] == 1 and o["volume"] == 300000 and "relativeStopLoss" not in o
    assert o["label"] == "Y261116L" and sent[0].startswith("BUY USD/JPY") and sent[0].endswith("| FTMO")
    st = autotrade.load("demo", "ctrader")
    assert st["yen"]["Y261116L"]["status"] == "open" and st["yen"]["Y261116L"]["size"] == 3000


def test_first_price_before_the_answer(env):
    """23 Dec 2026: the only price of a quiet market came before the subscription's answer and was thrown away."""
    class Quiet(YenWS):
        def send(self, raw):
            super().send(raw)
            if json.loads(raw)["payloadType"] == PT["sub_spots"]:
                self.out[-2:] = self.out[-2:][::-1]          # price first, then the answer; no further prices
    ws = Quiet(accounts=[{"ctidTraderAccountId": 9592, "isLive": True, "brokerTitleShort": "FTMO Platform"}])
    env.setattr(ctrader.websocket, "create_connection", lambda url, timeout=20: ws)
    f = ctrader.FTMO()
    f.login()
    s = f.market("USDJPY")["snapshot"]
    assert s["marketStatus"] == "TRADEABLE" and s["bid"] == 155.10


def test_hours_open():
    ts = lambda x: pd.Timestamp(x, tz="UTC").timestamp()
    yen = {"scheduleTimeZone": "Europe/Bucharest", "schedule": [dict(startSecond=a, endSecond=b) for a, b in
           ((86700, 172500), (173100, 258900), (259500, 345300), (345900, 431700), (432300, 518100))],
           "holiday": [dict(holidayDate=20811, startSecond=79200, endSecond=86399, scheduleTimeZone="UTC"),
                       dict(holidayDate=20812, startSecond=0, endSecond=79199, scheduleTimeZone="UTC")]}
    o = lambda x: ctrader.hours_open(yen, ts(x))
    assert o("2026-12-23 21:46") and o("2026-12-23 22:16")          # Wednesday flip; after the nightly break
    assert not o("2026-12-23 21:58") and not o("2026-12-19 12:00")   # nightly break; Saturday
    assert o("2026-12-24 15:00") and o("2026-12-24 21:46") and not o("2026-12-24 22:30") and not o("2026-12-25 12:00")   # closed for Christmas
    assert ctrader.hours_open({})


def test_ftmo_accounts_parse():
    a = autotrade.ftmo_accounts("1111=10k:0.33:10, 4567=100k:0.25:5,99=:")
    assert a[0] == dict(account="1111", name="10k", size=0.33, target=0.10)
    assert a[1]["size"] == 0.25 and a[1]["target"] == 0.05 and a[2]["name"] == "99" and a[2]["size"] == 0.33


def _two_accounts(env, tmp_path):
    fake(env, accounts=[{"ctidTraderAccountId": 9592, "isLive": True, "brokerTitleShort": "FTMO Platform"},
                        {"ctidTraderAccountId": 8811, "isLive": True, "brokerTitleShort": "FTMO Platform"}])
    env.setattr(autotrade, "BROKERS", dict(autotrade.BROKERS))
    env.setenv("CTRADER_ACCOUNTS", "9592=trial:0.33:0, 8811=100k:0.5:10")
    autotrade._ftmo_brokers()
    for k in ("ctrader-9592", "ctrader-8811"):
        autotrade.BROKERS[k]["state"] = str(tmp_path / (k + "-{mode}.json"))
    env.setattr(autotrade, "_wants", {})


def _want_noise(now):
    autotrade.want("N", [dict(ref="N2611181000", side=1, entry=25000.0, t_in=now - pd.Timedelta(minutes=5),
                              stop=24925.0, target=None)], scale_px=25010.0)


def test_two_ftmo_accounts_each_own_size_and_state(env, tmp_path):
    _two_accounts(env, tmp_path)
    assert "ctrader" not in autotrade.BROKERS and autotrade.BROKERS["ctrader-8811"]["label"] == "FTMO 100k"
    now = pd.Timestamp("2026-11-18 10:05", tz="America/New_York")
    _want_noise(now)
    autotrade._flush("dry", 1000.0, now, "ctrader-9592")
    autotrade._flush("dry", 1000.0, now, "ctrader-8811")
    a, b = autotrade.load("dry", "ctrader-9592"), autotrade.load("dry", "ctrader-8811")
    assert a["trades"]["N2611181000"]["size"] == 0.12 and b["trades"]["N2611181000"]["size"] == 0.22   # 0.5 x 0.40 / 0.33 (challenge)


def test_ftmo_max_loss_and_target_stop_new_trades(env, tmp_path, capsys):
    _two_accounts(env, tmp_path)
    now = pd.Timestamp("2026-11-18 10:05", tz="America/New_York")
    for k, start in (("ctrader-9592", 11000.0), ("ctrader-8811", 9000.0)):   # equity 9,974.5: -9.3 % / +10.8 %
        autotrade.save({"trades": {}, "day": {}, "start_balance": start}, "dry", k)
        _want_noise(now)
        autotrade._flush("dry", 1000.0, now, k)
        assert "N2611181000" not in autotrade.load("dry", k)["trades"]
    out = capsys.readouterr().out
    assert "9% below the start" in out and "profit target 10% reached" in out


def test_replaced_token_secret_beats_the_cached_pair(env, tmp_path):
    """2 Dec 2026: a new FTMO trial needs a new login; the bot cache must not keep using the old pair."""
    p = tmp_path / "tok.json"
    env.setattr(ctrader, "_SECRET", None)
    p.write_text(json.dumps({"access": "old", "refresh": "oldr"}))        # cache from before the check
    assert ctrader._load_tokens()["access"] == "old"                       # same secret: the cache is used
    assert json.loads(p.read_text())["from"] == ctrader._fp("x")
    env.setattr(ctrader, "_SECRET", None)
    env.setenv("CTRADER_ACCESS_TOKEN", "new-secret")                     # the owner replaced the secrets
    assert ctrader._load_tokens() == {}


def test_new_ftmo_account_starts_a_fresh_state(env, tmp_path):
    """The old trial's open yen week and start balance are dropped when the bot lands on another account."""
    fake(env, accounts=[{"ctidTraderAccountId": 9601, "isLive": True, "brokerTitleShort": "FTMO Platform"}])
    env.setattr(autotrade, "CT_STATE", str(tmp_path / "ct-{mode}.json"))
    env.setattr(autotrade, "_wants", {})
    autotrade.save({"trades": {"P2612010935": {"status": "open", "strat": "P", "deal": 5}}, "day": {},
                    "yen": {"Y261130L": {"status": "open"}}, "start_balance": 10000.0, "account": "9592"}, "dry", "ctrader")
    now = pd.Timestamp("2026-12-02 10:05", tz="America/New_York")
    autotrade._flush("dry", 1000.0, now, "ctrader")
    st = autotrade.load("dry", "ctrader")
    assert st["account"] == "9601" and "yen" not in st and st["trades"] == {}
    assert st["start_balance"] == pytest.approx(9974.5)
    autotrade._flush("dry", 1000.0, now, "ctrader")                        # same account next run: kept
    assert autotrade.load("dry", "ctrader")["start_balance"] == pytest.approx(9974.5)


def test_ftmo_half_size_once_5_pct_below_the_start(env, tmp_path, capsys):
    """21 Dec 2026: half size below -5 % instead of a hard stop at -8 % (round 46 re-run: no stuck challenges)."""
    _two_accounts(env, tmp_path)
    now = pd.Timestamp("2026-11-18 10:05", tz="America/New_York")
    autotrade.save({"trades": {}, "day": {}, "start_balance": 10600.0}, "dry", "ctrader-9592")   # equity 9,974.5: -5.9 %
    _want_noise(now)
    autotrade._flush("dry", 1000.0, now, "ctrader-9592")
    t = autotrade.load("dry", "ctrader-9592")["trades"]["N2611181000"]
    assert 0 < t["size"] <= 0.07 and "half size" in capsys.readouterr().out
    assert autotrade.ftmo_scale(9600, 10000) == 1.0 and autotrade.ftmo_scale(9400, 10000) == 0.5


def test_ftmo_size_follows_what_may_still_be_lost():
    """Challenge / verification: 0.40x at the start, 0.45x at most, 0.20x at -5 %; a funded account keeps the old rule."""
    x = lambda bal, target=0.10: round(0.33 * autotrade.ftmo_scale(bal, 10000, target), 3)
    assert [x(b) for b in (10000, 9988, 10100, 10125, 10900)] == [0.4, 0.395, 0.44, 0.45, 0.45]
    assert [x(b) for b in (9800, 9500, 9100, 8900)] == [0.32, 0.2, 0.1, 0.1]
    assert x(10000, 0.05) == 0.4 and x(10000, 0) == 0.33 and x(9400, 0) == 0.165
    assert autotrade.ftmo_scale(5, 0, 0.1) == 1.0

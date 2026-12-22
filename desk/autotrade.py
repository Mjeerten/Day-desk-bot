"""Automatic orders on the IG DEMO and Capital.com DEMO accounts (AUTOMATION.md): mirror what the bot's signals say should be open.

Each bot run reports, per strategy it evaluated, the trades that should be open right now (`want`):
  N noise band, S overnight sweep, I IBS (from desk/bot.py), M Monday dip (desk/monday_dip.py), P Session Momentum
  (desk/session_momentum.py), O Overnight Bias ORB (desk/overnight_bias.py). Paper strategies included: on the demo every signal is taken (no 'I took it' tap needed).
`flush()` then reconciles with the IG demo account:
  - a wanted trade not opened yet and at most LATE[strategy] minutes old -> open it at the IG price now, with its stop
    and target attached to the order (IG holds them, so a missed bot run never leaves a trade unprotected);
  - one of our positions whose trade is no longer wanted (the bot's exit / 16:00 / IBS sell / 24 h ...) -> close it;
  - Session Momentum's trailing stop -> move the stop on IG when it moved.
Prices: the bot's levels are on the index (N, S, I) or futures (M, P) scale; IG's US Tech 100 Cash differs from both, so
each level is moved by the broker's steady offset to the index (median of its last 150 samples) + (index - that scale) (round 50). Size: the plan's stake (desk/plan.py) / price, in
EUR 1 contracts (EUR 1 per point), rounded to IG's minimum step.
Safety: AUTO_TRADE (GitHub variable) off | dry (default: logs what it would do, sends nothing) | demo; the client only
knows IG's demo gateway; never a second position for the same trade; at most MAX_OPEN positions and MAX_STAKE_X x the
stake; no new trades once the account is DAY_LOSS below the day's starting balance. Every order -> ntfy message +
.daybot/ig.json (kept by the bot's cache) + the job log.
Brokers (BROKERS): 'ig' (desk/ig.py, switch AUTO_TRADE) and 'capital' (desk/capital.py, switch CAPITAL_TRADE, same
off | dry | demo; its dry run only logs, no phone messages). Each has its own state file; both get the same signals.
Capital.com takes market orders (no limit price) and makes its own deal references, so a position there that is not in
our state file blocks new orders that run (never a second position after a lost state file).
'ctrader' (desk/ctrader.py, switch CTRADER_TRADE, FTMO account): stake = CTRADER_SIZE (0.33, round 46) x the account's
starting balance, new trades stop at 3 % below the day's start (FTMO's daily limit is 5 %).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import time

import numpy as np
import pandas as pd
import requests

EPIC = "IX.D.NASDAQ.IAE.IP"          # US Tech 100 Cash (EUR 1) on the IG demo (desk/ig.py --check, 3 Nov 2026)
LATE = {"N": 30, "S": 30, "I": 20, "M": 75, "P": 25, "O": 25}   # minutes after the signal an order may still be opened
NAMES = {"N": "noise band", "S": "overnight sweep", "I": "IBS", "M": "Monday dip", "P": "Session Momentum", "O": "Overnight Bias ORB",
         "Y": "yen week"}
MAX_OPEN, MAX_STAKE_X, DAY_LOSS = 6, 3.0, 0.05
TRADED = ("open", "closed", "closed_by_ig")   # statuses of a trade that really went on (3 Dec 2026: a sweep the
                                             # broker's stop closed did not count, a second sweep followed)
ONE_A_DAY = ("S", "P", "I")    # overnight sweep, Session Momentum, IBS: one trade a day by rule
PAPER_ONLY = ("S",)            # no new orders (22 Dec 2026, round 59: the sweep loses on 2011-18, 2019+ is mostly 2020); the
                                # bot still logs it on paper (paper_desk.csv); a trade already open is managed to its end
SLIP = 5.0                            # limit price this many points through the quote (a market order that can't run away)
STATE = os.environ.get("IG_STATE") or ".daybot/ig-{mode}.json"   # one file per mode: a dry run never mixes with demo

BROKERS = {
    "ig": dict(label="IG demo", module="desk.ig", cls="IG", mode_env="AUTO_TRADE", demo_host="demo-api.ig.com",
               secrets=("IG_API_KEY", "IG_USERNAME", "IG_PASSWORD", "IG_ACCOUNT_ID")),
    "capital": dict(label="Capital.com demo", module="desk.capital", cls="Capital", mode_env="CAPITAL_TRADE",
                    demo_host="demo-api-capital.backend-capital.com",
                    secrets=("CAPITAL_API_KEY", "CAPITAL_IDENTIFIER", "CAPITAL_PASSWORD")),
    "ctrader": dict(label="FTMO", module="desk.ctrader", cls="FTMO", mode_env="CTRADER_TRADE",
                    demo_host="FTMO or demo accounts only", day_loss=0.03,
                    stake_x=float(os.environ.get("CTRADER_SIZE") or 0.33),    # round 46: 0.33x the desk
                    secrets=("CTRADER_CLIENT_ID", "CTRADER_CLIENT_SECRET", "CTRADER_ACCESS_TOKEN")),
}
    # REAL MONEY (off until the owner's go, plan.json 'real 1x'): orders only with CAPITAL_LIVE_TRADE=live AND
    # CAPITAL_LIVE_GO=yes; own secrets; size = CAPITAL_LIVE_SIZE (plan leverage, 1.0 then 1.5) x the balance on the
    # month's first run (plan.py's rule: gains reinvested monthly).
BROKERS["capital-live"] = dict(label="Capital.com REAL", module="desk.capital", cls="Capital", mode_env="CAPITAL_LIVE_TRADE",
                               live=True, init=dict(live=True), go_env="CAPITAL_LIVE_GO",
                               month_x=float(os.environ.get("CAPITAL_LIVE_SIZE") or 1.0),
                               state=".daybot/capital-live-{mode}.json",
                               secrets=("CAPITAL_LIVE_API_KEY", "CAPITAL_LIVE_IDENTIFIER", "CAPITAL_LIVE_PASSWORD"))
SEND = ("demo", "live")               # modes that send orders
CAP_STATE = os.environ.get("CAPITAL_STATE") or ".daybot/capital-{mode}.json"
CT_STATE = os.environ.get("CTRADER_STATE") or ".daybot/ctrader-{mode}.json"
FTMO_MAX_LOSS = 0.09                  # FTMO stops the account at 10 % below the start balance: no new trades below 9 %
FTMO_HALF_AT, FTMO_HALF_X = 0.05, 0.5 # below 5 % under the start: half size (21 Dec 2026: the old hard stop at 8 % left
                                      # 6 % of 2019-23 challenge starts stuck; half size below 5 % + stop at 9 % passed them all)


# While an FTMO account still has a profit target (challenge, verification): size in proportion to what may still be lost
# (22 Dec 2026, round 66). 0.40x at the start balance, up to 0.45x with a profit cushion, smaller as soon as it is behind
# (0.20x at -5 %). Written for the 0.33 in CTRADER_ACCOUNTS; another number there scales it along.
FTMO_BASE, FTMO_X, FTMO_X_MAX, FTMO_X_MIN = 0.33, 0.40, 0.45, 0.10


def ftmo_scale(bal, start, target=0):
    """Size factor (x CTRADER_ACCOUNTS' size) for an FTMO account. Funded (no target): 1, or FTMO_HALF_X once equity is
    FTMO_HALF_AT below the start balance."""
    if not start:
        return 1.0
    if target:
        left = (bal / start - 0.9) / 0.1               # 1 = the full 10 % may still be lost
        return min(max(FTMO_X * left, FTMO_X_MIN), FTMO_X_MAX) / FTMO_BASE
    return FTMO_HALF_X if bal < start * (1 - FTMO_HALF_AT) else 1.0


def ftmo_accounts(text=None):
    """CTRADER_ACCOUNTS = 'digits=name:size:target, ...' (e.g. '1111=10k:0.33:10, 4567=100k:0.33:10'): several FTMO accounts
    at once, each with its own size (x its start balance), phase profit target in % (10 challenge, 5 verification,
    0 funded = no target) and state file. Empty = the single account of CTRADER_ACCOUNT / CTRADER_SIZE (the newest)."""
    out = []
    for part in (text if text is not None else os.environ.get("CTRADER_ACCOUNTS") or "").split(","):
        part = part.strip()
        if not part:
            continue
        acc, _, rest = part.partition("=")
        name, size, target = (rest.split(":") + ["", "", ""])[:3]
        out.append(dict(account=acc.strip(), name=name.strip() or acc.strip()[-3:], size=float(size or 0.33),
                        target=float(target or 0) / 100))
    return out


def _ftmo_brokers():
    accs = ftmo_accounts()
    base = BROKERS.pop("ctrader")
    if not accs:
        BROKERS["ctrader"] = dict(base, ftmo=True, target=float(os.environ.get("CTRADER_TARGET") or 0) / 100)
        return
    for a in accs:
        BROKERS[f"ctrader-{a['account']}"] = dict(base, label=f"FTMO {a['name']}", init=dict(account=a["account"]),
                                                  stake_x=a["size"], target=a["target"], ftmo=True,
                                                  state=f".daybot/ctrader-{a['account']}-{{mode}}.json")


_ftmo_brokers()


def client(B, mod):
    """The broker client object for BROKERS entry B (FTMO entries name their account)."""
    return getattr(mod, B["cls"])(**B.get("init", {}))

_wants: dict[str, tuple[list[dict], float | None]] = {}
_index = None                         # (cash index price, its time) of this run, when fresh (bot.main, in the session)
OFF_N = 150                           # samples of (broker - index) kept per broker (~2 sessions with the fast runner)
enabled = False                       # bot.main sets it for live runs


def mode(broker="ig"):
    b = BROKERS[broker]
    m = (os.environ.get(b["mode_env"]) or "dry").strip().lower()
    if not all(os.environ.get(k) for k in b["secrets"]):
        return "off"
    if b.get("live"):                  # real money: 'live' needs the second switch too, anything else is a dry run
        if m == "live" and (os.environ.get(b["go_env"]) or "").strip().lower() != "yes":
            return "dry"
        return m if m in ("off", "dry", "live") else "dry"
    return m if m in ("off", "dry", "demo") else "dry"


def safe(B, mod, cl, m):
    """Refuse to trade on the wrong server: demo brokers only on their demo host, the real broker only in mode live/dry."""
    if B.get("live"):
        if not (getattr(cl, "live", False) and getattr(cl, "base", "") == mod.LIVE_BASE and m in ("dry", "live")):
            raise RuntimeError("real-money broker not set up as live: refusing to trade")
    elif B["demo_host"] not in mod.BASE or getattr(cl, "live", False):
        raise RuntimeError("not the demo server: refusing to trade")


def index_now(px, ts=None):
    """The bot's fresh ^NDX price this run (None outside the session or when Yahoo is late)."""
    global _index
    _index = (float(px), ts) if px is not None and np.isfinite(px) else None


def steady_shift(st, mid, scale_px):
    """How far to move the bot's levels to the broker's price (round 50, 26 Nov 2026).
    The old way, broker price now - the index's last 1-minute close, mixes two moments: on 25 Nov at 10:01 the index
    close was a minute old in a 60-point move, so every level moved 58 points too high and the sweep's stop was hit by
    0.4 points (-345 instead of +642). The brokers' US Tech 100 follows the cash index (Capital.com median -1.1 to +0.5
    points a day, 21 days), so: the median of this broker's last OFF_N samples of (broker - index), plus the exact
    (index - this strategy's scale) of this run (0 for N/S/I/O; minus the basis for Session Momentum's futures scale).
    Without a fresh index price (outside the session) it stays the old way."""
    if not scale_px:
        return None
    if _index is None:
        return mid - scale_px
    idx = _index[0]
    sam = st.setdefault("offsets", [])
    if not st.get("_sampled"):
        sam.append(round(mid - idx, 2))
        del sam[:-OFF_N]
        st["_sampled"] = True
    return float(np.median(sam)) + (idx - scale_px)


def want(strat, wants, scale_px=None):
    """Called by the bot for each strategy it evaluated this run: the trades that should be open now.
    wants: dicts ref, side (+1/-1), entry, t_in (tz-aware), stop (or None), target (or None). scale_px = the latest
    price on the scale of these levels (index for N/S/I, futures for M/P)."""
    _wants[strat] = (list(wants), scale_px)


def _state(m, broker):
    return ({"ig": STATE, "capital": CAP_STATE}.get(broker) or BROKERS.get(broker, {}).get("state", CT_STATE)).format(mode=m)


def _today():
    return dt.date.today()          # tests replace it (their trades are dated Nov 2026)


def new_account(st, client, broker):
    """A different account behind the same broker (2 Dec 2026: FTMO's free trial ended, a new one started): start a
    fresh state (trades, yen week, start balance); the old account's positions are not ours to manage any more."""
    acc = getattr(client, "acc", None)
    if acc is None:
        return st
    acc = str(acc)
    if st.get("account") not in (None, acc):
        print(f"[{broker}] new account ...{acc[-3:]} (was ...{str(st['account'])[-3:]}): fresh state")
        st = {"trades": {}, "day": {}}
    st["account"] = acc
    return st


def load(m, broker="ig"):
    try:
        with open(_state(m, broker), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"trades": {}, "day": {}}


def save(st, m, broker="ig"):
    path = _state(m, broker)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cut = f"{_today() - dt.timedelta(days=30):%y%m%d}"
    st["trades"] = {k: v for k, v in st["trades"].items() if v.get("status") == "open" or v.get("day", "999999") >= cut}
    st.pop("_sampled", None)       # one (broker - index) sample per run, not per strategy
    with open(path, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1, default=str)


def notify(title, body, quiet=False, tags=("robot",), prio=3):
    """ntfy message. Opens / closes go out at priority 4 (louder, shown on top) with an emoji tag; the money result is in
    the title, which the phone shows in bold (Markdown in the body only renders in ntfy's web app)."""
    if "FTMO" in title:                # that account is in dollars (its sizes and results too)
        title, body = title.replace("EUR ", "USD "), body.replace("EUR ", "USD ")
    topic = os.environ.get("NTFY_TOPIC", "")
    print(f"[{'CAP' if 'Capital' in title else 'IG'}] {title}: {body}")
    if topic and not quiet:
        try:
            requests.post(f"https://ntfy.sh/{topic}", data=body.encode(), timeout=20,
                          headers={"Title": title.encode("utf-8"), "Priority": str(prio), "Tags": ",".join(tags)})
        except requests.RequestException:
            pass


def money(eur):
    return f"{'+' if eur >= 0 else '-'}EUR {abs(eur):,.2f}"


def num(x):
    return f"{x:,.1f}".replace(",", " ")


def size_for(stake, price, step):
    s = math.floor(stake / price / step) * step
    return round(max(s, step), 4)


def retry_elsewhere(err, broker="ig"):
    """IG's firewall blocked this GitHub server (ig.Blocked). In the first job of a workflow run, ask daybot.yml to run
    the bot again on a fresh server (job 'retry') and stay quiet; returns True then. In the retry job (IG_RETRY_JOB=1)
    or outside GitHub it returns False, so the caller sends the 'problem' message as before."""
    out = os.environ.get("GITHUB_OUTPUT")
    if broker != "ig" or type(err).__name__ != "Blocked" or os.environ.get("IG_RETRY_JOB") or not out:
        return False
    with open(out, "a") as f:
        f.write("ig_blocked=true\n")
    print(f"[ig] {err}; no message yet, the workflow retries on another GitHub server")
    return True


def flush(stake, now=None):
    """Reconcile with each broker. Never raises: a broker problem must not stop the alerts (they already went out)."""
    if not enabled:
        return
    bell_guard(now or pd.Timestamp.now(tz="America/New_York"))
    if not _wants:
        return
    try:
        for broker, b in BROKERS.items():
            m = mode(broker)
            if m == "off":
                print(f"[{broker}] automatic orders off ({b['mode_env']}=off or secrets missing)")
                continue
            try:
                _flush(m, stake, now or pd.Timestamp.now(tz="America/New_York"), broker)
            except Exception as err:  # noqa
                if retry_elsewhere(err, broker):
                    continue
                notify(f"{b['label']}: problem", f"Automatic orders skipped this run: {err!r}"[:400],
                       quiet=(broker != "ig" and m == "dry"))   # a Capital.com / FTMO dry run never buzzes the phone
    finally:
        _wants.clear()
        index_now(None)


DAY_STRATS = ("N", "S", "P", "O")     # out the same day; IBS, the Monday dip and the yen week are held on purpose
BELL_GUARD = (15, 120)                # minutes after the close in which a run closes them even without the bot's word


def bell_guard(now):
    """After the close, a day trade must never stay open because the bot had no data (Yahoo late / down) or crashed
    before saying so: for each same-day strategy the run did not evaluate, want nothing -> its open trades close."""
    from desk.market_days import close_of
    now = pd.Timestamp(now).tz_convert("America/New_York")
    m = now.hour * 60 + now.minute - close_of(now.date())
    if now.weekday() < 5 and BELL_GUARD[0] <= m <= BELL_GUARD[1]:
        for k in DAY_STRATS:
            _wants.setdefault(k, ([], None))


def _flush(m, stake, now, broker="ig"):
    import importlib
    B = BROKERS[broker]
    mod = importlib.import_module(B["module"])
    lab = B["label"]
    quiet = broker != "ig" and m == "dry"
    say = lambda title, body, tags=("warning",), prio=3: notify(title, body, quiet, tags, prio)
    dry = " (dry run)" if m == "dry" else ""
    EPIC_ = EPIC if broker == "ig" else mod.EPIC
    ig = client(B, mod)
    safe(B, mod, ig, m)
    sess = ig.login()
    if m in SEND and hasattr(ig, "ensure_hedging") and ig.ensure_hedging():
        print(f"[{broker}] hedging mode switched on (long and short positions side by side)")
    st = load(m, broker)
    st = new_account(st, ig, broker)
    mk = ig.market(EPIC_)
    snap, rules = mk["snapshot"], mk["dealingRules"]
    bid, offer = float(snap["bid"]), float(snap["offer"])
    mid = (bid + offer) / 2
    tradeable = snap.get("marketStatus") == "TRADEABLE"
    step = float(rules["minDealSize"]["value"])
    min_dist = float(rules["minNormalStopOrLimitDistance"]["value"]) + 1
    pos = {p["position"]["dealId"]: p for p in ig.positions() if p["market"].get("epic") == EPIC_}
    on_ig = {str(p["position"].get("dealReference") or "").split("-")[0] for p in pos.values()}
    bal = float(sess.get("accountInfo", {}).get("balance") or 0) + float(sess.get("accountInfo", {}).get("profitLoss") or 0)
    today = f"{now:%y%m%d}"
    if B.get("ftmo"):
        # FTMO's daily limit runs from midnight Prague time and is a share of the START balance, floating P/L included
        dkey = f"p{pd.Timestamp(now).tz_convert('Europe/Prague'):%y%m%d}"
        start = st.setdefault("start_balance", bal)
        st["day"].setdefault(dkey, bal)
        loss_stop = bal < st["day"][dkey] - B.get("day_loss", DAY_LOSS) * start
        stop_why = None
        if bal < start * (1 - FTMO_MAX_LOSS):
            loss_stop, stop_why = True, f"equity {bal:,.0f} is {FTMO_MAX_LOSS:.0%} below the start {start:,.0f} (FTMO ends it at 10%)"
        elif B.get("target") and bal >= start * (1 + B["target"]):
            loss_stop, stop_why = True, f"profit target {B['target']:.0%} reached ({bal:,.0f}): no new trades, open ones run out"
        if stop_why and st.get("halt") != stop_why[:20]:
            st["halt"] = stop_why[:20]
            say(f"{lab}: new trades stopped", stop_why, ("warning",), 4)
        stake = B["stake_x"] * start * ftmo_scale(bal, start, B.get("target"))
        if B.get("target"):
            print(f"[{broker}] equity {bal:,.0f}, start {start:,.0f}: size {stake / start:.2f}x")
        elif stake < B["stake_x"] * start:
            print(f"[{broker}] equity {bal:,.0f} more than {FTMO_HALF_AT:.0%} below the start {start:,.0f}: half size")
        day_start = st["day"][dkey]
    else:
        st["day"].setdefault(today, bal)
        loss_stop = bal < st["day"][today] * (1 - B.get("day_loss", DAY_LOSS))
        if "month_x" in B:                 # real account: plan leverage x the balance at the month's first run
            mon = st.setdefault("month", {})
            mon.setdefault(f"{now:%y%m}", bal)
            stake = B["month_x"] * mon[f"{now:%y%m}"]
        if "stake_x" in B:                 # prop account: a share of its starting balance, not the plan's stake
            st.setdefault("start_balance", bal)
            stake = B["stake_x"] * st["start_balance"]
        day_start = st["day"][today]
    known = {t.get("deal") for t in st["trades"].values()}
    stray = [d for d in pos if d not in known] if broker != "ig" else []
    if stray:
        print(f"[{broker}] {len(stray)} position(s) not in our state file: no new orders this run")
    print(f"[{broker}] mode {m}; US Tech 100 bid {bid} offer {offer} {snap.get('marketStatus')}; {len(pos)} open; "
          f"equity {bal:.2f} (day start {day_start:.2f})")
    # positions IG closed itself (stop / target hit on IG)
    for ref, t in st["trades"].items():
        if t["status"] == "open" and t.get("deal") not in pos and m in SEND:
            t["status"] = "closed_by_ig"
            lv = [x for x in (t.get("stop"), t.get("target")) if x is not None]
            hit = min(lv, key=lambda x: abs(x - mid)) if lv else mid       # the level the price is nearest to now
            why = "target hit" if hit == t.get("target") else "stop hit" if hit == t.get("stop") else "closed"
            pts = t["side"] * (hit - t["level"])
            eur = pts * t["size"]
            t.update(exit=hit, pts=round(pts, 1), eur=round(eur, 2), closed=str(now))
            say(f"{money(eur)} (about) | {NAMES[t['strat']]} {why} | {lab}",
                f"Result about {money(eur)} ({pts:+.1f} points).\n"
                f"{'Buy' if t['side'] == 1 else 'Short'} from {num(t['level'])} closed by {lab} at its {why.split()[0]} "
                f"(~{num(hit)}). Exact amount: IG history.\n{ref}",
                ("white_check_mark",) if eur >= 0 else ("x",), 4)
    def close_trade(ref, t, p, what):
        """Close one open trade at the market; False if the broker refused (tries again next run)."""
        lvl = bid - SLIP if t["side"] == 1 else offer + SLIP
        if m in SEND:
            c = ig.close(t["deal"], "SELL" if t["side"] == 1 else "BUY", float(p["position"]["size"]), lvl, ref + "x")
            if c.get("dealStatus") != "ACCEPTED":
                say(f"{lab}: close refused", f"{ref}: {c.get('reason')}; tries again next run")
                return False
            exit_ = float(c.get("level") or (bid if t["side"] == 1 else offer))
        else:
            exit_ = bid if t["side"] == 1 else offer
        pts = t["side"] * (exit_ - t["level"])
        t.update(status="closed", exit=exit_, closed=str(now), pts=round(pts, 1), eur=round(pts * t["size"], 2))
        eur = pts * t["size"]
        say(f"{money(eur)} | {NAMES[t['strat']]} {what} | {lab}{dry}",
            f"Result {money(eur)} ({pts:+.1f} points).\n"
            f"{'Sold' if t['side'] == 1 else 'Bought back'} {t['size']} at {num(exit_)} "
            f"({'bought' if t['side'] == 1 else 'shorted'} at {num(t['level'])}), {lab}.\n{ref}",
            ("white_check_mark",) if eur >= 0 else ("x",), 4)
        return True

    for strat, (wants, scale_px) in _wants.items():
        shift = steady_shift(st, mid, scale_px)
        wanted = {w["ref"]: w for w in wants}
        # close what the bot says is over
        for ref, t in st["trades"].items():
            if t["strat"] != strat or t["status"] != "open" or ref in wanted:
                continue
            p = pos.get(t.get("deal"))
            if not p and m in SEND:
                continue
            if not tradeable:
                print(f"[{broker}] {ref}: should close, market {snap.get('marketStatus')}; next run")
                continue
            close_trade(ref, t, p, "CLOSED")
        # open new trades / move stops
        for ref, w in wanted.items():
            t = st["trades"].get(ref)
            if t and t["status"] == "open":
                if w.get("stop") is not None and shift is not None and m in SEND and t.get("deal") in pos:
                    new = round(w["stop"] + t.get("shift", shift), 1)
                    p = pos[t["deal"]]["position"]
                    old = float(p.get("stopLevel") or 0)
                    if old and w["side"] * (new - old) >= 1:
                        if w["side"] * (mid - new) < min_dist:
                            # the trailed stop is already at / past this broker's price (its quote drifts from
                            # ^NDX): the bot's stop is hit, so close now (FTMO / Capital refused such stops, 18 Nov)
                            if tradeable:
                                close_trade(ref, t, pos[t["deal"]], "STOP (trailed past the price)")
                            continue
                        try:
                            ig.update_stop(t["deal"], new, p.get("limitLevel"))
                        except Exception as e:     # one refused stop must not block the rest of the run
                            print(f"[{broker}] {ref}: stop move to {new:.1f} refused: {e}")
                            continue
                        t["stop"] = new
                        print(f"[{broker}] {ref}: stop moved {old:.1f} -> {new:.1f}")   # no phone message (the owner, 11 Nov)
                continue
            if t:                                  # already traded (closed / refused): never again
                continue
            if strat in PAPER_ONLY:
                print(f"[{broker}] {ref}: {NAMES[strat]} is paper only, no order")
                continue
            if strat in ONE_A_DAY and any(x.get("strat") == strat and x.get("day") == today and x.get("status") in
                                          TRADED for x in st["trades"].values()):
                # the bot recomputes the day each run; a moved basis can turn today's first sweep into a
                # different one later (19 Nov 2026: short at 10:00 hit its target, then a 'first' long at 10:45)
                st["trades"][ref] = dict(strat=strat, side=w["side"], status="second_today", day=today)
                print(f"[{broker}] {ref}: {NAMES[strat]} already traded today, one a day")
                continue
            if ref in on_ig:                       # opened by a run whose state was lost: never a second one
                print(f"[{broker}] {ref}: already on {lab}, not opened again")
                continue
            age = (now - w["t_in"]).total_seconds() / 60
            if age > LATE[strat]:
                st["trades"][ref] = dict(strat=strat, side=w["side"], status="too_late", day=today)
                print(f"[{broker}] {ref}: signal {age:.0f} min old (limit {LATE[strat]}), not opened")
                continue
            if not tradeable or loss_stop or stray or sum(1 for x in st["trades"].values() if x["status"] == "open") >= MAX_OPEN:
                why = ("market closed" if not tradeable else "day loss limit" if loss_stop
                       else "unknown position on the account" if stray else "too many open")
                print(f"[{broker}] {ref}: not opened ({why}); next run if still in time")
                continue
            px = offer if w["side"] == 1 else bid
            wstake = stake * w.get("x", 1.0)            # IBS 2x / 0.5x by the day's start (round 53b)
            size = size_for(wstake, px, step)
            if size * px > MAX_STAKE_X * wstake and size > step:
                print(f"[{broker}] {ref}: size {size} too big for stake {stake}")
                continue
            # IG's smallest size (0.2 = about EUR 5,700 of Nasdaq) is bigger than the practice plan's EUR 1,000: the demo
            # trades the minimum and records 'scale' so results can be shown at the plan's size. Real money: re-check.
            sh = shift if shift is not None else px - w["entry"]
            stop = None if w.get("stop") is None else round(w["stop"] + sh, 1)
            tgt = None if w.get("target") is None else round(w["target"] + sh, 1)
            if stop is not None and w["side"] * (px - stop) < min_dist:
                st["trades"][ref] = dict(strat=strat, side=w["side"], status="skipped_stop_passed", day=today)
                say(f"{lab}: {NAMES[strat]} skipped", f"Price {px:.1f} is already at its stop {stop:.1f} ({ref}).")
                continue
            if tgt is not None and w["side"] * (tgt - px) < min_dist:
                st["trades"][ref] = dict(strat=strat, side=w["side"], status="skipped_target_passed", day=today)
                print(f"[{broker}] {ref}: target {tgt} already reached at {px}")
                continue
            lvl = px + SLIP if w["side"] == 1 else px - SLIP
            if m in SEND:
                try:
                    c = ig.open(EPIC_, "BUY" if w["side"] == 1 else "SELL", size, lvl, stop, tgt,
                                f"{ref}-{int(time.time()) % 100000}")
                    if "WRONG_SIDE_OF_MARKET" in str(c.get("reason")):
                        # the price ran more than SLIP points past our limit while the order travelled (6 Nov, noise
                        # band at 10:00): one retry right away at a fresh quote, if stop and target are still far enough
                        s2 = ig.market(EPIC_)["snapshot"]
                        px = float(s2["offer"] if w["side"] == 1 else s2["bid"])
                        lvl = px + SLIP if w["side"] == 1 else px - SLIP
                        print(f"[{broker}] {ref}: price moved past the limit, retry at {px}")
                        if tgt is not None and w["side"] * (tgt - px) < min_dist:
                            st["trades"][ref] = dict(strat=strat, side=w["side"], status="skipped_target_passed", day=today)
                            print(f"[{broker}] {ref}: target {tgt} already reached at {px}")
                            continue
                        if stop is None or w["side"] * (px - stop) >= min_dist:
                            c = ig.open(EPIC_, "BUY" if w["side"] == 1 else "SELL", size, lvl, stop, tgt,
                                        f"{ref}-{int(time.time()) % 100000 + 1}")
                except Exception as err:  # noqa
                    # one refused order must not lose this run's other trades (1 Dec 2026: Capital.com refused the
                    # sweep's target as too close after the noise band had opened; the error skipped saving the state)
                    if "takeprofit" in str(err).lower():
                        st["trades"][ref] = dict(strat=strat, side=w["side"], status="skipped_target_passed", day=today)
                        print(f"[{broker}] {ref}: target {tgt} too close to the price for {lab}, skipped ({err})"[:300])
                    else:
                        say(f"{lab}: order refused", f"{NAMES[strat]} {ref}: {err!r}"[:300] + "; tries again next run")
                    continue
                if c.get("dealStatus") != "ACCEPTED":
                    say(f"{lab}: order refused", f"{NAMES[strat]} {ref}: {c.get('reason')}; tries again next run")
                    continue
                fill, deal = float(c.get("level") or px), c.get("dealId")
            else:
                fill, deal = px, None
            st["trades"][ref] = dict(strat=strat, side=w["side"], status="open", day=today,
                                     level=fill, size=size, stop=stop, target=tgt, deal=deal, shift=sh,
                                     opened=str(now), signal=w["entry"], scale=round(wstake / (size * px), 4))
            say(f"{'BUY' if w['side'] == 1 else 'SHORT'} {NAMES[strat]} at {num(fill)} | {lab}{dry}",
                f"OPENED: {'bought' if w['side'] == 1 else 'sold short'} {size} US Tech 100 (EUR {size:g} a point) on {lab}.\n"
                f"Stop {num(stop) if stop is not None else 'none'}, target {num(tgt) if tgt is not None else 'none'}.\n"
                f"{ref}, signal {age:.0f} min ago."
                + (f" Size {w['x']:g}x (round 53b)." if w.get("x", 1.0) != 1 else "")
                + (f" Minimum size = {size * px / wstake:.1f}x the plan's EUR {wstake:,.0f}." if size * px > 1.5 * wstake else ""),
                ("chart_with_upwards_trend",) if w["side"] == 1 else ("chart_with_downwards_trend",), 4)
    save(st, m, broker)


def ref_of(strat, t):
    """Trade id for IG's dealReference: letters, digits, '-' only."""
    return f"{strat}{pd.Timestamp(t).tz_convert('America/New_York'):%y%m%d%H%M}"


REPORT_HOUR = 23                      # Amsterdam: daily result message (the owner, 11 Nov 2026)


def report(now=None):
    """Once a weekday, on the first bot run from 23:00 Amsterdam: one ntfy message per demo account with the day's result
    (equity now vs the last report, open trades included, funding included) in EUR and %. Never raises."""
    if not enabled:
        return
    now = now or pd.Timestamp.now(tz="Europe/Amsterdam")
    now = pd.Timestamp(now).tz_convert("Europe/Amsterdam")
    if now.weekday() >= 5 or now.hour != REPORT_HOUR:
        return
    for broker, b in BROKERS.items():
        if mode(broker) not in SEND:
            continue
        try:
            _report(broker, now)
        except Exception as err:  # noqa
            print(f"[{broker}] daily report failed: {err!r}")


def _report(broker, now):
    import importlib
    B = BROKERS[broker]
    m = mode(broker)
    st = load(m, broker)
    key = f"{now:%y%m%d}"
    rep = st.setdefault("report", {})
    if key in rep:
        print(f"[{broker}] daily report already sent")
        return
    mod = importlib.import_module(B["module"])
    cl = client(B, mod)
    safe(B, mod, cl, m)
    info = cl.login().get("accountInfo", {})
    eq = float(info.get("balance") or 0) + float(info.get("profitLoss") or 0)
    ny = f"{now.tz_convert('America/New_York'):%y%m%d}"
    prev = [k for k in rep if k < key]
    day = st.get("day", {})
    prague = f"p{now.tz_convert('Europe/Prague'):%y%m%d}"            # FTMO keeps its day start by Prague date
    ref = rep[max(prev)] if prev else day.get(ny, day.get(prague, eq))   # first report: since the day's first bot run
    day_eur = eq - ref
    pct = day_eur / ref * 100 if ref else 0.0
    opened = [t for t in st["trades"].values() if t.get("status") == "open"] + \
        [dict(t, strat="Y") for t in st.get("yen", {}).values() if t.get("status") == "open"]
    since = (now.normalize().tz_convert("UTC")).strftime("%Y-%m-%dT%H:%M:%S")      # 00:00 Amsterdam
    closed = None
    if hasattr(cl, "closed_since"):                 # the broker's own amounts (IG); else the bot's estimates
        try:
            closed = [dict(name=_name_of(st, c["open"]), eur=c["eur"]) for c in cl.closed_since(since)]
        except Exception as err:  # noqa
            print(f"[{broker}] history not read ({err!r}): bot's estimates")
    if closed is None:
        day = f"{now.tz_convert('America/New_York'):%Y-%m-%d}"
        closed = [dict(name=NAMES[t["strat"]], eur=t["eur"]) for t in st["trades"].values()
                  if str(t.get("closed", ""))[:10] == day and t.get("eur") is not None]
    won = sum(1 for t in closed if t["eur"] >= 0)
    lines = [f"Day result {money(day_eur)} ({pct:+.2f}%).",
             f"Account EUR {eq:,.2f} (was {ref:,.2f}" + (" at the last report)." if prev else " at the day's first run).")]
    if closed:
        tot = sum(t["eur"] for t in closed)
        lines.append(f"Closed today: {len(closed)} trade{'s' * (len(closed) != 1)} ({won} won, {len(closed) - won} lost), "
                     f"{money(tot)}: " + ", ".join(f"{t['name']} {money(t['eur'])}" for t in closed) + ".")
        rest = day_eur - tot
        if abs(rest) >= 0.5:
            lines.append(f"Other {money(rest)}: " + ("open trades' price change and " if opened else "")
                         + "overnight funding / trades open at the day's start.")
    else:
        lines.append("No trades closed today.")
    if opened:
        lines.append("Still open: " + ", ".join(NAMES[t["strat"]] for t in opened)
                     + " (their open result is in the day result).")
    notify(f"{money(day_eur)} ({pct:+.2f}%) today | {B['label']}", "\n".join(lines),
           tags=("moneybag",) if day_eur >= 0 else ("chart_with_downwards_trend",), prio=4)
    rep[key] = round(eq, 2)
    st["report"] = {k: v for k, v in rep.items() if k >= f"{(now - pd.Timedelta(days=30)):%y%m%d}"}
    save(st, m, broker)


def _name_of(st, open_level):
    """Strategy name of a closed deal: the state trade with that fill level."""
    for t in st["trades"].values():
        if t.get("level") is not None and abs(float(t["level"]) - open_level) < 0.05:
            return NAMES[t["strat"]]
    for t in st.get("yen", {}).values():          # USD/JPY (desk/yen_week.py): prices around 150, 3 decimals
        if t.get("level") is not None and abs(float(t["level"]) - open_level) < 0.0005:
            return NAMES["Y"]
    return "trade"

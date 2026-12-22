"""Go-live check: every demo broker's trades next to the bot's own trades, per week (plan agreed 20 Nov 2026,
AUTOMATION.md 'Going live').

1. --fetch: reads the day bot's run logs (public repo Mjeerten/day-desk-bot, GitHub API) and keeps every broker order and
   close in journal/demo_trades.csv (date NY, broker, strategy, side, opened / closed UTC, points, euros; older rows kept,
   run logs expire after 90 days).
2. Matches them with the bot's paper logs (journal/paper_desk.csv = noise band / sweep / IBS, paper_momentum.csv,
   paper_obias.csv, paper_monday.csv; bot points = index points, after 2 points of cost) by date, strategy and order.
3. Writes journal/demo_check.txt: per broker per week (Mon-Fri) clean or not:
   - no extra trade (broker trade the bot did not make) and no missed one (bot trade the broker did not make);
   - no 'refused' / 'not checked' / 'problem' lines in the runs; a daily report every trading day;
   - no single trade more than TRADE_GAP points from the bot's (unless marked 'explained' in journal/demo_explained.txt:
     date,broker,strategy,reason - e.g. the 10-15 minute entry delay);
   - the week's points within WEEK_GAP of the bot's.
   A bot trade the broker skipped because the price had already passed its target / stop is not 'missed'. An explained
   line also clears a missed / left-open trade, and 'date,broker,-,reason' clears that day's problem lines (fixed bugs).
   Four clean weeks in a row on the broker that goes live = go (the owner decides).
The yen week has no bot paper log: listed per broker, not judged.

Run: python -m desk.weekly_check [--fetch] [--since YYYY-MM-DD]
"""
import argparse
import io
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd
import requests

REPO = "Mjeerten/day-desk-bot"
TRADE_GAP, WEEK_GAP = 100.0, 200.0
RUNS = ("day bot", "fast runner")        # since 27 Nov the fast runner places most orders in the session
MISSING = []                              # logs fetch() could not read (rate limit, expired): the report says so
START = "2026-11-23"                      # first week with every 19-20 Nov fix live
CODES = {"noise band": "N", "overnight sweep": "S", "IBS": "I", "Monday dip": "M", "Session Momentum": "P",
         "Overnight Bias ORB": "O"}
NAME = "|".join(sorted(map(re.escape, CODES), key=len, reverse=True))
TS = r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\S*\s+"
OPEN_RE = re.compile(TS + r"\[\w+\] (BUY|SHORT) (" + NAME + r") at ([\d ]+\.?\d*) \| (.+?): OPENED")
CLOSE_RE = re.compile(TS + r"\[\w+\] [-+](?:EUR|USD) [\d.]+(?: \(about\))? \| (" + NAME + r") (.+?) \| (.+?): Result (?:about )?"
                      r"([-+])(?:EUR|USD) ([\d.]+) \(([-+][\d.]+) points\)")
DAY_RE = re.compile(TS + r"\[\w+\] .*today \| (.+?): Day result")
YEN_RE = re.compile(TS + r".*yen week CLOSED \| (.+?): (.*)$")
# a correct skip: the price had already passed the target / stop when the order would go out (1 Dec: FTMO's sweep)
SKIP_RE = re.compile(TS + r"\[([\w-]+)\] ([A-Z])\d{10}: target \S+ (?:already reached|too close)")
SKIP2_RE = re.compile(TS + r"\[\w+\] (.+?): (" + NAME + r") skipped: Price .* already at its stop")
KEYS = {"ig": "IG demo", "capital": "Capital.com demo", "capital-live": "Capital.com REAL", "ctrader": "FTMO"}
BAD_RE = re.compile(TS + r"(.*(?:refused|not checked|problem|Traceback|not opened \((?!market closed)).*)$")
NY = "America/New_York"
PAPER_FROM = {"S": "2026-12-23"}          # from this day the sweep is paper only (autotrade.PAPER_ONLY): no broker trade expected
BUGS = set()                             # explained lines that were bot bugs: an extra trade stays a failure
DAY_ONLY = {"N", "S", "P", "O"}         # out the same day; IBS / Monday dip can be held over


def _broker(label):
    return label.replace(" (dry run)", "").strip()


def parse(text):
    """Broker events from one run log: opens, closes, day reports, yen closes, problems."""
    ev = []
    for line in text.splitlines():
        if "(dry run)" in line:
            continue
        if m := OPEN_RE.match(line):
            ev.append(dict(kind="open", utc=m[1], side=1 if m[2] == "BUY" else -1, strat=CODES[m[3]],
                           price=float(m[4].replace(" ", "")), broker=_broker(m[5])))
        elif m := CLOSE_RE.match(line):
            ev.append(dict(kind="close", utc=m[1], strat=CODES[m[2]], how=m[3], broker=_broker(m[4]),
                           eur=float(m[6]) * (1 if m[5] == "+" else -1), pts=float(m[7])))
        elif m := DAY_RE.match(line):
            ev.append(dict(kind="day", utc=m[1], broker=_broker(m[2])))
        elif m := YEN_RE.match(line):
            ev.append(dict(kind="yen", utc=m[1], broker=_broker(m[2]), text=m[3][:80]))
        elif (m := SKIP_RE.match(line)) and m[2] in KEYS:
            ev.append(dict(kind="skip", utc=m[1], broker=KEYS[m[2]], strat=m[3]))
        elif m := SKIP2_RE.match(line):
            ev.append(dict(kind="skip", utc=m[1], broker=_broker(m[2]), strat=CODES[m[3]]))
        elif m := BAD_RE.match(line):
            ev.append(dict(kind="bad", utc=m[1], text=m[2][:160]))
    return ev


def fetch(since, token=None):
    """All events of the day bot and fast runner runs created since `since` (UTC date)."""
    h = {"Authorization": f"Bearer {token}"} if token else {}
    runs, page = [], 1
    while True:
        r = requests.get(f"https://api.github.com/repos/{REPO}/actions/runs", headers=h, timeout=30,
                         params=dict(per_page=100, page=page, created=f">={since}")).json()
        got = [x for x in r.get("workflow_runs", []) if x["name"] in RUNS]
        runs += got
        if len(r.get("workflow_runs", [])) < 100:
            break
        page += 1
    ev = []
    for run in runs:
        if run.get("status", "completed") == "completed":      # one zip per finished run
            z = requests.get(f"https://api.github.com/repos/{REPO}/actions/runs/{run['id']}/logs", headers=h, timeout=60)
            if z.status_code != 200:
                MISSING.append(f"run {run['id']}: HTTP {z.status_code}")     # shown on top of the report
                continue
            with zipfile.ZipFile(io.BytesIO(z.content)) as f:
                names = [n for n in f.namelist() if "/" not in n] or f.namelist()
                ev += parse("\n".join(f.read(n).decode("utf-8", "replace") for n in names))
            continue
        # a run still going (the fast runner lasts until ~22:15 UTC, after the evening check): its finished parts
        r = requests.get(f"https://api.github.com/repos/{REPO}/actions/runs/{run['id']}/jobs", headers=h, timeout=30,
                         params=dict(per_page=100))
        if r.status_code != 200:
            MISSING.append(f"run {run['id']} jobs: HTTP {r.status_code}")
            continue
        for job in r.json().get("jobs", []):
            if job.get("status") == "completed":
                z = requests.get(f"https://api.github.com/repos/{REPO}/actions/jobs/{job['id']}/logs", headers=h, timeout=60)
                if z.status_code == 200:
                    ev += parse(z.content.decode("utf-8", "replace"))
                else:
                    MISSING.append(f"job {job['id']}: HTTP {z.status_code}")
    # a run's log holds the steps both as one file and per step: keep each event once
    seen, out = set(), []
    for e in ev:
        k = json.dumps(e, sort_keys=True)
        if k not in seen:
            seen.add(k)
            out.append(e)
    return sorted(out, key=lambda e: e["utc"])


def trades(ev):
    """Pair every open with the next close of the same broker + strategy."""
    rows, open_ = [], {}
    for e in ev:
        if e["kind"] == "open":
            open_.setdefault((e["broker"], e["strat"]), []).append(e)
        elif e["kind"] == "close":
            q = open_.get((e["broker"], e["strat"]))
            if q and e["strat"] in DAY_ONLY:   # an earlier day's open of a same-day strategy whose close never reached
                day = _ny(e["utc"])          # the logs (1 Dec): list it apart, don't pair every later close one off
                while q and _ny(q[0]["utc"]) < day:
                    o = q.pop(0)
                    rows.append(dict(opened=o["utc"], side=o["side"], entry=o["price"], broker=o["broker"], strat=o["strat"],
                                     closed="", how="no close logged", pts=np.nan, eur=np.nan))
            o = q.pop(0) if q else None
            rows.append(dict(opened=o["utc"] if o else "", side=o["side"] if o else np.nan, entry=o["price"] if o else np.nan,
                             broker=e["broker"], strat=e["strat"], closed=e["utc"], how=e["how"], pts=e["pts"], eur=e["eur"]))
    for q in open_.values():
        rows += [dict(opened=o["utc"], side=o["side"], entry=o["price"], broker=o["broker"], strat=o["strat"], closed="",
                      how="open", pts=np.nan, eur=np.nan) for o in q]
    t = pd.DataFrame(rows, columns=["opened", "side", "entry", "broker", "strat", "closed", "how", "pts", "eur"])
    t["date"] = [f"{pd.Timestamp(x or y, tz='UTC').tz_convert(NY):%Y-%m-%d}" for x, y in zip(t.opened, t.closed)]
    return t.sort_values(["date", "opened", "broker"]).reset_index(drop=True)


def bot_trades(root):
    """The bot's own closed trades: date, strat, n (order in the day), side, pts."""
    out = []
    def read(name):
        p = os.path.join(root, name)
        return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) else pd.DataFrame()
    d = read("paper_desk.csv")
    if len(d):
        d = d[d.why != "open"]
        out.append(pd.DataFrame(dict(date=d.date, strat=d.strat, side=np.where(d.side == "buy", 1, -1),
                                     pts=pd.to_numeric(d.pts) - 2.0)))
    for name, code in (("paper_momentum.csv", "P"), ("paper_obias.csv", "O"), ("paper_monday.csv", "M")):
        d = read(name)
        if len(d):
            d = d[pd.to_numeric(d.pct, errors="coerce").notna()]
            out.append(pd.DataFrame(dict(date=d.date, strat=code, side=np.where(d.side == "buy", 1, -1) if "side" in d else 1,
                                         pts=pd.to_numeric(d.pct) * pd.to_numeric(d.entry) / 100)))
    b = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["date", "strat", "side", "pts"])
    b["n"] = b.groupby(["date", "strat"]).cumcount()
    return b


def explained(root):
    p = os.path.join(root, "demo_explained.txt")
    if not os.path.exists(p):
        return set()
    rows = [[x.strip() for x in line.split(",", 3)] for line in open(p, encoding="utf-8")
            if line.strip() and not line.startswith("#")]
    BUGS.clear()
    BUGS.update(tuple(r[:3]) for r in rows if len(r) > 3 and r[3].startswith("bot bug"))
    return {tuple(r[:3]) for r in rows}


def _owner(text, labels):
    """The broker a problem line belongs to: its label ('IG demo:'), else its '[ig] ' prefix; None = every broker."""
    for x in labels:
        if x in text:
            return x.rstrip(":")
    if m := re.match(r"\[([\w-]+)\] ", text):
        return KEYS.get(m[1])
    return None


def _ny(utc):
    return f"{pd.Timestamp(utc, tz='UTC').tz_convert(NY):%Y-%m-%d}"


def check(t, bot, ev, ok_set=frozenset(), since=START):
    """Report text: per broker per week the matched trades and the verdict."""
    t = t[(t.date >= since) & (t.strat.isin(list(CODES.values())))].copy()
    t["n"] = t.groupby(["broker", "date", "strat"]).cumcount()
    bot = bot[(bot.date >= since) & ~(bot.date >= bot.strat.map(PAPER_FROM).fillna("9999"))]
    last_bot = bot.date.max() if len(bot) else since
    lines = [f"Demo brokers vs the bot, from {since} (trade gap {TRADE_GAP:.0f} pts, week gap {WEEK_GAP:.0f} pts)", ""]
    days_all = sorted({d for d in bot.date} | {d for d in t.date})
    for broker in sorted(t.broker.unique()):
        tb = t[t.broker == broker]
        first = tb.date.min()                       # a broker is judged from its first trade on
        m = tb.merge(bot[bot.date >= first], on=["date", "strat", "n"], how="outer", suffixes=("", "_bot"))
        m = m[(m.date <= last_bot) | m.how.notna()]
        m["week"] = [f"{(pd.Timestamp(d) - pd.Timedelta(days=pd.Timestamp(d).weekday())):%Y-%m-%d}" for d in m.date]
        rep = [e for e in ev if e["kind"] == "day" and e["broker"] == broker]
        rep_days = {f"{pd.Timestamp(e['utc'], tz='UTC').tz_convert(NY):%Y-%m-%d}" for e in rep}
        labels = ("IG demo:", "Capital.com demo:", "Capital.com REAL:", "FTMO")
        bad = [e for e in ev if e["kind"] == "bad" and _owner(e["text"], labels) in (broker, None)
               and (_ny(e["utc"]), broker, "-") not in ok_set]     # '-' in demo_explained.txt: that day's problem lines
        skips = {(_ny(e["utc"]), e["broker"], e["strat"]) for e in ev if e["kind"] == "skip"}
        lines.append(f"=== {broker}")
        for wk, g in m.groupby("week"):
            why = []
            rows = []
            for r in g.sort_values(["date", "strat", "n"]).itertuples():
                tag = ""
                if pd.isna(r.pts_bot) and r.how == r.how:
                    k = (r.date, broker, r.strat)
                    tag = "gap explained" if k in ok_set and k not in BUGS else "EXTRA (bot made no such trade)"
                elif r.how != r.how:
                    tag = ("skipped: price already past target / stop" if (r.date, broker, r.strat) in skips
                           else "gap explained" if (r.date, broker, r.strat) in ok_set
                           else "MISSED (bot traded, broker did not)")
                elif r.how == "no close logged":
                    tag = "gap explained" if (r.date, broker, r.strat) in ok_set else "NO CLOSE in the logs"
                elif r.how == "open":
                    tag = ("still open" if not (r.pts_bot == r.pts_bot and r.date < last_bot)
                           else "gap explained" if (r.date, broker, r.strat) in ok_set
                           else "OPEN on the broker, bot closed it")
                elif abs(r.pts - r.pts_bot) > TRADE_GAP:
                    tag = ("gap explained" if (r.date, broker, r.strat) in ok_set
                           else f"GAP {r.pts - r.pts_bot:+.0f} pts (explain or bug)")
                if tag and not tag.startswith(("still", "gap explained", "skipped")):
                    why.append(tag.split(" ")[0].replace("OPEN", "LEFT OPEN"))
                rows.append(f"  {r.date} {r.strat}  broker {r.pts:+7.1f}  bot {r.pts_bot:+7.1f}  {tag}".replace("nan", "  -  "))
            done = g[g.how.notna() & ~g.how.isin(["open", "no close logged"]) & g.pts_bot.notna()]
            keep = np.array([(d, broker, k) not in ok_set for d, k in zip(done.date, done.strat)], dtype=bool)
            done = done[keep]   # explained: out of the week gap (a bool array: an empty list would pick columns)
            diff = (done.pts - done.pts_bot).sum()
            if abs(diff) > WEEK_GAP:
                why.append(f"week gap {diff:+.0f}")
            wdays = [d for d in days_all if first <= d and wk <= d < f"{pd.Timestamp(wk) + pd.Timedelta(days=5):%Y-%m-%d}" and d <= last_bot]
            no_rep = [d for d in wdays if d not in rep_days]
            if no_rep:
                why.append(f"no daily report {','.join(no_rep)}")
            wbad = [e for e in bad if wk <= f"{pd.Timestamp(e['utc'], tz='UTC').tz_convert(NY):%Y-%m-%d}" <
                    f"{pd.Timestamp(wk) + pd.Timedelta(days=7):%Y-%m-%d}"]
            if wbad:
                why.append(f"{len(wbad)} problem lines")
            verdict = "CLEAN" if not why else "NOT CLEAN: " + "; ".join(dict.fromkeys(why))
            lines.append(f"week of {wk}: broker {g.pts.sum():+.0f} pts, bot {g.pts_bot.sum():+.0f} pts, "
                         f"difference {diff:+.0f} -> {verdict}")
            lines += rows
        lines.append("")
    yen = [e for e in ev if e["kind"] == "yen"]
    if yen:
        lines.append("Yen week closes (not judged):")
        lines += [f"  {e['utc'][:10]} {e['broker']}: {e['text']}" for e in yen]
    bad = [e for e in ev if e["kind"] == "bad"]
    if bad:
        lines += ["", "Problem lines in the runs:"] + [f"  {e['utc']} {e['text']}" for e in bad[-30:]]
    return "\n".join(lines)


def main():
    from desk.plan import ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--since", default=None, help="fetch runs from this date (default: 10 days back)")
    ap.add_argument("--from", dest="start", default=START, help="judge weeks from this date")
    a = ap.parse_args()
    tp, evp = os.path.join(ROOT, "demo_trades.csv"), os.path.join(ROOT, "demo_events.json")
    ev = json.load(open(evp)) if os.path.exists(evp) else []
    if a.fetch:
        since = a.since or f"{pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=10):%Y-%m-%d}"
        new = fetch(since, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"))
        ev = sorted([e for e in ev if e["utc"] < since] + new, key=lambda e: e["utc"])
        json.dump(ev, open(evp, "w"), indent=0)
    t = trades(ev)
    t.to_csv(tp, index=False)
    txt = check(t, bot_trades(ROOT), ev, explained(ROOT), a.start)
    if MISSING:
        txt = (f"WARNING: {len(MISSING)} run logs could not be read, this report can show trades as missed: "
               + "; ".join(MISSING[:5]) + "\n\n" + txt)
    open(os.path.join(ROOT, "demo_check.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

"""NBA quarters and halves: DraftKings and FanDuel against Pinnacle. A probe (scan of 2026-12-25).

What was found (pipeline/market_scan_study.py --study lock; 452 games 2026-10-20 to 12-24, every price change): at the
last build before a game, a DraftKings or FanDuel first-quarter, second-quarter or first-half price worth 2%+ against
Pinnacle's no-vig chance on the SAME line, the best one a game: 101-78, +13.7% (+-7.6), worth +2.5% (+-0.4) at Pinnacle's
close, 79% still +EV there. First half of the season +2% (101), second +29% (78). Pinnacle is the book to trust here:
when they disagree the result goes with Pinnacle (weight on DraftKings' disagreement -0.13 +-0.66, FanDuel's -0.45
+-0.55). The same rule on full games made nothing (59 bets, -2.8%, +0.1% at the close), nor on NFL, hockey or college
quarters, halves and periods: this is the one market of about a dozen that passed, so some of the return is luck. The
close says 2 to 3% is the honest size of it.

Why it could be real: the books copy the full-game line closely and look after the quarters less.

The rule: at each game's last build (nba/build.py props_lock), every two-way line in the three periods (moneyline,
spread, total, team totals, alternates included) at Pinnacle and at least one of the two books; Pinnacle's chance is its
price with half the margin off each side; the best EV of EV_MIN or more is one bet, RISK units, in its own ledger, off
the picks record. It pauses itself when the bets stop beating the close (PAUSE_N graded, average EV there at or below 0).

Prices: PropLine, one call a period a game (`period=`). Closes: Pinnacle's own history from OddsPapi once the game ends
(nba/odds.py keeps the period markets in data/nba/odds/periods/).
"""
import json
from datetime import datetime, timedelta
from statistics import NormalDist
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from board.ledger import append, read
from config import LEDGER, ROOT
from nba import espn
from nba.ledger import units_for

ET = ZoneInfo("America/New_York")
PICKS, RESULTS = LEDGER / "nba_quarters.jsonl", LEDGER / "nba_quarters_results.jsonl"
REPLAY = ROOT / "reports" / "nba_quarters_replay.json"
PERIODS = {"q1": ("p1", "1st quarter"), "q2": ("p2", "2nd quarter"), "h1": ("p1+p2", "1st half")}   # PropLine's name -> (OddsPapi's, ours)
SHOP = ("draftkings", "fanduel")
RISK, EV_MIN, EV_MAX, MAX_DEC = 0.25, 0.02, 0.15, 6.0      # beyond EV_MAX a price is a mistake in the feed more often than at the book
OVER = (0.97, 1.25)                                        # both sides' implied chances: a real two-way market
PAUSE_N = 40
SD = {"spreads": 12.5, "totals": 19.0, "team": 13.0}       # points, full game: moves Pinnacle's close to a line it no longer hangs
FRAC = {"q1": 0.25, "q2": 0.25, "h1": 0.5}


def _dec(american: float) -> float:
    return 1 + american / 100 if american > 0 else 1 + 100 / -american


def parse(o: dict, period: str) -> list[dict]:
    """One PropLine answer -> two-way prices: period, market, line (spreads: the home team's), side (home/away or
    over/under), book, dec, main, seen."""
    home, away = o["home_team"], o["away_team"]
    nick = {"home": home.split()[-1], "away": away.split()[-1]}

    def team(name) -> str | None:
        for s, full in (("home", home), ("away", away)):
            if name == full or (name or "").split(" ")[-1:] == [nick[s]]:
                return s
        return None

    out = {}
    for b in o.get("bookmakers") or []:
        if b.get("key") not in ("pinnacle", *SHOP):
            continue
        for m in b.get("markets") or []:
            if m.get("suspended_at") or m.get("period") != period:
                continue
            key, who = m.get("key"), team(m.get("team")) if m.get("team") else None
            if key not in ("h2h", "spreads", "totals") or (m.get("team") and (who is None or key != "totals")):
                continue
            for x in m.get("outcomes") or []:
                if x.get("price") is None or (x.get("last_seen_at") and m.get("last_update") and x["last_seen_at"] < m["last_update"]):
                    continue
                if key == "totals":
                    side, line = {"Over": "over", "Under": "under"}.get(x.get("name")), x.get("point")
                else:
                    side, line = team(x.get("name")), 0.0 if key == "h2h" else x.get("point")
                if side is None or line is None:
                    continue
                mk = {"h2h": "moneyline"}.get(key, key) if who is None else f"team_{who}"
                k = (mk, -float(line) if key == "spreads" and side == "away" else float(line), side, b["key"])
                r = {"period": period, "market": mk, "line": k[1] + 0.0, "side": side, "book": b["key"], "dec": _dec(float(x["price"])),
                     "main": m.get("line_type") == "main", "seen": m.get("last_update")}
                if k not in out or (r["main"] and not out[k]["main"]):
                    out[k] = r
    return list(out.values())


OTHER = {"home": "away", "away": "home", "over": "under", "under": "over"}


def priced(rows: list[dict]) -> list[dict]:
    """Every DraftKings and FanDuel price with Pinnacle's no-vig chance on the same line, best EV first."""
    by = {(r["period"], r["market"], r["line"], r["side"], r["book"]): r for r in rows}

    def pair(r: dict, book: str) -> tuple[dict, float] | None:
        a, b = (by.get((r["period"], r["market"], r["line"], s, book)) for s in (r["side"], OTHER[r["side"]]))
        if a is None or b is None:
            return None
        tot = 1 / a["dec"] + 1 / b["dec"]
        return (a, tot) if OVER[0] < tot < OVER[1] else None

    out = []
    for r in rows:
        if r["book"] not in SHOP or r["dec"] >= MAX_DEC or pair(r, r["book"]) is None:
            continue
        pin = pair(r, "pinnacle")
        if pin:
            p = 1 / pin[0]["dec"] - (pin[1] - 1) / 2
            out.append({**r, "p_win": p, "ev": p * r["dec"] - 1, "pin_seen": pin[0]["seen"]})
    return sorted(out, key=lambda r: -r["ev"])


def fetch(event_id: str) -> list[dict] | None:
    """The three periods' prices for one game (three PropLine calls); None when any call failed."""
    from pipeline import propline
    rows = []
    for period in PERIODS:
        o = propline.get(f"sports/basketball_nba/events/{event_id}/odds", {"markets": "h2h,spreads,totals", "period": period, "bookmakers": propline.BOOKS})
        if not isinstance(o, dict) or "error" in o:
            return None
        rows += parse(o, period)
    return rows


def label(r: dict, home: str, away: str) -> str:
    per, ln = PERIODS[r["period"]][1], f"{r['line']:g}"
    if r["market"] == "moneyline":
        return f"{home if r['side'] == 'home' else away} to win the {per}"
    if r["market"] == "spreads":
        x = r["line"] if r["side"] == "home" else -r["line"]
        return f"{home if r['side'] == 'home' else away} {'PK' if x == 0 else f'{x:+g}'} {per}"
    who = {"team_home": home + " ", "team_away": away + " "}.get(r["market"], "")
    return f"{who}{per} {r['side']} {ln}"


def outcome(r: dict, q: dict) -> str | None:
    """W, L or P from the quarter scores {"home": [...], "away": [...]}."""
    n = {"q1": slice(0, 1), "q2": slice(1, 2), "h1": slice(0, 2)}[r["period"]]
    if len(q["home"]) < 4 or len(q["away"]) < 4:
        return None
    h, a = sum(q["home"][n]), sum(q["away"][n])
    d = {"moneyline": h - a, "spreads": h - a + r["line"], "totals": h + a - r["line"], "team_home": h - r["line"], "team_away": a - r["line"]}[r["market"]]
    if d == 0:
        return "P"
    return "W" if (d > 0) == (r["side"] in ("home", "over")) else "L"


MK = {"moneyline": "moneyline", "spreads": "spreads", "totals": "totals", "team_home": "teamtotals-team1", "team_away": "teamtotals-team2"}


def close_chance(r: dict, H: pl.DataFrame, tip: datetime) -> float | None:
    """Pinnacle's no-vig chance for the bet's side at its last two-way price before the tip (H: nba/odds.py periods rows):
    on the same line, else its closest-to-even number moved to the line on a normal curve."""
    per = PERIODS[r["period"]][0]
    x = H.filter((pl.col("book") == "pinnacle") & (pl.col("market") == f"{per}|{MK[r['market']]}") & (pl.col("ts") <= tip - timedelta(minutes=1)))
    if not x.height:
        return None
    first = r["side"] in ("home", "over")
    for back in (1, 6, 15):      # it often pulls a period market minutes before the tip
        last = (x.filter(pl.col("ts") <= tip - timedelta(minutes=back)).sort(["ts", "active", "price"], descending=[False, True, False], maintain_order=True)
                .group_by("handicap", "outcome").agg(pl.col("price").last(), pl.col("active").last()).filter(pl.col("active")))
        p1 = {}
        for ln in last["handicap"].unique().to_list():
            o = dict(last.filter(pl.col("handicap") == ln).select("outcome", "price").iter_rows())
            a, b = o.get("1", o.get("Over")), o.get("2", o.get("Under"))
            if a and b and OVER[0] < 1 / a + 1 / b < OVER[1]:
                p1[ln] = 1 / a - (1 / a + 1 / b - 1) / 2
        if not p1:
            continue
        if r["line"] in p1:
            p = p1[r["line"]]
        elif r["market"] == "moneyline":
            continue
        else:
            l0 = min(p1, key=lambda z: abs(p1[z] - 0.5))
            sd = SD.get(r["market"], SD["team"]) * FRAC[r["period"]] ** 0.5
            step = (r["line"] - l0) if r["market"] == "spreads" else (l0 - r["line"])
            p = NormalDist().cdf(NormalDist().inv_cdf(min(max(p1[l0], 0.01), 0.99)) + step / sd)
        return p if first else 1 - p
    return None


def tally(rows: list[dict]) -> dict:
    d = [r for r in rows if r.get("result") in ("W", "L")]
    st, u = sum(r["risk"] for r in d), sum(r["units"] for r in d)
    c = [r["ev_close"] for r in rows if r.get("ev_close") is not None]
    return {"n": len(d), "w": sum(r["result"] == "W" for r in d), "l": sum(r["result"] == "L" for r in d), "p": sum(r.get("result") == "P" for r in rows),
            "units": round(u, 2), "staked": round(st, 2), "roi": round(u / st, 4) if st else None, "ev_close": round(float(np.mean(c)), 4) if c else None, "ev_close_n": len(c)}


def run(day_games: list[dict], due: list[int], tips: dict, fmap: dict, finals: dict, now: datetime, dry_run: bool, offline: bool) -> dict:
    """Lock what is due, grade what is finished; returns the board's block."""
    from nba.odds import PERIOD_DIR, team_abbr
    rows, res = read(PICKS), {r["id"]: r for r in read(RESULTS)}
    live = [{**r, **{k: v for k, v in res.get(r["id"], {}).items() if k != "at"}} for r in rows if r["kind"] == "quarter"]
    t = tally(live)
    paused = t["ev_close_n"] >= PAUSE_N and t["ev_close"] <= 0
    seen, new = {r["game_id"] for r in rows}, []
    todo = [g for g in day_games if g["game_id"] in due and g["game_id"] not in seen]
    if todo and not paused and not offline:
        from pipeline import propline
        names = team_abbr()
        nicks = {n.split()[-1]: a for n, a in names.items()}
        ab = lambda n: names.get(n) or nicks.get((n or "").split(" ")[-1])      # noqa: E731
        ev = propline.get("sports/basketball_nba/events", cache_name="events_nba.json", ttl_s=600)
        for g in todo:
            e = next((e for e in ev if isinstance(e, dict) and ab(e.get("home_team")) == g["home"] and ab(e.get("away_team")) == g["away"]
                      and abs((datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) - g["tip"]).total_seconds()) < 86400), None) if isinstance(ev, list) else None
            got = fetch(e["id"]) if e else None
            if not got:
                print(f"quarters: no prices for {g['away']} at {g['home']}")
                continue
            P = priced(got)
            best = next((r for r in P if EV_MIN <= r["ev"] <= EV_MAX), None)
            base = {"game_id": g["game_id"], "day": g["day"].isoformat(), "home": g["home"], "away": g["away"], "lines": len(P)}
            if best is None:
                new.append({"kind": "none", "id": f"{g['game_id']}:quarters", **base, "at": now.isoformat()})
                continue
            new.append({"kind": "quarter", "id": f"{g['game_id']}:quarters", **base, **{k: best[k] for k in ("period", "market", "line", "side", "book", "main", "pin_seen")},
                        "label": label(best, g["home"], g["away"]), "dec": round(best["dec"], 4), "p_win": round(best["p_win"], 4), "ev": round(best["ev"], 4),
                        "risk": RISK, "locked_at": now.isoformat()})
        print(f"quarters: {'would lock' if dry_run else 'locked'} {sum(r['kind'] == 'quarter' for r in new)} of {len(todo)} games, lines compared {sum(r['lines'] for r in new)}")
    fresh = []
    for r in live:
        if r["id"] in res or r["game_id"] not in finals or offline:
            continue
        try:
            out = outcome(r, espn.quarters(r["game_id"]))
        except (RuntimeError, KeyError, ValueError) as e:
            print(f"quarters: no quarter scores for {r['game_id']}: {type(e).__name__}")
            continue
        if out is None:
            continue
        f = PERIOD_DIR / f"{fmap.get(r['game_id'])}.parquet"
        pc = close_chance(r, pl.read_parquet(f), tips[r["game_id"]]) if f.exists() and r["game_id"] in tips else None
        fresh.append({"id": r["id"], "result": out, "units": round(units_for(out, r["dec"], r["risk"]), 4),
                      "ev_close": round(pc * r["dec"] - 1, 4) if pc is not None else None, "at": now.isoformat()})
    if not dry_run:
        append(PICKS, new)
        append(RESULTS, fresh)
    res |= {r["id"]: r for r in fresh}
    live = [{**r, **{k: v for k, v in res.get(r["id"], {}).items() if k != "at"}} for r in rows + new if r["kind"] == "quarter"]
    if fresh:
        print(f"quarters: graded {len(fresh)}; live {tally(live)}")
    today = now.astimezone(ET).date().isoformat()
    replay = json.loads(REPLAY.read_text(encoding="utf-8")) if REPLAY.exists() else None
    return {"risk": RISK, "ev_min": EV_MIN, "paused": paused, "record": tally(live), "replay": replay, "since": min((r["day"] for r in live), default=None),
            "today": [r for r in live if r["day"] == today], "checked": sum(r["day"] == today for r in rows + new),
            "past": sorted((r for r in live if r["day"] < today), key=lambda r: r["day"], reverse=True)[:80]}


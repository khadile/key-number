"""Build the NBA side of the board, every day (user, 2026-10-20).

    python -m nba.build                # refresh, grade, lock what is due, write board/nba_data.json, render the page
    python -m nba.build --offline      # no downloads: rebuild from what is on disk
    python -m nba.build --dry-run      # compute everything, write nothing to the ledgers
    python -m nba.build --lock-now     # an update run early: lock now what today's later builds would lock

Two builds a day (nba/slot.py runs the scheduled ones):

- Morning, 10:30am ET on: grades last night from ESPN's box scores, locks the day's game lines with their
  Picks of the Day and parlays, and locks props for games that tip before 6:30pm ET.
- Evening, 5:30pm ET on (after the league's 5pm injury report): locks the rest of the day's props, then the
  day's props Picks of the Day and parlays.

Game lines lock in the morning because a market-anchored pick has no edge but the price, and the morning's
DraftKings and FanDuel numbers have had the least sharp money through them; props wait for the injury report,
because who plays moves them most. Both are judgment calls, replayed at the first checkup: the archive keeps every
price, so morning against evening locks can be compared on the same games.
"""
import argparse
import json
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from board.ledger import append, read
from board.market import BOOK_NAMES, american, build_parlays, kelly
from config import PARLAY_RISK, REPORTS, ROOT
from model import betlist as BL
from model.staking import flat_risk, kelly_units
from nba import espn, ledger
from nba import props as NP
from nba.data import CURRENT, load
from nba import longshots as LS
from nba import shade as SH
from nba.ladders import best_ladder, ladder_legs
from nba.lines import GamePricer, fit as fit_lines
from pipeline import action_network as AN
from nba.odds import NbaLines, fixture_index, load_milestones, load_props, main_lines, player_map, rungs_at

ET = ZoneInfo("America/New_York")
SEASON = CURRENT
OUT = ROOT / "board" / "nba_data.json"
MORNING, EVENING, LATE_TIP = time(10, 30), time(17, 30), time(18, 30)
BOOKS = ["pinnacle", "draftkings", "fanduel"]
SHOP = ["draftkings", "fanduel"]
B2B_MARGIN = -2.2      # points of home margin per back-to-back (home minus away), 2020-21 to 2025-26
# How far the props level moves from the market's toward the model's (log rate). 0 until 2026-11-10. The 2026-11-11
# checkup measured it on 10,200 tracked props at the lock: result on the US books' chance plus log(model / market)
# gave the model's disagreement a weight of +0.38 +- 0.17 (z 2.3; positive in 7 of 8 markets), about a tenth of the
# way, and the 2022-24 replay at the open found 15%. Half the measured size, as for every measured nudge.
PROPS_K = 0.05
# NBA props picks before this day were priced against Pinnacle (nba/props.py REF_W): their EV at the close is not
# comparable, so the props bet list judges only picks from this day on (it starts empty and earns its cells).
PROPS_REF_FROM = "2026-11-11"
# NBA props are benched from 2026-12-12 (scan 2026-12-25): with the pick's chance moved halfway to the bet book's own
# price (SELF_W) no prop has reached 0% EV in 12 nights (best -0.9%), and nothing else tested this season beats the
# price: DraftKings/FanDuel against the other books' no-vig on the same line at 2%+, evening 742 bets -0.5% +- 3.9,
# morning 336 +2.4% +- 5.8; the model's own side at the best price -1% to -12% in every band (41,872 graded props).
# The pricing still runs (cards, leans, the over shift), and a pick comes back on its own if a price clears the bar.
PROPS_BENCHED_FROM = "2026-12-12"
POTD_N = 5
# the bet list (model/betlist.py, user 2026-10-26): what lately has been worth staking; ten-day half-life
LINES_BOARD, PROPS_BOARD = BL.Board(half_life=10, cap=4), BL.Board(half_life=10, cap=6)
PARLAY_POOL = 16
# A prop is a pick at 1% expected value or more. Below that the edge is inside the error of the no-vig estimate
# (splitting the vig evenly or by the odds moves a -110 side's chance by more): opening night had picks at +0.03%.
PROP_EV_MIN = 0.01
PROP_STAKE_MIN = 0.02   # under it a prop is a lean (user, 2026-10-28: 85 graded 1-2% picks +0.2% at the close, 2-4% +2.6%)


def _f(x, nd=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def _tip(dt: datetime) -> dict:
    et = dt.astimezone(ET)
    return {"iso": dt.isoformat(), "day": et.strftime("%A, %B ") + str(et.day),
            "time": et.strftime("%I:%M %p").lstrip("0") + " ET", "short": et.strftime("%a ") + et.strftime("%I:%M %p").lstrip("0")}


# ---------------------------------------------------------------- schedule and lock times

def schedule(season: int = SEASON) -> pl.DataFrame:
    s = load("schedule").filter((pl.col("season") == season) & pl.col("season_type").is_in([2, 3, 5]))
    s = s.select(pl.col("game_id").cast(pl.Int64), pl.col("game_date_time").dt.convert_time_zone("UTC").alias("tip"),
                 pl.col("home_abbreviation").alias("home"), pl.col("away_abbreviation").alias("away"),
                 pl.col("neutral_site").fill_null(False).alias("neutral"))
    return s.with_columns(day=pl.col("tip").dt.convert_time_zone("America/New_York").dt.date()).sort("tip", "game_id")


def _at(day: date, t: time) -> datetime:
    return datetime.combine(day, t, ET).astimezone(timezone.utc)


def lines_lock(tip: datetime) -> datetime:
    """Game lines lock at the morning build of the game's day (or half an hour before an earlier tip)."""
    return min(_at(tip.astimezone(ET).date(), MORNING), tip - timedelta(minutes=30))


def props_lock(tip: datetime) -> datetime:
    """Props lock at the evening build (after the 5pm injury report) for games tipping 6:30pm ET or later, and at
    the morning build for earlier games."""
    et = tip.astimezone(ET)
    t = _at(et.date(), EVENING if et.time() >= LATE_TIP else MORNING)
    return min(t, tip - timedelta(minutes=30))


def _due(lock: datetime, tip: datetime, now: datetime, lock_now: bool) -> bool:
    if lock_now and lock.astimezone(ET).date() == now.astimezone(ET).date():
        lock = min(lock, now)
    return lock <= now < tip


# ---------------------------------------------------------------- box scores: grading and this season's minutes

def fetch_boxes(sched: pl.DataFrame, now: datetime) -> int:
    """Save ESPN's box score for every game of the season that should be over and is not saved yet."""
    n = 0
    for r in sched.filter(pl.col("tip") < now - timedelta(hours=2, minutes=30)).iter_rows(named=True):
        p = NP.box_path(r["game_id"])
        if p.exists():
            continue
        try:
            b = espn.box(r["game_id"])
        except RuntimeError as e:
            print("box score unavailable:", r["game_id"], e)
            continue
        if b:
            b["date"] = r["day"].isoformat()
            p.write_text(json.dumps(b), encoding="utf-8")
            n += 1
    return n


def finals_and_stats() -> tuple[dict[int, tuple[int, int]], dict[tuple[int, int], dict]]:
    finals, stats = {}, {}
    for p in NP.BOX_DIR.glob("*.json"):
        b = json.loads(p.read_text(encoding="utf-8"))
        finals[b["game_id"]] = (b["home_score"], b["away_score"])
        for r in b["players"]:
            if r["played"]:
                s = {k: r[k] or 0.0 for k in NP.STATS}
                s.update({c: sum(s[x] for x in parts) for c, parts in NP.COMBOS.items()})
                stats[(b["game_id"], r["athlete_id"])] = s
    return finals, stats


# ---------------------------------------------------------------- the game model (shown, and the side of a lean)

def game_models(games: list[dict], today: date, roster: pl.DataFrame, out_ids: set[int], prof: pl.DataFrame,
                sched: pl.DataFrame) -> dict[int, dict]:
    """The game model (nba/strength.py, rebuilt 2026-11-12): team ratings, the players available tonight valued from
    their box scores, rest, and for totals the league's recent scoring level."""
    from nba import strength as ST
    return ST.live(games, today, roster, out_ids, sched, SEASON)


# How much of the model the price takes, learned from THIS season (user, 2026-11-12: "play for shorter term edges").
# Results are too noisy to learn from in weeks (a spread misses by 12 points); line moves are not. For each game
# locked with the rebuilt model, the build compares where the model stood against Pinnacle's fair number at the
# morning lock with where Pinnacle closed: k = how far the line moved toward the model, newer games counting more
# (half-life K_HALF days), pulled toward zero by a prior worth K_PRIOR games, kept within 0..K_MAX. The fair
# number is then Pinnacle's plus k of the way to the model. It starts at zero and has to be earned; if lines stop
# moving the model's way it decays back. EV at the close stays against Pinnacle's own close, so k never grades itself.
MODEL_V = 2
K_HALF, K_PRIOR, K_MAX = 14.0, 60, 0.3
K_VAR = {"spread": 5.8, "total": 17.6}     # the model-market gap's variance (backtest), to size the prior


def learn_k(picks: list[dict], results: list[dict], today: date) -> dict:
    res = {r["id"]: r for r in results}
    out = {}
    for market, mk, fk, ck in (("spread", "model_margin", "mkt_margin", "close_margin"), ("total", "model_total", "mkt_total", "close_total")):
        num = den = 0.0
        n = toward = moved = 0
        for p in picks:
            r = res.get(p.get("id"))
            if (p.get("kind") != "pick" or p.get("market") != market or p.get("model_v") != MODEL_V or not r
                    or r.get(ck) is None or p.get(mk) is None or p.get(fk) is None):
                continue
            w = 0.5 ** ((today - date.fromisoformat(p["day"])).days / K_HALF)
            gap, move = p[mk] - p[fk], r[ck] - p[fk]
            num, den, n = num + w * gap * move, den + w * gap * gap, n + 1
            if abs(move) >= 0.25 and gap:
                moved, toward = moved + 1, toward + int((move > 0) == (gap > 0))
        k = num / (den + K_PRIOR * K_VAR[market])
        out[market] = {"k": round(float(min(K_MAX, max(0.0, k))), 3), "raw": round(num / den, 3) if den else None,
                       "games": n, "moved": moved, "toward": toward}
    return out


def blend(fair: dict, model: dict | None, k: dict) -> dict:
    """The fair numbers with the model's share: Pinnacle's plus k of the way to the model. The market's own
    numbers are kept (mkt_margin, mkt_total): they are what k is learned against."""
    out = dict(fair)
    for name, key, market in (("margin", "margin", "spread"), ("total", "total", "total")):
        if name in fair:
            out[f"mkt_{name}"] = fair[name]
            if model and model.get(key) is not None:
                out[name] = fair[name] + k[market]["k"] * (model[key] - fair[name])
    return out


# ---------------------------------------------------------------- picks

def game_picks(g: dict, books: dict, fair: dict, model: dict | None, pricer: GamePricer, now: datetime) -> list[dict]:
    pk = pricer.picks(books, fair, g["home"], g["away"], (model or {}).get("margin"), (model or {}).get("total"))
    out = []
    for market, p in pk.items():
        out.append({**p, "kind": "pick", "id": f"{g['game_id']}:{market}", "game_id": g["game_id"], "day": g["day"].isoformat(),
                    "home": g["home"], "away": g["away"], "book_name": BOOK_NAMES.get(p["book"], p["book"]),
                    "p_win": round(p["p_win"], 4), "p_push": round(p["p_push"], 4), "ev": round(p["ev"], 4), "dec": round(p["dec"], 4),
                    "fair_margin": _f(fair.get("margin")), "fair_total": _f(fair.get("total")), "fair_p_home": _f(fair.get("p_home"), 4),
                    "mkt_margin": _f(fair.get("mkt_margin", fair.get("margin"))), "mkt_total": _f(fair.get("mkt_total", fair.get("total"))),
                    "model_v": MODEL_V if model else None,
                    "market_spread": (books.get("pinnacle") or {}).get("spread"), "market_total": (books.get("pinnacle") or {}).get("total"),
                    "model_margin": _f((model or {}).get("margin")), "model_total": _f((model or {}).get("total")),
                    "locked_at": now.isoformat(), "risk": flat_risk(p["ev"]), "kelly_u": kelly_units(p["p_win"], p["dec"], p["p_push"])})
    return out


def _books(L: pl.DataFrame) -> dict[tuple[int, int, str], dict]:
    out: dict = {}
    for r in L.iter_rows(named=True):
        out.setdefault((r["game_id"], r["gsis_id"], r["market"]), {})[r["book"]] = {
            "line": r["line"], "over": r["over"], "under": r["under"], "p_over": r["p_over"]}
    return out


def mixes_of(x: pl.DataFrame) -> dict[tuple[int, int, str], NP.Mix]:
    return {(r["game_id"], r["athlete_id"], m): NP.Mix.of(r, m) for r in x.iter_rows(named=True) for m in NP.MARKETS}


def prop_picks(x: pl.DataFrame, mixes: dict, books: dict, pricer: NP.PropPricerNba, day: date, now: datetime) -> list[dict]:
    """One prop per tracked player at DraftKings or FanDuel: his best real price edge by Kelly (beats Pinnacle's raw
    price by PROP_EV_MIN), else his best pick through the over correction (user, 2026-10-28: the correction had
    lifted every assists under alike, so it took players' slots from real price edges). Under PROP_STAKE_MIN it
    is a lean: shown, no stake, counted at 1u in the record."""
    out = []
    for r in x.iter_rows(named=True):
        cands = []
        for m in NP.MARKETS:
            key = (r["game_id"], r["athlete_id"], m)
            if key not in mixes or key not in books:
                continue
            pk = pricer.price(mixes[key], books[key], m)
            if not pk or pk["ev"] < PROP_EV_MIN:
                continue
            # the same pick on Pinnacle's raw price (no over correction): a real price gap, or only the correction
            lam_r, _ = pricer.anchor(mixes[key], books[key], None)
            ev_r = None
            if lam_r is not None:
                o, pu, u = mixes[key].probs(pk["line"], lam_r)
                pw = o if pk["side"] == "over" else u
                ev_r = pw * (pk["dec"] - 1) - (1 - pw - pu)
            cands.append({**pk, "market": m, "ev_r": ev_r})
        if not cands:
            continue
        price = [c for c in cands if c["ev_r"] is not None and c["ev_r"] >= PROP_EV_MIN]
        best = max(price or cands, key=kelly)
        ev_raw, staked = best["ev_r"], best["ev"] >= PROP_STAKE_MIN
        side = "Over" if best["side"] == "over" else "Under"
        out.append({
            "kind": "prop", "id": f"{r['game_id']}:{r['athlete_id']}:{best['market']}", "game_id": r["game_id"],
            "day": day.isoformat(), "athlete_id": r["athlete_id"], "name": r["name"], "team": r["team"], "opp": r["opp"],
            "role": r["role"], "status": r["status"], "market": best["market"], "side": best["side"], "line": best["line"],
            "label": f"{r['name']} {side} {best['line']:g} {NP.MARKET_LABEL[best['market']].lower()}",
            "book": best["book"], "book_name": BOOK_NAMES[best["book"]], "dec": round(best["dec"], 4), "american": american(best["dec"]),
            "p_win": round(best["p_win"], 4), "p_push": round(best["p_push"], 4), "ev": round(best["ev"], 4),
            "ev_raw": None if ev_raw is None else round(ev_raw, 4),
            "edge": None if ev_raw is None else ("price" if ev_raw >= PROP_EV_MIN else "correction"),
            "model_median": round(best["model_median"], 1), "market_median": round(best["market_median"], 1),
            "fair_median": round(best["fair_median"], 1), "anchor": best["anchor"], "exp_min": round(r["exp_min"], 1),
            "locked_at": now.isoformat(), "risk": 1.0 if staked else 0.0,
            "kelly_u": kelly_units(best["p_win"], best["dec"], best["p_push"]) if staked else 0.0,
            # the model as it priced the pick, so its closing chance can be worked out at grading
            "mix": {"exp_min": round(r["exp_min"], 3), "sd_min": round(r["sd_min"], 3),
                    **mixes[(r["game_id"], r["athlete_id"], best["market"])].params()}, "lam": round(best["lam"], 4)})
    return out


def potd(picks: list[dict], n: int = POTD_N) -> list[str]:
    # Price-gap picks first; a correction-only pick takes a slot only for a game with no price pick
    # (user, 2026-10-27: past props POTD price 10-5, correction 1-1). Game lines carry no "edge".
    seen, top = set(), []
    for p in sorted((p for p in picks if p["ev"] > 0 and p.get("risk", 1.0) > 0), key=lambda p: (p.get("edge") == "correction", -kelly(p))):
        if p["game_id"] in seen:
            continue
        seen.add(p["game_id"])
        top.append(p["id"])
        if len(top) == n:
            break
    return top


def bet_cat(p: dict) -> str:
    """A pick's bet-list category: the stat and side for props (combos pooled), favorite or underdog for spreads and
    moneylines, over or under for totals."""
    if p.get("kind") == "prop":   # a correction-only pick is its own category (user, 2026-10-27)
        return ("combo" if p["market"] in NP.COMBOS else p["market"]) + " " + p["side"] + (" (correction)" if p.get("edge") == "correction" else "")
    if p["market"] == "total":
        return f"total {p['side']}"
    fav = p["line"] < 0 if p["market"] == "spread" else p["dec"] < 2.0
    return f"{p['market']} {'fav' if fav else 'dog'}"


def bet_list(rows: list[dict], results: list[dict], pool: list[dict], board: BL.Board, day: date, now: datetime, mid: str) -> dict:
    """The day's bet list from the pool, judged on every earlier graded pick (model/betlist.py)."""
    res = {r["id"]: r for r in results}
    # a correction-only prop is judged at the reference's raw close: at the corrected close it would grade itself by the
    # same correction that made it a pick (user, 2026-10-28)
    close = lambda p: res[p["id"]].get("ev_close_raw" if p.get("edge") == "correction" else "ev_close")  # noqa: E731
    hist = [{"cat": bet_cat(p), "tier": BL.tier_of(p["ev"], board), "age": (day - date.fromisoformat(p["day"])).days,
             "units": ledger.units_for(res[p["id"]]["result"], p["dec"], 1.0), "ev_close": close(p)}
            for p in rows if p.get("kind") in ("pick", "prop") and res.get(p["id"], {}).get("result") in ("W", "L", "P")]
    cells = BL.estimate(hist, board)
    cands = [{"id": p["id"], "cat": bet_cat(p), "tier": BL.tier_of(p["ev"], board), "ev": p["ev"]}
             for p in pool if p["ev"] > 0 and p.get("risk", 1.0) > 0]
    return BL.marker(mid, BL.choose(cands, cells, board), cells, {"day": day.isoformat(), "at": now.isoformat()})


def parlays(picks: list[dict], day: date, prefix: str, now: datetime, want=("golden", "lottery")) -> list[dict]:
    pool = sorted((p for p in picks if p["ev"] > 0 and p.get("risk", 1.0) > 0), key=lambda p: -kelly(p))[:PARLAY_POOL]
    out = []
    for par in build_parlays(pool):
        if par and par["type"] in want:
            out.append({**par, "kind": "parlay", "id": f"{day.isoformat()}:{prefix}{par['type']}", "day": day.isoformat(),
                        "risk": PARLAY_RISK, "p": round(par["p"], 4), "ev": round(par["ev"], 4), "dec": round(par["dec"], 3),
                        "locked_at": now.isoformat()})
    return out


def props_golden(pool: list[dict], day: date, now: datetime) -> dict | None:
    import math
    by: dict = {}
    for p in pool:
        if p["ev"] > 0 and p.get("risk", 1.0) > 0:
            by.setdefault(p["game_id"], []).append(p)
    legs = best_ladder(by)
    if not legs:
        return None
    dec = math.prod(l["dec"] for l in legs)
    return {"kind": "parlay", "type": "golden", "id": f"{day.isoformat()}:props:golden", "day": day.isoformat(),
            "legs": [l["id"] for l in legs], "dec": round(dec, 3), "american": american(dec),
            "p": round(math.prod(l["p_win"] + l["p_push"] for l in legs) - math.prod(l["p_push"] for l in legs), 4),
            "ev": round(math.prod(l["p_win"] * l["dec"] + l["p_push"] for l in legs) - 1, 4), "risk": PARLAY_RISK,
            "locked_at": now.isoformat()}


def ladder_rows(legs: list[dict], games_by: dict, fair_now: dict, day: date, now: datetime) -> list[dict]:
    """The Ladder's legs (kind "alt": a main or alternate line, graded like a pick but kept out of the picks'
    record) and the ticket itself."""
    import math
    rows = []
    for l in legs:
        g = games_by[l["game_id"]]
        lid = f"{l['game_id']}:alt:{l['market']}:{l['side']}:{l['line']}:{l['book']}"
        rows.append({**l, "kind": "alt", "id": lid, "day": day.isoformat(), "home": g["home"], "away": g["away"],
                     "book_name": BOOK_NAMES.get(l["book"], l["book"]), "american": american(l["dec"]),
                     "p_win": round(l["p_win"], 4), "p_push": round(l["p_push"], 4), "ev": round(l["ev"], 4), "dec": round(l["dec"], 4),
                     "fair_margin": _f(fair_now[l["game_id"]].get("margin")), "fair_total": _f(fair_now[l["game_id"]].get("total")),
                     "fair_p_home": _f(fair_now[l["game_id"]].get("p_home"), 4), "locked_at": now.isoformat()})
    dec = math.prod(r["dec"] for r in rows)
    ev = math.prod(r["p_win"] * r["dec"] + r["p_push"] for r in rows) - 1
    hit = math.prod(r["p_win"] + r["p_push"] for r in rows) - math.prod(r["p_push"] for r in rows)
    rows.append({"kind": "parlay", "type": "golden", "id": f"{day.isoformat()}:golden", "day": day.isoformat(), "legs": [r["id"] for r in rows],
                 "dec": round(dec, 3), "american": american(dec), "p": round(hit, 4), "ev": round(ev, 4), "risk": PARLAY_RISK,
                 "locked_at": now.isoformat()})
    return rows


def with_potd(rows: list[dict]) -> list[dict]:
    ids = {i for r in rows if r.get("kind") == "potd" for i in r["picks"]}
    bets = {i for r in rows if r.get("kind") == "betlist" for i in r["picks"]}
    return [{**r, "potd": r["id"] in ids, "bet": r["id"] in bets} if r.get("kind") in ("pick", "prop") else r
            for r in rows if r.get("kind") not in ("potd", "betlist")]


def betlist_view(rows: list[dict], results: list[dict]) -> dict | None:
    """The latest bet list for the page, its picks filled in."""
    m = max((r for r in rows if r.get("kind") == "betlist"), key=lambda r: r["day"], default=None)
    if m is None:
        return None
    by_id, res = {p["id"]: p for p in rows}, {r["id"]: r for r in results}
    picks = []
    for i in m["picks"]:
        p = by_id.get(i)
        if p:
            r = res.get(i, {})
            picks.append({"label": p["label"],
                          "game": f"{p['away']} at {p['home']}" if p.get("kind") == "pick" else f"{p['team']} vs {p['opp']}",
                          "american": p["american"], "book": p.get("book_name"), "ev": p["ev"], **m["why"][i],
                          "result": r.get("result"), "units": None if r.get("result") is None else round(ledger.units_for(r["result"], p["dec"], 1.0), 2)})
    return {"day": m["day"], "picks": picks, "cells": m["cells"]}


# ---------------------------------------------------------------- closes (grading)

def game_closes(picks: list[dict], tips: dict, fmap: dict, pricer: GamePricer, finals: dict, done: set) -> dict:
    """Each newly gradable pick's closing value: points of line value and EV at Pinnacle's closing fair price."""
    out, cache = {}, {}
    for p in picks:
        if p.get("kind") != "pick" or p["game_id"] not in finals or p["id"] in done:
            continue
        gid = p["game_id"]
        if gid not in cache:
            L = NbaLines(fmap.get(gid), tips[gid])
            close = L.all_at(tips[gid], BOOKS)
            cache[gid] = (close, pricer.fair(close))
        close, fair = cache[gid]
        pin = close.get("pinnacle", {})
        r = {}
        if p["market"] == "spread" and "spread" in pin:
            r["clv"] = round(p["line"] - (-pin["spread"] if p["side"] == "home" else pin["spread"]), 2)
        elif p["market"] == "total" and "total" in pin:
            r["clv"] = round((pin["total"] - p["line"]) if p["side"] == "over" else (p["line"] - pin["total"]), 2)
        ps = pricer.p_side(p, fair)
        if ps:
            r["ev_close"] = round(ps[0] * (p["dec"] - 1) - (1 - ps[0] - ps[1]), 4)
            r["p_close"] = round(ps[0], 4)
        if fair.get("margin_src") == "pinnacle":     # where Pinnacle closed: what learn_k measures the model against
            r["close_margin"] = _f(fair.get("margin"))
        if fair.get("total_src") == "pinnacle":
            r["close_total"] = _f(fair.get("total"))
        out[p["id"]] = r
    return out


def prop_closes(picks: list[dict], tips: dict, pmap: pl.DataFrame, finished: set, done: set) -> dict:
    todo = [p for p in picks if p.get("kind") == "prop" and p["game_id"] in finished and p["id"] not in done]
    if not todo:
        return {}
    P = load_props(sorted({p["game_id"] for p in todo}), pmap)
    if not P.height:
        return {}
    C = _books(main_lines(P, pl.col("kickoff") - timedelta(minutes=5)))
    pr = NP.PropPricerNba(0.0)
    out = {}
    for p in todo:
        bk = C.get((p["game_id"], p["athlete_id"], p["market"]))
        if not bk:
            continue
        r = {}
        same = bk.get(p["book"])
        if same:
            r["clv"] = round((same["line"] - p["line"]) if p["side"] == "over" else (p["line"] - same["line"]), 2)
            if same["line"] == p["line"] and same.get("p_over") is not None:   # the bet book's own close, same line
                pw = same["p_over"] if p["side"] == "over" else 1 - same["p_over"]
                r["ev_close_book"] = round(pw * p["dec"] - 1, 4)
        if p.get("mix"):
            mx = p["mix"]
            mix = NP.Mix(NP.minute_draws(mx["exp_min"], mx["sd_min"]), mx["rate"], mx["disp"])
            lam, _ = pr.anchor(mix, bk, p["market"])
            if lam is not None:
                over, push, under = mix.probs(p["line"], lam)
                pw = over if p["side"] == "over" else under
                r.update(ev_close=round(pw * (p["dec"] - 1) - (1 - pw - push), 4), p_close=round(pw, 4))
            lam_r, _ = pr.anchor(mix, bk, None)   # the reference's raw close: the judge that does not assume the correction
            if lam_r is not None:
                over, push, under = mix.probs(p["line"], lam_r)
                pw = over if p["side"] == "over" else under
                r["ev_close_raw"] = round(pw * (p["dec"] - 1) - (1 - pw - push), 4)
        out[p["id"]] = r
    return out


# ---------------------------------------------------------------- page data

def _defense(hist: pl.DataFrame, today: date) -> dict:
    """The Defenses tab: this season's games only (nba/notes.py defense_table). Decoration: a failure is printed
    and the tab says it has nothing yet, never stopping the build."""
    try:
        from nba.notes import defense_table
        return defense_table(hist, SEASON, today + timedelta(days=1))
    except Exception as e:   # noqa: BLE001
        print(f"defense table skipped: {type(e).__name__}: {e}")
        return {"rows": [], "games": 0}


def _team_meta(sched: pl.DataFrame, finals: dict) -> dict:
    rec: dict[str, list[int]] = {}
    for g in sched.iter_rows(named=True):
        if g["game_id"] in finals:
            h, a = finals[g["game_id"]]
            for t, won in ((g["home"], h > a), (g["away"], a > h)):
                rec.setdefault(t, [0, 0])[0 if won else 1] += 1
    out = {}
    d = espn._get("teams")
    for t in (x["team"] for s in d["sports"] for lg in s["leagues"] for x in lg["teams"]):
        c = "#" + (t.get("color") or "555555")
        lum = sum(int(c[1 + i:3 + i], 16) * w for i, w in ((0, .299), (2, .587), (4, .114))) / 255
        w, l = rec.get(t["abbreviation"], [0, 0])
        out[t["abbreviation"]] = {"name": t["displayName"], "nick": t.get("shortDisplayName") or t["name"], "color": c,
                                  "ink": "#111111" if lum > 0.6 else "#ffffff", "record": f"{w}-{l}",
                                  "color2": "#" + (t.get("alternateColor") or "888888"),
                                  "logo": f"https://a.espncdn.com/combiner/i?img=/i/teamlogos/nba/500/{t['abbreviation'].lower()}.png&w=80&h=80"}
    return out


def _rows(picks: list[dict], results: list[dict]) -> list[dict]:
    res = {r["id"]: r for r in results}
    by_id = {p["id"]: p for p in picks}
    out = []
    for p in picks:
        if p.get("kind") == "alt":
            continue
        r = res.get(p["id"], {})
        base = {"day": p["day"], "result": r.get("result"), "ev": p.get("ev"), "ev_close": r.get("ev_close"), "clv": r.get("clv"),
                "edge": p.get("edge"), "ev_close_raw": r.get("ev_close_raw"),
                "american": p.get("american"), "potd": bool(p.get("potd")), "bet": bool(p.get("bet"))}
        if p.get("kind") == "parlay":
            legs = [by_id[l]["label"] for l in p["legs"] if l in by_id]
            out.append({**base, "market": p["type"], "label": {"golden": "Golden Parlay", "ladder": "Ladder"}.get(p["type"], "+EV Lottery"),
                        "game": f"{len(legs)} legs", "legs": legs, "book": None, "p_win": p.get("p"), "risk": p.get("risk", PARLAY_RISK),
                        "units": round(r["units"], 2) if "units" in r else None})
        else:
            game = f"{p['away']} at {p['home']}" if p.get("kind") == "pick" else f"{p['team']} vs {p['opp']}"
            out.append({**base, "market": p["market"], "label": p["label"], "game": game, "legs": [], "book": p.get("book_name"),
                        "p_win": p["p_win"], "risk": p.get("risk", 1.0), "kelly_u": p.get("kelly_u"), "side": p.get("side"),
                        "with_model": p.get("with_model"), "actual": r.get("actual"),
                        "units": None if r.get("result") is None else round(ledger.units_for(r["result"], p["dec"], 1.0), 2)})
    return out


def _rows_longshots(picks: list[dict], results: list[dict]) -> list[dict]:
    res = {r["id"]: r for r in results}
    return [{"day": p["day"], "label": p["label"], "game": f"{p['team']}", "book": p["book_name"], "american": p["american"],
             "p_lo": p["p_narrow"], "p_hi": p["p_wide"], "ev_lo": p["ev_narrow"], "ev_hi": p["ev_wide"],
             "result": res.get(p["id"], {}).get("result"), "actual": res.get(p["id"], {}).get("actual"),
             "units": res.get(p["id"], {}).get("units")} for p in picks if p.get("kind") == "longshot"]


def _angles_card() -> dict:
    """The betting-angle study (nba/angles.py, reports/nba_angles.json): the headline numbers for How it works."""
    p = REPORTS / "nba_angles.json"
    if not p.exists():
        return {}
    r = json.loads(p.read_text())
    band = {b["band"]: b for b in r["ml_close"] if b.get("n")}
    par = r["ml_parlays"]
    return {"games": r["games_with_ml"] if "games_with_ml" in r else None, "seasons": "2023-24 to 2025-26",
            "dogs": r["ml_close_dogs"], "favs": r["ml_close_favs"], "big_dogs": band.get("+500 or longer"),
            "heavy_favs": band.get("-500 or shorter"), "spread_dogs": r["spread"]["dogs"], "spread_favs": r["spread"]["favs"],
            "overs": r["totals"]["overs"], "unders": r["totals"]["unders"],
            "parlay2": par.get("favorites -400 to -200, 2 legs"), "parlay3": par.get("favorites -400 to -200, 3 legs"),
            "open_close": r["open_beats_close"]["bets"], "model_moves": r.get("model_moves")}


def _backtest_card() -> dict:
    """The walk-forward test's tallies (python -m nba.backtest writes reports/nba_backtest.json)."""
    p = REPORTS / "nba_backtest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lock-now", action="store_true")
    ap.add_argument("--now", help="replay a build at this moment (ISO time with offset); use with --offline --dry-run")
    a = ap.parse_args()
    now = datetime.fromisoformat(a.now).astimezone(timezone.utc) if a.now else datetime.now(timezone.utc)
    today = now.astimezone(ET).date()

    if not a.offline:
        from nba import data, odds
        data.refresh()
        odds.archive(ahead_hours=30)   # the rest of today's slate from any build time (16 hours missed tonight's games at 1am)
        try:   # OddsPapi serves finished games only (2026-11-20): today's prices come from PropLine
            from pipeline.propline_snap import snapshot_nba
            snapshot_nba(ts=now - timedelta(seconds=1), ahead_hours=30)
        except Exception as e:   # noqa: BLE001  (a failed snapshot leaves the last prices; never stops the build)
            print(f"propline NBA snapshot failed: {type(e).__name__}: {e}")
        try:   # the exchange's props (the level's lead book, nba/props.py REF_W); without them the US books set it
            odds.archive_exchange(ahead_hours=30)
        except Exception as e:
            print(f"novig props unavailable: {type(e).__name__}: {e}")
    sched = schedule()
    print(f"NBA {today}: {sched.filter(pl.col('day') == today).height} games today")
    if not a.offline:
        n = fetch_boxes(sched, now)
        if n:
            print(f"saved {n} box scores")
    finals, stats = finals_and_stats()

    roster = espn.rosters()
    inj = espn.injuries()
    out_ids = set(inj.filter(pl.col("status").is_in(list(espn.OUT_STATUSES)))["athlete_id"].to_list())
    positions = dict(zip(roster["athlete_id"].to_list(), roster["position"].to_list()))
    hist = NP.history(SEASON, positions)
    prof = NP.profiles(hist, today + timedelta(days=1), SEASON)   # through last night's games

    # the books' over shading, learned per market from this season's graded props at Pinnacle's price (nba/shade.py)
    try:
        if n := SH.bootstrap(read(ledger.PROPS_PICKS), hist):
            print(f"shade: rebuilt {n} tracked props from the committed board")
    except Exception as e:   # noqa: BLE001  (missing history never stops the build)
        print(f"shade bootstrap skipped: {type(e).__name__}: {e}")
    shade_rows = SH.rows()
    shade_g = SH.graded(shade_rows, stats)
    shade_est = SH.estimate(shade_g, today)
    NP.SHADE.update({m: v["shift"] for m, v in shade_est.items()})
    edge_idx = SH.edge_index(shade_rows)
    print(f"shade: learned from {shade_g.height} graded props:", {m: v["shift"] for m, v in shade_est.items()})

    def _edges(rows: list[dict]) -> list[dict]:
        for q in rows:
            if q.get("kind") == "prop" and q.get("edge") is None and (e := SH.edge_of(q, edge_idx, PROP_EV_MIN)):
                q["edge"] = e
        return rows

    md, td, dinfo = fit_lines()
    pricer = GamePricer(md, td)
    fidx = fixture_index()
    fmap = dict(zip(fidx["game_id"].to_list(), fidx["fixture_id"].to_list()))
    tips = dict(zip(sched["game_id"].to_list(), sched["tip"].to_list()))

    day_games = [g for g in sched.filter(pl.col("day") == today).iter_rows(named=True)]
    models = game_models(day_games, today, roster, out_ids, prof, sched) if day_games else {}
    lines_k = learn_k(read(ledger.PICKS), read(ledger.RESULTS), today)
    print("lines k:", {m: (v["k"], v["games"]) for m, v in lines_k.items()})
    lines_now, fair_now, lines_obj = {}, {}, {}
    for g in day_games:
        L = lines_obj[g["game_id"]] = NbaLines(fmap.get(g["game_id"]), g["tip"])
        lines_now[g["game_id"]] = L.all_at(now, BOOKS)
        fair_now[g["game_id"]] = blend(pricer.fair(lines_now[g["game_id"]]), models.get(g["game_id"]), lines_k)

    # --- public betting splits (pipeline/action_network.py, user 2026-10-26): context on the cards and on each pick as
    # it locks, never a pricing input; saved raw at every build (data/nba, Actions cache) for the public-tax study
    tmeta = _team_meta(sched, finals)
    sp_raw = {} if a.offline else AN.by_nick(AN.safe(AN.splits, "nba", day=today, snapshot_dir=ROOT / "data" / "nba" / "actionnetwork"))
    public = {g["game_id"]: s for g in day_games
              if (s := sp_raw.get(((tmeta.get(g["home"]) or {}).get("nick"), (tmeta.get(g["away"]) or {}).get("nick"))))}

    # --- game lines: lock what is due (today's games past their lock time and not started)
    existing = read(ledger.PICKS)
    locked = {p["game_id"] for p in existing if p.get("kind") == "pick"}
    writes: list[dict] = []
    for g in day_games:
        if g["game_id"] in locked or not _due(lines_lock(g["tip"]), g["tip"], now, a.lock_now):
            continue
        books = lines_now[g["game_id"]]
        if not any(b in books for b in SHOP):
            print(f"no DraftKings/FanDuel lines yet: {g['away']} at {g['home']}")
            continue
        writes += [{**p, "public": AN.side_split(public.get(g["game_id"]), p["market"], p["side"])} if p.get("kind") == "pick" else p
                   for p in game_picks(g, books, fair_now[g["game_id"]], models.get(g["game_id"]), pricer, now)]
    # the day's Picks of the Day and parlays, once every game of the day has locked or started, from games not started
    day_ids = {g["game_id"] for g in day_games}
    locked_now = {p["game_id"] for p in existing + writes if p.get("kind") == "pick"}
    have = {p["id"] for p in existing}
    if day_ids and all(gid in locked_now or tips[gid] <= now for gid in day_ids) and locked_now & day_ids:
        pool = [p for p in existing + writes if p.get("kind") == "pick" and p["game_id"] in day_ids and tips[p["game_id"]] > now]
        if f"{today}:potd" not in have:
            writes.append({"kind": "potd", "id": f"{today}:potd", "day": today.isoformat(), "picks": potd(pool), "at": now.isoformat()})
        if f"{today}:betlist" not in have:
            writes.append(bet_list(existing, read(ledger.RESULTS), pool, LINES_BOARD, today, now, f"{today}:betlist"))
        if f"{today}:lottery" not in have:
            writes += parlays(pool, today, "", now, ("lottery",))
        # the Golden Parlay (user, 2026-10-20): the 2-3 likely legs with value, main or alternate lines, most likely to
        # cash at +100 or longer (nba/ladders.py); none on a day nothing qualifies
        if f"{today}:golden" not in have:
            games_by = {g["game_id"]: g for g in day_games}
            legs_by = {gid: [{**l, "game_id": gid} for l in ladder_legs(lines_obj[gid].h, now, fair_now[gid], pricer, games_by[gid])]
                       for gid in day_ids if tips[gid] > now and lines_obj[gid].h.height}
            lad = best_ladder(legs_by)
            if lad:
                writes += ladder_rows(lad, games_by, fair_now, today, now)
            else:
                print(f"golden: no 2-3 leg ticket from {sum(map(len, legs_by.values()))} likely +EV legs")
    if writes:
        if a.dry_run:
            print(f"dry run: would lock {sum(w['kind'] == 'pick' for w in writes)} game-line picks and {sum(w['kind'] != 'pick' for w in writes)} daily items")
        else:
            append(ledger.PICKS, writes)
            print(f"game lines: locked {sum(w['kind'] == 'pick' for w in writes)} picks, {[w['id'] for w in writes if w['kind'] != 'pick']}")
    game_rows = existing + (writes if a.dry_run else [])
    if not a.dry_run:
        game_rows = read(ledger.PICKS)

    # --- props: tonight's tracked players, priced against the market
    pmap = player_map(roster.select("athlete_id", "name", "team"))
    games_for_props = [{"game_id": g["game_id"], "home": g["home"], "away": g["away"],
                        "spread": fair_now[g["game_id"]].get("margin", (models.get(g["game_id"]) or {}).get("margin")),
                        "pace_factor": (models.get(g["game_id"]) or {}).get("pace_factor", 1.0)} for g in day_games]
    # starters: who started each team's last game this season, then ESPN's depth chart (nba/props.py tracked)
    cur = hist.filter((pl.col("season") == SEASON) & (pl.col("date") < today))
    last_game = cur.group_by("team").agg(pl.col("date").max().alias("date"))
    last_five = {t: g["athlete_id"].to_list() for (t,), g in cur.join(last_game, on=["team", "date"]).filter(pl.col("starter")).group_by("team")}
    try:
        depth = espn.depth_starters()
    except Exception as e:   # noqa: BLE001
        print(f"depth charts skipped: {type(e).__name__}: {e}")
        depth = {}
    x = NP.slate(games_for_props, prof, roster, inj, today, last_five, depth) if day_games else pl.DataFrame()
    MX = mixes_of(x) if x.height else {}
    P = load_props(sorted(day_ids), pmap) if day_ids else pl.DataFrame()
    now_b = _books(main_lines(P, pl.lit(now))) if P.height else {}
    pp = NP.PropPricerNba(PROPS_K, NP.SELF_W if today.isoformat() >= NP.SELF_W_FROM else 0.0)
    p_existing = _edges(read(ledger.PROPS_PICKS))
    p_locked = {p["game_id"] for p in p_existing if p.get("kind") in ("prop", "props_locked")}
    p_writes: list[dict] = []
    due = [g["game_id"] for g in day_games if g["game_id"] not in p_locked and _due(props_lock(g["tip"]), g["tip"], now, a.lock_now)]
    if due and x.height:
        xd = x.filter(pl.col("game_id").is_in(due))
        priced = {gid for (gid, _, _) in now_b}
        no_lines = [gid for gid in due if gid not in priced]
        if no_lines:
            print(f"props: no lines yet for {no_lines}; they lock at the next build")
        p_writes += prop_picks(xd.filter(~pl.col("game_id").is_in(no_lines)), MX, now_b, pp, today, now)
        try:   # every tracked prop's price at the lock: the learned shading and the situational model's shadow record
            new_rows = SH.lock_rows(xd.filter(~pl.col("game_id").is_in(no_lines)), MX, now_b, today, now,
                                    {g["game_id"]: g["home"] for g in day_games}, fair_now)
            if not a.dry_run:
                SH.save(SH.with_sides(new_rows, hist))
            print(f"shade: {len(new_rows)} tracked props recorded at the lock")
        except Exception as e:   # noqa: BLE001  (never stops a lock)
            print(f"shade rows skipped: {type(e).__name__}: {e}")
        # a game whose props were priced locks even with no pick (nothing cleared the bar): a marker, so it is final
        p_writes += [{"kind": "props_locked", "id": f"{gid}:props", "game_id": gid, "day": today.isoformat(), "at": now.isoformat()}
                     for gid in due if gid not in no_lines]
    p_have = {p["id"] for p in p_existing}
    p_locked_now = {p["game_id"] for p in p_existing + p_writes if p.get("kind") in ("prop", "props_locked")}
    if day_ids and all(gid in p_locked_now or tips[gid] <= now for gid in day_ids) and p_locked_now & day_ids:
        pool = [p for p in p_existing + p_writes if p.get("kind") == "prop" and p["game_id"] in day_ids and tips[p["game_id"]] > now]
        if f"{today}:props:potd" not in p_have:
            p_writes.append({"kind": "potd", "id": f"{today}:props:potd", "day": today.isoformat(), "picks": potd(pool), "at": now.isoformat()})
        if f"{today}:props:betlist" not in p_have:
            p_writes.append(bet_list([p for p in p_existing if (p.get("day") or "") >= PROPS_REF_FROM], read(ledger.PROPS_RESULTS), pool,
                                     PROPS_BOARD, today, now, f"{today}:props:betlist"))
        if f"{today}:props:lottery" not in p_have:
            p_writes += parlays(pool, today, "props:", now, ("lottery",))
        # the props Golden Parlay: the +EV props most likely to cash together, +100 to +300, different games
        if f"{today}:props:golden" not in p_have and (gold := props_golden(pool, today, now)):
            p_writes.append(gold)
    if p_writes:
        if a.dry_run:
            print(f"props dry run: would lock {sum(w['kind'] == 'prop' for w in p_writes)} props, {[w['id'] for w in p_writes if w['kind'] not in ('prop', 'props_locked')]}")
        else:
            append(ledger.PROPS_PICKS, p_writes)
            print(f"props: locked {sum(w['kind'] == 'prop' for w in p_writes)} picks, {[w['id'] for w in p_writes if w['kind'] not in ('prop', 'props_locked')]}")
    prop_rows = p_existing + (p_writes if a.dry_run else [])
    if not a.dry_run:
        prop_rows = _edges(read(ledger.PROPS_PICKS))

    # --- long shots (user, 2026-10-20): every "N+" rung +200 or longer priced at each props lock; the ones with
    # value at both widths of the model's tail go on a watchlist at 0.25u, their own record (nba/longshots.py)
    ls_existing = read(LS.PICKS)
    ls_writes: list[dict] = []
    newly = [gid for gid in due if gid in {p["game_id"] for p in p_writes if p.get("kind") == "props_locked"}] if due else []
    # a props lock redone before tip (its props withdrawn, user 2026-10-28) prices no game's long shots twice
    done_ls = LS.priced_games(today) | {r["game_id"] for r in ls_existing if r.get("day") == today.isoformat()}
    newly = [gid for gid in newly if gid not in done_ls]
    if newly and x.height:
        M = load_milestones(newly, pmap)
        if M.height:
            R = LS.price_rungs(x.filter(pl.col("game_id").is_in(newly)), now_b, rungs_at(M, pl.lit(now)))
            if not a.dry_run:
                LS.snapshot(R, today, now)
            ls_writes = LS.flags(R, today, now)
            print(f"long shots: {R.height} rungs priced, {len(ls_writes)} on the watchlist")
    if ls_writes and not a.dry_run:
        append(LS.PICKS, ls_writes)
    ls_rows = ls_existing + ls_writes

    # --- grade
    raw_g, raw_p = game_rows, prop_rows
    game_rows, prop_rows = with_potd(game_rows), with_potd([r for r in prop_rows if r.get("kind") != "props_locked"])
    g_done = {r["id"] for r in read(ledger.RESULTS)}
    p_done = {r["id"] for r in read(ledger.PROPS_RESULTS)}
    g_res = ledger.grade_games(game_rows, finals, game_closes(game_rows, tips, fmap, pricer, finals, g_done))
    p_res = ledger.grade_props(prop_rows, stats, set(finals), prop_closes(prop_rows, tips, pmap, set(finals), p_done))
    try:
        have_c = set(SH.closes()["game_id"].to_list())
        need_c = sorted({g for g in shade_rows["game_id"].unique().to_list() if g in finals} - have_c) if shade_rows.height else []
        if need_c and not a.dry_run:
            P_c = load_props(need_c, pmap)
            C_c = _books(main_lines(P_c, pl.col("kickoff") - timedelta(minutes=5))) if P_c.height else {}
            SH.save_closes(SH.close_rows(shade_rows.filter(pl.col("game_id").is_in(need_c)), set(finals), SH.closes(), C_c))
    except Exception as e:   # noqa: BLE001
        print(f"shade closes skipped: {type(e).__name__}: {e}")
    ls_done = {r["id"] for r in read(LS.RESULTS)}
    ls_res = LS.grade(ls_rows, stats, set(finals))
    cal_done = {r["game_id"] for r in read(LS.CAL)}
    cal_new = LS.calibration_rows(set(finals), stats, cal_done)
    if a.dry_run:
        g_results = read(ledger.RESULTS) + [r for r in g_res if r["id"] not in g_done]
        p_results = read(ledger.PROPS_RESULTS) + [r for r in p_res if r["id"] not in p_done]
        ls_results = read(LS.RESULTS) + [r for r in ls_res if r["id"] not in ls_done]
        cal_rows = read(LS.CAL) + cal_new
    else:
        n1, n2 = ledger.append_new(ledger.RESULTS, g_res), ledger.append_new(ledger.PROPS_RESULTS, p_res)
        n3 = ledger.append_new(LS.RESULTS, ls_res)
        append(LS.CAL, cal_new)
        if n1 or n2 or n3:
            print(f"graded {len(n1)} game-line picks, {len(n2)} props, {len(n3)} long shots")
        g_results, p_results, ls_results, cal_rows = read(ledger.RESULTS), read(ledger.PROPS_RESULTS), read(LS.RESULTS), read(LS.CAL)

    # --- quarters and halves: a 0.25u probe with its own ledger, locked with each game's props (nba/quarters.py)
    try:
        from nba import quarters as NQ
        q_due = [g["game_id"] for g in day_games if _due(props_lock(g["tip"]), g["tip"], now, a.lock_now)]
        quarters = NQ.run(day_games, q_due, tips, fmap, finals, now, a.dry_run, a.offline)
    except Exception as e:   # noqa: BLE001  (a probe never stops the build)
        print(f"quarters skipped: {type(e).__name__}: {e}")
        quarters = {}

    # --- page data: today's games
    g_by = {}
    gres = {r["id"]: r for r in g_results}
    for p in game_rows:
        if p.get("kind") == "pick":
            g_by.setdefault(p["game_id"], {})[p["market"]] = {**p, **({"result": gres[p["id"]]["result"]} if p["id"] in gres else {})}
    status = {}
    try:
        for e in espn.scoreboard(today.strftime("%Y%m%d")):
            status[e["game_id"]] = e
    except RuntimeError:
        pass
    outs_by_team: dict[str, list] = {}
    for r in inj.iter_rows(named=True):
        outs_by_team.setdefault(r["team"], []).append({"name": r["name"], "status": r["status"], "detail": r["detail"]})
    cards = []
    for g in day_games:
        gid = g["game_id"]
        books = lines_now[gid]
        fair, m = fair_now[gid], models.get(gid)
        st = status.get(gid, {})
        fin = gid in finals
        cards.append({
            "id": gid, "tip": _tip(g["tip"]), "home": g["home"], "away": g["away"], "public": public.get(gid),
            "status": "final" if fin else ("live" if st.get("state") == "in" or g["tip"] <= now else "upcoming"),
            "detail": st.get("detail"),
            "score": {"home": finals[gid][0], "away": finals[gid][1]} if fin else (
                {"home": st["home_score"], "away": st["away_score"]} if st.get("state") == "in" else None),
            "fair": {"margin": _f(fair.get("margin"), 1), "total": _f(fair.get("total"), 1), "p_home": _f(fair.get("p_home"), 3),
                     "src": fair.get("margin_src")},
            "model": {"margin": _f(m["margin"], 1), "total": _f(m["total"], 1), "team": _f(m.get("team_part", m["team_margin"]), 1),
                      "b2b": _f(m["b2b"], 1), "lineup": _f(m["lineup"], 1), "pace": _f(m["pace"], 1), "rest": m["rest"]} if m else None,
            "books": [{"book": BOOK_NAMES.get(b, b), "sharp": b == "pinnacle", "spread": r.get("spread"),
                       "spread_home": american(r["spread_price_a"]) if "spread_price_a" in r else None,
                       "spread_away": american(r["spread_price_b"]) if "spread_price_b" in r else None,
                       "total": r.get("total"), "over": american(r["total_price_a"]) if "total_price_a" in r else None,
                       "under": american(r["total_price_b"]) if "total_price_b" in r else None,
                       "ml_home": american(r["ml_home"]) if "ml_home" in r else None,
                       "ml_away": american(r["ml_away"]) if "ml_away" in r else None}
                      for b in SHOP + ["pinnacle"] if (r := books.get(b))],
            "picks": g_by.get(gid, {}),
            "locks": {"lines": lines_lock(g["tip"]).isoformat(), "props": props_lock(g["tip"]).isoformat()},
            "injuries": {"home": outs_by_team.get(g["home"], []), "away": outs_by_team.get(g["away"], [])},
        })

    # --- context notes on each pick (user, 2026-10-20): situation records, matchups and form (nba/notes.py)
    from nba.notes import GameTrends, PropNotes
    trends = GameTrends()
    opener = sched["day"].min()
    for c in cards:
        m = models.get(c["id"]) or {}
        ctx = {"home_rest": (m.get("rest") or {}).get("home", 7), "away_rest": (m.get("rest") or {}).get("away", 7),
               "early": (today - opener).days < 21}
        for pk in c["picks"].values():
            pk["notes"] = trends.notes(pk, ctx)
    pnotes = PropNotes(hist, today + timedelta(days=1), SEASON)
    # regulars (24+ minutes) ruled out tonight, by team, most minutes first: whose absence a teammate's notes read
    usual = dict(zip(prof["athlete_id"].to_list(), prof["exp_min"].to_list()))
    outs = inj.filter(pl.col("status").is_in(list(espn.OUT_STATUSES)))
    mates_out: dict[str, list] = {}
    for o in outs.iter_rows(named=True):
        if (usual.get(o["athlete_id"]) or 0) >= PropNotes.REGULAR_MIN:
            mates_out.setdefault(o["team"], []).append((o["athlete_id"], o["name"], o["status"], usual[o["athlete_id"]]))
    mates_out = {t: [x[:3] for x in sorted(v, key=lambda x: -x[3])] for t, v in mates_out.items()}

    def player_notes(r: dict, market: str, pick: dict | None, matchup: bool = True) -> list[str]:
        """Facts for a player in one market ("sig": his own stat): the matchup (and, in a combo, the stat that is
        his), a teammate out, a back-to-back, the game's pace, and his form against a pick's line. A fact is
        decoration: one that fails is printed and left out, never stopping the build."""
        try:
            return _player_notes(r, market, pick, matchup)
        except Exception as e:   # noqa: BLE001
            print(f"notes skipped for {r.get('name')}: {type(e).__name__}: {e}")
            return []

    def _player_notes(r: dict, market: str, pick: dict | None, matchup: bool) -> list[str]:
        if market == "sig":
            market = pnotes.signature(r["athlete_id"], r["pos"])[0]
        out = []
        if matchup:
            out.append(pnotes.matchup(r["opp"], r["pos"], market))
            sig = pnotes.signature(r["athlete_id"], r["pos"])[0]
            if market in NP.COMBOS and sig in NP.COMBOS[market] and sig != "pts":
                out.append(pnotes.matchup(r["opp"], r["pos"], sig))
        out.append(pnotes.without(r["athlete_id"], r["team"], mates_out.get(r["team"], []), market))
        m = models.get(r["game_id"]) or {}
        if (m.get("rest") or {}).get("home" if r["home"] else "away") == 1:
            out.append(pnotes.b2b(r["athlete_id"], market))
        pf = m.get("pace_factor")
        if pf and abs(pf - 1) >= 0.02:
            out.append(f"Projected pace {m['pace']:.1f} possessions, {100 * (pf - 1):+.0f}% against the league average")
        if pick:
            out.append(pnotes.form(r["athlete_id"], market, pick["line"], pick["side"]))
        return [n for n in out if n]

    # --- page data: today's tracked players
    pres = {r["id"]: r for r in p_results}
    p_by = {(p["game_id"], p["athlete_id"]): {**{k: v for k, v in p.items() if k != "mix"},
                                              **({"result": pres[p["id"]]["result"], "actual": pres[p["id"]].get("actual")} if p["id"] in pres else {})}
            for p in prop_rows if p.get("kind") == "prop" and p["day"] == today.isoformat()}
    players = []
    if x.height:
        role_order = {"Starter": 0, "Sixth man": 1}
        for r in x.sort("game_id", "team", pl.col("role").replace_strict(role_order, return_dtype=pl.Int8), pl.col("exp_min"), descending=[False, False, False, True]).iter_rows(named=True):
            mk = []
            for m in NP.MARKETS:
                key = (r["game_id"], r["athlete_id"], m)
                mix = MX.get(key)
                if mix is None:
                    continue
                bk = now_b.get(key) or {}
                priced = pp.price(mix, bk, m) if bk else None
                q = mix.quantiles()
                # the model's own chance of the under at the main bettable line (tagged at 55%+ for rebounds: the one
                # model edge that held against the close in 2023-24, 2024-25 and 2025-26, CLAUDE.md 9)
                mu = None
                b0 = next((b for b in ("draftkings", "fanduel", "pinnacle") if b in bk), None)
                if m == "reb" and b0:
                    o_, _, u_ = mix.probs(bk[b0]["line"])
                    mu = {"line": bk[b0]["line"], "book": BOOK_NAMES[b0], "p": round(u_ / max(o_ + u_, 1e-12), 3)}
                mk.append({"market": m, "median": q[2], "q": q, "mean": round(mix.mean(), 1), "model_under": mu,
                           "books": {BOOK_NAMES[b]: {"line": v["line"], "over": american(v["over"]), "under": american(v["under"])} for b, v in bk.items()},
                           "fair": _f(priced["fair_median"], 1) if priced else None,
                           "lean": ({"side": priced["side"], "line": priced["line"], "book": BOOK_NAMES[priced["book"]],
                                     "american": american(priced["dec"]), "p": round(priced["p_win"], 3), "ev": round(priced["ev"], 4)} if priced else None),
                           "actual": stats.get((r["game_id"], r["athlete_id"]), {}).get(m)})
            pk = p_by.get((r["game_id"], r["athlete_id"]))
            if pk:
                pk["notes"] = player_notes(r, pk["market"], pk)
            # without a pick, his card reads his own stats (a center's rebounds, a passing guard's assists), then
            # the teammate, back-to-back and pace facts in his main stat
            try:
                card = pnotes.card(r["athlete_id"], r["pos"], r["opp"])
            except Exception as e:   # noqa: BLE001
                print(f"card notes skipped for {r['name']}: {type(e).__name__}: {e}")
                card = []
            extra = player_notes(r, "sig", None, matchup=False)
            # situations that leaned the under against the close in all three back-test seasons (CLAUDE.md 9), each
            # 1-3 points: tagged only when two or more stack
            sit = []
            if ((models.get(r["game_id"]) or {}).get("rest") or {}).get("home" if r["home"] else "away") == 1:
                sit.append("second night of a back-to-back")
            if r["role"] != "Starter":
                sit.append("off the bench")
            mins = pnotes.h.filter(pl.col("athlete_id") == r["athlete_id"]).sort("date")["min"].to_list()
            if len(mins) >= 15 and np.mean(mins[-3:]) - np.mean(mins[-15:]) >= 4:
                sit.append(f"minutes up lately ({np.mean(mins[-3:]):.0f} a game over his last 3, {np.mean(mins[-15:]):.0f} over 15)")
            players.append({"img": f"https://a.espncdn.com/combiner/i?img=/i/headshots/nba/players/full/{r['athlete_id']}.png&w=96&h=70&scale=crop",
                            "notes": (card + extra)[:4], "matchup": card[0] if card else None, "recent": pnotes.recent(r["athlete_id"]),
                            "id": r["athlete_id"], "name": r["name"], "team": r["team"], "opp": r["opp"], "game_id": r["game_id"],
                            "role": r["role"], "status": r["status"], "min": round(r["exp_min"], 1), "min_short": round(r.get("min_short") or 0.0, 1), "games_now": r["games_now"],
                            "markets": mk, "pick": p_by.get((r["game_id"], r["athlete_id"])), "situation": sit if len(sit) >= 2 else []})

    def daily(rows, results, prefix):
        res = {r["id"]: r for r in results}
        by_id = {p["id"]: p for p in rows}
        out = {}
        for t in ("golden", "lottery", "ladder"):
            p = by_id.get(f"{today}:{prefix}{t}")
            if p:
                out[t] = {**p, "leg_picks": [{k: v for k, v in by_id[l].items() if k != "mix"} for l in p["legs"] if l in by_id],
                          **({"result": res[p["id"]]["result"]} if p["id"] in res else {})}
        return out

    live_g = [p for p in game_rows if p.get("kind") in ("pick", "parlay", "alt")]
    ls_by = {r["id"]: r for r in ls_results}
    live_p = [p for p in prop_rows if p.get("kind") in ("prop", "parlay")]
    def _shadow() -> list[dict]:   # the situational model's record, never bet (nba/shade.py)
        try:
            return SH.shadow(SH.graded(SH.rows(), stats), SH.closes())
        except Exception as e:   # noqa: BLE001
            print(f"shadow record skipped: {type(e).__name__}: {e}")
            return []

    data = {
        "meta": {"season": SEASON, "label": f"{SEASON - 1}-{str(SEASON)[2:]}", "day": today.isoformat(),
                 "day_label": now.astimezone(ET).strftime("%A, %B ") + str(today.day), "generated": now.isoformat(),
                 "books": [BOOK_NAMES[b] for b in SHOP], "games_today": len(day_games),
                 "slots": {"morning": "10:30am ET", "evening": "5:30pm ET"}, "props_k": PROPS_K,
                 "props_ref": NP.REF_W, "props_ref_from": PROPS_REF_FROM, "props_novig_from": "2026-11-12", "longshots_paused": LS.PAUSED,
                 "props_benched_from": PROPS_BENCHED_FROM,
                 "checkup_first": "2026-11-02", "dist": dinfo,
                 "lines_k": lines_k, "model_from": "2026-11-12"},
        "teams": tmeta,
        "games": cards,
        "parlays": daily(game_rows, g_results, ""),
        "record": {"live": ledger.record_games(live_g, g_results), "rows": _rows(live_g, g_results)},
        "longshots": {"today": [{**p, **({"result": ls_by[p["id"]]["result"], "actual": ls_by[p["id"]].get("actual")} if p["id"] in ls_by else {})}
                                for p in ls_rows if p["day"] == today.isoformat()],
                      "record": ledger.record_longshots(ls_rows, ls_results), "rows": _rows_longshots(ls_rows, ls_results),
                      "calibration": LS.calibration_table(cal_rows), "flag_ev": LS.FLAG_EV, "stake": LS.STAKE},
        "props": {"players": players, "parlays": daily(prop_rows, p_results, "props:"),
                  "record": {"live": ledger.record_props(live_p, p_results), "rows": _rows(live_p, p_results)},
                  "locked": sorted(p_locked_now), "shade": shade_est, "shadow": _shadow()},
        "quarters": quarters,
        "betlist": {"lines": betlist_view(raw_g, g_results), "props": betlist_view(raw_p, p_results)},
        "model": {"backtest": _backtest_card(), "angles": _angles_card()},
        "defense": _defense(hist, today),
    }
    # the page is written on a dry run too (it shows what would lock), only the ledgers are left alone
    OUT.write_text(json.dumps(_clean(data), default=str, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    from board.render import render
    html = render()
    print(f"{'dry run: ' if a.dry_run else ''}wrote {OUT.name} and the board ({len(html) / 1024:.0f} KB): {len(cards)} games, "
          f"{len(players)} tracked players, {len(MX)} markets modeled")


if __name__ == "__main__":
    main()

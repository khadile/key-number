"""Quarterback runs, under: a probe (scan of 2026-12-25).

What was found: of every prop market in this season's archive (props/market_study.py: 16 types by position, about 30
groups), one bias paid when it was learned from earlier weeks only: books hang quarterbacks' carries and rushing yards
too high. Every under at DraftKings' lock price through week 16: carries +21% (+-7, 151), rushing yards +13% (+-6,
255), spread over 40 quarterbacks and ahead in weeks 1-4, 5-8 and 9-12, but flat in weeks 13-16. Running backs show
nothing like it. Learning a bias for EVERY group the same way made nothing overall, so this is the best of about 30
tries: some of it is luck, and it may already be closing. Hence a probe: 0.25u, its own ledger, off the props record.

Why it could be real: quarterbacks run less this season (15+ attempt games: 3.6 carries for 15.5 yards, against 4.0
for 19.2 in 2024 and 3.8 for 17.2 in 2025) and the lines lagged. Carries were back to 4.0 in weeks 13-16, which is
when the unders stopped paying.

The rule, at each game's lock. The market's over chance is Pinnacle's no-vig on the same number, else the bet book's
own. Each market's over shift (log-odds) is learned from every starting quarterback's line of the EARLIER weeks, at
that game's lock: prior N(0, TAU), half-life HALF_LIFE weeks. The better under of the two markets at DraftKings or
FanDuel is taken when it is worth EV_MIN. TAU is tight on purpose (the bias was picked out of many). As the bias
fades the shift does too, and the bets stop by themselves.

A closing-line judge cannot see this one: the close carries the same bias, so read the results and the shift.
"""
from datetime import datetime

import numpy as np
import polars as pl

from config import RAW, ROOT
from props import ledger
from props.lines import load, main_lines
from props.pricing import lock_time

LEDGER = ROOT / "ledger" / "nfl_qb_runs.jsonl"
RESULTS = ROOT / "ledger" / "nfl_qb_runs_results.jsonl"
MARKETS = {"playertotals-rushattempts": "carries", "playertotals-rushyards": "rush_yds"}
LABEL = {"carries": "carries", "rush_yds": "rush yds"}
SHOP = ("draftkings", "fanduel")
TAU, HALF_LIFE, EV_MIN, RISK = 0.15, 6.0, 0.02, 0.25
MIN_WEEK = 4               # the replay starts once three weeks have been seen


def _logit(p):
    return np.log(p / (1 - p))


def shift(rows: list[dict], week: int) -> tuple[float, float]:
    """The over shift (log-odds) at the start of `week`, from earlier weeks' rows, and its standard error."""
    rows = [r for r in rows if r["week"] < week]
    if not rows:
        return 0.0, TAU
    z, y = _logit(np.array([r["ref"] for r in rows])), np.array([r["over"] for r in rows], float)
    w = 0.5 ** ((week - np.array([r["week"] for r in rows])) / HALF_LIFE)
    b = 0.0
    for _ in range(30):
        q = 1 / (1 + np.exp(-(z + b)))
        h = np.sum(w * q * (1 - q)) + 1 / TAU ** 2
        b += (np.sum(w * (y - q)) - b / TAU ** 2) / h
    return float(b), float(1 / np.sqrt(h))


def _lines(P: pl.DataFrame, cut) -> dict[tuple[str, str], dict[str, dict[str, dict]]]:
    """(game, quarterback) -> market -> book -> main line."""
    out: dict = {}
    for r in main_lines(P, cut).iter_rows(named=True) if P.height else ():
        out.setdefault((r["game_id"], r["gsis_id"]), {}).setdefault(r["market"], {})[r["book"]] = r
    return out


def _ref(books: dict[str, dict], b: str) -> float:
    pin = books.get("pinnacle")
    return pin["p_over"] if pin and pin["line"] == books[b]["line"] else books[b]["p_over"]


def best_under(books_by: dict[str, dict], b: dict[str, float]) -> dict | None:
    """The best under for one quarterback over both markets and both books, whatever its EV."""
    best = None
    for m, books in books_by.items():
        for bk in SHOP:
            if bk not in books:
                continue
            x = books[bk]
            q = 1 / (1 + np.exp(_logit(_ref(books, bk)) + b[m]))      # the under's chance (half-point lines: no push)
            ev = q * x["under"] - 1
            if best is None or ev > best["ev"]:
                best = {"market": m, "side": "under", "line": x["line"], "book": bk, "dec": x["under"], "p_win": round(float(q), 4), "ev": round(float(ev), 4)}
    return best


def _tally(rows: list[dict]) -> dict:
    d = [r for r in rows if r["result"] in ("W", "L")]
    st = sum(r["risk"] for r in d)
    u = sum(r["units"] for r in d)
    return {"n": len(d), "w": sum(r["result"] == "W" for r in d), "l": sum(r["result"] == "L" for r in d), "units": round(u, 2), "staked": round(st, 2),
            "roi": round(u / st, 4) if st else None, "said": round(float(np.mean([r["p_win"] for r in d])), 4) if d else None}


def run(season: int, week: int, games: pl.DataFrame, upcoming_qbs: list[dict], now: datetime, due: list[str], dry_run: bool) -> dict:
    """Learn, replay, lock what is due, grade; returns the board's block. `upcoming_qbs`: this week's projected
    starters (game_id, gsis_id, name, team, opp); `due`: games locking in this build."""
    sg = games.filter(pl.col("season") == season)
    kick = dict(zip(sg["game_id"], sg["kickoff_utc"]))
    wk = dict(zip(sg["game_id"], sg["week"]))
    done = set(sg.filter(pl.col("result").is_not_null())["game_id"])
    st = pl.read_parquet(RAW / "player_stats" / f"{season}.parquet").filter(pl.col("game_id").is_in(list(done)))
    played = {(r["game_id"], r["player_id"]): {"carries": r["carries"] or 0, "rush_yds": r["rushing_yards"] or 0, "att": r["attempts"] or 0,
                                               "name": r["player_display_name"], "team": r["team"], "opp": r["opponent_team"]}
              for r in st.filter(pl.col("position") == "QB").iter_rows(named=True)}
    # a game's starter, near enough: the team's quarterback with the most pass attempts among those a book priced
    ids = sorted({k[1] for k in played} | {q["gsis_id"] for q in upcoming_qbs})
    P = load(list(kick), markets=MARKETS, gsis=ids)
    if P.height == 0:
        return {}
    locks = pl.DataFrame({"game_id": list(kick), "lock": [lock_time(k) for k in kick.values()]}).with_columns(pl.col("lock").dt.cast_time_unit("us").dt.convert_time_zone("UTC"))
    P = P.join(locks, on="game_id")
    at_lock, at_now = _lines(P, pl.col("lock")), _lines(P, pl.lit(now))
    hist: dict[str, list[dict]] = {m: [] for m in LABEL}
    for (g, pid), by in at_lock.items():
        a = played.get((g, pid))
        if a is None or a["att"] + a["carries"] == 0:
            continue
        for m, books in by.items():
            bk = "draftkings" if "draftkings" in books else next(iter(books))
            line = books[bk]["line"]
            if a[m] != line and wk[g] <= week:
                hist[m].append({"week": wk[g], "ref": _ref(books, bk), "over": a[m] > line})

    shifts: dict[int, dict[str, float]] = {}
    at = lambda w: shifts.setdefault(w, {m: shift(hist[m], w)[0] for m in LABEL})    # noqa: E731

    def pick(g: str, pid: str, books_by: dict, who: dict) -> dict | None:
        b = best_under(books_by, at(wk[g]))
        if b is None or b["ev"] < EV_MIN:
            return None
        return {"id": f"{g}:qbrun:{pid}", "kind": "qb_run", "game_id": g, "season": season, "week": wk[g], "gsis_id": pid, "player": who["name"],
                "team": who["team"], "opp": who["opp"], **b, "shift": round(at(wk[g])[b["market"]], 4), "risk": RISK}

    def graded(q: dict) -> dict:
        a = played.get((q["game_id"], q["gsis_id"]))
        res = ledger.grade_one(q, a[q["market"]] if a and a["att"] + a["carries"] > 0 else None)
        return {"id": q["id"], "result": res, "actual": a[q["market"]] if a else None, "units": round(ledger.units_for(res, q["dec"], q["risk"]), 4), "at": now.isoformat()}

    rows = ledger.read(LEDGER)
    have = {r["id"] for r in rows}
    # the replay: the same rule on every finished week before the probe began, never in the ledger
    first = min((r["week"] for r in rows), default=week)
    replay = [q for (g, pid), by in at_lock.items() if (g, pid) in played and MIN_WEEK <= wk[g] < first and (q := pick(g, pid, by, played[(g, pid)]))]
    replay = [{**q, **graded(q)} for q in replay]
    new = []
    for q in upcoming_qbs:
        if q["game_id"] in due and f"{q['game_id']}:qbrun:{q['gsis_id']}" not in have and (x := pick(q["game_id"], q["gsis_id"], at_now.get((q["game_id"], q["gsis_id"]), {}), q)):
            new.append({**x, "locked_at": now.isoformat()})
    res = {r["id"]: r for r in ledger.read(RESULTS)}
    fresh = [graded(r) for r in rows if r["id"] not in res and r["game_id"] in done and any(k[0] == r["game_id"] for k in played)]
    if new or fresh:
        print(f"qb runs: {'would lock' if dry_run else 'locked'} {len(new)}, graded {len(fresh)}")
    if not dry_run:
        ledger.append(LEDGER, new)
        ledger.append(RESULTS, fresh)
    res |= {r["id"]: r for r in fresh}
    live = [{**r, **{k: v for k, v in res.get(r["id"], {"result": None, "units": 0.0}).items() if k != "at"}} for r in rows + new]
    now_s = {m: shift(hist[m], week) for m in LABEL}
    sec = {m: {"shift": round(b, 4), "se": round(se, 4), "points": round(float(1 / (1 + np.exp(-b)) - 0.5), 4), "n": len(hist[m]),
               "said": round(float(np.mean([1 - r["ref"] for r in hist[m]])), 4) if hist[m] else None, "under": round(float(np.mean([not r["over"] for r in hist[m]])), 4) if hist[m] else None}
           for m, (b, se) in now_s.items()}
    t = _tally(replay)
    print(f"qb runs: shifts now carries {sec['carries']['points']:+.3f}, rush yds {sec['rush_yds']['points']:+.3f}; replay weeks {MIN_WEEK}-{first - 1}: {t['w']}-{t['l']}, {t['units']:+.2f}u on {t['staked']}u; live {_tally(live)}")
    weeks = [{"week": w, "replay": w < first, **_tally([r for r in replay + live if r["week"] == w])} for w in sorted({r["week"] for r in replay + live})]
    return {"risk": RISK, "ev_min": EV_MIN, "markets": sec, "record": _tally(live), "replay": t, "weeks": weeks, "since": first,
            "picks": [r for r in live if r["week"] == week], "past": sorted([r for r in live if r["week"] < week], key=lambda r: -r["week"])[:60]}

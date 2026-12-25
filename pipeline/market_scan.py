"""Where are DraftKings and FanDuel softest? Every market of five leagues against Pinnacle (2026-12-25 scan).

The board has only ever priced full-game lines and a few props in the NFL and NBA. This pulls whole price histories
(pregame) for finished games of this season from OddsPapi's free /historical-odds, one call a game for Pinnacle,
DraftKings and FanDuel: college basketball, NHL, college football, NBA and NFL, every period (halves, quarters), team
totals and alternates, plus player props in the NHL. `--fetch` fills data/mscan/ (its own Actions cache, never the
builds'); `--results` pulls period scores from ESPN; the analysis lives in pipeline/market_scan_study.py.

Prices never leave the cache: the log prints counts only (a public repository's log is public).

    python -m pipeline.market_scan --fetch --leagues ncaab,nhl,ncaaf,nba,nfl --until 13:45
    python -m pipeline.market_scan --results
"""
import argparse
import gc
import json
import re
import time
import unicodedata
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np
import polars as pl

from config import DATA
from pipeline.oddspapi import CACHE, _get, account

ROOT = DATA / "mscan"
BOOKS = "pinnacle,draftkings,fanduel"
SEASON_START = "2026-08-20"
# league -> (OddsPapi tournament id, sport id, ESPN path, ESPN query)
LEAGUES = {
    "ncaab": (648, 11, "basketball/mens-college-basketball", "groups=50&limit=400"),
    "nhl": (234, 15, "hockey/nhl", "limit=100"),
    "ncaaf": (None, 14, "football/college-football", "groups=80&limit=300"),
    "nba": (132, 11, "basketball/nba", "limit=100"),
    "nfl": (31, 14, "football/nfl", "limit=100"),
}
SCHEMA = {"book": pl.String, "oid": pl.Int64, "player": pl.Int64, "ts": pl.String, "price": pl.Float32,
          "active": pl.Boolean, "limit": pl.Float32}


def _cached(name: str, path: str, params: dict):
    """A billable lookup, kept in the study's own cache."""
    f = ROOT / name
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    r = _get(path, params, billable=True)
    if isinstance(r, dict) and "error" in r:
        print(f"{name}: status {r['error']} {str(r.get('detail'))[:200]}")
        return []
    f.write_text(json.dumps(r), encoding="utf-8")
    return r


def catalog(sport: int) -> list[dict]:
    f = CACHE / f"markets_s{sport}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else _cached(f"markets_s{sport}.json", "markets", {"sportId": sport})


def tournament(league: str) -> int:
    tid = LEAGUES[league][0]
    if tid:
        return tid
    ts = _cached("tournaments_s14.json", "tournaments", {"sportId": 14})
    c = [t for t in ts if t["categorySlug"] == "usa" and "ncaa" in t["tournamentSlug"]]
    print("college football tournaments:", [(t["tournamentId"], t["tournamentSlug"], t.get("futureFixtures")) for t in c][:12])
    c = [t for t in c if "regular" in t["tournamentSlug"]] or c
    return c[0]["tournamentId"]


def fixtures(league: str) -> list[dict]:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    fx = _cached(f"fixtures_{league}_{today}.json", "fixtures", {"tournamentId": tournament(league), "from": SEASON_START, "to": today})
    if not fx:   # a day's list failed: use the newest one in hand
        old = sorted(ROOT.glob(f"fixtures_{league}_*.json"))
        fx = json.loads(old[-1].read_text(encoding="utf-8")) if old else []
    return fx


def tidy(h: dict, start: datetime, keep: set[int]) -> pl.DataFrame:
    """Every pregame price point, thinned to the last one in each 10 minutes over the final 36 hours and each hour before."""
    cut, fine = start.strftime("%Y-%m-%dT%H:%M:%S"), (start - timedelta(hours=36)).strftime("%Y-%m-%dT%H:%M:%S")
    rows = []
    for book, b in (h.get("bookmakers") or {}).items():
        for m in (b.get("markets") or {}).values():
            for oid, o in (m.get("outcomes") or {}).items():
                if int(oid) not in keep:
                    continue
                for pid, pts in (o.get("players") or {}).items():
                    last: dict[str, tuple] = {}
                    for p in pts:
                        t = p["createdAt"][:19]
                        if t >= cut:
                            continue
                        k = t[:15] if t >= fine else t[:13]
                        if k not in last or t >= last[k][0]:
                            last[k] = (t, float(p["price"]), bool(p["active"]), p.get("limit"))
                    rows += [(book, int(oid), int(pid), *v[:3], None if v[3] is None else float(v[3])) for v in last.values()]
    return pl.DataFrame(rows, schema=SCHEMA, orient="row").sort("book", "oid", "player", "ts")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s.replace("&", " and ").replace("'", ""))
    s = re.sub(r"\bst\b", "state", s)
    s = re.sub(r"\bla\b", "los angeles", s)
    return " ".join(s.split())


@lru_cache(maxsize=None)
def _sim(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    ta, tb = set(a.split()), set(b.split())
    return max(SequenceMatcher(None, a, b).ratio(), len(ta & tb) / max(1, min(len(ta), len(tb))) * 0.97 if len(ta & tb) >= 2 else 0)


def match(lg: str):
    """(home name, away name, start) -> (score, ESPN's row, home and away swapped): the ESPN game nearest in name and time."""
    R = pl.read_parquet(ROOT / f"results_{lg}.parquet").with_columns(
        t=pl.col("start").map_elements(lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp(), return_dtype=pl.Float64))
    res, times = R.to_dicts(), R["t"].to_numpy()

    def find(p1: str, p2: str, s: datetime) -> tuple[float, dict | None, bool]:
        best = (0.0, None, False)
        gap = np.abs(times - s.timestamp())
        for i in np.flatnonzero(gap < 30 * 3600):
            r, near = res[i], 0.05 if gap[i] < 2 * 3600 else 0.0
            a = (_sim(p1, r["home"]) + _sim(p2, r["away"])) / 2 + near
            b = (_sim(p1, r["away"]) + _sim(p2, r["home"])) / 2 + near
            if max(a, b) > best[0]:
                best = (max(a, b), r, b > a)
        return best
    return find


def fetch(leagues: list[str], stop: datetime | None, cap: int) -> None:
    for lg in leagues:
        out = ROOT / lg
        out.mkdir(parents=True, exist_ok=True)
        # player props only where the builds do not already archive them
        keep = {o["outcomeId"] for m in catalog(LEAGUES[lg][1]) if not m["playerProp"] or lg == "nhl" for o in m["outcomes"]}
        now, todo = datetime.now(timezone.utc), []
        find = match(lg) if lg in ("ncaab", "ncaaf") else None    # their lists carry lower divisions, which no book prices
        fx = fixtures(lg)
        print(f"{lg}: {len(fx)} fixtures; status {dict(Counter(f.get('statusId') for f in fx))}, hasOdds {dict(Counter(f.get('hasOdds') for f in fx))}")
        for f in fx:   # a finished game's hasOdds is false whether or not it had prices, so it is not a filter
            s = datetime.fromisoformat((f.get("trueStartTime") or f["startTime"]).replace("Z", "+00:00"))
            if s < now - timedelta(hours=6) and f.get("statusId") not in (3, 4) and (find is None or find(f["participant1Name"], f["participant2Name"], s)[0] >= 0.80):
                todo.append((s, f["fixtureId"]))
        todo.sort(reverse=True)
        empty = ROOT / f"{lg}_empty.json"
        gone = set(json.loads(empty.read_text())) if empty.exists() else set()
        have = {p.stem for p in out.glob("*.parquet")}
        ask = [(s, f) for s, f in todo if f not in have and f not in gone][:cap]
        print(f"{lg}: {len(todo)} finished with odds, {len(have)} in hand, asking for {len(ask)}", flush=True)
        got = none = 0
        t0 = time.time()
        for s, fid in ask:
            if stop and datetime.now(timezone.utc) > stop:
                print("stop time reached")
                break
            h = _get("historical-odds", {"fixtureId": fid, "bookmakers": BOOKS}, billable=False)
            if "error" in h:
                none += 1
                if h["error"] == 404:
                    gone.add(fid)
                continue
            d = tidy(h, s, keep)
            del h
            if d.height:
                d.write_parquet(out / f"{fid}.parquet", compression="zstd")
                got += 1
            else:
                gone.add(fid)
            if (got + none) % 50 == 0:
                gc.collect()
                print(f"  {lg}: {got} saved, {none} failed, {(time.time() - t0) / max(got + none, 1):.1f} s a game", flush=True)
        empty.write_text(json.dumps(sorted(gone)))
        mb = sum(p.stat().st_size for p in out.glob("*.parquet")) / 1e6
        print(f"{lg}: saved {got}, failed {none}, {len(list(out.glob('*.parquet')))} games in hand, {mb:.0f} MB", flush=True)
        if stop and datetime.now(timezone.utc) > stop:
            return


def results(leagues: list[str]) -> None:
    for lg in leagues:
        path, q = LEAGUES[lg][2:]
        f = ROOT / f"results_{lg}.parquet"
        old = pl.read_parquet(f) if f.exists() else None
        start = datetime(2026, 8, 25) if lg in ("ncaaf", "nfl") else datetime(2026, 10, 1)
        if old is not None:
            start = max(start, datetime.fromisoformat(old["day"].max()) - timedelta(days=2))
        rows, day = [], start
        while day <= datetime.now():
            url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard?dates={day:%Y%m%d}&{q}"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=40) as r:
                    sb = json.loads(r.read())
            except Exception as e:   # noqa: BLE001
                print(lg, f"{day:%Y-%m-%d}", type(e).__name__)
                sb = {}
            for e in sb.get("events", []):
                c = e["competitions"][0]
                if not c["status"]["type"].get("completed"):
                    continue
                t = {x["homeAway"]: x for x in c["competitors"]}
                per = lambda s: json.dumps([p.get("value") for p in t[s].get("linescores", [])])
                rows.append({"espn_id": e["id"], "day": f"{day:%Y-%m-%d}", "start": e["date"], "neutral": bool(c.get("neutralSite")),
                             "home": t["home"]["team"]["displayName"], "away": t["away"]["team"]["displayName"],
                             "home_abbr": t["home"]["team"].get("abbreviation"), "away_abbr": t["away"]["team"].get("abbreviation"),
                             "hs": int(t["home"].get("score") or 0), "as": int(t["away"].get("score") or 0),
                             "hp": per("home"), "ap": per("away")})
            day += timedelta(days=1)
            time.sleep(0.15)
        new = pl.DataFrame(rows, infer_schema_length=None)
        if old is not None and new.height:
            new = pl.concat([old, new], how="vertical_relaxed")
        if new.height:
            new = new.unique("espn_id", keep="last").sort("start")
            new.write_parquet(f)
        print(f"{lg}: {new.height} results", flush=True)


def box() -> None:
    """Hockey's player names (one billable call, kept) and box scores for the games in hand, to grade its player props."""
    from concurrent.futures import ThreadPoolExecutor
    _cached("participants_s15.json", "participants", {"sportId": 15})
    f = ROOT / "nhl_box.parquet"
    old = pl.read_parquet(f) if f.exists() else None
    done = set(old["espn_id"]) if old is not None else set()
    todo = [e for e in pl.read_parquet(ROOT / "results_nhl.parquet")["espn_id"] if e not in done]

    def one(eid: str) -> list[dict]:
        url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary?event={eid}"
        for _ in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=40) as r:
                    b = json.loads(r.read())["boxscore"].get("players", [])
                break
            except Exception:   # noqa: BLE001
                time.sleep(2)
        else:
            return []
        out = []
        for t in b:
            for g in t.get("statistics", []):
                for a in g.get("athletes", []):
                    v = dict(zip(g.get("keys", []), a.get("stats") or []))
                    if not v or str(v.get("timeOnIce", "0")) in ("0", "0:00", "--", ""):
                        continue
                    n = lambda k: float(v[k]) if str(v.get(k, "")).replace(".", "", 1).isdigit() else None
                    out.append({"espn_id": eid, "name": a["athlete"].get("displayName"), "goals": n("goals"), "assists": n("assists"),
                                "shots": n("shotsTotal"), "saves": n("saves"), "blocks": n("blockedShots")})
        return out
    with ThreadPoolExecutor(4) as ex:
        rows = [r for x in ex.map(one, todo) for r in x]
    new = pl.DataFrame(rows, schema={"espn_id": pl.String, "name": pl.String, **{k: pl.Float64 for k in ("goals", "assists", "shots", "saves", "blocks")}})
    new = pl.concat([old, new]) if old is not None else new
    new.write_parquet(f)
    print(f"nhl box scores: {new['espn_id'].n_unique()} games, {new.height} player lines", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--results", action="store_true")
    ap.add_argument("--leagues", default=",".join(LEAGUES))
    ap.add_argument("--until", default=None, help="UTC HH:MM (the next one): stop fetching then")
    ap.add_argument("--cap", type=int, default=5000, help="most games a league")
    a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    lgs = [x for x in a.leagues.split(",") if x]
    if a.results:
        results(lgs)
    if a.results and "nhl" in lgs:
        box()
    if a.fetch:
        stop = None
        if a.until:
            hh, mm = map(int, a.until.split(":"))
            stop = datetime.now(timezone.utc).replace(hour=hh, minute=mm, second=0, microsecond=0)
            stop += timedelta(days=1) if stop < datetime.now(timezone.utc) else timedelta(0)
        fetch(lgs, stop, a.cap)
        acc = account()
        for s in acc.get("subscriptions", []):
            if s.get("is_active"):
                print(f"OddsPapi plan: {s.get('request_count')} of {s.get('request_limit')} billable used")


if __name__ == "__main__":
    main()

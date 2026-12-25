"""What the market scan says (pipeline/market_scan.py): where do DraftKings and FanDuel hang a price worth taking?

For every two-way market at every hour before the start, DraftKings' and FanDuel's price against Pinnacle's no-vig chance
on the SAME line (half of Pinnacle's margin off each side, Shin's method), judged twice: at Pinnacle's close and by the
result. And, per market, who knows more: a joint fit of the result on each book's even-split chance (NBA props taught
that Pinnacle is not the sharp book everywhere).

Tallies only, never a price (the log is public). Studies, comma-separated:
    shop       the line-shopping rule by league, market, period and hour
    who        which book's price tells more about the result
    coverage   what is in hand and how many games matched a score

    python -m pipeline.market_scan_study --study coverage,shop,who [--leagues ncaab,nhl]
"""
import argparse
import json
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher

import numpy as np
import polars as pl

from pipeline.market_scan import LEAGUES, ROOT, catalog

HOURS = (24.0, 12.0, 6.0, 3.0, 1.0, 0.25)
CLOSE = 0.02          # hours: the last price a minute before the start
SHOP = ("draftkings", "fanduel")
MAIN = ("moneyline", "spreads", "totals", "teamtotals-team1", "teamtotals-team2", "1x2")


# --- games and scores ------------------------------------------------------------------------------------------

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s.replace("&", " and ").replace("'", ""))
    s = re.sub(r"\bst\b", "state", s)
    s = re.sub(r"\bla\b", "los angeles", s)
    return " ".join(s.split())


def _sim(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    ta, tb = set(a.split()), set(b.split())
    return max(SequenceMatcher(None, a, b).ratio(), len(ta & tb) / max(1, min(len(ta), len(tb))) * 0.97 if len(ta & tb) >= 2 else 0)


def games(lg: str) -> pl.DataFrame:
    """fixture_id -> start and the final score by period, matched on names within 30 hours."""
    fx: dict[str, dict] = {}
    for f in sorted(ROOT.glob(f"fixtures_{lg}_*.json")):
        for x in json.loads(f.read_text(encoding="utf-8")):
            fx[x["fixtureId"]] = x
    have = {p.stem for p in (ROOT / lg).glob("*.parquet")}
    R = pl.read_parquet(ROOT / f"results_{lg}.parquet").with_columns(
        t=pl.col("start").map_elements(lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp(), return_dtype=pl.Float64))
    res, times = R.to_dicts(), R["t"].to_numpy()
    out = []
    for fid in have & set(fx):
        x = fx[fid]
        s = datetime.fromisoformat((x.get("trueStartTime") or x["startTime"]).replace("Z", "+00:00"))
        best = (0.0, None, False)
        for i in np.flatnonzero(np.abs(times - s.timestamp()) < 30 * 3600):
            r = res[i]
            near = 0.05 if abs(times[i] - s.timestamp()) < 2 * 3600 else 0
            a = (_sim(x["participant1Name"], r["home"]) + _sim(x["participant2Name"], r["away"])) / 2 + near
            b = (_sim(x["participant1Name"], r["away"]) + _sim(x["participant2Name"], r["home"])) / 2 + near
            if max(a, b) > best[0]:
                best = (max(a, b), r, b > a)
        row = {"fixture_id": fid, "start": s, "match": best[0], "hs": None, "as": None, "hp": None, "ap": None}
        if best[0] >= 0.80:
            r, sw = best[1], best[2]
            row |= {"hs": r["as"] if sw else r["hs"], "as": r["hs"] if sw else r["as"], "hp": r["ap"] if sw else r["hp"], "ap": r["hp"] if sw else r["ap"]}
        out.append(row)
    return pl.DataFrame(out, infer_schema_length=None)


def _score(lg: str, period: str, g: dict) -> tuple[float, float] | None:
    """(home, away) over the market's period."""
    if g["hs"] is None:
        return None
    if period == "result":
        return g["hs"], g["as"]
    try:
        h, a = [float(v or 0) for v in json.loads(g["hp"])], [float(v or 0) for v in json.loads(g["ap"])]
    except (TypeError, ValueError):
        return None
    if len(h) != len(a) or len(h) < {"ncaab": 2, "nhl": 3}.get(lg, 4):
        return None
    if lg == "ncaab":     # two halves
        sl = {"p1+p2": slice(0, 1), "p1": slice(0, 1), "p2": slice(1, 2), "p3+p4": slice(1, 2), "p3+p4+overtime": slice(1, None), "fulltime": slice(0, 2)}
    elif lg == "nhl":
        sl = {"p1": slice(0, 1), "p2": slice(1, 2), "p3": slice(2, 3), "fulltime": slice(0, 3)}
    else:
        sl = {"p1": slice(0, 1), "p2": slice(1, 2), "p3": slice(2, 3), "p4": slice(3, 4), "p4+overtime": slice(3, None),
              "p1+p2": slice(0, 2), "p3+p4": slice(2, 4), "p3+p4+overtime": slice(2, None), "fulltime": slice(0, 4)}
    s = sl.get(period)
    return None if s is None else (sum(h[s]), sum(a[s]))


def _won(mtype: str, name: str, line: float, sc: tuple[float, float]) -> float | None:
    """1 won, 0 lost, None a push or a market this does not settle."""
    h, a = sc
    if mtype == "totals":
        d = h + a - line
    elif mtype == "teamtotals-team1":
        d = h - line
    elif mtype == "teamtotals-team2":
        d = a - line
    elif mtype == "spreads":
        d = h - a + line           # the handicap is team 1's
    elif mtype == "moneyline":
        d = h - a
    else:
        return None
    if d == 0:
        return None
    first = name in ("1", "Over", "over")
    return float((d > 0) == first)


# --- prices ----------------------------------------------------------------------------------------------------

def snapshot(lg: str) -> pl.DataFrame:
    """One row per game, hour, market and side: Pinnacle's no-vig chance now and at the close, each shop book's price and even split."""
    cat = []
    for m in catalog(LEAGUES[lg][1]):
        if m["marketLength"] != 2 or (not m["playerProp"] and m["marketType"] not in MAIN):
            continue
        for i, o in enumerate(sorted(m["outcomes"], key=lambda z: z["outcomeId"])):
            cat.append((o["outcomeId"], m["marketId"], m["marketType"], m["period"], float(m["handicap"] or 0), str(o["outcomeName"]), i, bool(m["playerProp"])))
    cat = pl.DataFrame(cat, schema=["oid", "mid", "mtype", "period", "line", "name", "idx", "prop"], orient="row").unique("oid")
    G = games(lg)
    out = []
    for g in G.iter_rows(named=True):
        d = pl.read_parquet(ROOT / lg / f"{g['fixture_id']}.parquet").join(cat, on="oid").with_columns(
            t=pl.col("ts").str.to_datetime("%Y-%m-%dT%H:%M:%S", time_zone="UTC"))
        if not d.height:
            continue
        cuts = pl.DataFrame({"h": [*HOURS, CLOSE]}).with_columns(cut=pl.lit(g["start"]) - pl.duration(minutes=(pl.col("h") * 60).round().cast(pl.Int64)))
        s = (d.join(cuts, how="cross").filter(pl.col("t") <= pl.col("cut")).sort("t")
             .group_by("h", "book", "oid", "player").agg(pl.col("price").last(), pl.col("active").last(), pl.col("t").last(),
                                                         pl.col("mid", "mtype", "period", "line", "name", "idx", "prop").first(), pl.col("cut").first()))
        s = s.filter(pl.col("active") & (pl.col("price") > 1))
        k = ["h", "book", "mid", "player"]
        s = s.with_columns(n=pl.len().over(k), over=(1 / pl.col("price")).sum().over(k)).filter((pl.col("n") == 2) & (pl.col("over") < 1.25) & (pl.col("over") > 0.97))
        s = s.with_columns(p=1 / pl.col("price") - (pl.col("over") - 1) / 2, age=(pl.col("cut") - pl.col("t")).dt.total_minutes() / 60)
        pin = s.filter(pl.col("book") == "pinnacle").select("h", "oid", "player", "mid", "mtype", "period", "line", "name", "idx", "prop",
                                                             pl.col("p").alias("pin"), pl.col("over").alias("pin_over"), pl.col("age").alias("pin_age"))
        if not pin.height:
            continue
        for b in SHOP:
            pin = pin.join(s.filter(pl.col("book") == b).select("h", "oid", "player", pl.col("price").alias(f"{b}_dec"), pl.col("p").alias(f"{b}_p"),
                                                                pl.col("age").alias(f"{b}_age")), on=["h", "oid", "player"], how="left")
        close = pin.filter(pl.col("h") == CLOSE).select("oid", "player", pl.col("pin").alias("pin_close"))
        pin = pin.join(close, on=["oid", "player"], how="left")
        sc = {p: _score(lg, p, g) for p in pin["period"].unique()}
        won = [None if pr or sc[p] is None else _won(mt, nm, ln, sc[p]) for pr, p, mt, nm, ln in pin.select("prop", "period", "mtype", "name", "line").iter_rows()]
        out.append(pin.with_columns(won=pl.Series(won, dtype=pl.Float64), fixture_id=pl.lit(g["fixture_id"]), start=pl.lit(g["start"])))
    return pl.concat(out, how="vertical_relaxed") if out else pl.DataFrame()


def bets(S: pl.DataFrame) -> pl.DataFrame:
    """Each shop price as a bet: EV now and at Pinnacle's close on the same line, and the result."""
    x = pl.concat([S.filter(pl.col(f"{b}_dec").is_not_null()).with_columns(book=pl.lit(b), dec=pl.col(f"{b}_dec"), own=pl.col(f"{b}_p"), own_age=pl.col(f"{b}_age"))
                   .drop([c for c in S.columns if c.startswith(SHOP)]) for b in SHOP])
    return x.with_columns(ev=pl.col("pin") * pl.col("dec") - 1, evc=pl.col("pin_close") * pl.col("dec") - 1,
                          u=pl.when(pl.col("won") == 1).then(pl.col("dec") - 1).when(pl.col("won") == 0).then(-1.0))


def _clust(v: np.ndarray, g: np.ndarray) -> float:
    """Standard error of a mean, clustered by game."""
    if len(v) < 2:
        return float("nan")
    e = v - v.mean()
    _, inv = np.unique(g, return_inverse=True)
    return float(np.sqrt((np.bincount(inv, e) ** 2).sum()) / len(v))


def line(b: pl.DataFrame) -> str:
    c, r = b.filter(pl.col("evc").is_not_null()), b.filter(pl.col("u").is_not_null())
    s = f"n {b.height:5d} ({b['fixture_id'].n_unique()} games) EV {100 * b['ev'].mean():+5.1f}%"
    if c.height > 1:
        v = c["evc"].to_numpy()
        s += f" | close {100 * v.mean():+5.1f} ±{100 * _clust(v, c['fixture_id'].to_numpy()):.1f} on {c.height}, still + {100 * (v > 0).mean():.0f}%"
    if r.height > 1:
        v = r["u"].to_numpy()
        s += f" | result {100 * v.mean():+6.1f} ±{100 * _clust(v, r['fixture_id'].to_numpy()):.1f} on {r.height} ({int((v > 0).sum())}-{int((v < 0).sum())})"
    return s


def one_each(b: pl.DataFrame) -> pl.DataFrame:
    """The best price per game, hour, market type, period and player: alternates of one market are one opinion."""
    return b.sort("ev", descending=True).unique(["fixture_id", "h", "mtype", "period", "player"], keep="first", maintain_order=True)


def shop(lg: str, B: pl.DataFrame) -> None:
    print(f"\n===== {lg}: DraftKings/FanDuel against Pinnacle's no-vig, same line, one bet a market a game")
    plus = one_each(B.filter(pl.col("dec") < 6))
    for prop in (False, True):
        P = plus.filter(pl.col("prop") == prop)
        if not P.height:
            continue
        print(f"--- {'player props' if prop else 'lines'}: by hour before the start")
        for h in (*HOURS, CLOSE):
            for lo, hi in ((0.0, 0.02), (0.02, 0.05), (0.05, 0.5)):
                x = P.filter((pl.col("h") == h) & (pl.col("ev") > lo) & (pl.col("ev") <= hi))
                if x.height >= 15:
                    print(f"  {h:5.2f}h {100 * lo:2.0f}-{100 * hi:2.0f}%  {line(x)}")
        print("--- by market and period, EV 2%+, 12h / 3h / 1h before")
        for (mt, pr), x in sorted(P.filter(pl.col("ev") > 0.02).group_by("mtype", "period"), key=lambda z: z[0]):
            for h in (12.0, 3.0, 1.0):
                y = x.filter(pl.col("h") == h)
                if y.height >= 15:
                    print(f"  {mt:24s} {pr:15s} {h:4.0f}h  {line(y)}")


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _fit(X, y, g):
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-(X @ b)))
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(len(b))
        b = b + np.linalg.solve(H, X.T @ (y - p))
    p = 1 / (1 + np.exp(-(X @ b)))
    A = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(len(b)))
    s = X * (y - p)[:, None]
    _, inv = np.unique(g, return_inverse=True)
    cl = np.stack([np.bincount(inv, s[:, j]) for j in range(X.shape[1])], 1)
    return b, np.sqrt(np.diag(A @ (cl.T @ cl) @ A))


def who(lg: str, S: pl.DataFrame) -> None:
    print(f"\n===== {lg}: whose price tells more about the result (log loss on the same lines; joint fit, clustered by game)")
    T = S.filter((pl.col("idx") == 0) & pl.col("won").is_not_null() & ~pl.col("prop"))
    for h in (12.0, 3.0, 0.25):
        for b in SHOP:
            for (mt, full), x in sorted(T.filter((pl.col("h") == h) & pl.col(f"{b}_p").is_not_null()).with_columns(full=pl.col("period") == "result")
                                        .group_by("mtype", "full"), key=lambda z: (z[0][0], -z[0][1])):
                # one line a game and period: Pinnacle's closest to even
                x = x.with_columns(d=(pl.col("pin") - 0.5).abs()).sort("d").unique(["fixture_id", "period"], keep="first")
                if x.height < 120:
                    continue
                y, pp, pb, g = (x[c].to_numpy() for c in ("won", "pin", f"{b}_p", "fixture_id"))
                ll = lambda p: float(-(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1))).mean())
                w, se = _fit(np.c_[np.ones(len(y)), _logit(pp), _logit(pb) - _logit(pp)], y, g)
                print(f"  {h:5.2f}h {mt:18s} {'full game' if full else 'periods  '} {b[:2]}  n {x.height:4d}  logloss pin {ll(pp):.4f} {b[:2]} {ll(pb):.4f}"
                      f"  weight on {b[:2]}'s disagreement {w[2]:+.2f} ±{se[2]:.2f}  slope {w[1]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="coverage,shop,who")
    ap.add_argument("--leagues", default=",".join(LEAGUES))
    a = ap.parse_args()
    todo = a.study.split(",")
    pl.Config.set_tbl_rows(60)
    for lg in a.leagues.split(","):
        if not (ROOT / lg).exists() or not list((ROOT / lg).glob("*.parquet")):
            print(lg, "nothing in hand")
            continue
        S = snapshot(lg)
        if not S.height:
            print(lg, "no Pinnacle two-way prices")
            continue
        if "coverage" in todo:
            m = games(lg)
            print(f"\n{lg}: {m.height} games with prices, {m['hs'].is_not_null().sum()} matched a score; with Pinnacle {S['fixture_id'].n_unique()}, "
                  f"DraftKings {S.filter(pl.col('draftkings_p').is_not_null())['fixture_id'].n_unique()}, FanDuel {S.filter(pl.col('fanduel_p').is_not_null())['fixture_id'].n_unique()}")
            c = S.filter((pl.col("h") == CLOSE) & (pl.col("idx") == 0))
            print(c.group_by("prop", "mtype", "period").agg(games=pl.col("fixture_id").n_unique(), lines=pl.len(), dk=pl.col("draftkings_p").is_not_null().sum(),
                  fd=pl.col("fanduel_p").is_not_null().sum(), margin=(pl.col("pin_over").mean() - 1).round(3), said=pl.col("pin").mean().round(3),
                  won=pl.col("won").mean().round(3)).sort("games", descending=True).head(45))
        if "shop" in todo:
            shop(lg, bets(S))
        if "who" in todo:
            who(lg, S)


if __name__ == "__main__":
    main()

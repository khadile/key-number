"""What the market scan says (pipeline/market_scan.py): where do DraftKings and FanDuel hang a price worth taking?

For every two-way market at every hour before the start, DraftKings' and FanDuel's price against Pinnacle's no-vig chance
on the SAME line (half of Pinnacle's margin off each side, Shin's method), judged twice: at Pinnacle's close and by the
result. And, per market, who knows more: a joint fit of the result on each book's even-split chance (NBA props taught
that Pinnacle is not the sharp book everywhere).

Tallies only, never a price (the log is public). Studies, comma-separated:
    shop       the line-shopping rule by league, market, period and hour
    who        which book's price tells more about the result
    coverage   what is in hand and how many games matched a score
    lock       the rule at the builds' clock times, quarters and halves apart

    python -m pipeline.market_scan_study --study coverage,shop,who [--leagues ncaab,nhl]
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from statistics import NormalDist
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from pipeline.market_scan import LEAGUES, ROOT, catalog, match

HOURS = (24.0, 12.0, 6.0, 3.0, 1.0, 0.25)
CLOSE = 0.02          # hours: the last price a minute before the start
LATE = 0.1            # Pinnacle often pulls a college game a few minutes early: its price 6, else 15 minutes before, is the close then
# How far results land from the number (one standard deviation, full game: spread, total, team total): moves Pinnacle's
# closing number to a line it no longer hangs. Hockey and baseball scores are too lumpy for it.
SD = {"ncaab": (11.0, 17.0, 10.5), "ncaaf": (15.5, 16.0, 11.0), "nba": (12.5, 19.0, 13.0), "nfl": (12.8, 13.3, 9.5)}
FRAC = {"p1": .25, "p2": .25, "p3": .25, "p4": .25, "p1+p2": .5, "p3+p4": .5, "p3+p4+overtime": .5}
SHOP = ("draftkings", "fanduel")
ET = ZoneInfo("America/New_York")
MAIN = ("moneyline", "spreads", "totals", "teamtotals-team1", "teamtotals-team2", "1x2")


# --- games and scores ------------------------------------------------------------------------------------------

def games(lg: str) -> pl.DataFrame:
    """fixture_id -> start and the final score by period, matched on names within 30 hours."""
    fx: dict[str, dict] = {}
    for f in sorted(ROOT.glob(f"fixtures_{lg}_*.json")):
        for x in json.loads(f.read_text(encoding="utf-8")):
            fx[x["fixtureId"]] = x
    have = {p.stem for p in (ROOT / lg).glob("*.parquet")}
    find = match(lg)
    out = []
    for fid in have & set(fx):
        x = fx[fid]
        s = datetime.fromisoformat((x.get("trueStartTime") or x["startTime"]).replace("Z", "+00:00"))
        best = find(x["participant1Name"], x["participant2Name"], s)
        row = {"fixture_id": fid, "start": s, "match": best[0], "hs": None, "as": None, "hp": None, "ap": None, "espn_id": None}
        if best[0] >= 0.80:
            r, sw = best[1], best[2]
            row |= {"espn_id": best[1].get("espn_id"), "hs": r["as"] if sw else r["hs"], "as": r["hs"] if sw else r["as"], "hp": r["ap"] if sw else r["hp"], "ap": r["hp"] if sw else r["ap"]}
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

STAT = {"goals": ("goals",), "assists": ("assists",), "points": ("goals", "assists"), "shotsongoal": ("shots",), "saves": ("saves",), "blockedshots": ("blocks",)}


def boxes(lg: str) -> tuple[dict, dict]:
    """{player id: names} and {game: {name: stat line}} for the league whose props the builds do not already grade."""
    f, g = ROOT / "nhl_box.parquet", ROOT / "players_s15.json"
    if lg != "nhl" or not f.exists() or not g.exists():
        return {}, {}
    from pipeline.prop_players import _flip, norm
    raw = json.loads(g.read_text(encoding="utf-8"))
    raw = raw.get("participants", raw) if isinstance(raw, dict) else {}
    who = {p["playerId"]: norm(_flip(p["playerName"])) for v in raw.values() if isinstance(v, dict) for p in v.get("players", []) if p.get("playerName")}
    out: dict[str, dict] = {}
    for r in pl.read_parquet(f).iter_rows(named=True):
        out.setdefault(r["espn_id"], {})[norm(r["name"])] = r
    print(f"{lg}: {len(who)} player names, box scores for {len(out)} games")
    return who, out


def _prop(mtype: str, name: str, ln: float, who: str | None, bx: dict) -> float | None:
    ks = STAT.get(mtype.removeprefix("playertotals-"))
    if not ks or not who or not bx:
        return None
    r = bx.get(who)
    if r is None:    # Matt for Matthew: the only man in the game with that last name and first letter
        c = [v for k, v in bx.items() if k.split(" ")[-1] == who.split(" ")[-1] and k[:1] == who[:1]]
        r = c[0] if len(c) == 1 else None
    if r is None or any(r[k] is None for k in ks):
        return None
    d = sum(r[k] for k in ks) - ln
    return None if d == 0 else float((d > 0) == (name in ("Over", "over", "1")))


def _moved(lg: str, pin: pl.DataFrame, last: pl.DataFrame) -> pl.DataFrame:
    """pin_close for lines Pinnacle no longer hangs at the close: its closing number moved to the line on a normal curve."""
    if lg not in SD:
        return pin
    m = (last.filter(~pl.col("prop") & (pl.col("idx") == 0) & (pl.col("mtype") != "moneyline")).with_columns(d=(pl.col("pin") - 0.5).abs()).sort("d")
         .unique(["mtype", "period"], keep="first").select("mtype", "period", pl.col("line").alias("l0"), pl.col("pin").alias("p0")))
    if not m.height:
        return pin
    ref = {(a, b): (c, d) for a, b, c, d in m.iter_rows()}
    N, new = NormalDist(), []
    for mt, pr, ln, i, c, prop in pin.select("mtype", "period", "line", "idx", "pin_close", "prop").iter_rows():
        if c is None and not prop and (mt, pr) in ref:
            l0, p0 = ref[mt, pr]
            sd = SD[lg][0 if mt == "spreads" else 1 if mt == "totals" else 2] * (.5 if lg == "ncaab" and pr in ("p1", "p2") else FRAC.get(pr, 1.0)) ** .5
            step = (ln - l0) if mt == "spreads" else (l0 - ln)      # more points for the home side, or a lower number for the over
            q = N.cdf(N.inv_cdf(min(max(p0, .01), .99)) + step / sd)
            c = q if i == 0 else 1 - q
        new.append(c)
    return pin.with_columns(pin_close=pl.Series(new, dtype=pl.Float64))


def snapshot(lg: str, clock: tuple[float, ...] = ()) -> pl.DataFrame:
    """One row per game, hour, market and side: Pinnacle's no-vig chance now and at the close, each shop book's price and even split.
    With `clock` (hours of the day in New York, 10.75 = 10:45am) the moments are those times on game day, labelled 100 + the hour."""
    cat = []
    for m in catalog(LEAGUES[lg][1]):
        if m["marketLength"] != 2 or (not m["playerProp"] and m["marketType"] not in MAIN):
            continue
        for i, o in enumerate(sorted(m["outcomes"], key=lambda z: z["outcomeId"])):
            cat.append((o["outcomeId"], m["marketId"], m["marketType"], m["period"], float(m["handicap"] or 0), str(o["outcomeName"]), i, bool(m["playerProp"])))
    cat = pl.DataFrame(cat, schema=["oid", "mid", "mtype", "period", "line", "name", "idx", "prop"], orient="row").unique("oid")
    who, bx = boxes(lg)
    remap = {}
    if lg == "nhl":     # OddsPapi files FanDuel's totals and team totals as regulation; they are priced with overtime (0.1 points
        full = {(mt, ln, i): o for o, mt, pr, ln, i in cat.select("oid", "mtype", "period", "line", "idx").iter_rows() if pr == "result"}   # from Pinnacle's, 4 off its regulation price)
        remap = {o: full.get((mt, ln, i), -1) for o, mt, pr, ln, i in cat.select("oid", "mtype", "period", "line", "idx").iter_rows() if pr == "fulltime" and "totals" in mt}
    G = games(lg)
    out = []
    for g in G.iter_rows(named=True):
        d = pl.read_parquet(ROOT / lg / f"{g['fixture_id']}.parquet")
        if remap:
            d = d.with_columns(oid=pl.when(pl.col("book") == "fanduel").then(pl.col("oid").replace(remap)).otherwise(pl.col("oid")))
        d = d.join(cat, on="oid").with_columns(
            t=pl.col("ts").str.to_datetime("%Y-%m-%dT%H:%M:%S", time_zone="UTC"))
        if not d.height:
            continue
        cuts = pl.DataFrame({"h": [*(() if clock else HOURS), 0.25, LATE, CLOSE]}).unique().with_columns(cut=pl.lit(g["start"]) - pl.duration(minutes=(pl.col("h") * 60).round().cast(pl.Int64)))
        if clock:
            day = g["start"].astimezone(ET).replace(hour=0, minute=0, second=0, microsecond=0)
            at = [(100 + c, (day + timedelta(hours=c)).astimezone(timezone.utc)) for c in clock]
            at = [z for z in at if z[1] < g["start"] - timedelta(minutes=5)]
            if at:
                cuts = pl.concat([cuts, pl.DataFrame({"h": [z[0] for z in at], "cut": [z[1] for z in at]}).with_columns(pl.col("cut").cast(cuts["cut"].dtype))])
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
        last = pin.filter(pl.col("h") <= 0.25).sort("h")
        # one closing moment per market: a line pulled before it is not the close, the number that replaced it is
        last = last.filter(pl.col("h") == pl.col("h").min().over("mtype", "period", "player"))
        pin = pin.join(last.select("oid", "player", pl.col("pin").alias("pin_close")), on=["oid", "player"], how="left")
        pin = _moved(lg, pin, last)
        pin = pin.filter(pl.col("h") != LATE)
        sc = {p: _score(lg, p, g) for p in pin["period"].unique()}
        won = [(_prop(mt, nm, ln, who.get(pid), bx.get(g["espn_id"], {})) if p == "result" else None) if pr else None if sc[p] is None else _won(mt, nm, ln, sc[p])
               for pr, p, mt, nm, ln, pid in pin.select("prop", "period", "mtype", "name", "line", "player").iter_rows()]
        out.append(pin.with_columns(pin_close=pl.col("pin_close").cast(pl.Float64), won=pl.Series(won, dtype=pl.Float64), fixture_id=pl.lit(g["fixture_id"]), start=pl.lit(g["start"])))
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
    T = S.filter(pl.col("idx") == 0)
    for h in (12.0, 3.0, 0.25):
        for b in SHOP:
            for (mt, full), x in sorted(T.filter((pl.col("h") == h) & pl.col(f"{b}_p").is_not_null()).with_columns(full=pl.col("period") == "result")
                                        .group_by("mtype", "full"), key=lambda z: (z[0][0], -z[0][1])):
                # one line a game and period: Pinnacle's closest to even
                x = x.with_columns(d=(pl.col("pin") - 0.5).abs()).sort("d").unique(["fixture_id", "period", "player"], keep="first").filter(pl.col("won").is_not_null())
                if x.height < 120:
                    continue
                y, pp, pb, g = (x[c].to_numpy() for c in ("won", "pin", f"{b}_p", "fixture_id"))
                ll = lambda p: float(-(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1))).mean())
                w, se = _fit(np.c_[np.ones(len(y)), _logit(pp), _logit(pb) - _logit(pp)], y, g)
                print(f"  {h:5.2f}h {mt:24s} {'full game' if full else 'periods  '} {b[:2]}  n {x.height:4d}  logloss pin {ll(pp):.4f} {b[:2]} {ll(pb):.4f}"
                      f"  weight on {b[:2]}'s disagreement {w[2]:+.2f} ±{se[2]:.2f}  slope {w[1]:.2f}")


def side(lg: str, S: pl.DataFrame) -> None:
    """Every market's main line, each side: what Pinnacle said, how often it won, and what the better US price returned,
    in the two halves of the season. A standing lean in a price shows here, whatever the close thinks of it."""
    print(f"\n===== {lg}: each side of the main line at the better DraftKings/FanDuel price")
    T = S.filter(~pl.col("prop"))
    mid = T["start"].median()
    for h in (12.0, 1.0):
        x = T.filter(pl.col("h") == h)
        m = x.filter(pl.col("idx") == 0).with_columns(d=(pl.col("pin") - 0.5).abs()).sort("d").unique(["fixture_id", "mtype", "period"], keep="first").select("fixture_id", "mid")
        x = x.join(m, on=["fixture_id", "mid"]).with_columns(dec=pl.max_horizontal("draftkings_dec", "fanduel_dec")).filter(pl.col("dec").is_not_null())
        x = x.filter(pl.col("won").is_not_null())    # pushes go only after the main line is picked: dropped first, a 2-goal period
        # with a main line of 2 was read at 1.5 instead, and every such over won
        x = x.with_columns(u=pl.when(pl.col("won") == 1).then(pl.col("dec") - 1).otherwise(-1.0), late=pl.col("start") > mid,
                           own=pl.when(pl.col("mtype") == "spreads").then(pl.when(pl.col("idx") == 0).then(pl.col("line")).otherwise(-pl.col("line"))).otherwise(None))
        def show(nm, z):
            if z.height >= 80:
                g = z["fixture_id"].to_numpy()
                r = lambda q: f"{100 * q['u'].mean():+.1f}" if q.height else "-"
                gap = (z["won"] - z["pin"]).to_numpy()
                print(f"  {h:4.0f}h {nm:44s} n {z.height:4d} said {100 * z['pin'].mean():.1f} won {100 * z['won'].mean():.1f} (gap {100 * gap.mean():+.1f} ±{100 * _clust(gap, g):.1f})  returned {r(z)} ±{100 * _clust(z['u'].to_numpy(), g):.1f}%"
                      f"  early {r(z.filter(~pl.col('late')))} late {r(z.filter(pl.col('late')))}")
        for (mt, pr, i), z in sorted(x.group_by("mtype", "period", "idx"), key=lambda q: q[0]):
            nm = f"{mt} {pr} {({0: 'home', 1: 'away'} if mt in ('spreads', 'moneyline') else {0: 'over', 1: 'under'})[i]}"
            show(nm, z)
            if mt == "moneyline":
                for a, b in ((0, .2), (.2, .35), (.35, .5), (.5, .65), (.65, .8), (.8, 1)):
                    show(f"  {nm}, chance {a:.0%}-{b:.0%}", z.filter(pl.col("pin").is_between(a, b)))
            if mt == "spreads":
                for a, b in ((-60, -14.6), (-14.6, -7), (-7, -0.1), (0.1, 7), (7, 14.6), (14.6, 60)):
                    show(f"  {nm}, spread {a:g} to {b:g}", z.filter(pl.col("own").is_between(a, b)))
            if mt == "totals":
                q1, q2 = z["line"].quantile(1 / 3), z["line"].quantile(2 / 3)
                show(f"  {nm}, line to {q1:g}", z.filter(pl.col("line") <= q1))
                show(f"  {nm}, line above {q2:g}", z.filter(pl.col("line") > q2))


def cells(lg: str, S: pl.DataFrame) -> None:
    """The line-shopping bets (2%+ against Pinnacle) by market, period, book and side: the result in each half of the season,
    and the same bet at Pinnacle's price an hour before the start (it pulls many period markets before its close)."""
    print(f"\n===== {lg}: line shopping at 2%+, by market, period, book and side")
    B = bets(S).filter((pl.col("dec") < 6) & ~pl.col("prop"))
    hour = S.filter(pl.col("h") == 1.0).select("fixture_id", "oid", pl.col("pin").alias("pin_1h"))
    mid = B["start"].median()
    B = one_each(B.filter(pl.col("ev") > 0.02)).join(hour, on=["fixture_id", "oid"], how="left").with_columns(ev1=pl.col("pin_1h") * pl.col("dec") - 1, late=pl.col("start") > mid)
    for h in (12.0, 6.0, 3.0, 1.0):
        for (mt, pr, b, i), z in sorted(B.filter(pl.col("h") == h).group_by("mtype", "period", "book", "idx"), key=lambda q: q[0]):
            if z.height >= 12:
                nm = ({0: "home", 1: "away"} if mt in ("spreads", "moneyline") else {0: "over", 1: "under"})[i]
                r = lambda q: f"{100 * (q['u'].mean() or 0):+.0f} ({q['u'].drop_nulls().len()})"
                k = z["ev1"].drop_nulls()
                print(f"  {h:3.0f}h {mt:17s} {pr:14s} {b[:2]} {nm:5s} {line(z)} | at 1h {100 * (k.mean() or 0):+.1f} on {k.len()} | early {r(z.filter(~pl.col('late')))} late {r(z.filter(pl.col('late')))}")


def lock(lg: str) -> None:
    """The line-shopping rule as a board would run it: at the clock time of each build, quarters and halves apart from the full game."""
    S = snapshot(lg, (10.75, 17.75))
    B = one_each(bets(S).filter((pl.col("dec") < 6) & ~pl.col("prop")))
    # the last build before the game: evening if there is one, else morning
    late = B.filter(pl.col("h") >= 100).group_by("fixture_id").agg(pl.col("h").max().alias("lh"))
    Lk = B.join(late, on="fixture_id").filter(pl.col("h") == pl.col("lh")).with_columns(h=pl.lit(200.0)).drop("lh")
    B = pl.concat([B, Lk], how="diagonal_relaxed").with_columns(
        kind=pl.when(pl.col("period") == "result").then(pl.lit("full game")).when(pl.col("period").str.contains(r"\+")).then(pl.lit("half")).otherwise(pl.lit("quarter")),
        fam=pl.when(pl.col("mtype").str.starts_with("teamtotals")).then(pl.lit("team total")).otherwise(pl.col("mtype")),
        mon=pl.col("start").dt.convert_time_zone("America/New_York").dt.strftime("%Y-%m"))
    mid = S["start"].median()
    r = lambda q: f"{100 * (q['u'].mean() or 0):+.0f} ({q['u'].drop_nulls().len()})"
    halves = lambda z: f" | early {r(z.filter(pl.col('start') <= mid))} late {r(z.filter(pl.col('start') > mid))}"
    print(f"\n===== {lg}: line shopping at the builds' clock times (10:45am, 5:45pm ET, the last build before the game)")
    for h, nm in ((110.75, "10:45am"), (117.75, "5:45pm"), (200.0, "last build")):
        P = B.filter((pl.col("h") == h) & (pl.col("ev") > 0))
        for kind, x in sorted(P.group_by("kind"), key=lambda q: q[0]):
            for lo, hi in ((0, .01), (.01, .02), (.02, .03), (.03, .05), (.05, .5), (.02, .5)):
                y = x.filter((pl.col("ev") > lo) & (pl.col("ev") <= hi))
                if y.height >= 12:
                    print(f"  {nm:10s} {kind[0]:9s} {100 * lo:.0f}-{100 * hi:.0f}%  {line(y)}{halves(y)}")
    P = B.filter((pl.col("h") == 200.0) & (pl.col("ev") > 0.02) & (pl.col("kind") != "full game"))
    print("--- last build, 2%+, quarters and halves: by market, period, side, book, month, Pinnacle's age, price")
    P = P.with_columns(sd=pl.when(pl.col("mtype").is_in(["spreads", "moneyline"])).then(pl.when(pl.col("idx") == 0).then(pl.lit("home")).otherwise(pl.lit("away"))).otherwise(pl.when(pl.col("idx") == 0).then(pl.lit("over")).otherwise(pl.lit("under"))),
                       old=pl.when(pl.col("pin_age") < 1).then(pl.lit("Pinnacle moved <1h ago")).when(pl.col("pin_age") < 4).then(pl.lit("Pinnacle 1-4h")).otherwise(pl.lit("Pinnacle 4h+")),
                       bold=pl.when(pl.col("own_age") < 1).then(pl.lit("book moved <1h ago")).when(pl.col("own_age") < 4).then(pl.lit("book 1-4h")).otherwise(pl.lit("book 4h+")),
                       odds=pl.when(pl.col("dec") < 1.8).then(pl.lit("under 1.80")).when(pl.col("dec") <= 2.1).then(pl.lit("1.80-2.10")).otherwise(pl.lit("over 2.10")))
    for ks in (["fam"], ["period"], ["fam", "period"], ["fam", "period", "sd"], ["book"], ["mon"], ["old"], ["bold"], ["odds"]):
        for k, y in sorted(P.group_by(ks), key=lambda q: q[0]):
            if y.height >= 10:
                print(f"  {' '.join(k):38s} {line(y)}{halves(y)}")
    for n in (1, 2, 3):      # the best few a game, as a board would keep them
        y = P.sort("ev", descending=True).group_by("fixture_id", maintain_order=True).head(n)
        print(f"  best {n} a game{'':27s} {line(y)}{halves(y)}")
    # luck of the side, or the price? the same markets and sides at the same book when it did NOT beat Pinnacle
    A = bets(S).filter((pl.col("h") >= 100) & ~pl.col("prop") & (pl.col("period") != "result") & (pl.col("ev") <= 0) & pl.col("dec").is_between(1.8, 2.1))
    A = A.with_columns(d=(pl.col("pin") - .5).abs()).sort("d").unique(["fixture_id", "h", "mtype", "period", "book", "idx"], keep="first")
    print("--- the same sides when the book did not beat Pinnacle (price 1.80-2.10, main line)")
    for k, y in sorted(A.filter(pl.col("mtype") == "totals").group_by("period", "book", "idx"), key=lambda q: q[0]):
        print(f"  totals {k[0]:8s} {k[1][:2]} {('over', 'under')[k[2]]:5s}  {line(y)}{halves(y)}")
    # who is right when they disagree: the result on Pinnacle's chance and each book's, quarters and halves pooled
    T = S.filter((pl.col("h") >= 100) & (pl.col("idx") == 0) & ~pl.col("prop") & (pl.col("period") != "result") & pl.col("won").is_not_null())
    for b in SHOP:
        for mt in (None, "totals", "spreads", "moneyline", "teamtotals-team1", "teamtotals-team2"):
            x = T.filter(pl.col(f"{b}_p").is_not_null() & (pl.lit(mt is None) | (pl.col("mtype") == (mt or ""))))
            x = x.with_columns(d=(pl.col("pin") - .5).abs()).sort("d", "h", descending=[False, True]).unique(["fixture_id", "mtype", "period"], keep="first")
            if x.height >= 150:
                y, g = x["won"].to_numpy(), x["fixture_id"].to_numpy()
                w, se = _fit(np.c_[np.ones(len(y)), _logit(x["pin"].to_numpy()), _logit(x[f"{b}_p"].to_numpy()) - _logit(x["pin"].to_numpy())], y, g)
                print(f"  who is right, {mt or 'all'} {b[:2]}: n {len(y)}  intercept {w[0]:+.3f} ±{se[0]:.3f}  weight on the book's disagreement {w[2]:+.2f} ±{se[2]:.2f}")


def points(lg: str, S: pl.DataFrame) -> None:
    """How many points results land from Pinnacle's main number, an hour before: finer than wins and losses. By month."""
    print(f"\n===== {lg}: result minus Pinnacle's number, in points (home margin, total, team totals), and by month")
    G = {r["fixture_id"]: r for r in games(lg).iter_rows(named=True)}
    x = S.filter((pl.col("h") == 1.0) & (pl.col("idx") == 0) & ~pl.col("prop") & (pl.col("mtype") != "moneyline"))
    x = x.with_columns(d=(pl.col("pin") - .5).abs()).sort("d").unique(["fixture_id", "mtype", "period"], keep="first")
    sc = [_score(lg, p, G[f]) for f, p in x.select("fixture_id", "period").iter_rows()]
    val = [None if s is None else s[0] - s[1] + ln if mt == "spreads" else s[0] + s[1] - ln if mt == "totals" else s[0] - ln if mt.endswith("1") else s[1] - ln if mt.endswith("2") else None
           for s, mt, ln in zip(sc, x["mtype"], x["line"])]
    x = x.with_columns(miss=pl.Series(val, dtype=pl.Float64), mon=pl.col("start").dt.convert_time_zone("America/New_York").dt.strftime("%Y-%m")).filter(pl.col("miss").is_not_null())
    f = lambda z: f"{z['miss'].mean():+.2f} ±{(z['miss'].std() or 0) / max(z.height, 1) ** .5:.2f} ({z.height})"
    for (mt, pr), z in sorted(x.group_by("mtype", "period"), key=lambda q: q[0]):
        if z.height >= 60:
            print(f"  {mt:18s} {pr:8s} {f(z)}   " + "  ".join(f"{m} {f(q)}" for (m,), q in sorted(z.group_by(["mon"]), key=lambda q: q[0]) if q.height >= 15))


def props(lg: str, S: pl.DataFrame) -> None:
    """Player props, graded: each side at the better US price; and each book's word on the same line."""
    P = S.filter(pl.col("prop"))
    print(f"\n===== {lg}: player props graded {P.filter(pl.col('won').is_not_null()).height} of {P.height} sides")
    P = P.filter(pl.col("won").is_not_null())
    if not P.height:
        return
    mid = P["start"].median()
    P = P.with_columns(dec=pl.max_horizontal("draftkings_dec", "fanduel_dec"), late=pl.col("start") > mid)
    P = P.with_columns(u=pl.when(pl.col("won") == 1).then(pl.col("dec") - 1).otherwise(-1.0))
    for h in (6.0, 1.0):
        for (mt, i), z in sorted(P.filter((pl.col("h") == h) & pl.col("dec").is_not_null()).group_by("mtype", "idx"), key=lambda q: q[0]):
            for nm, q in ((" ", z), (" under 2.00", z.filter(pl.col("dec") < 2)), (" 2.00 and up", z.filter(pl.col("dec") >= 2))):
                if q.height >= 60:
                    g = q["fixture_id"].to_numpy()
                    print(f"  {h:.0f}h {mt:26s} {('over', 'under')[i]:5s}{nm:13s} n {q.height:4d} said {100 * q['pin'].mean():.1f} won {100 * q['won'].mean():.1f} ±{100 * _clust(q['won'].to_numpy(), g):.1f}"
                          f"  returned {100 * q['u'].mean():+.1f} ±{100 * _clust(q['u'].to_numpy(), g):.1f}%  early {100 * (q.filter(~pl.col('late'))['u'].mean() or 0):+.1f} late {100 * (q.filter(pl.col('late'))['u'].mean() or 0):+.1f}")


def move(lg: str, S: pl.DataFrame) -> None:
    """Does Pinnacle's price on a line move toward the shop books' disagreement by the close, and does a move it already made carry on?"""
    print(f"\n===== {lg}: does Pinnacle follow? its later move on its gap to each book; and on its own earlier move")
    T = S.filter((pl.col("idx") == 0) & ~pl.col("prop") & pl.col("pin_close").is_not_null())
    for h, h0 in ((12.0, 24.0), (6.0, 12.0), (3.0, 6.0), (1.0, 3.0)):
        x = T.filter(pl.col("h") == h).join(T.filter(pl.col("h") == h0).select("fixture_id", "mid", pl.col("pin").alias("p0")), on=["fixture_id", "mid"], how="left")
        for (mt, full), z in sorted(x.with_columns(full=pl.col("period") == "result").group_by("mtype", "full"), key=lambda q: (q[0][0], -q[0][1])):
            for nm, e in (("DraftKings' gap", pl.col("draftkings_p") - pl.col("pin")), ("FanDuel's gap", pl.col("fanduel_p") - pl.col("pin")), ("its own move", pl.col("pin") - pl.col("p0"))):
                q = z.with_columns(e=e, d=(pl.col("pin") - 0.5).abs()).filter(pl.col("e").is_not_null()).sort("d").unique(["fixture_id", "period"], keep="first")
                a, m = q["e"].to_numpy(), (q["pin_close"] - q["pin"]).to_numpy()
                if len(a) >= 120 and (a ** 2).sum() > 0:
                    b = (a * m).sum() / (a ** 2).sum()
                    _, inv = np.unique(q["fixture_id"].to_numpy(), return_inverse=True)
                    se = np.sqrt((np.bincount(inv, a * (m - b * a)) ** 2).sum()) / (a ** 2).sum()
                    print(f"  {h:3.0f}h {mt:18s} {'full game' if full else 'periods  '} {nm:16s} {b:+.2f} ±{se:.2f} (n {len(a)}, gap {100 * a.std():.1f} pts)")


def label(lg: str, S: pl.DataFrame) -> None:
    """Is each shop market really the period it is filed under? Its even split against Pinnacle's price for the same line
    in every period of that market type: the right period is the one it sits closest to."""
    print(f"\n===== {lg}: which Pinnacle period does each shop market match? (mean gap / mean absolute gap, points of the first side)")
    T = S.filter((pl.col("idx") == 0) & ~pl.col("prop") & (pl.col("h") == 1.0))
    for b in SHOP:
        a = T.filter(pl.col(f"{b}_p").is_not_null()).select("fixture_id", "mtype", "line", "period", pl.col(f"{b}_p").alias("q"))
        j = a.join(T.select("fixture_id", "mtype", "line", pl.col("period").alias("as"), "pin", "won"), on=["fixture_id", "mtype", "line"])
        both = j.group_by("fixture_id", "mtype", "line", "period").agg(pl.col("as").n_unique().alias("k"))
        for (mt, pr, z), x in sorted(j.join(both, on=["fixture_id", "mtype", "line", "period"]).filter(pl.col("k") >= 2).group_by("mtype", "period", "as"), key=lambda q: q[0]):
            if x.height >= 40 and pr in ("fulltime", "result") and z in ("fulltime", "result"):
                d = (x["q"] - x["pin"]).to_numpy() * 100
                w = x.filter(pl.col("won").is_not_null())
                print(f"  {b[:2]} {mt:18s} filed {pr:9s} vs Pinnacle {z:9s} n {x.height:4d}  {d.mean():+.2f} / {abs(d).mean():.2f}   book said {100 * w['q'].mean():.1f}, Pinnacle {100 * w['pin'].mean():.1f}, won under that period {100 * w['won'].mean():.1f}")
    B = one_each(bets(S).filter((pl.col("dec") < 6) & ~pl.col("prop") & (pl.col("h") == 1.0) & (pl.col("ev") > 0.02)))
    print(B.group_by("mtype", "period", "idx", "book").agg(pl.len().alias("bets"), (100 * pl.col("ev").mean()).round(1).alias("ev")).sort("bets", descending=True).head(16))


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
        if "lock" in todo:
            lock(lg)
        if todo == ["lock"]:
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
        if "label" in todo:
            label(lg, S)
        if "side" in todo:
            side(lg, S)
        if "cells" in todo:
            cells(lg, S)
        if "props" in todo:
            props(lg, S)
        if "points" in todo:
            points(lg, S)
        if "move" in todo:
            move(lg, S)


if __name__ == "__main__":
    main()

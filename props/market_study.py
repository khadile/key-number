"""Every NFL player-prop market the archive holds, not only the four the board prices (2026-12-25 scan).

data/oddspapi/props keeps every full-game prop at Pinnacle, DraftKings and FanDuel all season: attempts, completions,
carries, touchdown passes, interceptions, longest plays, kicking points, tackles, sacks. For each type, this season only,
at the board's lock and an hour before kickoff:
- what each book's over said (no-vig) against how often it hit, and what every over / every under returned at the
  better of DraftKings and FanDuel;
- the line-shopping rule against Pinnacle's no-vig on the same number, at Pinnacle's close and by the result;
- the same against the OTHER US book where Pinnacle hangs nothing;
- whose price tells more about the result.
Tallies only, never a price (research.yml's log is public).

    python -m props.market_study
"""
import sys
from datetime import timedelta

import numpy as np
import polars as pl

from config import CLEAN
from pipeline.market_scan_study import _clust, _fit, _logit
from pipeline.odds_history import PROPS, fixture_index
from props.pricing import lock_time

SEASON = 2026
US = ("draftkings", "fanduel")


def actuals() -> pl.DataFrame:
    """game_id, gsis_id, market type -> what the player did (played players only)."""
    import nflreadpy as nr
    s = nr.load_player_stats([SEASON]).with_columns(pl.selectors.numeric().fill_null(0))
    p = nr.load_pbp([SEASON]).select("game_id", "passer_player_id", "receiver_player_id", "rusher_player_id", "complete_pass", "passing_yards",
                                     "receiving_yards", "rushing_yards", "sack", "sack_player_id", "half_sack_1_player_id", "half_sack_2_player_id")
    longest = lambda who, yds: (p.filter(pl.col(who).is_not_null() & pl.col(yds).is_not_null()).group_by("game_id", pl.col(who).alias("player_id"))
                                .agg(pl.col(yds).max().alias(f"long_{yds}")))
    s = s.join(longest("passer_player_id", "passing_yards"), on=["game_id", "player_id"], how="left")
    s = s.join(longest("rusher_player_id", "rushing_yards"), on=["game_id", "player_id"], how="left")
    s = s.join(longest("receiver_player_id", "receiving_yards"), on=["game_id", "player_id"], how="left")
    c = pl.col
    M = {
        "passyards": (c("passing_yards"), c("attempts") > 0), "passattempts": (c("attempts"), c("attempts") > 0),
        "passcompletions": (c("completions"), c("attempts") > 0), "tdpasses": (c("passing_tds"), c("attempts") > 0),
        "interceptions": (c("passing_interceptions"), c("attempts") > 0),
        "longestpasscomp": (c("long_passing_yards").fill_null(0), c("attempts") > 0),
        "rushyards": (c("rushing_yards"), c("position").is_in(["RB", "QB", "FB", "WR", "TE"])), "rushattempts": (c("carries"), c("position").is_in(["RB", "QB", "FB"])),
        "longestrushyards": (c("long_rushing_yards").fill_null(0), c("carries") > 0),
        "receivingyards": (c("receiving_yards"), c("position").is_in(["RB", "WR", "TE", "FB"])), "receptions": (c("receptions"), c("position").is_in(["RB", "WR", "TE", "FB"])),
        "kickingpoints": (3 * c("fg_made") + c("pat_made"), c("position") == "K"), "fieldgoals": (c("fg_made"), c("position") == "K"),
        "tacass": (c("def_tackles_solo") + c("def_tackles_with_assist") + c("def_tackle_assists"), c("position_group").is_in(["LB", "DB", "DL"])),
        "assists": (c("def_tackles_with_assist") + c("def_tackle_assists"), c("position_group").is_in(["LB", "DB", "DL"])),
        "sacks": (c("def_sacks"), c("position_group").is_in(["LB", "DB", "DL"])),
        "rushtd": (c("rushing_tds"), c("carries") > 0), "td": (c("rushing_tds") + c("receiving_tds"), c("position").is_in(["RB", "WR", "TE", "FB", "QB"])),
    }
    return pl.concat([s.filter(ok).select("game_id", "week", pl.col("player_id").alias("gsis_id"), pl.lit(k).alias("mk"), v.cast(pl.Float64).alias("y"))
                      for k, (v, ok) in M.items()])


def lines_at(P: pl.DataFrame, cut: pl.Expr) -> pl.DataFrame:
    """Every two-sided line showing at `cut`: over and under, each book, with the no-vig over (half the margin off each side)."""
    k = ["game_id", "book", "mk", "gsis_id", "handicap"]
    last = (P.filter(pl.col("ts") <= cut).sort("ts").group_by(k + ["outcome"]).agg(pl.col("price").last(), pl.col("active").last()).filter(pl.col("active") & (pl.col("price") > 1)))
    o = last.filter(pl.col("outcome") == "Over").select(*k, pl.col("price").alias("over"))
    u = last.filter(pl.col("outcome") == "Under").select(*k, pl.col("price").alias("under"))
    x = o.join(u, on=k).with_columns(m=1 / pl.col("over") + 1 / pl.col("under") - 1).filter(pl.col("m").is_between(-0.02, 0.25))
    return x.with_columns(p=1 / pl.col("over") - pl.col("m") / 2)


def rep(u: np.ndarray, g: np.ndarray) -> str:
    return f"{100 * u.mean():+6.1f} ±{100 * _clust(u, g):4.1f}"


LEADS = (("rushattempts", "under"), ("rushyards", "under"), ("longestrushyards", "under"), ("passyards", "over"), ("receivingyards", "over"), ("longestpasscomp", "over"))


def leads(AT: dict[str, pl.DataFrame], A: pl.DataFrame) -> None:
    """The one-sided leads the main study turned up, cut a few ways fixed in advance: position, favorite or underdog,
    size of the line, three-week blocks, book, and whether the price was already moving that way."""
    import nflreadpy as nr
    pos = nr.load_player_stats([SEASON]).select("game_id", pl.col("player_id").alias("gsis_id"), "position", "team").unique(["game_id", "gsis_id"])
    g = pl.read_parquet(CLEAN / "games.parquet").filter(pl.col("season") == SEASON).select("game_id", "home_team", "spread_line", "total_line")
    k = ["game_id", "mk", "gsis_id"]
    C = AT["close"].filter(pl.col("book") == "pinnacle").select(*k, "handicap", pl.col("p").alias("pc"))
    for name in ("the lock", "an hour before"):
        Q = AT[name].join(A, on=k, how="inner").join(pos, on=["game_id", "gsis_id"]).filter((pl.col("position") == "QB") & pl.col("mk").is_in(["rushattempts", "rushyards"]) & (pl.col("y") != pl.col("handicap")))
        Q = Q.join(g, on="game_id").with_columns(fav=pl.when(pl.col("team") == pl.col("home_team")).then(pl.col("spread_line")).otherwise(-pl.col("spread_line")))
        print(f"\n######## quarterbacks' runs, under, at {name}")
        for bk in (*US, "pinnacle"):
            q0 = Q.filter(pl.col("book") == bk).sort((pl.col("p") - 0.5).abs()).unique(k, keep="first").with_columns(win=pl.col("y") < pl.col("handicap"))
            q0 = q0.with_columns(u=pl.when(pl.col("win")).then(pl.col("under") - 1).otherwise(-1.0))
            for mk in ("rushattempts", "rushyards"):
                q = q0.filter(pl.col("mk") == mk)
                if q.height < 60:
                    continue
                per = q.group_by("gsis_id").agg(pl.len().alias("n"), pl.col("u").sum()).sort("u")
                t = q["handicap"].quantile(0.5)
                print(f"--- {bk} {mk}: {q.height} bets, {per.height} quarterbacks ({(per['u'] > 0).sum()} of them ahead), units {q['u'].sum():+.1f}, without the best three {per['u'][:-3].sum():+.1f} on {per['n'][:-3].sum()}, "
                      f"weighing each quarterback once {100 * (per['u'] / per['n']).mean():+.1f}%; line minus actual, median {(q['handicap'] - q['y']).median():+.1f}")
                for nm, z in (("all", q), *[(f"weeks {a}-{a + 3}", q.filter(pl.col("week").is_between(a, a + 3))) for a in (1, 5, 9, 13)], ("line to the median", q.filter(pl.col("handicap") <= t)), ("line above", q.filter(pl.col("handicap") > t)),
                              ("favored by 3+", q.filter(pl.col("fav") >= 3)), ("within 3", q.filter(pl.col("fav").abs() < 3)), ("underdog 3+", q.filter(pl.col("fav") <= -3)), ("price under -120", q.filter(pl.col("under") < 1.833)), ("price -120 or better", q.filter(pl.col("under") >= 1.833))):
                    if z.height >= 12:
                        print(f"  {nm:20s} n {z.height:4d}  under said {100 * (1 - z['p'].mean()):.1f} won {100 * z['win'].mean():.1f}  result {rep(z['u'].to_numpy(), z['game_id'].to_numpy())}%")
        if "--qb" in sys.argv:
            continue
        L = AT[name].join(A, on=k, how="inner").join(pos, on=["game_id", "gsis_id"], how="left").join(g, on="game_id", how="left")
        L = L.with_columns(fav=pl.when(pl.col("team") == pl.col("home_team")).then(pl.col("spread_line")).otherwise(-pl.col("spread_line")))
        main = L.filter(pl.col("book").is_in(US)).sort((pl.col("p") - 0.5).abs()).unique([*k, "book"], keep="first")
        print(f"\n######## leads at {name}")
        for mk, side in LEADS:
            x = main.filter(pl.col("mk") == mk)
            b = x.sort(["handicap", side], descending=[side == "under", True]).unique(k, keep="first", maintain_order=True).filter(pl.col("y") != pl.col("handicap"))
            b = b.with_columns(win=(pl.col("y") > pl.col("handicap")) == (side == "over"))
            b = b.with_columns(u=pl.when(pl.col("win")).then(pl.col(side) - 1).otherwise(-1.0)).join(C, on=[*k, "handicap"], how="left")
            b = b.with_columns(evc=(pl.col("pc") if side == "over" else 1 - pl.col("pc")) * pl.col(side) - 1)
            t = b["handicap"].quantile(1 / 3), b["handicap"].quantile(2 / 3)
            med = (b["handicap"] - b["y"]).to_numpy()
            print(f"--- {mk} {side}: line minus actual, mean {med.mean():+.2f} median {np.median(med):+.1f}")
            cuts = [("all", b), *[(f"pos {p}", b.filter(pl.col("position") == p)) for p in ("QB", "RB", "WR", "TE")],
                    ("favored by 3+", b.filter(pl.col("fav") >= 3)), ("within 3", b.filter(pl.col("fav").abs() < 3)), ("underdog 3+", b.filter(pl.col("fav") <= -3)),
                    (f"line to {t[0]:g}", b.filter(pl.col("handicap") <= t[0])), (f"line to {t[1]:g}", b.filter((pl.col("handicap") > t[0]) & (pl.col("handicap") <= t[1]))), ("line above", b.filter(pl.col("handicap") > t[1])),
                    *[(f"weeks {a}-{a + 2}", b.filter(pl.col("week").is_between(a, a + 2))) for a in range(1, 17, 3)],
                    *[(f"at {q}", b.filter(pl.col("book") == q)) for q in US],
                    ("plus money", b.filter(pl.col(side) >= 2)), ("minus money", b.filter(pl.col(side) < 2))]
            for nm, z in cuts:
                if z.height >= 25:
                    c = z.filter(pl.col("evc").is_not_null())
                    print(f"  {nm:16s} n {z.height:4d}  won {100 * z['win'].mean():.1f}  result {rep(z['u'].to_numpy(), z['game_id'].to_numpy())}%  at the close {100 * c['evc'].mean() if c.height else float('nan'):+.1f}% ({c.height})")


def walk(AT: dict[str, pl.DataFrame], A: pl.DataFrame) -> None:
    """Would learning each market's over bias from EARLIER weeks only have paid? Every market x position group, none
    picked by hand: a shift on the log-odds of the reference price (Pinnacle's no-vig on that number, else the bet
    book's own), prior N(0, tau), weeks decayed by half-life; a bet when the shifted chance beats the price."""
    import nflreadpy as nr
    pos = nr.load_player_stats([SEASON]).select("game_id", pl.col("player_id").alias("gsis_id"), "position").unique(["game_id", "gsis_id"])
    k = ["game_id", "mk", "gsis_id"]
    for name in ("the lock", "an hour before"):
        L = AT[name].join(A, on=k, how="inner").join(pos, on=["game_id", "gsis_id"]).filter(pl.col("y") != pl.col("handicap"))
        L = L.join(L.filter(pl.col("book") == "pinnacle").select(*k, "handicap", pl.col("p").alias("pp")), on=[*k, "handicap"], how="left")
        L = L.with_columns(ref=pl.coalesce("pp", "p"), grp=pl.col("mk") + " " + pl.when(pl.col("position") == "FB").then(pl.lit("RB")).otherwise(pl.col("position")).fill_null("?"), hit=(pl.col("y") > pl.col("handicap")).cast(pl.Float64))
        one = L.sort((pl.col("p") - 0.5).abs()).unique([*k, "book"], keep="first").filter(pl.col("book").is_in(US))
        learn = one.sort((pl.col("ref") - 0.5).abs()).unique(k, keep="first")
        print(f"\n######## learned over shifts, walk-forward, at {name}")
        for tau, hl in ((0.15, 6.0), (0.25, 6.0), (0.25, 3.0), (0.25, 99.0)):
            bets = []
            for w in range(4, 17):
                past, now = learn.filter(pl.col("week") < w), one.filter(pl.col("week") == w)
                b = {}
                for (gr,), x in past.group_by("grp"):
                    z, y, wt = _logit(x["ref"].to_numpy()), x["hit"].to_numpy(), 0.5 ** ((w - x["week"].to_numpy()) / hl)
                    s = 0.0
                    for _ in range(20):
                        q = 1 / (1 + np.exp(-(z + s)))
                        s += (np.sum(wt * (y - q)) - s / tau ** 2) / (np.sum(wt * q * (1 - q)) + 1 / tau ** 2)
                    b[gr] = s
                now = now.with_columns(b=pl.col("grp").replace_strict(b, default=0.0, return_dtype=pl.Float64)).with_columns(q=1 / (1 + (-((pl.col("ref") / (1 - pl.col("ref"))).log() + pl.col("b"))).exp()))
                for side in ("over", "under"):
                    c = pl.col("q") if side == "over" else 1 - pl.col("q")
                    bets.append(now.with_columns(side=pl.lit(side), dec=pl.col(side), ev=c * pl.col(side) - 1, win=pl.col("hit") == (1.0 if side == "over" else 0.0)))
            B = pl.concat(bets).sort("ev", descending=True).unique(k, keep="first", maintain_order=True).with_columns(u=pl.when(pl.col("win")).then(pl.col("dec") - 1).otherwise(-1.0))
            print(f"--- prior sd {tau}, half-life {hl:g} weeks")
            sh = B.filter(pl.col("ev") > 0.02)
            for nm, x in (("0-2%", B.filter(pl.col("ev").is_between(0, 0.02))), ("2-4%", B.filter(pl.col("ev").is_between(0.02, 0.04))), ("4%+", B.filter(pl.col("ev") > 0.04)), ("2%+ weeks 4-9", sh.filter(pl.col("week") < 10)),
                          ("2%+ weeks 10-16", sh.filter(pl.col("week") >= 10)), ("2%+ one a player", sh.unique(["game_id", "gsis_id"], keep="first", maintain_order=True)),
                          *([(f"2%+ {g}", sh.filter(pl.col("grp") == g)) for g in sorted(sh["grp"].unique())] if (tau, hl) == (0.25, 6.0) else [])):
                if x.height >= 20:
                    print(f"  {nm:26s} n {x.height:4d}  EV {100 * x['ev'].mean():+.1f}%  result {rep(x['u'].to_numpy(), x['game_id'].to_numpy())}%  overs {100 * (x['side'] == 'over').mean():.0f}%")
            if hl == 6.0:
                print("  shifts now: " + ", ".join(f"{g} {100 * (1 / (1 + np.exp(-v)) - 0.5):+.1f}" for g, v in sorted(b.items(), key=lambda z: z[1]) if abs(v) > 0.06))


def main() -> None:
    if not (CLEAN / "games.parquet").exists():
        from pipeline.clean import build_games
        CLEAN.mkdir(parents=True, exist_ok=True)
        build_games().write_parquet(CLEAN / "games.parquet")
    from pipeline import prop_players
    if not (CLEAN / "prop_players.parquet").exists():
        prop_players.main()
    idx = fixture_index().with_columns(kickoff=pl.col("start").str.to_datetime(time_zone="UTC"))
    who = pl.read_parquet(CLEAN / "prop_players.parquet").select(pl.col("op_id").alias("player"), "gsis_id")
    A = actuals()
    parts: dict[str, list] = {"the lock": [], "an hour before": [], "close": []}
    for r in idx.iter_rows(named=True):      # game by game: the archive's in-game ticks do not fit in memory at once
        f = PROPS / f"{r['fixture_id']}.parquet"
        if not f.exists():
            continue
        ko = r["kickoff"]
        P = (pl.scan_parquet(f).filter(pl.col("market").str.starts_with("playertotals-")).select("book", "market", "handicap", "outcome", "player", "ts", "price", "active")
             .with_columns(pl.col("ts").cast(pl.String).str.slice(0, 19).str.replace("T", " ").str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC"))
             .filter(pl.col("ts") < ko).collect())
        P = P.join(who, on="player").with_columns(game_id=pl.lit(r["game_id"]), mk=pl.col("market").str.replace("playertotals-", ""))
        if P.height:
            for nm, cut in (("the lock", lock_time(ko)), ("an hour before", ko - timedelta(hours=1)), ("close", ko - timedelta(minutes=2))):
                parts[nm].append(lines_at(P, pl.lit(cut)))
    AT = {k: pl.concat(v) for k, v in parts.items()}
    print(f"{len(parts['close'])} games; players by type at the close: "
          + ", ".join(f"{k} {n}" for k, n in AT["close"].group_by("mk").agg(pl.struct('game_id', 'gsis_id').n_unique().alias('n')).sort("n", descending=True).iter_rows()))
    C = AT["close"]
    pinc = C.filter(pl.col("book") == "pinnacle").select("game_id", "mk", "gsis_id", "handicap", pl.col("p").alias("pc"))
    pinc_m = (C.filter(pl.col("book") == "pinnacle").sort((pl.col("p") - 0.5).abs()).unique(["game_id", "mk", "gsis_id"], keep="first")
              .select("game_id", "mk", "gsis_id", pl.col("handicap").alias("lc")))
    if "--walk" in sys.argv:
        return walk(AT, A)
    if "--leads" in sys.argv:
        return leads(AT, A)
    for name in ("the lock", "an hour before"):
        L = AT[name].join(A, on=["game_id", "mk", "gsis_id"], how="inner")
        k = ["game_id", "mk", "gsis_id"]
        main = L.sort((pl.col("p") - 0.5).abs()).unique([*k, "book"], keep="first")
        print(f"\n######## at {name}")
        print("--- each book's main line: the over's no-vig chance against how often it hit (pushes out)")
        for (mk, book), x in sorted(main.filter(pl.col("y") != pl.col("handicap")).group_by("mk", "book"), key=lambda z: z[0]):
            if x.height >= 60:
                hit = (x["y"] > x["handicap"]).cast(float).to_numpy()
                h1 = x.with_columns(h=pl.Series(hit)).group_by(pl.col("week") <= 8).agg((pl.col("h").mean() - pl.col("p").mean()) * 100).sort("week")["h"].to_list()
                print(f"  {mk:16s} {book[:9]:9s} n {x.height:4d}  margin {100 * x['m'].mean():4.1f}%  said {100 * x['p'].mean():.1f}  hit {100 * hit.mean():.1f}  gap {rep(hit - x['p'].to_numpy(), x['game_id'].to_numpy())}"
                      f"   weeks 9+ / 1-8: {' / '.join(f'{v:+.1f}' for v in h1)}")
        print("--- every over and every under at the better US price (one a player: the main line's best number for that side)")
        us = main.filter(pl.col("book").is_in(US))
        for (mk,), x in sorted(us.group_by("mk"), key=lambda z: z[0]):
            for side in ("over", "under"):
                b = x.sort(["handicap", side], descending=[side == "under", True]).unique(k, keep="first", maintain_order=True).filter(pl.col("y") != pl.col("handicap"))
                if b.height < 60:
                    continue
                won = (b["y"] > b["handicap"]).to_numpy() == (side == "over")
                u = np.where(won, b[side].to_numpy() - 1, -1.0)
                late = b["week"].to_numpy() >= 9
                print(f"  {mk:16s} {side:5s} n {b.height:4d}  {rep(u, b['game_id'].to_numpy())}%   weeks 1-8 {100 * u[~late].mean() if (~late).any() else 0:+.1f}  9+ {100 * u[late].mean() if late.any() else 0:+.1f}")
        for ref in ("pinnacle", "the other US book"):
            print(f"--- line shopping against {ref}'s no-vig, same number, best side and book a player")
            bets = []
            for b in US:
                r = "pinnacle" if ref == "pinnacle" else [z for z in US if z != b][0]
                x = L.filter(pl.col("book") == b).join(L.filter(pl.col("book") == r).select(*k, "handicap", pl.col("p").alias("pr")), on=[*k, "handicap"])
                for side in ("over", "under"):
                    q = pl.col("pr") if side == "over" else 1 - pl.col("pr")
                    bets.append(x.with_columns(side=pl.lit(side), dec=pl.col(side), ev=q * pl.col(side) - 1, bk=pl.lit(b)))
            B = pl.concat(bets).join(pinc, on=[*k, "handicap"], how="left").sort("ev", descending=True).unique(k, keep="first", maintain_order=True)
            B = B.filter(pl.col("y") != pl.col("handicap")).with_columns(win=(pl.col("y") > pl.col("handicap")) == (pl.col("side") == "over"),
                qc=pl.when(pl.col("side") == "over").then(pl.col("pc")).otherwise(1 - pl.col("pc")))
            B = B.with_columns(u=pl.when(pl.col("win")).then(pl.col("dec") - 1).otherwise(-1.0), evc=pl.col("qc") * pl.col("dec") - 1)
            groups = [("ALL 0-2%", B.filter(pl.col("ev").is_between(0, 0.02))), ("ALL 2-4%", B.filter(pl.col("ev").is_between(0.02, 0.04))),
                      ("ALL 4%+", B.filter(pl.col("ev") > 0.04)), ("2%+ overs", B.filter((pl.col("ev") > 0.02) & (pl.col("side") == "over"))),
                      ("2%+ unders", B.filter((pl.col("ev") > 0.02) & (pl.col("side") == "under"))),
                      ("2%+ weeks 1-8", B.filter((pl.col("ev") > 0.02) & (pl.col("week") <= 8))), ("2%+ weeks 9+", B.filter((pl.col("ev") > 0.02) & (pl.col("week") > 8)))]
            groups += [(f"2%+ {mk}", B.filter((pl.col("ev") > 0.02) & (pl.col("mk") == mk))) for mk in sorted(B["mk"].unique())]
            for nm, x in groups:
                if x.height >= 15:
                    c = x.filter(pl.col("evc").is_not_null())
                    print(f"  {nm:22s} n {x.height:4d}  EV {100 * x['ev'].mean():+5.1f}%  close {rep(c['evc'].to_numpy(), c['game_id'].to_numpy()) if c.height > 2 else '-'}% ({c.height})"
                          f"  result {rep(x['u'].to_numpy(), x['game_id'].to_numpy())}%  said {100 * (x['ev'] + 1).to_numpy().dot(1 / x['dec'].to_numpy()) / x.height:.1f} won {100 * x['win'].mean():.1f}")
        print("--- whose price: result on Pinnacle's chance and the US book's disagreement with it, same number")
        for b in US:
            x0 = L.filter(pl.col("book") == b).join(L.filter(pl.col("book") == "pinnacle").select(*k, "handicap", pl.col("p").alias("pr")), on=[*k, "handicap"]).filter(pl.col("y") != pl.col("handicap"))
            x0 = x0.sort((pl.col("pr") - 0.5).abs()).unique(k, keep="first")
            for nm, x in [("all", x0)] + [(m, x0.filter(pl.col("mk") == m)) for m in sorted(x0["mk"].unique())]:
                if x.height >= 150:
                    y = (x["y"] > x["handicap"]).cast(float).to_numpy()
                    w, se = _fit(np.c_[np.ones(len(y)), _logit(x["pr"].to_numpy()), _logit(x["p"].to_numpy()) - _logit(x["pr"].to_numpy())], y, x["game_id"].to_numpy())
                    print(f"  {b[:9]:9s} {nm:16s} n {x.height:4d}  over shift {w[0]:+.3f} ±{se[0]:.3f}  Pinnacle slope {w[1]:.2f} ±{se[1]:.2f}  weight on {b[:2]}'s disagreement {w[2]:+.2f} ±{se[2]:.2f}")
        mv = main.filter(pl.col("book").is_in(US)).join(main.filter(pl.col("book") == "pinnacle").select(*k, pl.col("handicap").alias("lp")), on=k).join(pinc_m, on=k)
        for (b,), x in mv.group_by("book"):
            g, m = (x["handicap"] - x["lp"]).to_numpy(), (x["lc"] - x["lp"]).to_numpy()
            keep = x["mk"].is_in(["passyards", "rushyards", "receivingyards"]).to_numpy() & (g != 0)
            if keep.sum() > 50:
                print(f"  Pinnacle's yardage number moved {100 * (g[keep] * m[keep]).sum() / (g[keep] ** 2).sum():+.0f}% of the way to {b}'s different number by the close ({keep.sum()})")


if __name__ == "__main__":
    main()

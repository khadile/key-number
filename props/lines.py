"""Player prop lines from the OddsPapi archive (data/oddspapi/props/).

The archive holds every price change for every prop line at Pinnacle,
DraftKings and FanDuel, pregame and in-game. Books post a main line (Over and
Under at one number) plus alternate overs; the main line is the one priced on
both sides, closest to even. `main_lines` reads it at any moment.

Prices are decimal odds. `p_over` is the no-vig chance of the over at that
book (both sides' implied probabilities scaled to sum to one).
"""
import glob
from datetime import timedelta

import polars as pl

from config import CLEAN
from pipeline.odds_history import PROPS, fixture_index

MARKET_OF = {"playertotals-passyards": "pass_yds", "playertotals-rushyards": "rush_yds",
             "playertotals-receivingyards": "rec_yds", "playertotals-receptions": "receptions"}
KEYS = ["game_id", "book", "market", "gsis_id"]


def load(game_ids: list[str] | None = None, pregame_only: bool = True, markets: dict[str, str] = MARKET_OF, gsis: list[str] | None = None) -> pl.DataFrame:
    """Price points for the four main markets (or `markets`), keyed by nflverse game and player ids; `gsis`: only these players."""
    idx = fixture_index().with_columns(kickoff=pl.col("start").str.to_datetime(time_zone="UTC"))
    if game_ids is not None:
        idx = idx.filter(pl.col("game_id").is_in(game_ids))
    files = [PROPS / f"{fid}.parquet" for fid in idx["fixture_id"] if (PROPS / f"{fid}.parquet").exists()]
    if not files:
        return pl.DataFrame()
    players = pl.read_parquet(CLEAN / "prop_players.parquet").select(pl.col("op_id").alias("player"), "gsis_id")
    if gsis is not None:
        players = players.filter(pl.col("gsis_id").is_in(gsis))
    P = (pl.scan_parquet(files).filter(pl.col("market").is_in(list(markets)) & (pl.lit(gsis is None) | pl.col("player").is_in(players["player"].to_list())))
         .with_columns(market=pl.col("market").replace_strict(markets))
         .collect()
         .join(idx.select("fixture_id", "game_id", "kickoff"), on="fixture_id")
         .join(players, on="player", how="inner"))
    if pregame_only:
        P = P.filter(pl.col("ts") < pl.col("kickoff"))
    return P.drop("fixture_id", "player")


def main_lines(P: pl.DataFrame, cut: pl.Expr) -> pl.DataFrame:
    """Each (game, book, market, player)'s main line as of `cut` (an expression,
    e.g. pl.col("kickoff") - 5 minutes, or a per-game column joined onto P).

    Every (line, side) keeps its last record at or before the cut; a line whose
    last record is inactive had been pulled. Of the lines priced on both sides,
    the main one is closest to even; equal gaps break on the line, so a rerun
    gives the same answer."""
    last = (P.filter(pl.col("ts") <= cut)
            .sort(["ts", "active", "price"], descending=[False, True, False], maintain_order=True)
            .group_by(KEYS + ["handicap", "outcome"])
            .agg(pl.col("price").last(), pl.col("active").last(), pl.col("ts").last().alias("seen"))
            .filter(pl.col("active")))
    o = last.filter(pl.col("outcome") == "Over").select(KEYS + ["handicap", pl.col("price").alias("over"), pl.col("seen").alias("so")])
    u = last.filter(pl.col("outcome") == "Under").select(KEYS + ["handicap", pl.col("price").alias("under"), pl.col("seen").alias("su")])
    pair = o.join(u, on=KEYS + ["handicap"]).with_columns(
        gap=(1 / pl.col("over") - 1 / pl.col("under")).abs(),
        p_over=(1 / pl.col("over")) / (1 / pl.col("over") + 1 / pl.col("under")),
        seen=pl.max_horizontal("so", "su"))
    return (pair.sort(["gap", "handicap"]).group_by(KEYS, maintain_order=True).first()
            .select(KEYS + [pl.col("handicap").alias("line"), "over", "under", "p_over", "seen"]))


def lines_at(game_ids: list[str], cuts: dict, markets: dict[str, str] = MARKET_OF, gsis: list[str] | None = None) -> dict[str, pl.DataFrame]:
    """Main lines of many games at several moments: `cuts` maps a name to a function of the game's kickoff that gives the
    moment. The same lines as load() + main_lines(), one game in memory at a time: a season's price points do not fit
    (over 13 GB by week 16 of 2026, which killed the build's runner 2026-12-21 to 26)."""
    empty = pl.DataFrame(schema={**{k: pl.String for k in KEYS}, "line": pl.Float64, "over": pl.Float64, "under": pl.Float64,
                                 "p_over": pl.Float64, "seen": pl.Datetime("us", "UTC")})
    idx = fixture_index().with_columns(kickoff=pl.col("start").str.to_datetime(time_zone="UTC")).filter(pl.col("game_id").is_in(game_ids))
    players = pl.read_parquet(CLEAN / "prop_players.parquet").select(pl.col("op_id").alias("player"), "gsis_id")
    if gsis is not None:
        players = players.filter(pl.col("gsis_id").is_in(gsis))
    ids = players["player"].to_list()
    out: dict[str, list] = {k: [] for k in cuts}
    for (g,), fx in idx.group_by(["game_id"], maintain_order=True):
        files = [PROPS / f"{fid}.parquet" for fid in fx["fixture_id"] if (PROPS / f"{fid}.parquet").exists()]
        if not files:
            continue
        kick = fx["kickoff"][0]
        P = (pl.scan_parquet(files).filter(pl.col("market").is_in(list(markets)) & pl.col("player").is_in(ids) & (pl.col("ts") < kick))
             .select("book", "market", "handicap", "outcome", "player", "ts", "price", "active").collect()
             .with_columns(market=pl.col("market").replace_strict(markets, return_dtype=pl.String), game_id=pl.lit(g))
             .join(players, on="player", how="inner").drop("player"))
        if P.height:
            for k, at in cuts.items():
                out[k].append(main_lines(P, pl.lit(at(kick))).with_columns(pl.col("seen").dt.cast_time_unit("us")))
    gap = (1 / pl.col("over") - 1 / pl.col("under")).abs()       # main_lines' own order: consumers take the first book seen
    return {k: pl.concat(v).sort([gap, "line", *KEYS]) if v else empty for k, v in out.items()}


def first_seen(P: pl.DataFrame) -> pl.DataFrame:
    return P.group_by(KEYS).agg(first=pl.col("ts").min())


def at_offsets(P: pl.DataFrame, offsets: dict[str, timedelta]) -> pl.DataFrame:
    """Main lines at several moments before each game's kickoff, plus "open"
    (one hour after the book first posted that player's line), long form with a `when` column."""
    out = []
    fs = first_seen(P)
    Pf = P.join(fs, on=KEYS)
    out.append(main_lines(Pf, pl.col("first") + timedelta(hours=1)).with_columns(when=pl.lit("open")))
    for name, off in offsets.items():
        out.append(main_lines(P, pl.col("kickoff") - off).with_columns(when=pl.lit(name)))
    return pl.concat(out)


def files_available() -> int:
    return len(glob.glob(str(PROPS / "*.parquet")))


if __name__ == "__main__":     # lines_at against load() + main_lines() on a spread of games
    from props.pricing import lock_time
    ids = [g for g, f in fixture_index().select("game_id", "fixture_id").iter_rows() if g and (PROPS / f"{f}.parquet").exists()][::8]
    old = load(ids)
    kicks = old.select("game_id", "kickoff").unique()
    old = old.join(kicks.with_columns(lock=pl.col("kickoff").map_elements(lock_time, return_dtype=pl.Datetime("us", "UTC"))).drop("kickoff"), on="game_id")
    new = lines_at(ids, {"close": lambda k: k - timedelta(minutes=5), "lock": lock_time})
    for name, cut in (("close", pl.col("kickoff") - timedelta(minutes=5)), ("lock", pl.col("lock"))):
        a = main_lines(old, cut).with_columns(pl.col("seen").dt.cast_time_unit("us")).sort(KEYS)
        b = new[name].select(a.columns).sort(KEYS)
        print(f"{name}: {len(ids)} games, {a.height} main lines the old way, {b.height} the new, identical {a.equals(b)}")
        assert a.height and a.equals(b)

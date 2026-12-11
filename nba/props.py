"""NBA player props: who is tracked, their minutes and per-minute rates, and simulated stat lines.

Tracked (user, 2026-10-20): each team's five starters and its sixth man. Markets: points, rebounds, assists,
3-pointers, and the combos points+rebounds+assists, points+rebounds, points+assists, rebounds+assists.

- Minutes: a weighted average of recent games he played (newer count more; last season counts `PREV_W` as
  much, so the first weeks lean on it), plus STARTER_BUMP for a starter, with 1.2 x his recent spread (at least
  5.5) as the uncertainty. A rotation player ruled out who played in the last three weeks hands his minutes to
  the available rotation; in a lopsided game the starters sit late (BLOWOUT per point of spread past 7).
- Age is counted in league game days, not calendar days: the summer and the All-Star break do not age a
  player's games. On the calendar, last season's games were six months old on opening night and weighed about
  0.3 minutes against PRIOR_MIN's 150, so every player was priced at his position's average (2026-27 opening
  night: Gilgeous-Alexander 0.49 points a minute against his 0.94), and a starter out since the spring never
  handed his minutes on.
- After an absence he comes in short (BACK_MIN, by league game days missed, fading over BACK_RAMP's four
  games), and so does everyone in the season's first games (SUMMER_MIN: the summer is a short absence of its own).
  His usual minutes keep his ramp-up games as they were: counting them at full minutes instead (and leaving out
  the game he left hurt) made every kind of game worse out of sample in 2023-24 and 2024-25 (first games back
  -0.7 -> -1.4 minutes, games 2-4 back 0.0 -> -1.3, normal games -0.8 -> -1.1). Players back from an absence
  stay below their old minutes for a while, so their latest games are the better guide.
- Rates: each stat per minute over the same games, pulled toward his own record over both seasons (PRIOR_MIN
  minutes of it, itself pulled toward his position's average by as much) so a hot week does not run away, and
  scaled by the game's projected pace.
- Outcomes: 4,000 simulated games: minutes, then each stat as a negative binomial around rate x minutes
  (dispersion DISP, variance over mean given minutes); combos are the sums of the same simulated games.

The model supplies the shape of each player's range; the level comes from the market: FanDuel's and DraftKings'
no-vig prices (REF_W below; Pinnacle until 2026-11-10), nudged toward the model by k.
"""
import json
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from config import DATA
from nba.data import load

STATS = {"pts": "points", "reb": "rebounds", "ast": "assists", "fg3": "three_point_field_goals_made"}
COMBOS = {"pra": ("pts", "reb", "ast"), "pr": ("pts", "reb"), "pa": ("pts", "ast"), "ra": ("reb", "ast")}
MARKETS = list(STATS) + list(COMBOS)
MARKET_LABEL = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3": "3-pointers", "pra": "Pts+Reb+Ast",
                "pr": "Pts+Reb", "pa": "Pts+Ast", "ra": "Reb+Ast"}
# Measured on 2025-26 starters (10,672 games, profiles refit every two weeks): variance over mean given minutes was
# 2.49 points, 1.12 rebounds, 1.21 assists, 1.08 threes; starters played 1.6 minutes over their all-games average,
# and minutes missed by 6.8 (sd) against a recent spread of 5.4. With these settings the simulated ranges held 50%
# of outcomes in their middle half and 79% in their 10-90 band, for every stat and for PRA.
DISP = {"pts": 2.5, "reb": 1.15, "ast": 1.2, "fg3": 1.1}
HALF_LIFE, PREV_W, PRIOR_MIN = 21.0, 0.4, 150.0
SD_MIN_SCALE, SD_MIN_FLOOR, SD_MIN_CAP = 1.2, 5.5, 10.0
STARTER_BUMP = 1.5
BLOWOUT = 0.012
# Minutes after an absence, 2025-26 walk-forward (every starter and sixth man with 18+ expected minutes, where a
# normal game ran 1.0 under): the first game back ran 3.8 under after missing 8-15 league game days, 5.3 after
# 15-30 and 8.4 after 30+, and the shortfall faded over about four games (-5.0, -3.7, -2.0, -1.8, then -1.1). The
# season's first four games ran 3.3, 2.8, 2.2 and 1.9 under. Below: the shortfall beyond a normal game.
BACK_MIN = ((30, 7.5), (15, 4.4), (8, 2.9))     # league game days missed -> minutes short in the first game back
SUMMER_MIN = 2.3                                # the season's first game
BACK_RAMP = (1.0, 0.7, 0.4, 0.3)                # its share in games 1-4 back
N_SIM = 4000


def box(seasons) -> pl.DataFrame:
    pb = load("player_box", seasons).filter(pl.col("season_type").is_in([2, 5]))
    return pb.select(pl.col("game_id").cast(pl.Int64), "season", pl.col("game_date").cast(pl.Date).alias("date"),
                     pl.col("athlete_id").cast(pl.Int64), pl.col("athlete_display_name").alias("name"),
                     pl.col("team_abbreviation").alias("team"), pl.col("athlete_position_abbreviation").alias("pos"),
                     pl.col("minutes").fill_null(0.0).alias("min"), "starter", "did_not_play",
                     *[pl.col(c).fill_null(0).cast(pl.Float64).alias(k) for k, c in STATS.items()])


def _pos(p: str | None) -> str:
    p = (p or "F").upper()
    return "C" if p.startswith("C") else "G" if p.startswith(("G", "P", "S")) else "F"


def game_day_age(h: pl.DataFrame) -> pl.DataFrame:
    """Each game's age in league game days: 1 for the last day anyone played, counting back only days with games."""
    days = h.select("date").unique().sort("date", descending=True).with_columns(age=pl.int_range(1, pl.len() + 1).cast(pl.Float64))
    return h.join(days, on="date", how="left")


def _short(missed) -> pl.Expr:
    """BACK_MIN as an expression on league game days missed."""
    e = pl.when(missed >= BACK_MIN[0][0]).then(BACK_MIN[0][1])
    for lo, m in BACK_MIN[1:]:
        e = e.when(missed >= lo).then(m)
    return e.otherwise(0.0)


def profiles(bx: pl.DataFrame, before: date, season: int) -> pl.DataFrame:
    """Per player: expected minutes, minutes spread, per-minute rates (shrunk), starts share, last team;
    `last_age`, the league game days since he last played; his latest return from an absence (`back_short`, the
    minutes it cost his first game back, and `back_n`, his games since) and `season_days`, this season's game
    days so far."""
    recent = bx.filter((pl.col("date") < before) & (pl.col("season") >= season - 1) & (pl.col("min") > 0))
    # a player with no minutes in the last two seasons (a season lost to injury) keeps the one before: without it
    # he could not be projected at all (2026-27: Haliburton, back from missing 2025-26, went untracked)
    older = bx.filter((pl.col("date") < before) & (pl.col("season") == season - 2) & (pl.col("min") > 0)
                      & ~pl.col("athlete_id").is_in(recent["athlete_id"].unique().to_list()))
    h = game_day_age(pl.concat([recent, older], how="vertical_relaxed"))
    h = h.with_columns(w=0.5 ** (pl.col("age") / HALF_LIFE) * pl.when(pl.col("season") < season).then(PREV_W).otherwise(1.0),
                       pg=pl.col("pos").map_elements(_pos, return_dtype=pl.String))
    # returns: a game after 8+ league game days without one, or his first of a season (its days missed are the
    # new season's days before it)
    first_age = h.filter(pl.col("season") == season)["age"].max() or 0.0
    g = h.sort("athlete_id", "date").with_columns(prev_age=pl.col("age").shift(1).over("athlete_id"),
                                                  prev_season=pl.col("season").shift(1).over("athlete_id"))
    new = pl.col("prev_season") < pl.col("season")
    g = g.with_columns(short=pl.when(new).then(pl.max_horizontal(_short(first_age - pl.col("age")), pl.lit(SUMMER_MIN)))
                             .otherwise(_short(pl.col("prev_age") - pl.col("age") - 1)))
    ev = (g.filter(pl.col("short") > 0).group_by("athlete_id")
           .agg(back_short=pl.col("short").sort_by("age").first(), back_age=pl.col("age").min()))
    back = (h.join(ev, on="athlete_id").filter(pl.col("age") <= pl.col("back_age"))
             .group_by("athlete_id").agg(back_short=pl.col("back_short").first(), back_n=pl.len()))
    prior = h.filter(pl.col("min") >= 10).group_by("pg").agg(*[(pl.col(k).sum() / pl.col("min").sum()).alias(f"prior_{k}") for k in STATS])
    agg = (h.sort("date").group_by("athlete_id")
             .agg(name=pl.col("name").last(), team=pl.col("team").last(), pg=pl.col("pg").last(),
                  exp_min=(pl.col("min") * pl.col("w")).sum() / pl.col("w").sum(),
                  sd_min=((pl.col("w") * (pl.col("min") - (pl.col("min") * pl.col("w")).sum() / pl.col("w").sum()) ** 2).sum() / pl.col("w").sum()).sqrt(),
                  wmin=(pl.col("min") * pl.col("w")).sum(), amin=pl.col("min").sum(),
                  starts=(pl.col("starter").cast(pl.Float64) * pl.col("w")).sum() / pl.col("w").sum(),
                  games_now=(pl.col("season") == season).sum(), last=pl.col("date").max(), last_age=pl.col("age").min(),
                  *[(pl.col(k) * pl.col("w")).sum().alias(f"s_{k}") for k in STATS],
                  *[pl.col(k).sum().alias(f"a_{k}") for k in STATS])
             .join(prior, on="pg", how="left"))
    # the prior for his recent form: his own record over both seasons, pulled toward his position's average (on
    # 2025-26 walk-forward this cut the points error from 4.77 to 4.64 a game, and from 5.37 to 4.72 in the
    # season's first three weeks, with the ranges still holding 50% / 80%)
    agg = agg.with_columns(*[((pl.col(f"a_{k}") + PRIOR_MIN * pl.col(f"prior_{k}")) / (pl.col("amin") + PRIOR_MIN)).alias(f"base_{k}") for k in STATS])
    return (agg.join(back, on="athlete_id", how="left")
               .with_columns(season_days=pl.lit(float(first_age)), sd_min=pl.col("sd_min").clip(3.5, 9.0),
                             *[((pl.col(f"s_{k}") + PRIOR_MIN * pl.col(f"base_{k}")) / (pl.col("wmin") + PRIOR_MIN)).alias(f"r_{k}") for k in STATS]))


def minutes_short(p: dict) -> float:
    """The minutes he is likely to come in short tonight after an absence (BACK_MIN), the summer included."""
    if not p.get("games_now"):                                      # his first game of the season
        missed = p.get("season_days") or 0.0
        return max(next((m for lo, m in BACK_MIN if missed >= lo), 0.0), SUMMER_MIN)
    missed = (p.get("last_age") or 1.0) - 1                         # league game days since his last game
    if missed >= BACK_MIN[-1][0]:
        return next(m for lo, m in BACK_MIN if missed >= lo)
    k = p.get("back_n")
    return float(p["back_short"]) * BACK_RAMP[k] if p.get("back_short") and k is not None and k < len(BACK_RAMP) else 0.0


def tracked(prof: pl.DataFrame, roster: pl.DataFrame, out_ids: set[int], last_five: dict | None = None,
            depth: dict | None = None) -> pl.DataFrame:
    """Each team's five starters and sixth man among players on its roster now and not ruled out. Starters (user,
    2026-10-24: the model's own pick was right on 231 of 280 in the first four nights, missing players back from
    injury, on new teams and rookies): who started the team's last game this season (96% right), then ESPN's
    depth chart (93%), then how often they started lately and minutes. The sixth man: the most-used of the rest."""
    r = roster.select("athlete_id", pl.col("team").alias("now_team"), pl.col("position").alias("now_pos"), pl.col("name").alias("now_name"))
    p = (r.join(prof, on="athlete_id", how="left")
          .filter(~pl.col("athlete_id").is_in(list(out_ids)))
          .with_columns(exp_min=pl.col("exp_min").fill_null(12.0), starts=pl.col("starts").fill_null(0.0)))
    # a priority per player: last game's five first, then the depth chart's, then everyone by starts share
    pri = {}
    for team in p["now_team"].unique().to_list():
        k = 0
        for a in (last_five or {}).get(team, []) + (depth or {}).get(team, []):
            if (a, team) not in pri:
                pri[(a, team)] = k
                k += 1
    p = p.with_columns(pri=pl.struct("athlete_id", "now_team").map_elements(lambda s: pri.get((s["athlete_id"], s["now_team"]), 99), return_dtype=pl.Int64))
    p = p.sort(["now_team", "pri", "starts", "exp_min"], descending=[False, False, True, True]).with_columns(
        rank=pl.int_range(1, pl.len() + 1).over("now_team")).drop("pri")
    starters = p.filter(pl.col("rank") <= 5).with_columns(role=pl.lit("Starter"))
    bench = (p.filter(pl.col("rank") > 5).sort(["now_team", "exp_min"], descending=[False, True])
               .group_by("now_team", maintain_order=True).head(1).with_columns(role=pl.lit("Sixth man")))
    return pl.concat([starters, bench], how="diagonal_relaxed").drop("rank")


def rotation_minutes(prof: pl.DataFrame, roster: pl.DataFrame, team: str, out_ids: set[int], top: int = 9) -> dict[int, float]:
    """Expected minutes for the team's available rotation, rescaled so the team sums to 240."""
    r = roster.filter(pl.col("team") == team).select("athlete_id").join(prof.select("athlete_id", "exp_min"), on="athlete_id", how="left")
    r = r.filter(~pl.col("athlete_id").is_in(list(out_ids))).with_columns(pl.col("exp_min").fill_null(6.0)).sort("exp_min", descending=True).head(top)
    m = r["exp_min"].to_numpy()
    if m.sum() <= 0:
        return {}
    m = np.minimum(m * 240.0 / m.sum(), 42.0)
    return dict(zip(r["athlete_id"].to_list(), m))


def simulate(exp_min: float, sd_min: float, rates: dict[str, float], pace_factor: float = 1.0,
             rng: np.random.Generator | None = None, n: int = N_SIM) -> dict[str, np.ndarray]:
    """Simulated stat lines: minutes, then each stat around rate x minutes; combos sum the same games."""
    rng = rng or np.random.default_rng(7)
    mins = np.clip(rng.normal(exp_min, sd_min, n), 0, 48)
    out = {}
    for k in STATS:
        mu = np.maximum(rates[k] * mins * pace_factor, 1e-6)
        d = DISP[k]
        if d <= 1.0001:
            out[k] = rng.poisson(mu).astype(float)
        else:
            r_ = mu / (d - 1)               # negative binomial with variance d x mean
            out[k] = rng.negative_binomial(r_, 1 / d).astype(float)
    for c, parts in COMBOS.items():
        out[c] = sum(out[p] for p in parts)
    return {k: np.sort(v) for k, v in out.items()}


# ---------------------------------------------------------------- ESPN box scores (this season, before hoopR has them)

BOX_DIR = DATA / "nba" / "box"
BOX_DIR.mkdir(parents=True, exist_ok=True)


def box_path(game_id: int):
    return BOX_DIR / f"{game_id}.json"


def espn_frame(season: int, positions: dict[int, str]) -> pl.DataFrame:
    """Cached ESPN box scores (nba/build.py saves each final) in box()'s columns."""
    rows = []
    for p in sorted(BOX_DIR.glob("*.json")):
        b = json.loads(p.read_text(encoding="utf-8"))
        day = date.fromisoformat(b["date"])
        for r in b["players"]:
            rows.append({"game_id": b["game_id"], "season": season, "date": day, "athlete_id": r["athlete_id"],
                         "name": r["name"], "team": r["team"], "pos": positions.get(r["athlete_id"]),
                         "min": r["min"] or 0.0, "starter": r["starter"], "did_not_play": not r["played"],
                         **{k: r[k] or 0.0 for k in STATS}})
    schema = {"game_id": pl.Int64, "season": pl.Int32, "date": pl.Date, "athlete_id": pl.Int64, "name": pl.String,
              "team": pl.String, "pos": pl.String, "min": pl.Float64, "starter": pl.Boolean, "did_not_play": pl.Boolean,
              **{k: pl.Float64 for k in STATS}}
    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)


def history(season: int, positions: dict[int, str]) -> pl.DataFrame:
    """hoopR player games for the last two seasons and this one, plus ESPN's for this season's games hoopR lacks
    (the season two back serves only players who missed all of last season: profiles)."""
    bx = box(range(season - 2, season + 1))
    es = espn_frame(season, positions)
    if es.height:
        es = es.join(bx.select("game_id").unique(), on="game_id", how="anti")
        bx = pl.concat([bx, es.select(bx.columns)], how="vertical_relaxed")
    return bx


# ---------------------------------------------------------------- tonight's tracked players

def expected_minutes(prof: pl.DataFrame, roster: pl.DataFrame, team: str, out_ids: set[int], before: date) -> dict[int, float]:
    """Each available player's expected minutes: his recent average, plus his share of the minutes of rotation
    players (12+ a game) ruled out who played in the last three weeks of games (an older absence is already in
    everyone's recent averages; the summer does not count, so a starter hurt since the spring hands his minutes
    on at the start of the season), capped at 40; the top ten scaled down if they add up to more than 245."""
    r = (roster.filter(pl.col("team") == team).select("athlete_id")
         .join(prof.select("athlete_id", "exp_min", "last_age", "games_now"), on="athlete_id", how="left")
         .with_columns(pl.col("exp_min").fill_null(4.0), pl.col("games_now").fill_null(0)))
    out = r.filter(pl.col("athlete_id").is_in(list(out_ids)))
    avail = r.filter(~pl.col("athlete_id").is_in(list(out_ids)))
    # once the team has played this season, a player who has played none of it is already missing from everyone's
    # this-season minutes, which carry most of the weight (2026-10-27: SAC handed on Raynaud's and Cardwell's
    # minutes after three games without them; LaVine, Sabonis and Acuff hit the 40 cap and were scaled to 25.6)
    played = (avail["games_now"].max() or 0) > 0
    recent = out.filter((pl.col("exp_min") >= 12) & pl.col("last_age").is_not_null() & (pl.col("last_age") <= 21)
                        & ((pl.col("games_now") > 0) | (not played)))
    lost = float(recent["exp_min"].sum())
    m = dict(zip(avail["athlete_id"].to_list(), avail["exp_min"].to_list()))
    rot = {a: v for a, v in m.items() if v >= 12}
    if lost > 0 and rot:
        tot = sum(rot.values())
        for a, v in rot.items():
            m[a] = min(v + lost * v / tot, 40.0)
    top = sorted(m.values(), reverse=True)[:10]
    if sum(top) > 245:
        f = 240.0 / sum(top)
        m = {a: v * f for a, v in m.items()}
    return m


def slate(games: list[dict], prof: pl.DataFrame, roster: pl.DataFrame, injuries: pl.DataFrame, before: date,
          last_five: dict | None = None, depth: dict | None = None) -> pl.DataFrame:
    """Tracked players for the given games: starters and sixth man, expected minutes, minutes spread, rates.
    `games`: game_id, home, away, spread (expected home margin, market), pace_factor."""
    status = dict(zip(injuries["athlete_id"].to_list(), injuries["status"].to_list())) if injuries.height else {}
    out_ids = {a for a, s in status.items() if s in ("Out", "Doubtful")}
    rows = []
    for g in games:
        for team, opp, sign in ((g["home"], g["away"], 1), (g["away"], g["home"], -1)):
            tr = tracked(prof, roster.filter(pl.col("team") == team), out_ids, last_five, depth)
            mins = expected_minutes(prof, roster, team, out_ids, before)
            spread = abs(g.get("spread") or 0.0)
            for p in tr.iter_rows(named=True):
                aid = p["athlete_id"]
                if p.get("r_pts") is None:      # no NBA minutes in the last two seasons: nothing to project from
                    continue
                short = minutes_short(p)
                em = mins.get(aid, p["exp_min"]) + (STARTER_BUMP if p["role"] == "Starter" else 0.0) - short
                if p["role"] == "Starter" and spread > 7:
                    em *= 1 - BLOWOUT * (spread - 7)
                rows.append({"game_id": g["game_id"], "athlete_id": aid, "name": p["now_name"] or p["name"],
                             "team": team, "opp": opp, "home": sign == 1, "pos": p["now_pos"] or p["pg"], "role": p["role"],
                             "status": status.get(aid), "exp_min": float(min(em, 42.0)), "min_short": float(short),
                             "sd_min": float(min(max((p["sd_min"] or 6.0) * SD_MIN_SCALE, SD_MIN_FLOOR), SD_MIN_CAP)),
                             "pace_factor": float(g.get("pace_factor") or 1.0), "games_now": int(p["games_now"] or 0),
                             **{f"r_{k}": float(p[f"r_{k}"]) for k in STATS}})
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()   # "status" is null for most players


def samples(x: pl.DataFrame, seed: int = 17) -> dict[tuple[int, int, str], np.ndarray]:
    """Simulated outcomes per (game, player, market), each count spread evenly over its one-unit slot (k - 0.5 to
    k + 0.5). The price anchors the model to the market by shifting it until it gives the market's chance at the
    market's line (props/pricing.py); a whole-number count cannot be shifted to an exact chance, so without the
    spread every 1.5-threes line came out a few points off Pinnacle's own price and looked like an edge (opening
    night 2026: 101 of 245 markets +EV, threes averaging +6%)."""
    rng = np.random.default_rng(seed)
    out = {}
    for r in x.iter_rows(named=True):
        s = simulate(r["exp_min"], r["sd_min"], {k: r[f"r_{k}"] for k in STATS}, r["pace_factor"], rng)
        for m, v in s.items():
            out[(r["game_id"], r["athlete_id"], m)] = np.sort(v + rng.uniform(-0.5, 0.5, len(v)))
    return out


# ---------------------------------------------------------------- pricing: the model's shape at the market's level

N_MIN = 1500


def minute_draws(exp_min: float, sd_min: float, n: int = N_MIN, seed: int = 11) -> np.ndarray:
    """Minutes, normal around the expectation and kept within 0-48 (the same draws for every player: a fixed seed,
    so a locked pick's chances can be recomputed exactly at grading)."""
    return np.clip(np.random.default_rng(seed).normal(exp_min, sd_min, n), 0, 48)


@dataclass
class Mix:
    """A player's count in one market: given his minutes, a negative binomial with mean lam x rate x minutes and
    variance `disp` times the mean (a combo's dispersion is its parts' weighted by their rates), mixed over the
    minutes draws. lam = 1 is the model; the market's level is the lam at which the mix gives the market's chance
    at the market's line. Scaling the rate (rather than shifting the curve) keeps a count a count: at 1.5 threes
    the chance of none grows with a smaller rate the way a count's does."""
    mins: np.ndarray
    rate: float
    disp: float

    @classmethod
    def of(cls, row: dict, market: str) -> "Mix":
        parts = COMBOS.get(market, (market,))
        rates = {k: row[f"r_{k}"] * row.get("pace_factor", 1.0) for k in parts}
        R = sum(rates.values())
        return cls(minute_draws(row["exp_min"], row["sd_min"]), R, sum(DISP[k] * rates[k] for k in parts) / R)

    def params(self) -> dict:
        return {"rate": round(self.rate, 6), "disp": round(self.disp, 4)}

    def _dist(self, lam: float):
        from scipy.stats import nbinom, poisson
        mu = np.maximum(lam * self.rate * self.mins, 1e-9)
        return poisson(mu) if self.disp <= 1.0001 else nbinom(mu / (self.disp - 1), 1 / self.disp)

    def probs(self, line: float, lam: float = 1.0) -> tuple[float, float, float]:
        """(over, push, under) at `line`."""
        d = self._dist(lam)
        if float(line).is_integer():
            over, push = float(d.sf(line).mean()), float(d.pmf(line).mean())
        else:
            over, push = float(d.sf(np.floor(line)).mean()), 0.0
        return over, push, max(1 - over - push, 0.0)

    def solve(self, line: float, p_over: float) -> float:
        """The rate multiplier at which the chance of the over, pushes aside, is `p_over`."""
        lo, hi = np.log(0.15), np.log(6.0)
        for _ in range(30):
            mid = (lo + hi) / 2
            o, _, u = self.probs(line, float(np.exp(mid)))
            if o / max(o + u, 1e-12) < p_over:
                lo = mid
            else:
                hi = mid
        return float(np.exp((lo + hi) / 2))

    def quantiles(self, qs=(0.1, 0.25, 0.5, 0.75, 0.9), lam: float = 1.0) -> list[float]:
        d = self._dist(lam)
        top = int(lam * self.rate * 48 * 2.5) + 25
        grid = np.arange(0, top)
        cdf = np.cumsum(d.pmf(grid[:, None]).mean(axis=1))
        return [float(grid[min(np.searchsorted(cdf, q), len(grid) - 1)]) for q in qs]

    def mean(self, lam: float = 1.0) -> float:
        return float(lam * self.rate * self.mins.mean())


# Books shade overs (user, 2026-10-25, after the first five nights' threes went 2-14, overs at plus money): splitting
# the vig evenly overstates the over. Measured on 2022-23 (ESPN's prop history, five books, ~100k props a stat; the
# other books' even-split chance against the result), the over's true chance is this much lower, in logit; 2023-24
# confirmed the shift (threes overs as the plus-money side: 1.5 41.7% said, 39.7% won; 2.5 43.2%, 40.1%). Applied
# to the anchor's no-vig chance of the over. Combos take their main stat's. About -2 to -3 points near even.
OVER_SHADE = {"pts": -0.088, "reb": -0.122, "ast": -0.026, "fg3": -0.128, "pra": -0.088, "pr": -0.088, "pa": -0.088, "ra": -0.122}
# Since 2026-10-27 each build learns the shift per market from this season's graded props at the reference's price
# (nba/shade.py estimate) and sets SHADE before pricing; since 2026-10-29 it starts from zero, not from OVER_SHADE
# (kept here as the 2022-23 measurement and the default before a build sets SHADE).
SHADE: dict[str, float] = dict(OVER_SHADE)


def unshade(p_over: float, market: str | None) -> float:
    """A book's even-split chance of the over, corrected for the books' over shading (SHADE)."""
    if not market or market not in SHADE:
        return p_over
    p = min(max(p_over, 1e-6), 1 - 1e-6)
    return float(1 / (1 + np.exp(-(np.log(p / (1 - p)) + SHADE[market]))))


# Whose prices set the level (2026-11-11 checkup). Pinnacle is not the sharp book for NBA props. On 10,208 tracked
# props at the lock, 2026-10-23 to 11-09, graded: in a joint fit of the result on the three books' even-split
# chances (same line, 2,979 props) Pinnacle's weight was -0.52 +- 0.60 against DraftKings' +0.62 and FanDuel's +0.81;
# where the US books sat 2-4 points off Pinnacle the result went their way (over 42.8% where Pinnacle said 51.2% and
# they said 48.5%; 50.0% where Pinnacle said 46.6% and they said 49.3%); FanDuel's level read at DraftKings' other
# number beat DraftKings' own price (log loss 0.6856 vs 0.6870 and 0.6841 vs 0.6864), not the reverse. Pinnacle's
# props also carry more margin (7.0% against 6.7% and 6.3%) and move least. Outside rankings agree (Pikkit, Dec
# 2024: FanDuel first for NBA props, Pinnacle fifth). The board's picks against Pinnacle's price had gone 356-370
# at a stated 53.2% (won 49.0%), worse the bigger the stated edge. So the level is FanDuel's and DraftKings', FanDuel
# counting more; Pinnacle sets it only when neither has the prop (then nothing can be bet anyway).
#
# 2026-11-12: Novig, the exchange, leads the level. The same test on the season (157 games, its midpoint at 5:45pm ET
# against each book's even split on the same line, nba/exchange_test.py): against FanDuel, Novig's weight +1.02 +-
# 0.39 with FanDuel's +0.06 (8,935 props; log loss 0.68818 vs 0.68881); against DraftKings +1.34 +- 0.31 with
# DraftKings' -0.15 (8,476; 0.68661 vs 0.68826); against Pinnacle +2.27 with -1.20 (3,924). Its two sides sit 3.7%
# apart where the books' sit 6.3-6.7%. The best DraftKings/FanDuel side against Novig's price at that lock returned
# +1.2% +- 3.7 at 0-2% EV (730 bets), +15.0% +- 7.2 at 2-4% (199), -5.5% +- 12.4 at 4%+ (77): the first reference
# that tested above zero at the lock, not yet proof. Ten minutes before the tip the same bets returned nothing
# (-0.5% at 2-4%): the books have caught up by then, so the edge is the books lagging the exchange in the evening.
# Where Novig stood ABOVE FanDuel on the over it was wrong (361 props, the over hit 44.9% where it said 51.1%), so
# FanDuel and DraftKings keep a share. Novig is never a book to bet at here: DraftKings and FanDuel only.
REF_W = {"novig": 0.7, "fanduel": 0.2, "draftkings": 0.1}
_SHORT = {"novig": "novig", "fanduel": "fd", "draftkings": "dk"}


def ref_book(books: dict[str, dict]) -> str | None:
    """The book the over shift is measured against: FanDuel when it has the prop, else DraftKings."""
    return next((b for b in ("fanduel", "draftkings") if b in books), None)


# The winner's curse (2026-12-11 recalibration, scratchpad recal/): on every tracked prop at every committed build
# 2026-10-20 to 12-03 (22,790 graded at the last build before the tip), the board's chance was honest where it saw
# no edge (EV <= 0: said 50.5-52.1%, won 50.3-51.9%) and 2 to 10 points too high where it saw one, which is the only
# place it picks: the +EV sides said 52.9% and won 49.1%. The bet book's own even-split chance said 48.7%. A logistic
# fit of the result on both (+EV sides, 3,367) gave the board's chance 0.32 +- 0.17 and the bet book's 1.17 +- 0.16:
# a DraftKings or FanDuel price off the reference is the book knowing something more often than the book lagging.
# The ledger agreed (1,171 graded picks said 53.6%, won 48.3%; the US close said 52.4%). Halfway between the two
# (SELF_W) the chances came out honest on the picks it leaves (evening, 2%+ EV: 57 props, said 54.8%, won 57.9%),
# about 1.4 a night instead of 10. In the morning the board's chance carried more weight (0.72 against 0.47).
SELF_W = 0.5
SELF_W_FROM = "2026-12-12"


def self_weighted(over: float, under: float, push: float, book_p_over: float, w: float) -> tuple[float, float]:
    """The pick's over and under chances moved `w` of the way (in logit) to the bet book's own no-vig over chance;
    the push chance is kept."""
    live = max(1.0 - push, 1e-9)
    q = min(max(over / live, 1e-6), 1 - 1e-6)
    b = min(max(book_p_over, 1e-6), 1 - 1e-6)
    z = (1 - w) * np.log(q / (1 - q)) + w * np.log(b / (1 - b))
    o = float(1 / (1 + np.exp(-z))) * live
    return o, live - o


@dataclass
class PropPricerNba:
    """The market's level from Novig's midpoint and FanDuel's and DraftKings' no-vig prices (REF_W; each book's line
    and price turned into the rate at which the count gives that chance, averaged in logs over the books that have
    the prop), moved toward the model by k (in log rate), priced at DraftKings and FanDuel. A pick is one of the
    two hanging a number or a price that level beats."""
    k: float = 0.0
    self_w: float = 0.0   # weight of the bet book's own no-vig chance in the pick's chance (SELF_W, from SELF_W_FROM)

    def anchor(self, mix: Mix, books: dict[str, dict], market: str | None = None) -> tuple[float | None, str | None]:
        use = [(b, w) for b, w in REF_W.items() if b in books]
        if not use:
            if "pinnacle" not in books:
                return None, None
            return mix.solve(books["pinnacle"]["line"], unshade(books["pinnacle"]["p_over"], market)), "pinnacle"
        logs = sum(w * np.log(mix.solve(books[b]["line"], unshade(books[b]["p_over"], market))) for b, w in use)
        return float(np.exp(logs / sum(w for _, w in use))), use[0][0] if len(use) == 1 else "+".join(_SHORT[b] for b, _ in use)

    def price(self, mix: Mix, books: dict[str, dict], market: str | None = None) -> dict | None:
        lam_m, src = self.anchor(mix, books, market)
        if lam_m is None:
            return None
        lam = float(np.exp((1 - self.k) * np.log(lam_m)))
        best = None
        for b in ("draftkings", "fanduel"):
            if b not in books:
                continue
            L = books[b]
            over, push, under = mix.probs(L["line"], lam)
            if self.self_w and L.get("p_over") is not None:
                over, under = self_weighted(over, under, push, L["p_over"], self.self_w)
            for side, p, dec in (("over", over, L["over"]), ("under", under, L["under"])):
                ev = p * (dec - 1) - (1 - p - push)
                if best is None or ev > best["ev"]:
                    best = {"side": side, "line": L["line"], "book": b, "dec": dec, "p_win": p, "p_push": push, "ev": ev}
        if best is None:
            return None
        best.update(model_median=mix.quantiles((0.5,))[0], market_median=mix.quantiles((0.5,), lam_m)[0],
                    fair_median=mix.quantiles((0.5,), lam)[0], anchor=src, lam=lam_m, model_mean=mix.mean())
        return best

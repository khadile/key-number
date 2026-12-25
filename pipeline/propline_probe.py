"""Which quarter and half markets does PropLine carry before an NBA game, and at which books? (scan of 2026-12-25)

A handful of calls; prints market names, periods and books, never a price (the log is public).

    python -m pipeline.propline_probe [--games 2]
"""
import argparse
from collections import Counter
from datetime import datetime, timezone

from pipeline import propline

BASES = ("h2h", "spreads", "totals", "team_totals")
KEYS = [f"{b}_{p}" for b in BASES for p in ("q1", "q2", "h1", "1h", "1q", "2q")] + ["h2h", "spreads", "totals", "team_totals"]


def show(tag: str, o) -> None:
    if not isinstance(o, dict) or "error" in o:
        print(f"{tag}: {o.get('error') if isinstance(o, dict) else type(o).__name__} {str(o.get('detail', ''))[:300] if isinstance(o, dict) else ''}")
        return
    c: Counter = Counter()
    for b in o.get("bookmakers") or []:
        for m in b.get("markets") or []:
            c[(m.get("key"), m.get("period"), m.get("line_type"), bool(m.get("team")), b.get("key"))] += 1
    print(f"{tag}: top-level {sorted(k for k in o if k != 'bookmakers')}, {sum(c.values())} markets")
    if not c:
        return
    by: dict = {}
    for (k, p, lt, t, b), n in c.items():
        by.setdefault((str(k), str(p), str(lt), t), {})[b] = n
    for k, v in sorted(by.items()):
        if not k[0].startswith("player_"):
            print(f"  {k[0]:26s} period {k[1]:10s} {k[2]:10s} {'team ' if k[3] else '     '} {dict(sorted(v.items()))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2)
    a = ap.parse_args()
    ev = propline.get("sports/basketball_nba/events")
    if not isinstance(ev, list):
        print(ev)
        return
    now = datetime.now(timezone.utc)
    ahead = sorted((e for e in ev if datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) > now), key=lambda e: e["commence_time"])
    print(f"{len(ahead)} NBA games ahead")
    for e in ahead[:a.games]:
        hrs = (datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) - now).total_seconds() / 3600
        print(f"\n--- a game {hrs:.1f} hours away")
        m = propline.get(f"sports/basketball_nba/events/{e['id']}/markets")
        if isinstance(m, list):
            first = m[0] if m and isinstance(m[0], dict) else {}
            print("markets endpoint: fields", sorted(first))
            names = {str(x.get("key") or x.get("market") or x.get("name")) if isinstance(x, dict) else str(x) for x in m}
            print("  ", sorted(names))
            for p in ("q1", "1st_quarter", "first_half"):    # a period asked for apart from the market's name
                show(f"period={p}", propline.get(f"sports/basketball_nba/events/{e['id']}/odds", {"markets": "h2h,spreads,totals", "period": p, "bookmakers": propline.BOOKS}))
        else:
            print("markets endpoint:", m.get("error") if isinstance(m, dict) else type(m).__name__)
        show("asked by name", propline.get(f"sports/basketball_nba/events/{e['id']}/odds", {"markets": ",".join(KEYS), "bookmakers": propline.BOOKS}))
        show("asked for all", propline.get(f"sports/basketball_nba/events/{e['id']}/odds", {"bookmakers": propline.BOOKS}))
    from nba import quarters as Q     # the probe's own reading of the feed: how many lines meet Pinnacle's, and how many clear the bar
    for e in ahead[:a.games]:
        got = Q.fetch(e["id"])
        P = Q.priced(got or [])
        print(f"quarters: {len(got or [])} prices, books {dict(Counter((r['period'], r['market'], r['book']) for r in got or []))}")
        print(f"  against Pinnacle on the same line {len(P)}: {dict(Counter((r['period'], r['market'], r['book']) for r in P))}")
        ages = {b: sorted((now - datetime.fromisoformat(r["seen"].replace("Z", "+00:00"))).total_seconds() / 60 for r in got or [] if r["book"] == b and r["seen"])
                for b in ("pinnacle", "draftkings", "fanduel")}
        print("  minutes since each book's quote was refreshed (median, oldest):", {b: (round(v[len(v) // 2], 1), round(v[-1], 1)) for b, v in ages.items() if v})
        print(f"  EV {Q.EV_MIN:.0%}+: {sum(Q.EV_MIN <= r['ev'] <= Q.EV_MAX for r in P)}, over {Q.EV_MAX:.0%}: {sum(r['ev'] > Q.EV_MAX for r in P)}, "
              f"median EV {sorted(r['ev'] for r in P)[len(P) // 2] if P else 0:+.1%}")
    print(propline.server_usage())


if __name__ == "__main__":
    main()

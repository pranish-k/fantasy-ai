"""Honest valuation of a squad in real expected points.

The MILP objective mixes decayed gameweeks, a bench weight and a terminal
value term, so its units are not points and its differences must never be
reported to a human as "points gained". This module re-scores a squad the way
it will actually be played: best legal XI each gameweek, captain doubled,
bench only as insurance.
"""
from __future__ import annotations

import pandas as pd

XI_MIN = {1: 1, 2: 3, 3: 2, 4: 1}
XI_MAX = {1: 1, 2: 5, 3: 5, 4: 3}


def best_xi(sub: pd.DataFrame, ep_col: str) -> pd.DataFrame:
    """Highest-EP legal XI: one keeper, 3-5 def, 2-5 mid, 1-3 fwd.

    Selection is by index throughout. Building the frame by concatenating
    single rows would coerce every column to object dtype, which silently
    breaks later numeric operations.
    """
    sub = sub.copy()
    sub[ep_col] = pd.to_numeric(sub[ep_col], errors="coerce").fillna(0.0)

    picked: list = []
    counts: dict[int, int] = {}
    for pos, n in XI_MIN.items():
        pool = sub[sub["et"] == pos].nlargest(n, ep_col)
        picked.extend(pool.index.tolist())
        counts[pos] = len(pool)

    rest = sub.drop(index=picked).sort_values(ep_col, ascending=False)
    for i, row in rest.iterrows():
        if len(picked) >= 11:
            break
        pos = int(row["et"])
        if counts.get(pos, 0) < XI_MAX[pos]:
            picked.append(i)
            counts[pos] = counts.get(pos, 0) + 1
    return sub.loc[picked]


def squad_points(players: pd.DataFrame, squad: list[int], gws: list[int]) -> float:
    """Expected points for a squad played optimally across `gws`."""
    sub_all = players[players["element"].isin(squad)]
    total = 0.0
    for gw in gws:
        col = f"ep_{gw}"
        if col not in players.columns:
            continue
        sub = sub_all.copy()
        xi = best_xi(sub, col)
        total += float(xi[col].sum() + xi[col].max())  # captain scores twice
    return total


def compare(players: pd.DataFrame, current: list[int], solution, gws: list[int]) -> dict:
    """Real expected-point gain of a plan, net of any hit taken."""
    before = squad_points(players, current, gws)
    after = squad_points(players, solution.squad, gws)
    hit = 4 * solution.hits
    return {
        "before": before,
        "after": after,
        "gross_gain": after - before,
        "hit_cost": hit,
        "net_gain": after - before - hit,
        "n_transfers": len(solution.transfers_in),
        "hits": solution.hits,
    }

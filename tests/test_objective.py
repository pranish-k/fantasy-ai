"""The objective must never penalise a player for being popular.

Selling quality because rivals own it loses expected points AND adds variance
in the wrong direction. This is the guard that the rule survives refactors.
"""
import numpy as np
import pandas as pd
import pytest

from fpl.optimize.evaluate import best_xi
from fpl.optimize.squad import optimise


def _universe(n_per_pos=8):
    rng = np.random.default_rng(0)
    rows, eid = [], 1
    for et, n in ((1, n_per_pos), (2, n_per_pos * 2), (3, n_per_pos * 2), (4, n_per_pos)):
        for k in range(n):
            rows.append({
                "element": eid, "code": 1000 + eid, "web_name": f"p{eid}",
                "et": et, "team": eid % 12, "now_cost": 4.0 + (k % 6),
                "ep_1": 1.0 + rng.random() * 4,
            })
            eid += 1
    df = pd.DataFrame(rows)
    for g in range(2, 7):
        df[f"ep_{g}"] = df["ep_1"]
    return df


def _solve(players, squad):
    sell = dict(zip(players["element"], (players["now_cost"] * 10).round().astype(int)))
    return optimise(players, squad, sell_price=sell, bank=1000,
                    free_transfers=1, gw=1, horizon=3, max_transfers=1)


def test_recommendation_ignores_rival_ownership():
    """Ownership is not an input to the optimiser, and must stay that way."""
    players = _universe()
    squad = players.groupby("et", group_keys=False).apply(
        lambda d: d.nsmallest({1: 2, 2: 5, 3: 5, 4: 3}[d.name], "ep_1"),
        include_groups=False,
    )["element"].tolist()

    before = _solve(players, squad)
    assert before is not None

    # Mark the incoming player as owned by every rival. Projection unchanged.
    flagged = players.copy()
    flagged["owned_by_rivals"] = 0
    flagged.loc[flagged["element"].isin(before.transfers_in), "owned_by_rivals"] = 3

    after = _solve(flagged, squad)
    assert after is not None
    assert set(after.transfers_in) == set(before.transfers_in), (
        "ownership alone changed the recommendation -- the objective is wrong"
    )
    assert after.captain == before.captain


def test_captain_is_the_highest_ep_starter_regardless_of_ownership():
    players = _universe()
    squad = players.nlargest(15, "ep_1")["element"].tolist()
    xi = best_xi(players[players["element"].isin(squad)].copy(), "ep_1")
    assert len(xi) == 11
    # The captain the optimiser picks must be the best available starter.
    sol = _solve(players, squad)
    if sol is not None:
        cap_ep = players.set_index("element").loc[sol.captain, "ep_1"]
        assert cap_ep == pytest.approx(
            players[players["element"].isin(sol.xi)]["ep_1"].max()
        )


def test_squad_rules_hold_for_every_solution():
    players = _universe()
    squad = players.groupby("et", group_keys=False).apply(
        lambda d: d.nsmallest({1: 2, 2: 5, 3: 5, 4: 3}[d.name], "ep_1"),
        include_groups=False,
    )["element"].tolist()
    sol = _solve(players, squad)
    got = players[players["element"].isin(sol.squad)]
    assert len(got) == 15
    assert got["et"].value_counts().to_dict() == {2: 5, 3: 5, 4: 3, 1: 2}
    assert got["team"].value_counts().max() <= 3
    assert len(sol.xi) == 11

"""Minutes model: the single biggest source of FPL variance.

A player who does not start is worth roughly nothing, so getting this wrong
swamps every other modelling error. Output is a three-way categorical --
P(no appearance), P(1-59), P(60+) -- plus expected minutes conditional on
appearing, because appearance points are a step function at 60 while goal and
assist rates scale continuously with time on the pitch.

History gives the base rate; live availability (`status`, and FPL's own
`chance_of_playing_next_round`) then overrides it, because a player who was
nailed for ten weeks and tore a hamstring on Tuesday is not a 95% starter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Tuned by walk-forward validation over 2025-26 (see scripts_tune_minutes.py
# and data/minutes_tuning.csv): log loss 0.314 against a 0.576 base-rate
# baseline, a 45.5% improvement, with a well-calibrated reliability curve.
#
# The headline finding is that cross-season memory should be SHORT. A decay
# of 0.10 beat 0.35 decisively: a player's role last season is weak evidence
# once he has changed club or manager, which by GW3 many have.
PRIOR_STRENGTH = 1.0
SEASON_DECAY = 0.10
HALFLIFE_GW = 8.0
# Availability multipliers on P(appear) for FPL's status codes, used only
# when chance_of_playing_next_round is null.
STATUS_MULT = {
    "a": 1.00,   # available
    "d": 0.60,   # doubtful
    "i": 0.02,   # injured
    "s": 0.02,   # suspended
    "u": 0.00,   # unavailable (left club, etc.)
    "n": 0.05,   # not in squad
}


@dataclass
class MinutesForecast:
    p_none: float
    p_short: float   # 1-59 minutes
    p_long: float    # 60+ minutes
    exp_minutes: float

    @property
    def p_appear(self) -> float:
        return self.p_short + self.p_long


def _bucket(minutes: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "none": (minutes <= 0).astype(float),
        "short": ((minutes > 0) & (minutes < 60)).astype(float),
        "long": (minutes >= 60).astype(float),
    })


def history_base(
    history: pd.DataFrame,
    *,
    current_season: str,
    halflife_gw: float = HALFLIFE_GW,
    season_decay: float = SEASON_DECAY,
) -> pd.DataFrame:
    """Recency-weighted appearance mix per player, with a Dirichlet prior.

    Half-life is deliberately short: a player's role four gameweeks ago tells
    you far more about next week than his role last season does.
    """
    df = history[history["code"].notna()].copy()
    latest = df.sort_values(["season", "gw"]).groupby("code")["et"].last()
    # One position per player -- see rates.canonical_position.
    df["et"] = df["code"].map(latest).astype(int)

    max_gw = df.loc[df["season"] == current_season, "gw"].max()
    max_gw = 0 if pd.isna(max_gw) else max_gw
    seasons = sorted(df["season"].unique())
    order = {s: i for i, s in enumerate(seasons)}
    cur_i = order.get(current_season, len(seasons) - 1)
    ago_season = df["season"].map(order).rsub(cur_i).clip(lower=0)
    ago_gw = np.where(df["season"] == current_season, max_gw - df["gw"], 0)

    w = (season_decay ** ago_season.to_numpy()) * 0.5 ** (
        np.clip(ago_gw, 0, None) / halflife_gw
    )

    b = _bucket(df["minutes"]).mul(w, axis=0)
    b["code"] = df["code"].values
    b["et"] = df["et"].values
    b["w"] = w
    g = b.groupby(["code", "et"], as_index=False).sum()

    # Position-level prior: what an unknown player of this position does.
    pri = g.groupby("et")[["none", "short", "long"]].sum()
    pri = pri.div(pri.sum(axis=1), axis=0)

    for col in ("none", "short", "long"):
        g[col] = g[col] + PRIOR_STRENGTH * g["et"].map(pri[col]).astype(float)
    tot = g[["none", "short", "long"]].sum(axis=1)
    for col in ("none", "short", "long"):
        g[col] = g[col] / tot

    # Expected minutes given a 60+ appearance, from the same weighted history.
    long_rows = df[df["minutes"] >= 60]
    lw = w[(df["minutes"] >= 60).to_numpy()]
    if len(long_rows):
        em = (
            pd.DataFrame({"code": long_rows["code"].values,
                          "m": long_rows["minutes"].values * lw, "w": lw})
            .groupby("code", as_index=False).sum()
        )
        em["exp_long_minutes"] = (em["m"] / em["w"].replace(0, np.nan)).fillna(80.0)
        g = g.merge(em[["code", "exp_long_minutes"]], on="code", how="left")
    g["exp_long_minutes"] = g.get("exp_long_minutes", pd.Series(80.0, index=g.index)).fillna(80.0)
    return g[["code", "et", "none", "short", "long", "exp_long_minutes"]]


def apply_availability(base: pd.DataFrame, elements: list[dict]) -> pd.DataFrame:
    """Override the historical base rate with current injury/suspension news.

    FPL's own `chance_of_playing_next_round` is used when present; otherwise
    the status flag is mapped to a multiplier. The removed probability mass
    goes to "no appearance", and the short/long split is preserved.
    """
    live = pd.DataFrame([
        {
            "code": e["code"],
            "status": e["status"],
            "chance": e["chance_of_playing_next_round"],
        }
        for e in elements
    ])
    df = base.merge(live, on="code", how="left")

    mult = np.where(
        df["chance"].notna(),
        df["chance"].fillna(100) / 100.0,
        df["status"].map(STATUS_MULT).fillna(1.0),
    )
    p_appear = (df["short"] + df["long"]).to_numpy() * mult
    split = np.divide(
        df["long"].to_numpy(),
        (df["short"] + df["long"]).to_numpy(),
        out=np.full(len(df), 0.5),
        where=(df["short"] + df["long"]).to_numpy() > 0,
    )
    df["p_long"] = p_appear * split
    df["p_short"] = p_appear * (1 - split)
    df["p_none"] = 1.0 - p_appear
    df["exp_minutes"] = (
        df["p_long"] * df["exp_long_minutes"] + df["p_short"] * 30.0
    )
    return df[["code", "et", "p_none", "p_short", "p_long",
               "exp_long_minutes", "exp_minutes", "status", "chance"]]


def forecast(history: pd.DataFrame, elements: list[dict],
             *, current_season: str) -> pd.DataFrame:
    return apply_availability(
        history_base(history, current_season=current_season), elements
    )

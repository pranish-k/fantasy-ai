"""Hierarchical match-level Monte Carlo.

Simulating players independently would be wrong in a way that matters. A
defender's clean sheet *is* his goalkeeper's clean sheet; opposing attackers'
returns are negatively correlated with both. Since P(win a mini-league)
depends entirely on the variance of score *differences*, mis-modelling that
correlation produces confidently wrong answers even with perfect per-player
means.

So we sample top-down: scoreline first, then player events conditional on it.

Every player in the league is simulated on the same draws, producing a
[players x sims] points matrix. Any squad's score is then a subset-sum of
that matrix, which gives common random numbers for free: two candidate
squads are always compared on identical match outcomes, so the noise in
their *difference* is dramatically smaller than in either level.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.scoring import DEF, FWD, GKP, MID, Rules

# BPS awarded for events we model explicitly. The remainder of a player's
# BPS rate (passing, tackles, recoveries) is carried as a residual rate so we
# neither double-count nor ignore it.
BPS_GOAL = {GKP: 12, DEF: 12, MID: 18, FWD: 24}
BPS_ASSIST = 9
BPS_CLEAN_SHEET = {GKP: 12, DEF: 12, MID: 0, FWD: 0}
BPS_PLAY_LONG, BPS_PLAY_SHORT = 6, 3
# Share of goals that are assisted (league-wide, stable season to season).
ASSIST_RATE = 0.74


@dataclass
class SimInputs:
    """Everything needed to simulate one gameweek."""
    players: pd.DataFrame   # code, et, team, p_none, p_short, p_long,
                            # exp_long_minutes, *_p90 rates
    fixtures: pd.DataFrame  # home, away (team names)
    rules: Rules


def _neg_binomial(rng, mean, k=6.0):
    """Overdispersed counts. Real football counts are not Poisson-tight."""
    mean = np.clip(mean, 1e-9, None)
    p = k / (k + mean)
    return rng.negative_binomial(k, p)


def simulate_gameweek(
    inputs: SimInputs,
    n_sims: int = 10_000,
    seed: int = 0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return (points[n_players, n_sims], player_index)."""
    rng = np.random.default_rng(seed)
    # The scorelines were drawn ahead of time; a mismatch here would broadcast
    # into a confusing shape error deep in the allocation loop.
    got = len(inputs.fixtures["home_goals_sim"].iloc[0])
    if got != n_sims:
        raise ValueError(
            f"fixtures carry {got} sampled scorelines but n_sims={n_sims}. "
            "Re-run sample_scorelines with the same n_sims."
        )
    P = inputs.players.reset_index(drop=True)
    n = len(P)
    et = P["et"].to_numpy(int)

    # --- 1. minutes -------------------------------------------------------
    u = rng.random((n, n_sims))
    p_none = P["p_none"].to_numpy()[:, None]
    p_short = P["p_short"].to_numpy()[:, None]
    played = u >= p_none
    is_long = u >= (p_none + p_short)
    is_short = played & ~is_long
    minutes = np.where(
        is_long, P["exp_long_minutes"].to_numpy()[:, None], np.where(is_short, 30.0, 0.0)
    )
    frac90 = minutes / 90.0

    # --- 2. scorelines, then goals conditional on them --------------------
    goals = np.zeros((n, n_sims), dtype=np.int16)
    assists = np.zeros((n, n_sims), dtype=np.int16)
    conceded = np.zeros((n, n_sims), dtype=np.int16)
    clean = np.zeros((n, n_sims), dtype=bool)
    match_id = np.full(n, -1, dtype=int)

    team_rows = {t: np.where(P["team"].to_numpy() == t)[0] for t in P["team"].unique()}

    for m_i, fx in enumerate(inputs.fixtures.itertuples()):
        gh, ga = fx.home_goals_sim, fx.away_goals_sim  # [n_sims] each
        for side, team, gf, gagainst in (
            ("h", fx.home, gh, ga),
            ("a", fx.away, ga, gh),
        ):
            idx = team_rows.get(team)
            if idx is None or len(idx) == 0:
                continue
            match_id[idx] = m_i
            conceded[idx, :] = gagainst[None, :]
            clean[idx, :] = (gagainst == 0)[None, :]
            _allocate(rng, idx, gf, P, frac90, goals, assists, n_sims)

    # A clean sheet only pays if the player was on for 60+ minutes.
    clean &= is_long

    # --- 3. independent per-player counts ---------------------------------
    dc = _neg_binomial(rng, P["defensive_contribution_p90"].to_numpy()[:, None] * frac90)
    saves = _neg_binomial(rng, P["saves_p90"].to_numpy()[:, None] * frac90, k=8.0)
    yellows = (rng.random((n, n_sims)) <
               np.clip(P["yellow_cards_p90"].to_numpy()[:, None] * frac90, 0, 1))

    # --- 4. bonus: rank BPS within each match -----------------------------
    bonus = _bonus(rng, P, et, inputs, minutes, is_long, is_short, goals,
                   assists, clean, saves, frac90, match_id, n_sims)

    # --- 5. compose points ------------------------------------------------
    pts = np.zeros((n, n_sims), dtype=np.float32)
    pts += np.where(is_long, inputs.rules.long_play,
                    np.where(is_short, inputs.rules.short_play, 0))
    goal_val = np.array([inputs.rules.goals[e] for e in et])[:, None]
    pts += goals * goal_val
    pts += assists * inputs.rules.assists
    cs_val = np.array([inputs.rules.clean_sheets[e] for e in et])[:, None]
    pts += clean * cs_val

    gk_def = np.isin(et, [GKP, DEF])[:, None]
    pts -= gk_def * (conceded // inputs.rules.goals_conceded_per)
    is_gk = (et == GKP)[:, None]
    pts += is_gk * (saves // inputs.rules.saves_per_point)
    pts += yellows * inputs.rules.yellow_cards
    pts += bonus

    # Defensive Contribution is a threshold, not a rate: crossing it pays a
    # flat 2 and doing double the work pays exactly the same.
    for e, (thresh, val) in inputs.rules.defensive_contribution.items():
        mask = (et == e)[:, None]
        pts += mask * (dc >= thresh) * val

    pts *= played  # a player who does not appear scores nothing
    return pts, P[["code", "et", "team"]]


def _allocate(rng, idx, team_goals, P, frac90, goals, assists, n_sims):
    """Distribute a team's sampled goals among its players.

    Goals are already fixed by the scoreline; this only decides *who* scored,
    weighted by expected goals and time on the pitch. That keeps the team
    total consistent with the match result, which independent per-player
    sampling would not.
    """
    w = P["expected_goals_p90"].to_numpy()[idx][:, None] * frac90[idx]
    wa = P["expected_assists_p90"].to_numpy()[idx][:, None] * frac90[idx]
    tot = w.sum(axis=0, keepdims=True)
    tota = wa.sum(axis=0, keepdims=True)
    if not np.any(tot > 0):
        return
    cw = np.cumsum(np.divide(w, tot, out=np.zeros_like(w), where=tot > 0), axis=0)
    ca = np.cumsum(np.divide(wa, tota, out=np.zeros_like(wa), where=tota > 0), axis=0)

    max_g = int(team_goals.max()) if len(team_goals) else 0
    for k in range(max_g):
        live = team_goals > k
        if not live.any():
            break
        ug = rng.random(n_sims)
        scorer = (cw < ug[None, :]).sum(axis=0).clip(0, len(idx) - 1)
        hit = live
        np.add.at(goals, (idx[scorer[hit]], np.where(hit)[0]), 1)

        ua = rng.random(n_sims)
        assisted = (rng.random(n_sims) < ASSIST_RATE) & hit
        assister = (ca < ua[None, :]).sum(axis=0).clip(0, len(idx) - 1)
        # A player cannot assist his own goal.
        assisted &= assister != scorer
        np.add.at(assists, (idx[assister[assisted]], np.where(assisted)[0]), 1)


def _bonus(rng, P, et, inputs, minutes, is_long, is_short, goals, assists,
           clean, saves, frac90, match_id, n_sims):
    """Bonus is a within-match ranking, so it cannot be modelled per player.

    We rebuild each player's BPS from the events we simulated, add a residual
    involvement rate for the passing/tackling components we do not model,
    then award 3/2/1 to the top three in each match with FPL's duplicate-tie
    handling.
    """
    n = len(P)
    bps = np.zeros((n, n_sims), dtype=np.float32)
    bps += is_long * BPS_PLAY_LONG + is_short * BPS_PLAY_SHORT
    bps += goals * np.array([BPS_GOAL[e] for e in et])[:, None]
    bps += assists * BPS_ASSIST
    bps += clean * np.array([BPS_CLEAN_SHEET[e] for e in et])[:, None]
    bps += (saves // 3) * 2

    # Residual: observed BPS rate minus what our modelled events explain.
    explained = (
        BPS_PLAY_LONG
        + P["expected_goals_p90"].to_numpy() * np.array([BPS_GOAL[e] for e in et])
        + P["expected_assists_p90"].to_numpy() * BPS_ASSIST
    )
    residual_rate = np.clip(P["bps_p90"].to_numpy() - explained, 0, None)
    bps += _neg_binomial(rng, residual_rate[:, None] * frac90, k=10.0)
    bps *= minutes > 0

    bonus = np.zeros((n, n_sims), dtype=np.float32)
    for m in np.unique(match_id):
        if m < 0:
            continue
        rows = np.where(match_id == m)[0]
        sub = bps[rows]                       # [n_in_match, n_sims]
        order = np.argsort(-sub, axis=0)
        top = sub[order[:3], np.arange(n_sims)[None, :]]  # top-3 BPS values
        for rank, pts_award in enumerate((3, 2, 1)):
            # Ties share the higher award, matching FPL's rule.
            tie = sub >= top[rank][None, :]
            if rank == 0:
                bonus[rows] += tie * pts_award
            else:
                better = np.zeros_like(sub, dtype=bool)
                for r2 in range(rank):
                    better |= sub >= top[r2][None, :]
                bonus[rows] += (tie & ~better) * pts_award
    return bonus


def sample_scorelines(model, fixtures: pd.DataFrame, n_sims: int,
                      seed: int = 0) -> pd.DataFrame:
    """Draw scorelines for each fixture from the Dixon-Coles joint pmf."""
    rng = np.random.default_rng(seed + 999)
    hg, ag = [], []
    for fx in fixtures.itertuples():
        m = model.score_matrix(fx.home, fx.away)
        flat = m.ravel()
        flat = flat / flat.sum()
        draw = rng.choice(len(flat), size=n_sims, p=flat)
        hg.append(draw // m.shape[1])
        ag.append(draw % m.shape[1])
    out = fixtures.copy().reset_index(drop=True)
    out["home_goals_sim"] = hg
    out["away_goals_sim"] = ag
    return out

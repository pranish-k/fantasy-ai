"""Choose the time-decay rate by walk-forward held-out log-likelihood."""
import sys, time; sys.path.insert(0,'src')
import numpy as np, pandas as pd
from scipy.stats import poisson
from fpl.data.history import load_all_fixtures
from fpl.models import team_strength as TS

fx = load_all_fixtures().sort_values('date').reset_index(drop=True)

def match_ll(model, rows):
    """Log-likelihood of observed scorelines under the fitted model."""
    out = []
    for r in rows.itertuples():
        if r.home not in model.teams or r.away not in model.teams:
            continue
        m = model.score_matrix(r.home, r.away)
        h, a = int(r.home_goals), int(r.away_goals)
        if h < m.shape[0] and a < m.shape[1]:
            out.append(np.log(max(m[h, a], 1e-12)))
    return out

HELD = ['2022-23','2023-24','2024-25','2025-26']
BLOCK = 6  # refit every 6 gameweeks
t0=time.time()
results = []
for xi in [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005]:
    lls = []
    for season in HELD:
        s = fx[fx['season']==season]
        for start in range(1, 39, BLOCK):
            block = s[(s['event']>=start) & (s['event']<start+BLOCK)]
            if block.empty: continue
            train = fx[fx['date'] < block['date'].min()]
            if len(train) < 200: continue
            model = TS.fit(train, xi=xi, ref_date=block['date'].min())
            lls += match_ll(model, block)
    results.append((xi, float(np.mean(lls)), len(lls)))
    print(f"xi={xi:<7} mean held-out logLik={np.mean(lls):>8.4f}  n={len(lls)}  ({time.time()-t0:.0f}s)", flush=True)

best = max(results, key=lambda r: r[1])
print(f"\nBEST xi = {best[0]}  (mean logLik {best[1]:.4f})")
hl = np.log(2)/best[0] if best[0] > 0 else float('inf')
print(f"half-life = {hl:.0f} days")
pd.DataFrame(results, columns=['xi','mean_loglik','n']).to_csv('data/xi_tuning.csv', index=False)

"""
Exploration for the residual (LightGBM) model. NOT part of run.sh -- this is a
one-off analysis whose *conclusions* (chosen lags) get baked into preprocessing
and whose *numbers* go into the portfolio. Three questions:
 
1. DRIVER RESPONSE LAGS -- at what lag does each driver best predict kNDVI?
   We cross-correlate ANOMALIES (series minus its own seasonal climatology), not
   raw series, so we measure the true response lag, not shared seasonality.
 
2. RESIDUAL STATIONARITY -- is (kNDVI - climatology) centred ~0 with stable
   spread across the record? If yes, trees model a stationary target.
 
3. RESIDUAL IN-RANGE -- do residuals in the last 92 steps fall inside the range
   of residuals in the context? If yes, trees interpolate (safe), not extrapolate.
"""
import sys
import numpy as np
 
PATH = sys.argv[1]
PERIOD = 46
HORIZON = 92
KNDVI = 4
NAMES = ["air_temp", "evaporation", "precip", "radiation", "kNDVI"]
STEP_DAYS = 8  # nominal, for reporting lags in days
N_SAMPLE = 10000 # change to explore more data, but 10k proved to be enough to determine intial lag structure
MAX_LAG = 12   # 0..12 steps ~ 0..96 days, covers the 1-2 month literature range
 
rng = np.random.default_rng(0)
 
def seasonal_anomalies(cube):
    """Return cube minus its per-pixel, per-phase seasonal climatology.
    Built from the full series here (this is analysis, not prediction)."""
    N, T, V = cube.shape
    sidx = np.arange(T) % PERIOD
    clim = np.empty((N, PERIOD, V), dtype=np.float64)
    for p in range(PERIOD):
        clim[:, p, :] = cube[:, sidx == p, :].mean(axis=1)
    return cube - clim[:, sidx, :], sidx
 
def main():
    print("loading train (sampling", N_SAMPLE, "pixels)")
    tr = np.load(f"{PATH}/train.npz")["train"]
    idx = rng.choice(tr.shape[0], min(N_SAMPLE, tr.shape[0]), replace=False)
    sub = tr[idx].astype(np.float64)          # [N, T, 5]
    N, T, V = sub.shape
 
    anom, sidx = seasonal_anomalies(sub)      # anomalies for all 5 vars
    kanom = anom[:, :, KNDVI]                 # kNDVI anomaly [N, T]
 
    # ---- 1. Cross-correlation: driver anomaly (lead) vs kNDVI anomaly --------
    print("\n=== 1. DRIVER->kNDVI ANOMALY CROSS-CORRELATION (peak = response lag) ===")
    print(f"{'lag(steps)':>10} {'lag(days)':>9}", end="")
    for j in range(4):
        print(f"{NAMES[j]:>12}", end="")
    print()
    best = {j: (0, -1) for j in range(4)}     # driver -> (lag, |corr|)
    for L in range(0, MAX_LAG + 1):
        row = []
        for j in range(4):
            d = anom[:, :T - L, j].ravel() if L > 0 else anom[:, :, j].ravel()
            k = kanom[:, L:].ravel() if L > 0 else kanom.ravel()
            # pearson
            d = d - d.mean(); k = k - k.mean()
            c = float((d * k).mean() / (d.std() * k.std() + 1e-12))
            row.append(c)
            if abs(c) > best[j][1]:
                best[j] = (L, abs(c))
        print(f"{L:>10} {L*STEP_DAYS:>9}", end="")
        for c in row:
            print(f"{c:>12.3f}", end="")
        print()
    print("\npeak |correlation| lag per driver:")
    for j in range(4):
        L, c = best[j]
        print(f"  {NAMES[j]:12} lag {L} steps (~{L*STEP_DAYS} days), |r|={c:.3f}")
 
    # ---- 2. Residual stationarity (kNDVI - climatology), per year-block ------
    print("\n=== 2. RESIDUAL STATIONARITY (per 46-step year-block) ===")
    year = np.arange(T) // PERIOD
    print(f"{'year':>5} {'mean':>10} {'std':>10}")
    for y in range(year.max() + 1):
        r = kanom[:, year == y]
        print(f"{y:>5} {r.mean():>10.4f} {r.std():>10.4f}")
    print("  (flat mean~0 and stable std across years => stationary target)")
 
    # ---- 3. Residual in-range: context vs forecast window -------------------
    print("\n=== 3. RESIDUAL IN-RANGE (context steps vs last 92) ===")
    ctx = kanom[:, :T - HORIZON].ravel()
    win = kanom[:, T - HORIZON:].ravel()
    lo, hi = np.percentile(ctx, [0.1, 99.9])
    below = np.mean(win < lo) * 100
    above = np.mean(win > hi) * 100
    print(f"  context residual p0.1..p99.9 : {lo:.4f} .. {hi:.4f}")
    print(f"  window  residual min..max    : {win.min():.4f} .. {win.max():.4f}")
    print(f"  window residuals below ctx   : {below:.2f} %")
    print(f"  window residuals above ctx   : {above:.2f} %")
    print("  (tiny %% outside => trees interpolate on the residual, safe)")
 
if __name__ == "__main__":
    main()
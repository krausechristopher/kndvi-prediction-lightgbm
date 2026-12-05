"""
Portfolio figure: distribution of per-pixel validation error.
 
Left  : histogram of per-pixel MAE (shows the right-skew; mean >> median).
Right : 2-D density (hexbin) of per-pixel MAE vs seasonal amplitude, coloured by
        pixel count, so the dense band of typical vegetated pixels is visible
        rather than an overplotted blob. Shows error scales with amplitude:
        barren pixels are trivially predicted; vegetated pixels carry the MAE.
Analysis/portfolio artifact; not part of run.sh.
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import lightgbm as lgb
 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
 
DATA = sys.argv[1]
rng = np.random.default_rng(T.SEED)
 
 
def fit_model(train):
    clim, pm, amp = T.climatology(train)
    N = train.shape[0]
    pixels = rng.choice(N, min(T.N_TRAIN_PIXELS, N), replace=False)
    pix = np.repeat(pixels, T.STEPS_PER_PIXEL)
    t = rng.integers(T.MIN_T, train.shape[1], size=pix.shape)
    X = T.build_features(train, clim, pm, amp, pix, t)
    y = train[pix, t, T.KNDVI].astype(np.float64) - clim[pix, t % T.PERIOD]
    m = lgb.LGBMRegressor(**T.LGB_PARAMS); m.fit(X, y)
    return m
 
 
def main():
    print("retraining model")
    train = T.load_cube(DATA, "train.npz", "train")
    model = fit_model(train); del train
 
    print("scoring validation")
    val = T.load_cube(DATA, "validation.npz", "validation")
    clim_v, pm_v, amp_v = T.climatology(val)
    pred = T.predict_window(model, val, clim_v, pm_v, amp_v)
    true = val[:, -T.HORIZON:, T.KNDVI].astype(np.float64)
    per_mae = np.mean(np.abs(pred - true), axis=1)
    amp = amp_v
 
    overall, med = float(per_mae.mean()), float(np.median(per_mae))
    p90 = float(np.percentile(per_mae, 90))
    below = float(np.mean(per_mae < overall)) * 100
    print(f"  mean={overall:.4f}  median={med:.4f}  p90={p90:.4f}  "
          f"{below:.1f}% below mean")
 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
 
    # Left: histogram of per-pixel MAE
    xmax = np.percentile(per_mae, 99.5)
    ax1.hist(per_mae, bins=80, range=(0, xmax), color="#4c78a8", alpha=0.9)
    ax1.axvline(overall, color="#d62728", ls="--", lw=1.5, label=f"mean {overall:.4f}")
    ax1.axvline(med, color="#2ca02c", ls=":", lw=1.5, label=f"median {med:.4f}")
    ax1.set_xlabel("per-pixel MAE"); ax1.set_ylabel("number of pixels")
    ax1.set_title("Per-pixel MAE distribution")
    ax1.legend(fontsize=9); ax1.grid(alpha=0.3)
 
    # Right: density (hexbin) of MAE vs amplitude, log-count colour
    ymax = np.percentile(per_mae, 99.5)
    hb = ax2.hexbin(amp, per_mae, gridsize=60, bins="log", cmap="viridis",
                    extent=(0, float(amp.max()), 0, ymax), mincnt=1)
    cb = fig.colorbar(hb, ax=ax2); cb.set_label("pixels per cell (log)")
    ax2.set_xlabel("seasonal amplitude (max-min of climatology)")
    ax2.set_ylabel("per-pixel MAE")
    ax2.set_title("Per-pixel MAE vs vegetation amplitude")
    ax2.grid(alpha=0.3)
 
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig("results/error_distribution.png", dpi=130, bbox_inches="tight")
    print("saved results/error_distribution.png")
 
 
if __name__ == "__main__":
    if len(sys.argv) < 2 or not os.path.exists(sys.argv[1]):
        print("usage: error_distribution.py <data_dir>"); sys.exit(1)
    main()
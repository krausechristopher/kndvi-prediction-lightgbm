"""
Portfolio figure: 5 representative validation predictions.
 
Retrains the residual model (deterministic, same seed as train.py), predicts the
92-step window for every validation pixel, then selects 5 pixels spanning the
per-pixel error distribution (near-best -> near-worst) and plots, for each:
  * actual kNDVI            (ground truth)
  * climatology only        (the seasonal baseline)
  * residual model          (climatology + LightGBM correction)
so the panels show what the driver-residual layer adds, and where it fails
(the near-worst panel is typically an unpredictable disturbance). Not part of
run.sh -- this is an analysis/portfolio artifact.
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # reuse climatology / feature / prediction logic
 
DATA = sys.argv[1]
OUT = "results/validation_predictions.png"
rng = np.random.default_rng(T.SEED)
 
 
def fit_model(train):
    clim, pm, amp = T.climatology(train)
    N = train.shape[0]
    pixels = rng.choice(N, min(T.N_TRAIN_PIXELS, N), replace=False)
    pix = np.repeat(pixels, T.STEPS_PER_PIXEL)
    t = rng.integers(T.MIN_T, train.shape[1], size=pix.shape)
    X = T.build_features(train, clim, pm, amp, pix, t)
    y = train[pix, t, T.KNDVI].astype(np.float64) - clim[pix, t % T.PERIOD]
    model = lgb.LGBMRegressor(**T.LGB_PARAMS)
    model.fit(X, y)
    return model
 
 
def main():
    print("retraining model")
    train = T.load_cube(DATA, "train.npz", "train")
    model = fit_model(train)
    del train
 
    print("predicting validation")
    val = T.load_cube(DATA, "validation.npz", "validation")
    clim_v, pm_v, amp_v = T.climatology(val)
    n = val.shape[0]
    pred = T.predict_window(model, val, clim_v, pm_v, amp_v)          # residual model
    fc_phase = (np.arange(T.HORIZON) + (1004 - T.HORIZON)) % T.PERIOD
    clim_only = clim_v[:, fc_phase]                                   # climatology only
    true = val[:, -T.HORIZON:, T.KNDVI].astype(np.float64)
 
    per_mae = np.mean(np.abs(pred - true), axis=1)
    order = np.argsort(per_mae)
    pct = [20, 40, 60, 80, 97]
    labels = ["good", "fair", "median", "harder", "near-worst"]
    sel = [order[int(p / 100 * (n - 1))] for p in pct]
 
    steps = np.arange(T.HORIZON)
    fig, axes = plt.subplots(5, 1, figsize=(9, 12), sharex=True)
    for ax, i, lab in zip(axes, sel, labels):
        ax.plot(steps, true[i], color="#222222", lw=2.0, label="actual")
        ax.plot(steps, clim_only[i], color="#1f77b4", lw=1.4, ls="--",
                label="climatology only")
        ax.plot(steps, pred[i], color="#d62728", lw=1.4, ls=":",
                label="residual model")
        ax.set_title(f"{lab}  |  pixel {i}, MAE = {per_mae[i]:.4f}",
                     fontsize=10, loc="left")
        ax.set_ylabel("kNDVI")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="best", fontsize=9, framealpha=0.9)
    axes[-1].set_xlabel("forecast step (8-day intervals; last 92 steps)")
    fig.suptitle("Validation predictions: actual vs climatology vs residual model",
                 y=0.997, fontsize=12)
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig(OUT, dpi=130, bbox_inches="tight")
    print("saved", OUT)
    for lab, i in zip(labels, sel):
        print(f"  {lab:12} pixel {i:7d}  MAE={per_mae[i]:.4f}  "
              f"clim-only MAE={np.mean(np.abs(clim_only[i]-true[i])):.4f}")
 
 
if __name__ == "__main__":
    if len(sys.argv) < 2 or not os.path.exists(sys.argv[1]):
        print("usage: plot.py <data_dir>"); sys.exit(1)
    main()
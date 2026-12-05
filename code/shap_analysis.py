"""
Interpretation of the residual model: which features drive the predicted kNDVI
anomaly, and in which direction. Retrains the model (same seed as train.py),
then computes LightGBM gain importance and SHAP values on a sample. Produces:
  results/shap_importance.png  -- mean |SHAP| bar chart (feature ranking)
  results/shap_beeswarm.png    -- beeswarm (ranking + direction of effect)
Analysis/portfolio artifact; not part of run.sh.
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap
 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T
 
DATA = sys.argv[1]
rng = np.random.default_rng(T.SEED)
 
 
def feature_names():
    d = ["temp", "evap", "precip", "rad"]
    names = list(d)                                  # drivers at t
    for L in T.LAGS:
        names += [f"{x}_lag{L}" for x in d]          # lagged drivers
    for w in T.ROLL:
        names += [f"{x}_roll{w}" for x in d]         # rolling means
    names += ["phase", "clim_value", "pixel_mean", "amplitude", "year"]
    return names
 
 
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
    return model, X
 
 
def main():
    names = feature_names()
    print("retraining model")
    train = T.load_cube(DATA, "train.npz", "train")
    model, X = fit_model(train)
 
    print("\n=== LightGBM gain importance (top 15) ===")
    imp = model.booster_.feature_importance(importance_type="gain")
    for i in np.argsort(imp)[::-1][:15]:
        print(f"  {names[i]:14} {imp[i]:12.0f}")
 
    print("\ncomputing SHAP values on a 40k sample")
    Xs = X[rng.choice(X.shape[0], min(40000, X.shape[0]), replace=False)]
    sv = shap.TreeExplainer(model).shap_values(Xs)
 
    os.makedirs("results", exist_ok=True)
    plt.figure()
    shap.summary_plot(sv, Xs, feature_names=names, plot_type="bar",
                      show=False, max_display=15)
    plt.tight_layout(); plt.savefig("results/shap_importance.png", dpi=130,
                                    bbox_inches="tight"); plt.close()
    plt.figure()
    shap.summary_plot(sv, Xs, feature_names=names, show=False, max_display=15)
    plt.tight_layout(); plt.savefig("results/shap_beeswarm.png", dpi=130,
                                    bbox_inches="tight"); plt.close()
 
    print("\n=== mean |SHAP| ranking (top 15) ===")
    msv = np.abs(sv).mean(0)
    for i in np.argsort(msv)[::-1][:15]:
        print(f"  {names[i]:14} {msv[i]:.6f}")
 
    # Quantitative direction: correlation between each feature's VALUE and its
    # SHAP value. Positive => higher feature value pushes the predicted residual
    # UP; negative => pushes it DOWN. This replaces eyeballing the beeswarm.
    print("\n=== signed direction (corr of feature value with its SHAP) ===")
    print("  sign tells which way a HIGH feature value pushes the prediction")
    for i in np.argsort(msv)[::-1][:15]:
        fv = Xs[:, i].astype(np.float64)
        sc = sv[:, i]
        r = float(np.corrcoef(fv, sc)[0, 1]) if fv.std() > 0 and sc.std() > 0 else 0.0
        print(f"  {names[i]:14} corr={r:+.3f}  high value pushes "
              f"{'UP' if r > 0 else 'DOWN'}")
 
    print("\nsaved results/shap_importance.png, results/shap_beeswarm.png")
 
 
if __name__ == "__main__":
    if len(sys.argv) < 2 or not os.path.exists(sys.argv[1]):
        print("usage: shap_analysis.py <data_dir>"); sys.exit(1)
    main()
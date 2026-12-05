"""
Residual gradient-boosting model for the Kamay kNDVI prediction challenge.
 
Two-stage model
---------------
1. SEASONAL CLIMATOLOGY (per pixel): mean kNDVI at each of the 46 phases of the
   annual cycle (phase = step % 46; period from the kNDVI ACF). Dominant signal.
2. DRIVER RESIDUAL (LightGBM): the climatology cannot see year-specific
   anomalies (a drought summer sits below the average summer). Those anomalies
   correlate with the meteorological drivers, which are present in the forecast
   window (only kNDVI is withheld). So gradient-boosted trees predict the
   residual (actual - climatology) from the drivers; then:
       prediction = climatology + predicted_residual.
 
Key constraint: lagged *kNDVI* is NOT usable (it is the NaN target in the
window). We never build it; the climatology value is its always-available proxy.
Contract: results/solution.npz key "solution" [n_test, 92] float32; info.toml. 
Target values after prediction are clipped to the valid kNDVI range of 0 to 1.
"""
 
import sys
import os
import numpy as np
import lightgbm as lgb
from tomlkit import toml_file
 
DATA_PATH = sys.argv[1]
RESULTS_PATH = "results/solution.npz"
 
PERIOD = 46
HORIZON = 92
KNDVI = 4
DRIVERS = slice(0, 4)
LAGS = [1, 2, 3, 4, 5, 6]
ROLL = [3, 6]
MIN_T = max(LAGS)
 
N_TRAIN_PIXELS = 60000
STEPS_PER_PIXEL = 90
N_TRAIN_EVAL_PIXELS = 40000
SEED = 0
 
NUM_THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
 
LGB_PARAMS = dict(
    objective="regression_l1",
    n_estimators=500, learning_rate=0.05, num_leaves=63,
    min_child_samples=200, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, num_threads=NUM_THREADS,
    seed=SEED, deterministic=True, force_row_wise=True, verbosity=-1,
)
 
rng = np.random.default_rng(SEED)
 
 
def climatology(cube):
    N, T, _ = cube.shape
    ctx = T - HORIZON
    sidx = np.arange(ctx) % PERIOD
    k = cube[:, :ctx, KNDVI].astype(np.float64)
    clim = np.empty((N, PERIOD), dtype=np.float64)
    for p in range(PERIOD):
        sel = sidx == p
        clim[:, p] = k[:, sel].mean(axis=1) if sel.any() else k.mean(axis=1)
    return clim, k.mean(axis=1), clim.max(axis=1) - clim.min(axis=1)
 
 
def build_features(cube, clim, pixel_mean, amplitude, pix, t):
    feats = [cube[pix, t][:, DRIVERS]]
    for L in LAGS:
        feats.append(cube[pix, t - L][:, DRIVERS])
    for w in ROLL:
        s = np.zeros((len(pix), 4), dtype=np.float64)
        for kk in range(w):
            s += cube[pix, t - kk][:, DRIVERS]
        feats.append(s / w)
    phase = t % PERIOD
    extra = np.column_stack([
        phase, clim[pix, phase], pixel_mean[pix], amplitude[pix], t // PERIOD,
    ])
    return np.hstack([np.hstack(feats), extra]).astype(np.float32)
 
 
def window_rows(n_pixels, pixels=None):
    if pixels is None:
        pixels = np.arange(n_pixels)
    steps = np.arange(HORIZON) + (1004 - HORIZON)
    return np.repeat(pixels, HORIZON), np.tile(steps, len(pixels))
 
 
def load_cube(path, name, key):
    return np.load(os.path.join(path, name))[key]
 
 
def load_test(path):
    if os.path.exists(os.path.join(path, "test.npz")):
        return load_cube(path, "test.npz", "test")
    if os.path.exists(os.path.join(path, "test_nosolution.npz")):
        return load_cube(path, "test_nosolution.npz", "test")
    print("No test data found. Exiting.")
    sys.exit(1)
 
 
def predict_window(model, cube, clim, pixel_mean, amplitude, pixels=None):
    pix, t = window_rows(cube.shape[0], pixels)
    X = build_features(cube, clim, pixel_mean, amplitude, pix, t)
    pred = clim[pix, t % PERIOD] + model.predict(X)
    return np.nan_to_num(pred.reshape(-1, HORIZON), nan=0.0)
 
 
def mae_window(model, cube, clim, pixel_mean, amplitude, pixels):
    pred = predict_window(model, cube, clim, pixel_mean, amplitude, pixels)
    true = cube[pixels, -HORIZON:, KNDVI].astype(np.float64)
    return float(np.mean(np.abs(pred - true)))
 
 
def write_info(path, train_err, val_err, solution_path):
    info = toml_file.TOMLFile(path)
    data = info.read()
    data["errors"]["train_error"] = train_err
    data["errors"]["validation_error"] = val_err
    info.write(data)
 
 
def main():
    print("starting; threads =", NUM_THREADS)
 
    print("loading train")
    train = load_cube(DATA_PATH, "train.npz", "train")
    N, T, _ = train.shape
    print("train:", train.shape)
 
    print("building climatology")
    clim_tr, pm_tr, amp_tr = climatology(train)
 
    print("sampling training rows")
    npix = min(N_TRAIN_PIXELS, N)
    pixels = rng.choice(N, npix, replace=False)
    pix = np.repeat(pixels, STEPS_PER_PIXEL)
    t = rng.integers(MIN_T, T, size=pix.shape)
    X = build_features(train, clim_tr, pm_tr, amp_tr, pix, t)
    y = train[pix, t, KNDVI].astype(np.float64) - clim_tr[pix, t % PERIOD]
    print("training matrix:", X.shape)
 
    print("fitting LightGBM")
    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(X, y)
 
    print("scoring train error")
    tr_eval = rng.choice(N, min(N_TRAIN_EVAL_PIXELS, N), replace=False)
    train_err = mae_window(model, train, clim_tr, pm_tr, amp_tr, tr_eval)
    del X, y, train
 
    print("loading validation")
    val = load_cube(DATA_PATH, "validation.npz", "validation")
    clim_v, pm_v, amp_v = climatology(val)
    val_err = mae_window(model, val, clim_v, pm_v, amp_v, np.arange(val.shape[0]))
    del val
 
    print("loading test")
    test = load_test(DATA_PATH)
    clim_te, pm_te, amp_te = climatology(test)
    solution = predict_window(model, test, clim_te, pm_te, amp_te)
    print("solution.shape:", solution.shape)
 
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    # kNDVI = tanh(NDVI^2) is bounded to [0, ~0.76); the additive residual can
    # push barren-pixel predictions slightly out of range, so clip to be valid.
    solution = np.clip(solution, 0.0, 1.0)
    np.savez_compressed(RESULTS_PATH, solution=solution.astype(np.float32))
 
    print("training error:", train_err)
    print("validation error:", val_err)
    write_info("info.toml", train_err=train_err, val_err=val_err,
               solution_path=RESULTS_PATH)
    print("done")
 
 
def check_args():
    if len(sys.argv) < 2:
        print("Please provide the data path as an argument.")
        sys.exit(1)
    if not os.path.exists(sys.argv[1]):
        print("The provided data path does not exist.")
        sys.exit(1)
 
 
if __name__ == "__main__":
    check_args()
    main()
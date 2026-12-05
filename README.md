# kNDVI Time Series Prediction with a LightGBM Residual Model

Predicting the last 92 time steps of kNDVI time series from meteorological drivers.
My solution decomposes each pixel's series into a seasonal baseline and residuals, and uses LightGBM to predict the residuals.
It reached a test MAE of **0.0183** and placed in the **top 5** of the course leaderboard.

Developed for the kNDVI Prediction Challenge in the *Spatio-Temporal Data* course (summer term 2026, Leipzig University).
The project scaffold (`run.sh`, `pyproject.toml` and the data loading) is based on the course template by [Guido Kraemer](https://github.com/gdkrmr) (Leipzig University).

![Validation predictions: observed kNDVI vs. climatology vs. residual model](fig/validation_predictions.png)

## The task

Each sample is a pixel time series with five variables: air temperature, evaporation, precipitation, radiation and kNDVI.
In the test set, only kNDVI is masked for the last 92 time steps; the meteorological drivers remain available.
Training, validation and test data come from separate geographic blocks, so the model has to generalise to unseen locations.
Predictions are scored with the mean absolute error (MAE).

## Approach

**Reframing the task.**
Because the drivers are known for the full period, the task can be treated as a driver-informed regression at each time step
instead of a forecast of kNDVI from its own past.

**Finding the seasonal cycle.**
The documented time axis (2000-03-01 to 2021-12-27, 8-day steps) implies 996 steps, but the files contain 1004,
so calendar dates could not be matched reliably. Instead, I derived the yearly cycle from the kNDVI autocorrelation,
which peaks at lag 46 (r ≈ 0.91) and again at lag 92. Each step is assigned a seasonal phase with `t mod 46`.

**Two-stage decomposition.**
1. *Seasonal baseline:* For each pixel, kNDVI is averaged per phase over the observed 912 steps only, which avoids temporal leakage.
2. *Residual model:* LightGBM (L1 objective, matching the MAE metric) predicts the deviation from this baseline.
   The final prediction is the seasonal value plus the predicted residual, clipped to the valid kNDVI range of 0 to 1.

Removing the seasonality leaves approximately stationary residuals, and the residuals in the forecast window stay within the range seen during training,
so the trees interpolate rather than extrapolate.

**Features**
- Seasonal baseline value, seasonal phase, per-pixel mean and amplitude (as a proxy for land cover)
- Meteorological drivers at the same time step
- Lags of 1 to 6 steps and rolling means of 3 to 6 steps, selected from a cross-correlation analysis between drivers and kNDVI residuals
- A year index (`t // 46`) to capture trends

No lagged kNDVI is used, since it is the target. The model was trained on about 5.4 million pixel–time-step rows.

## Results

| Method | Train MAE | Validation MAE | Test MAE |
|---|---|---|---|
| Linear baseline, drivers only (provided by the course) | ≈ 0.060 | ≈ 0.060 | 0.0737 |
| Seasonal baseline only | 0.0174 | 0.0175 | 0.0204 |
| **Seasonal baseline + LightGBM residuals** | **0.0140** | **0.0151** | **0.0183** |

Seasonality explains most of the kNDVI variation: the seasonal baseline alone is about 3.6 times better than the linear model on the test set. The residual model improves on it by about 10–14 % on validation and test data. That is close to what the drivers can offer, since their correlation with the kNDVI residuals is weak (|r| ≤ 0.15).

![Per-pixel MAE distribution and relation to seasonal amplitude](fig/error_distribution.png)

The per-pixel validation error is right-skewed (mean 0.0151, median 0.0104).
Bare or sparsely vegetated pixels are predicted accurately, while strongly seasonal, vegetated pixels show larger errors.

![SHAP summary plot of the residual model](fig/shap_beeswarm.png)

The SHAP analysis shows that the seasonal baseline has the largest influence on the residuals, followed by the accumulated effects of temperature and precipitation.
The year index captures a trend in the data. Evaporation was not used by the model, although the cross-correlation analysis had suggested it. High seasonal values push the predicted residual down and low values push it up. This is a property of the L1 loss, which fits the median of skewed residuals at the seasonal extremes, and I confirmed it on synthetic data.

## Critical assessment

The score is good for this challenge setup, but it would overstate the skill for a genuine future forecast:

- **Mild temporal optimism.** The seasonal baseline excludes the forecast window, but the residual model is trained on all time steps of the training pixels, including the years of the forecast window. The test years therefore lie inside the model's training period.
- **Spatial blocking separates space, not time.** The greening trend is consistent across regions, and spatially smooth drivers such as temperature carry correlation across blocks, so part of what the model learned transfers easily to the test regions.
- **The trend is a staircase, not a slope.** The year index gives a global, step-wise offset. It works within the observed years but flattens beyond them, and it cannot capture spatially uneven warming.
- **Disturbances and artefacts set a floor on the error.** Abrupt changes (fires, floods, harvest) and physically impossible negative kNDVI values in the targets cannot be predicted from smooth drivers. Clipping fixes the predictions, not the targets.
- **The aggregate MAE is dominated by vegetated pixels.** Bare pixels are trivial to predict, so the per-pixel error distribution is right-skewed.

**What I would do differently** for a true forecasting setting: detrend each pixel explicitly and add the projected trend back at inference, or use linear leaves (`linear_tree=True`) so the trend can extrapolate; exclude the forecast window from model training as well, for an honest out-of-sample estimate; and add drought or water-deficit indices derived from the drivers, or a temporal neural network.

## Running it

The full analysis runs with a single entry point and is reproducible on Leipzig University's HPC cluster:

```bash
./run.sh
```

`run.sh` sets up a pinned uv environment (`uv.lock`), computes the seasonal baseline and features, trains the model
and writes the prediction to `results/solution.npz`. It runs without user input, can be repeated safely,
and reproduced identical errors on the cluster.
To run it elsewhere, set the data location via an environment variable:

```bash
KNDVI_DATA_DIR=/path/to/kndvi_prediction_data ./run.sh
```

## Data

The challenge data were provided by the course and cannot be shared.
A similar dataset can be built from the public [Earth System Data Cube (ESDC)](https://earthsystemdatalab.net/guide/data/pre-generated/ESDC/),
which provides kNDVI, air temperature, evaporation, precipitation and radiation at 8-day resolution.

## Repository structure

```
├── run.sh            # entry point: environment, seasonal baseline, features, training, prediction
├── code/             # analysis code
├── fig/              # figures shown in this README
├── results/          # solution.npz is written here by run.sh (not committed)
├── pyproject.toml    # project and dependency definition
├── uv.lock           # pinned dependency versions
└── .python-version   # Python version used by uv
```

## References

Camps-Valls, G., Campos-Taberner, M., Moreno-Martínez, Á., Walther, S., Duveiller, G., Cescatti, A., Mahecha, M. D., Muñoz-Marí, J., García-Haro, F. J., Guanter, L., Jung, M., Gamon, J. A., Reichstein, M., & Running, S. W. (2021). A unified vegetation index for quantifying the terrestrial biosphere. *Science Advances, 7*(9), eabc7447. https://doi.org/10.1126/sciadv.abc7447

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*, 3146–3154. https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*, 4765–4774. https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html

Wu, D., Zhao, X., Liang, S., Zhou, T., Huang, K., Tang, B., & Zhao, W. (2015). Time-lag effects of global vegetation responses to climate change. *Global Change Biology, 21*(9), 3520–3531. https://doi.org/10.1111/gcb.12945

## License

Code: MIT License (see `LICENSE`).

## Author

Christopher Krause, M.Sc. student in Earth System Data Science and Remote Sensing, Leipzig University

# Interview notes

## Walkthrough

Run `uv run --locked forecast-demo` and compare the two models' pooled MAE. Inspect the first fold's origin, final training timestamp, actuals and predictions. In the seasonal model each prediction reads the corresponding phase from the final training cycle. In the naive model every prediction repeats the last training value.

## Design decisions

- **Why start with these methods?** The models form strong, transparent reference points for persistent and periodic series. A costly model should earn its place on a realistic evaluation.
- **Why roll the origin forward?** Forward splits preserve what the model could know at issuance. Expanding training windows approximate having access to more history over time and expose variation across horizons and origins.
- **How do you test leakage?** Change the first fold's first held-out value and compare the forecasts from that fold. Predictions stay identical and the errors change. A later fold may legitimately see the observation as part of its history.
- **How do you interpret WAPE?** The denominator scales errors by total observed magnitude. It is undefined on an all-zero set. Report MAE alongside it and compare model results within the same evaluation window.
- **What happens with missing timestamps?** Input validation requires equal UTC intervals for the supplied frequency. An upstream data contract should define whether a missing reading is unknown or an actual zero before resampling.
- **How would you add a model?** Add a deterministic fit/predict interface that receives only the training prefix. Select hyperparameters on earlier folds, reserve a later evaluation period, and test distribution shifts by horizon and source.

## Portfolio description

Built a FastAPI forecasting service with seasonal baselines, leakage-aware rolling-origin backtests and error reports by forecast horizon.

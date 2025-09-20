OVERVIEW
- Leak-free pipeline: chronological split, Min–Max [0,1] scaling on TRAIN only, feature selection on TRAIN only.
- Models: Persistence, Random Forest (Bagging), LSBoost, and a stacked ensemble.

SCRIPTS
1) 00_run_all.m
   - Runs 01_prepare_data.m then 02_train_models.m; writes outputs and summary_metrics.csv.
   - Run: run('code/00_run_all.m')

2) 01_prepare_data.m
   - Input: data/Raw.csv (timestamp required, ISO 8601)
   - Output: data/Processed.csv (sorted by timestamp)
   - Add cleaning/feature engineering here.

3) 02_train_models.m
   - Input: data/Processed.csv
   - Steps: sort, 80/20 split (chronological), Min–Max scale TRAIN only, feature selection TRAIN only, train/evaluate models.
   - Outputs: predictions_test.csv, feature_list.txt, hyperparams.json, processed_* CSVs.

CONFIGURATION
- Target variable: set manually (e.g., target = 'NO2') or rely on auto-pick.
- Split ratio: change idxCut = floor(0.8 * n); or use a calendar cut.
- Normalization: Min–Max [0,1] (TRAIN only). To use z-score later, replace scaling block.
- Feature selection: threshold = TRAIN median importance; adjust with percentile.
- Models: tune NumLearningCycles/hyperopt options.
- Reproducibility: set rng(42, 'twister') at the top.

DATA REQUIREMENTS
- 'timestamp' column parseable as YYYY-MM-DD HH:MM:SS
- At least one pollutant column: NO2 / PM2_5 / PM25 / PM10 / CO

OUTPUT FORMATS
- predictions_test.csv: timestamp, y_true, y_pred_persist, y_pred_rf, y_pred_boost, y_pred_stacked
- feature_list.txt: kept features (one per line)
- hyperparams.json: target, model params, scaler method=minmax_0_1, min/max arrays, KeptFeatures
- processed_train/test(.csv): original units, kept features only
- processed_train/test_minmax(.csv): scaled to [0,1], kept features only

TROUBLESHOOTING
- Missing timestamp: fix Raw.csv to include a valid timestamp.
- No target found: ensure a valid pollutant column or set target manually.
- Few rows: adjust split size (idxCut) or add more data.
- Out-of-range scaling: values clipped to [0,1]; indicates TEST outside TRAIN range.

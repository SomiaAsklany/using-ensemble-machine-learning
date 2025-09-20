%% 00_run_all.m
% Orchestrates the full pipeline:
% 1) Prepare data (read + chronological sort) -> data/Processed.csv
% 2) Train/evaluate models with leak-free pipeline -> exports artifacts to outputs/
% 3) Summarize metrics from outputs/predictions_test.csv -> outputs/summary_metrics.csv

clc; fprintf('=== Air Quality Forecasting: Full Run ===\n');
fprintf('Start time: %s\n\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));

% Sanity check
if ~isfile(fullfile('data','Raw.csv'))
    error('data/Raw.csv not found. Please place your raw dataset (with a timestamp column) into data/Raw.csv');
end

% 1) Prepare data
fprintf('Step 1: Preparing data...\n');
run(fullfile('code','01_prepare_data.m'));

% 2) Train and evaluate
fprintf('\nStep 2: Training & evaluating models...\n');
run(fullfile('code','02_train_models.m'));

% 3) Summarize metrics
fprintf('\nStep 3: Summarizing metrics...\n');
predPath = fullfile('outputs','predictions_test.csv');
if ~isfile(predPath)
    error('Predictions not found at outputs/predictions_test.csv');
end

Tpred = readtable(predPath);
reqCols = {'y_true','y_pred_persist','y_pred_rf','y_pred_boost','y_pred_stacked'};
for i=1:numel(reqCols)
    assert(any(strcmp(Tpred.Properties.VariableNames, reqCols{i})), 'Missing column: %s', reqCols{i});
end

rmse = @(a,b) sqrt(mean((a-b).^2));
mae  = @(a,b) mean(abs(a-b));
r2   = @(yt,yp) 1 - sum((yt-yp).^2) / sum((yt-mean(yt)).^2);

models = {'y_pred_persist','y_pred_rf','y_pred_boost','y_pred_stacked'};
M = table('Size',[numel(models) 4], 'VariableTypes',{'string','double','double','double'}, ...
    'VariableNames',{'model','RMSE','MAE','R2'});

for i=1:numel(models)
    yhat = Tpred.(models[i]);
    yt   = Tpred.y_true;
    M.model(i) = string(models[i]);
    M.RMSE(i)  = rmse(yt, yhat);
    M.MAE(i)   = mae(yt, yhat);
    M.R2(i)    = r2(yt, yhat);
end

writetable(M, fullfile('outputs','summary_metrics.csv'));
disp(M);

fprintf('\nArtifacts ready in outputs/:\n');
fprintf(' - predictions_test.csv\n - feature_list.txt\n - hyperparams.json\n - processed_train.csv / processed_test.csv\n - processed_train_standardized.csv / processed_test_standardized.csv\n - summary_metrics.csv\n');

fprintf('\nEnd time: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
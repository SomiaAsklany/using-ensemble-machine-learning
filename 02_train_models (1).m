%% 02_train_models.m
% (ii) Perform ALL feature selection & normalization strictly within TRAIN to prevent leakage
% Normalization method: Min-Max scaling to [0,1], fitted on TRAIN ONLY.
% (iii) Export reproducible outputs: processed train/test splits, kept features, hyperparams, and test predictions.

procPath = fullfile('data', 'Processed.csv');
outDir = fullfile('outputs'); if ~isfolder(outDir); mkdir(outDir); end

T = readtable(procPath);
assert(any(strcmpi(T.Properties.VariableNames,'timestamp')), 'Processed.csv must contain timestamp');

% --- Chronological sort
T.timestamp = datetime(T.timestamp, 'InputFormat','yyyy-MM-dd HH:mm:ss');
T = sortrows(T, 'timestamp');

% --- Choose target pollutant (prefer NO2 if present)
varNames = T.Properties.VariableNames;
nonFeature = {'timestamp'};
preferredTargets = {'NO2','NO','PM2_5','PM25','PM10','CO'};
target = '';
for i = 1:numel(preferredTargets)
    if any(strcmpi(varNames, preferredTargets{i}))
        target = varNames{strcmpi(varNames, preferredTargets{i})};
        break;
    end
end
if isempty(target)
    error('Target pollutant not found. Ensure a column like NO2/PM2_5/PM10 exists.');
end

% --- Build features/target
Xvars = setdiff(varNames, [nonFeature, {target}]);
X = T{:, Xvars};
y = T{:, target};

% --- Temporal split 80/20
n = size(T,1);
idxCut = max(2, floor(0.8 * n)); % keep at least one point for persistence baseline
idxTrain = 1:idxCut;
idxTest  = (idxCut+1):n;

Xtrain = X(idxTrain, :);
ytrain = y(idxTrain, :);
Xtest  = X(idxTest, :);
ytest  = y(idxTest, :);

Ttrain = T(idxTrain, :);
Ttest  = T(idxTest, :);

% --- Min-Max normalization to [0,1] (FIT ON TRAIN ONLY) ---
xmin = min(Xtrain, [], 1, 'omitnan');
xmax = max(Xtrain, [], 1, 'omitnan');
den = xmax - xmin;
den(den == 0) = 1;  % avoid division by zero for constant features

XtrainS = (Xtrain - xmin) ./ den;
XtestS  = (Xtest  - xmin) ./ den;

% Clip to [0,1] in case of out-of-range values
XtrainS = max(0, min(1, XtrainS));
XtestS  = max(0, min(1, XtestS));

% --- Feature selection on TRAIN only using RandomForest importance ---
tempModel = TreeBagger(800, XtrainS, ytrain, 'Method','regression', 'OOBPredictorImportance','on');
imp = tempModel.OOBPermutedPredictorDeltaError;
th = median(imp(~isnan(imp)));
keep = find(imp > th);
XtrainFS = XtrainS(:, keep);
XtestFS  = XtestS(:, keep);
keptFeatures = Xvars(keep);

% --- Persistence baseline (y_hat(t+1) = y(t)) ---
yPrev = y(idxTest - 1);
yhat_persist = yPrev;

rmse = @(a,b) sqrt(mean((a-b).^2));
mae  = @(a,b) mean(abs(a-b));
r2   = @(yt,yp) 1 - sum((yt-yp).^2) / sum((yt-mean(yt)).^2);

rmse_persist = rmse(ytest, yhat_persist);
mae_persist  = mae(ytest, yhat_persist);
r2_persist   = r2(ytest, yhat_persist);

% --- Random Forest (Bagging) with limited hyperopt ---
t = templateTree('Reproducible', true);
rfModel = fitrensemble(XtrainFS, ytrain, 'Method','Bag', 'NumLearningCycles',800, 'Learners',t, ...
    'OptimizeHyperparameters', {'MinLeafSize','NumVariablesToSample'}, ...
    'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName','expected-improvement-plus','ShowPlots',false,'Verbose',0));

yhat_rf = predict(rfModel, XtestFS);

% --- LSBoost ---
boostModel = fitrensemble(XtrainFS, ytrain, 'Method','LSBoost', 'NumLearningCycles',800, ...
    'OptimizeHyperparameters', {'MinLeafSize'}, ...
    'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName','expected-improvement-plus','ShowPlots',false,'Verbose',0));

yhat_boost = predict(boostModel, XtestFS);

% --- Simple stacked ensemble of RF + Boost ---
stackInputTrain = [predict(rfModel, XtrainFS), predict(boostModel, XtrainFS)];
stackInputTest  = [yhat_rf, yhat_boost];
stacked = fitrensemble(stackInputTrain, ytrain, 'Method','LSBoost');
yhat_stack = predict(stacked, stackInputTest);

% --- Metrics ---
rmse_rf = rmse(ytest, yhat_rf);       mae_rf = mae(ytest, yhat_rf);       r2_rf = r2(ytest, yhat_rf);
rmse_boost = rmse(ytest, yhat_boost); mae_boost = mae(ytest, yhat_boost); r2_boost = r2(ytest, yhat_boost);
rmse_stack = rmse(ytest, yhat_stack); mae_stack = mae(ytest, yhat_stack); r2_stack = r2(ytest, yhat_stack);

fprintf('\n=== Test Performance ===\n');
fprintf('Persistence  -> RMSE: %.4f | MAE: %.4f | R2: %.4f\n', rmse_persist, mae_persist, r2_persist);
fprintf('RandomForest -> RMSE: %.4f | MAE: %.4f | R2: %.4f\n', rmse_rf, mae_rf, r2_rf);
fprintf('LSBoost      -> RMSE: %.4f | MAE: %.4f | R2: %.4f\n', rmse_boost, mae_boost, r2_boost);
fprintf('Stacked      -> RMSE: %.4f | MAE: %.4f | R2: %.4f\n\n', rmse_stack, mae_stack, r2_stack);

% --- (iii) Export reproducible outputs ---

% A) Test predictions
predTbl = table(T.timestamp(idxTest), ytest, yhat_persist, yhat_rf, yhat_boost, yhat_stack, ...
    'VariableNames', {'timestamp','y_true','y_pred_persist','y_pred_rf','y_pred_boost','y_pred_stacked'});
writetable(predTbl, fullfile(outDir, 'predictions_test.csv'));

% B) Kept features list
fid = fopen(fullfile(outDir, 'feature_list.txt'), 'w');
fprintf(fid, 'Target: %s\n', target);
fprintf(fid, 'Kept features (%d):\n', numel(keptFeatures));
for i=1:numel(keptFeatures), fprintf(fid, '%s\n', keptFeatures{i}); end
fclose(fid);

% C) Hyperparameters + scaler params (min/max)
hp.target = target;
hp.NumLearningCycles_RF = 800;
hp.MinLeafSize_RF = rfModel.ModelParameters.MinLeaf;
hp.NumVariablesToSample_RF = rfModel.ModelParameters.NumVariablesToSample;
hp.NumLearningCycles_Boost = 800;
hp.MinLeafSize_Boost = boostModel.ModelParameters.MinLeaf;
hp.Scaler.method = 'minmax_0_1';
hp.Scaler.min = xmin(:, keep);
hp.Scaler.max = xmax(:, keep);
hp.KeptFeatures = keptFeatures;
jsonStr = jsonencode(hp);
fid = fopen(fullfile(outDir, 'hyperparams.json'), 'w'); fwrite(fid, jsonStr, 'char'); fclose(fid);

% D) Export processed TRAIN/TEST splits with kept features (original units)
trainOut = Ttrain(:, [{'timestamp', target}, keptFeatures]);
testOut  = Ttest(:,  [{'timestamp', target}, keptFeatures]);
writetable(trainOut, fullfile(outDir, 'processed_train.csv'));
writetable(testOut,  fullfile(outDir, 'processed_test.csv'));

% E) Export SCALED versions (Min-Max [0,1]) for the kept features
trainS = array2table(XtrainFS, 'VariableNames', strcat(keptFeatures, "_mm01"));
testS  = array2table(XtestFS,  'VariableNames', strcat(keptFeatures, "_mm01"));
trainS = [Ttrain(:, {'timestamp', target}) trainS];
testS  = [Ttest(:,  {'timestamp', target}) testS];
writetable(trainS, fullfile(outDir, 'processed_train_minmax.csv'));
writetable(testS,  fullfile(outDir, 'processed_test_minmax.csv'));

fprintf('Artifacts exported to %s\n', outDir);
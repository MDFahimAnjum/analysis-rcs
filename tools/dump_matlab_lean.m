function dump_matlab_lean(deviceFolder, outFile, rcsLibPath)
%DUMP_MATLAB_LEAN Run ProcessRCS + createCombinedTable; save numeric columns to a v7.3 .mat.
%
%   Lean variant of dump_matlab_intermediates for batch comparison: no CSVs,
%   only numeric/logical table columns (HDF5, readable with h5py).

addpath(genpath(rcsLibPath));

info = struct();
info.ok = 0;
info.errorMessage = '';
info.processElapsedSec = NaN;
info.combinedElapsedSec = NaN;

try
    tic;
    [unifiedDerivedTimes, timeDomainData, ~, ~, AccelData, ~, ~, ...
        PowerData, ~, ~, FFTData, ~, ~, AdaptiveData, ~, ~, ...
        ~, ~, ~, eventLogTable, metaData, ...
        stimSettingsOut, ~, stimLogSettings, DetectorSettings, ...
        AdaptiveStimSettings, AdaptiveEmbeddedRuns_StimSettings] = ...
        ProcessRCS(deviceFolder, 2, 0);
    info.processElapsedSec = toc;

    tic;
    combinedDataTable = table();
    if ~isempty(timeDomainData)
        dataStreams = {timeDomainData, AccelData, PowerData, FFTData, AdaptiveData};
        combinedDataTable = createCombinedTable(dataStreams, unifiedDerivedTimes, metaData);
    end
    info.combinedElapsedSec = toc;

    TD = table_numeric(timeDomainData);
    Accel = table_numeric(AccelData);
    Power = table_numeric(PowerData);
    FFT = table_numeric(FFTData);
    Adaptive = table_numeric(AdaptiveData);
    Comb = table_numeric(combinedDataTable);
    if isempty(unifiedDerivedTimes)
        Unified = zeros(0, 1);
    else
        Unified = unifiedDerivedTimes(:);
    end

    info.nEventLog = safe_height(eventLogTable);
    info.nStimSettings = safe_height(stimSettingsOut);
    info.nStimLog = safe_height(stimLogSettings);
    info.nDetector = safe_height(DetectorSettings);
    info.nAdaptiveStim = safe_height(AdaptiveStimSettings);
    info.nAdaptiveEmbedded = safe_height(AdaptiveEmbeddedRuns_StimSettings);
    info.ok = 1;

    save(outFile, 'info', 'Unified', 'TD', 'Accel', 'Power', 'FFT', 'Adaptive', 'Comb', '-v7.3');
catch err
    info.ok = 0;
    info.errorMessage = getReport(err, 'basic');
    save(outFile, 'info', '-v7.3');
end
end

function S = table_numeric(T)
S = struct();
S.nRows = 0;
if isempty(T) || ~istable(T)
    return;
end
S.nRows = height(T);
names = T.Properties.VariableNames;
for i = 1:numel(names)
    v = T.(names{i});
    if isnumeric(v) || islogical(v)
        S.(matlab.lang.makeValidName(names{i})) = double(v);
    end
end
end

function n = safe_height(T)
if isempty(T)
    n = 0;
elseif istable(T)
    n = height(T);
else
    n = numel(T);
end
end

function dump_matlab_analysis(deviceFolder, outDir, rcsLibPath)
%DUMP_MATLAB_ANALYSIS Dump getPowerFromTimeDomain / calculateNewPower / Hann /
% debug table / rcs_anonymize for Python parity checks.

if nargin < 3 || isempty(rcsLibPath)
    error('rcsLibPath is required (path to Analysis-rcs-data-master/code)');
end
if ~isfolder(deviceFolder)
    error('deviceFolder not found: %s', deviceFolder);
end
if ~isfolder(outDir)
    mkdir(outDir);
end

addpath(genpath(rcsLibPath));

%% Hann windows (no session data)
hannDir = fullfile(outDir, 'hann');
if ~isfolder(hannDir), mkdir(hannDir); end
Ls = [64, 256, 1024];
pcts = {'100% Hann', '50% Hann', '25% Hann'};
for iL = 1:numel(Ls)
    for iP = 1:numel(pcts)
        w = hannWindow(Ls(iL), pcts{iP});
        tag = strrep(strrep(pcts{iP}, '%', 'pct'), ' ', '_');
        writematrix(w(:), fullfile(hannDir, sprintf('L%d_%s.csv', Ls(iL), tag)));
    end
end

%% ProcessRCS + combined table (same flags as dump_matlab_intermediates)
processFlag = 2;
shortGaps_systemTick = 0;
fprintf('ProcessRCS: %s\n', deviceFolder);
tic;
[unifiedDerivedTimes, timeDomainData, timeDomainData_onlyTimeVariables, timeDomain_timeVariableNames, ...
    AccelData, AccelData_onlyTimeVariables, Accel_timeVariableNames, ...
    PowerData, PowerData_onlyTimeVariables, Power_timeVariableNames, ...
    FFTData, FFTData_onlyTimeVariables, FFT_timeVariableNames, ...
    AdaptiveData, AdaptiveData_onlyTimeVariables, Adaptive_timeVariableNames, ...
    ~, powerSettings, fftSettings, ~, metaData] = ...
    ProcessRCS(deviceFolder, processFlag, shortGaps_systemTick);
fprintf('ProcessRCS done in %.2f s\n', toc);

dataStreams = {timeDomainData, AccelData, PowerData, FFTData, AdaptiveData};
if ~isempty(timeDomainData)
    combinedDataTable = createCombinedTable(dataStreams, unifiedDerivedTimes, metaData);
else
    combinedDataTable = table();
end

fid = fopen(fullfile(outDir, 'analysis_dump_info.txt'), 'w');
fprintf(fid, 'deviceFolder=%s\n', deviceFolder);
fprintf(fid, 'nCombined=%d\n', height(combinedDataTable));
if ~isempty(powerSettings)
    fprintf(fid, 'nPowerSettings=%d\n', height(powerSettings));
else
    fprintf(fid, 'nPowerSettings=0\n');
end

%% getPowerFromTimeDomain type 1 and 2
if ~isempty(combinedDataTable) && ~isempty(powerSettings)
    fprintf('getPowerFromTimeDomain calculationType=1\n');
    tic;
    combinedPowerTable = getPowerFromTimeDomain(combinedDataTable, fftSettings, powerSettings, metaData, 1);
    fprintf('  type 1 in %.2f s\n', toc);
    write_power_numeric(combinedPowerTable, fullfile(outDir, 'combinedPowerTable_type1.csv'));
    fprintf(fid, 'nPowerType1=%d\n', height(combinedPowerTable));
    fprintf(fid, 'nFiniteBand1_type1=%d\n', sum(~isnan(combinedPowerTable.Power_Band1)));

    fprintf('getPowerFromTimeDomain calculationType=2\n');
    tic;
    [combinedPowerTable2, powerTablesBySetting] = getPowerFromTimeDomain( ...
        combinedDataTable, fftSettings, powerSettings, metaData, 2);
    fprintf('  type 2 in %.2f s\n', toc);
    write_power_numeric(combinedPowerTable2, fullfile(outDir, 'combinedPowerTable_type2.csv'));
    if exist('powerTablesBySetting', 'var') && ~isempty(powerTablesBySetting)
        write_power_numeric(powerTablesBySetting, fullfile(outDir, 'powerTablesBySetting.csv'));
        fprintf(fid, 'nPowerBySetting=%d\n', height(powerTablesBySetting));
    else
        fprintf(fid, 'nPowerBySetting=0\n');
    end

    %% calculateNewPower default band [8 12.2] channel 1
    fprintf('calculateNewPower channel=1 [8 12.2]\n');
    tic;
    [newPower, newSettings] = calculateNewPower( ...
        combinedDataTable, fftSettings, powerSettings, metaData, 1, [8 12.2]);
    fprintf('  calculateNewPower in %.2f s\n', toc);
    write_power_numeric(newPower, fullfile(outDir, 'newPower_8_12p2.csv'));
    fprintf(fid, 'nFiniteNewPower=%d\n', sum(~isnan(newPower.calculatedPower)));
    try
        fid2 = fopen(fullfile(outDir, 'newPower_8_12p2_bins.txt'), 'w');
        fprintf(fid2, '%s\n', newSettings.powerSettings.powerBands.powerBinsInHz);
        fclose(fid2);
    catch
    end

    %% calculateNewPower custom FFT (DEMO_CalculatePowerRCS second example)
    try
        srcFft = fftSettings;
        if istable(srcFft)
            srcFft = srcFft(1, :);
        end
        cfg = srcFft.fftConfig;
        if iscell(cfg), cfg = cfg{1}; end
        if numel(cfg) > 1, cfg = cfg(1); end
        sr = srcFft.TDsampleRates;
        if iscell(sr), sr = sr{1}; end
        sr = double(sr);
        sr = sr(1);
        cfg.interval = 50;
        cfg.size = 256;
        cfg.windowLoad = '100% Hann';
        % calculateNewPower does T(2:end,:) = [] which needs a table, not a scalar struct
        newfftSettings = table();
        newfftSettings.TDsampleRates = sr;
        newfftSettings.fftConfig = cfg;
        freqBand = [20, 23];
        numBins = 256 / 2;
        binWidth = (sr / 2) / numBins;
        lowerBins = (0:numBins-1) * binWidth;
        fftBins = lowerBins + binWidth / 2;
        psCustom = table();
        psCustom.fftConfig = struct('interval', 50, 'size', 256);
        % calculateNewPower deletes indices_BandStart_BandStop(:,:) — field must exist
        bands = struct();
        bands.fftBins = fftBins;
        bands.indices_BandStart_BandStop = [1 2];
        bands.powerBandsInHz = {};
        bands.lowerBound = [];
        bands.upperBound = [];
        bands.powerBinsInHz = {};
        psCustom.powerBands = bands;
        [newPowerCustom, newSettingsCustom] = calculateNewPower( ...
            combinedDataTable, newfftSettings, psCustom, metaData, 1, freqBand);
        write_power_numeric(newPowerCustom, fullfile(outDir, 'newPower_custom_20_23.csv'));
        fid2 = fopen(fullfile(outDir, 'newPower_custom_20_23_bins.txt'), 'w');
        fprintf(fid2, '%s\n', newSettingsCustom.powerSettings.powerBands.powerBinsInHz);
        fclose(fid2);
        fprintf(fid, 'customPower=1\n');
    catch ME
        fprintf(fid, 'customPower=0\n');
        fprintf(fid, 'customPowerError=%s\n', ME.message);
        fprintf('custom calculateNewPower failed: %s\n', ME.message);
    end
else
    fprintf(fid, 'skippedPower=1\n');
end

%% Debug combined table
try
    if ~isempty(timeDomainData_onlyTimeVariables)
        timeDomainData_onlyTimeVariables = createTableFromSparseMatrix( ...
            timeDomainData_onlyTimeVariables, timeDomain_timeVariableNames);
        timeDomainData_onlyTimeVariables.TimeDomainStream = ones(height(timeDomainData_onlyTimeVariables), 1);
    end
    if ~isempty(AccelData_onlyTimeVariables)
        AccelData_onlyTimeVariables = createTableFromSparseMatrix( ...
            AccelData_onlyTimeVariables, Accel_timeVariableNames);
        AccelData_onlyTimeVariables.AccelStream = ones(height(AccelData_onlyTimeVariables), 1);
    else
        AccelData_onlyTimeVariables = [];
    end
    if ~isempty(PowerData_onlyTimeVariables)
        PowerData_onlyTimeVariables = createTableFromSparseMatrix( ...
            PowerData_onlyTimeVariables, Power_timeVariableNames);
        PowerData_onlyTimeVariables.PowerStream = ones(height(PowerData_onlyTimeVariables), 1);
    else
        PowerData_onlyTimeVariables = [];
    end
    if ~isempty(FFTData_onlyTimeVariables)
        FFTData_onlyTimeVariables = createTableFromSparseMatrix( ...
            FFTData_onlyTimeVariables, FFT_timeVariableNames);
        FFTData_onlyTimeVariables.FFTStream = ones(height(FFTData_onlyTimeVariables), 1);
    else
        FFTData_onlyTimeVariables = [];
    end
    if ~isempty(AdaptiveData_onlyTimeVariables)
        AdaptiveData_onlyTimeVariables = createTableFromSparseMatrix( ...
            AdaptiveData_onlyTimeVariables, Adaptive_timeVariableNames);
        AdaptiveData_onlyTimeVariables.AdaptiveStream = ones(height(AdaptiveData_onlyTimeVariables), 1);
    else
        AdaptiveData_onlyTimeVariables = [];
    end
    timeDataStreams = {timeDomainData_onlyTimeVariables, AccelData_onlyTimeVariables, ...
        PowerData_onlyTimeVariables, FFTData_onlyTimeVariables, AdaptiveData_onlyTimeVariables};
    debugTable = createCombinedTable_debugTable(timeDataStreams, unifiedDerivedTimes, metaData);
    write_debug_numeric(debugTable, fullfile(outDir, 'debugTable.csv'));
    fprintf(fid, 'nDebug=%d\n', height(debugTable));
catch ME
    fprintf(fid, 'debugError=%s\n', ME.message);
    fprintf('debug table failed: %s\n', ME.message);
end

%% rcs_anonymize on a copy (do not touch source Device folder)
try
    anonIn = fullfile(outDir, 'anon_in');
    if ~isfolder(anonIn), mkdir(anonIn); end
    names = {'DeviceSettings','AdaptiveLog','DiagnosticsLog','ErrorLog','EventLog', ...
        'RawDataAccel','RawDataFFT','RawDataPower','RawDataTD','StimLog','TimeSync'};
    for i = 1:numel(names)
        src = fullfile(deviceFolder, [names{i} '.json']);
        if isfile(src)
            copyfile(src, fullfile(anonIn, [names{i} '.json']));
        end
    end
    rcs_anonymize(anonIn, struct('replace', 0));
    % drop the PHI copy; keep DeviceNPC_Anonymized for comparison
    if isfolder(anonIn)
        rmdir(anonIn, 's');
    end
    fprintf(fid, 'anonymize=1\n');
catch ME
    fprintf(fid, 'anonymize=0\n');
    fprintf(fid, 'anonymizeError=%s\n', ME.message);
    fprintf('anonymize failed: %s\n', ME.message);
end

fclose(fid);
fprintf('Dumped analysis CSVs to %s\n', outDir);
end


function write_power_numeric(T, path)
if isempty(T)
    fid = fopen(path, 'w'); fclose(fid);
    return;
end
keep = {};
vars = T.Properties.VariableNames;
for i = 1:numel(vars)
    name = vars{i};
    if any(strcmp(name, {'DerivedTimes','calculatedPower'})) || startsWith(name, 'Power_Band') ...
            || strcmp(name, 'Power Settings Change Number')
        keep{end+1} = name; %#ok<AGROW>
    end
end
writetable(T(:, keep), path);
end


function write_debug_numeric(T, path)
if isempty(T)
    fid = fopen(path, 'w'); fclose(fid);
    return;
end
vars = T.Properties.VariableNames;
keep = {};
for i = 1:numel(vars)
    name = vars{i};
    if strcmp(name, 'DerivedTime') || endsWith(name, '_systemTick') ...
            || endsWith(name, '_timestamp') || endsWith(name, '_PacketGenTime')
        keep{end+1} = name; %#ok<AGROW>
    end
end
writetable(T(:, keep), path);
end

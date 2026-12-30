function dump_matlab_intermediates(deviceFolder, outDir, rcsLibPath)
%DUMP_MATLAB_INTERMEDIATES Run ProcessRCS + createCombinedTable and dump CSVs.
%
%   dump_matlab_intermediates(deviceFolder, outDir, rcsLibPath)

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

processFlag = 2;
shortGaps_systemTick = 0;

fprintf('ProcessRCS: %s\n', deviceFolder);
tic;
[unifiedDerivedTimes, timeDomainData, ~, ~, AccelData, ~, ~, ...
    PowerData, ~, ~, FFTData, ~, ~, AdaptiveData, ~, ~, ...
    timeDomainSettings, powerSettings, fftSettings, eventLogTable, metaData, ...
    stimSettingsOut, stimMetaData, stimLogSettings, DetectorSettings, ...
    AdaptiveStimSettings, AdaptiveEmbeddedRuns_StimSettings] = ...
    ProcessRCS(deviceFolder, processFlag, shortGaps_systemTick);
elapsed = toc;
fprintf('ProcessRCS done in %.2f s\n', elapsed);

tic;
dataStreams = {timeDomainData, AccelData, PowerData, FFTData, AdaptiveData};
if ~isempty(timeDomainData) && size(timeDomainData, 1) <= size(unifiedDerivedTimes, 1)
    combinedDataTable = createCombinedTable(dataStreams, unifiedDerivedTimes, metaData);
else
    combinedDataTable = table();
end
combinedElapsed = toc;
totalElapsed = elapsed + combinedElapsed;
fprintf('createCombinedTable done in %.2f s (total %.2f s)\n', combinedElapsed, totalElapsed);

% Timing arrays
if ~isempty(unifiedDerivedTimes)
    writematrix(unifiedDerivedTimes, fullfile(outDir, 'unifiedDerivedTimes.csv'));
end

% Stream tables (numeric-friendly export)
write_table_safe(timeDomainData, fullfile(outDir, 'timeDomainData.csv'));
write_table_safe(AccelData, fullfile(outDir, 'AccelData.csv'));
write_table_safe(PowerData, fullfile(outDir, 'PowerData.csv'));
write_table_safe(FFTData, fullfile(outDir, 'FFTData.csv'));
write_table_safe(AdaptiveData, fullfile(outDir, 'AdaptiveData.csv'));
write_table_safe(combinedDataTable, fullfile(outDir, 'combinedDataTable.csv'));

% Settings / metadata for cross-checks (best-effort)
try
    write_table_safe(timeDomainSettings, fullfile(outDir, 'timeDomainSettings.csv'));
catch
end
try
    save(fullfile(outDir, 'metaData.mat'), 'metaData');
    save(fullfile(outDir, 'powerSettings.mat'), 'powerSettings');
    save(fullfile(outDir, 'fftSettings.mat'), 'fftSettings');
catch
end
try
    save(fullfile(outDir, 'stimLogSettings.mat'), 'stimLogSettings');
    save(fullfile(outDir, 'DetectorSettings.mat'), 'DetectorSettings');
    save(fullfile(outDir, 'AdaptiveStimSettings.mat'), 'AdaptiveStimSettings');
    save(fullfile(outDir, 'AdaptiveEmbeddedRuns_StimSettings.mat'), 'AdaptiveEmbeddedRuns_StimSettings');
catch
end
% Flat CSV extracts for Python parity tests (nested structs stay in .mat)
try
    if ~isempty(stimLogSettings)
        flatStim = stimLogSettings(:, {'HostUnixTime','activeGroup','therapyStatus',...
            'therapyStatusDescription','stimParams_prog1','stimParams_prog2',...
            'stimParams_prog3','stimParams_prog4'});
        writetable(flatStim, fullfile(outDir, 'stimLogSettings_flat.csv'));
        % GroupA numeric fields from first row
        gA = stimLogSettings.GroupA(1);
        writematrix([gA.RateInHz, gA.ampInMilliamps(:)', gA.pulseWidthInMicroseconds(:)'], ...
            fullfile(outDir, 'stimLog_GroupA_row1.csv'));
    end
catch
end
try
    if ~isempty(DetectorSettings)
        nDet = height(DetectorSettings);
        host = DetectorSettings.HostUnixTime;
        ur0 = zeros(nDet,1); ur1 = zeros(nDet,1);
        blank0 = zeros(nDet,1); onset0 = zeros(nDet,1);
        hold0 = zeros(nDet,1); term0 = zeros(nDet,1);
        din0 = strings(nDet,1); den0 = strings(nDet,1);
        for i = 1:nDet
            ur0(i) = DetectorSettings.Ld0(i).updateRate;
            ur1(i) = DetectorSettings.Ld1(i).updateRate;
            blank0(i) = DetectorSettings.Ld0(i).blankingDurationUponStateChange;
            onset0(i) = DetectorSettings.Ld0(i).onsetDuration;
            hold0(i) = DetectorSettings.Ld0(i).holdoffTime;
            term0(i) = DetectorSettings.Ld0(i).terminationDuration;
            din0(i) = string(DetectorSettings.Ld0(i).detectionInputs_BinaryCode);
            den0(i) = string(DetectorSettings.Ld0(i).detectionEnable_BinaryCode);
        end
        detFlat = table(host, ur0, ur1, blank0, onset0, hold0, term0, din0, den0, ...
            'VariableNames', {'HostUnixTime','Ld0_updateRate','Ld1_updateRate',...
            'Ld0_blanking','Ld0_onset','Ld0_holdoff','Ld0_termination',...
            'Ld0_detectionInputs','Ld0_detectionEnable'});
        writetable(detFlat, fullfile(outDir, 'DetectorSettings_flat.csv'));
    end
catch
end
try
    if ~isempty(AdaptiveStimSettings)
        flatAd = AdaptiveStimSettings(:, {'HostUnixTime','stimRate','adaptiveMode',...
            'currentState','deltaLimitsValid','deltasValid'});
        writetable(flatAd, fullfile(outDir, 'AdaptiveStimSettings_flat.csv'));
        d = AdaptiveStimSettings.deltas{1};
        if iscell(d)
            d = d{1};
        end
        writematrix([[d.fall]' [d.rise]'], fullfile(outDir, 'AdaptiveStim_deltas_row1.csv'));
    end
catch
end
try
    if ~isempty(AdaptiveEmbeddedRuns_StimSettings)
        writetable(AdaptiveEmbeddedRuns_StimSettings(:, {'HostUnixTime','adaptiveMode','currentState'}), ...
            fullfile(outDir, 'AdaptiveEmbeddedRuns_flat.csv'));
    else
        fid = fopen(fullfile(outDir, 'AdaptiveEmbeddedRuns_flat.csv'), 'w');
        fprintf(fid, 'HostUnixTime,adaptiveMode,currentState\n');
        fclose(fid);
    end
catch
end
save(fullfile(outDir, 'timing.mat'), 'elapsed', 'combinedElapsed', 'totalElapsed');

fid = fopen(fullfile(outDir, 'dump_info.txt'), 'w');
fprintf(fid, 'deviceFolder=%s\n', deviceFolder);
fprintf(fid, 'processElapsedSec=%.6f\n', elapsed);
fprintf(fid, 'combinedElapsedSec=%.6f\n', combinedElapsed);
fprintf(fid, 'totalElapsedSec=%.6f\n', totalElapsed);
fprintf(fid, 'nUnified=%d\n', numel(unifiedDerivedTimes));
if ~isempty(timeDomainData)
    fprintf(fid, 'nTD=%d\n', height(timeDomainData));
else
    fprintf(fid, 'nTD=0\n');
end
if ~isempty(AccelData)
    fprintf(fid, 'nAccel=%d\n', height(AccelData));
else
    fprintf(fid, 'nAccel=0\n');
end
if ~isempty(PowerData)
    fprintf(fid, 'nPower=%d\n', height(PowerData));
else
    fprintf(fid, 'nPower=0\n');
end
if ~isempty(FFTData)
    fprintf(fid, 'nFFT=%d\n', height(FFTData));
else
    fprintf(fid, 'nFFT=0\n');
end
if ~isempty(AdaptiveData)
    fprintf(fid, 'nAdaptive=%d\n', height(AdaptiveData));
else
    fprintf(fid, 'nAdaptive=0\n');
end
if ~isempty(combinedDataTable)
    fprintf(fid, 'nCombined=%d\n', height(combinedDataTable));
    fprintf(fid, 'combinedCols=%s\n', strjoin(combinedDataTable.Properties.VariableNames, ','));
else
    fprintf(fid, 'nCombined=0\n');
end
fclose(fid);

fprintf('Dumped intermediates to %s\n', outDir);
end

function write_table_safe(T, path)
if isempty(T)
    fid = fopen(path, 'w');
    fprintf(fid, '');
    fclose(fid);
    return;
end
try
    writetable(T, path);
catch
    % Fall back: save MAT for complex nested cell columns
    [p, n, ~] = fileparts(path);
    save(fullfile(p, [n '.mat']), 'T');
    fid = fopen(path, 'w');
    fprintf(fid, 'see %s.mat\n', n);
    fclose(fid);
end
end

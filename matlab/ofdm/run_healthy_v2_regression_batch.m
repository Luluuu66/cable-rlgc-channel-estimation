function summary = run_healthy_v2_regression_batch(outputDir,numSymbols)
% RUN_HEALTHY_V2_REGRESSION_BATCH Generate the reproducible 30-condition pilot.
% Use run_healthy_v2_regression_batch("",32) for the 32-symbol version.
arguments
    outputDir (1,1) string = ""
    numSymbols (1,1) double {mustBeInteger,mustBePositive} = 8
end
root = fileparts(mfilename('fullpath'));
if strlength(outputDir)==0
    folderName = "results_healthy_v2_regression_30";
    if numSymbols~=8
        folderName = folderName + "_" + numSymbols + "sym";
    end
    outputDir = fullfile(root,'..','..','datasets','healthy',folderName);
end
parameterDir = fullfile(root,'..','cable_parameters');
oldPath = path;
oldRng = rng;
restorePath = onCleanup(@() path(oldPath));
restoreRng = onCleanup(@() rng(oldRng));
addpath(parameterDir,fullfile(root,'..','channel_model'));

experiment = struct('fs_hz',64e6,'nfft',4096,'fmin_hz',1e6,'fmax_hz',30e6, ...
    'nsymbols',numSymbols,'seed',20261103);
targetSnrDb = 20;
sampleCount = 30;
lengthRange = [500,1000];
loadRange = [25,100];
conditionSeed = 20261004;
splitSeed = 20261006;
noiseSeedBase = 2026120200;
magnitudeFloor = 1e-12;
fftStepHz = experiment.fs_hz/experiment.nfft;
activeFreqHz = (64:1920)' * fftStepHz;
bin_zero_based = (64:2:1918)';
freq_hz = bin_zero_based * fftStepHz;
[parameters,parameterFile] = load_layered_v2_ofdm_parameters(activeFreqHz);
parameterHash = sha256File(parameterFile);

% Verify the saved sweep against the current healthy v2 physics on every active bin.
v2 = impedance_config_v2;
assert(isequal(v2.frequency_hz,activeFreqHz),'Unexpected v2 OFDM grid.');
z = solve_impedance(activeFreqHz,v2,'bessel');
y = solve_admittance(activeFreqHz,v2);
omega = 2*pi*activeFreqHz;
computed = [real(z(:,3)),imag(z(:,3))./omega,real(y),imag(y)./omega];
saved = parameters{:,{'R_ohm_per_m','L_h_per_m','G_s_per_m','C_f_per_m'}};
rlgcError = max(abs(computed-saved)./abs(saved),[],1);
assert(all(rlgcError < 1e-10),'Current v2 configuration differs from the saved RLGC sweep.');

conditionStream = RandStream('mt19937ar','Seed',conditionSeed);
lengthM = lengthRange(1) + diff(lengthRange)*rand(conditionStream,sampleCount,1);
loadOhm = loadRange(1) + diff(loadRange)*rand(conditionStream,sampleCount,1);
sample_id = (1:sampleCount)';
condition_id = sample_id;
noiseSeeds = noiseSeedBase + condition_id;
assert(size(unique([lengthM,loadOhm],'rows'),1)==sampleCount);
assert(numel(unique(noiseSeeds))==sampleCount);

% Freeze the partition by physical condition before simulating any observation.
splitStream = RandStream('mt19937ar','Seed',splitSeed);
order = randperm(splitStream,sampleCount);
split = strings(sampleCount,1);
split(order(1:21)) = "train";
split(order(22:26)) = "validation";
split(order(27:30)) = "test";
partition = table(condition_id,split);

H_est = complex(zeros(numel(freq_hz),sampleCount));
Z_in = complex(zeros(size(H_est)));
measuredSnr = zeros(sampleCount,1);
noiselessError = zeros(sampleCount,1);
labelError = zeros(sampleCount,1);
lsReplayError = zeros(sampleCount,1);
for i = 1:sampleCount
    channel = layered_channel_model(parameters,lengthM(i),loadOhm(i));
    [metrics,t] = simulate_ofdm_case(channel,experiment,targetSnrDb,noiseSeeds(i));
    assert(t.cfg.source_ohm==50);
    [lsFound,lsRows] = ismember(bin_zero_based,t.k);
    [labelFound,labelRows] = ismember(freq_hz,channel.f);
    assert(all(lsFound) && all(labelFound),'Missing regression frequency.');
    lsFreqHz = t.k(lsRows)*fftStepHz;
    labelFreqHz = channel.f(labelRows);
    assert(isequal(lsFreqHz,t.freqHz(lsRows),labelFreqHz,freq_hz), ...
        'LS and impedance frequency arrays or their order differ.');
    H_est(:,i) = t.Hhat_mean(lsRows);
    Z_in(:,i) = channel.Zinput_ohm(labelRows);
    replay = mean(t.Ygrid(bin_zero_based+1,:)./t.pilots(lsRows,:),2);
    lsReplayError(i) = max(abs(H_est(:,i)-replay));
    % Independent termination formula checks the same complex label.
    propagation = tanh(channel.gamma*lengthM(i));
    zReference = channel.Zc.*(loadOhm(i)+channel.Zc.*propagation) ./ ...
        (channel.Zc+loadOhm(i)*propagation);
    labelError(i) = max(abs(Z_in(:,i)-zReference(labelRows)));
    measuredSnr(i) = metrics.metrics.measured_time_snr_db;
    noiselessError(i) = metrics.checks.noiseless_relative_error;
    if i==1
        exampleH = t.Htrue(lsRows);
    end
end
assert(max(lsReplayError)<1e-12 && max(labelError)<1e-9);
H_est_db = 20*log10(max(abs(H_est),magnitudeFloor));
sourceOhm = 50;
samples = table(sample_id,condition_id,lengthM,loadOhm, ...
    repmat(sourceOhm,sampleCount,1),repmat(targetSnrDb,sampleCount,1),measuredSnr, ...
    repmat(experiment.nsymbols,sampleCount,1),repmat(conditionSeed,sampleCount,1), ...
    repmat(experiment.seed,sampleCount,1),noiseSeeds,split, ...
    'VariableNames',{'sample_id','condition_id','length_m','load_ohm','source_ohm', ...
    'target_rx_snr_db','measured_rx_snr_db','num_symbols','condition_seed', ...
    'pilot_seed','noise_seed','split'});
validateBundle(H_est,H_est_db,Z_in,freq_hz,bin_zero_based,sample_id,condition_id, ...
    samples,partition,magnitudeFloor,experiment);
assert(strcmp(sha256File(parameterFile),parameterHash),'The source sweep changed during the run.');

if ~isfolder(outputDir)
    mkdir(outputDir);
end
save(fullfile(outputDir,'observations.mat'),'H_est','H_est_db','freq_hz', ...
    'bin_zero_based','sample_id','condition_id','-v7');
z_unit = 'ohm';
save(fullfile(outputDir,'labels.mat'),'Z_in','z_unit','freq_hz','bin_zero_based', ...
    'sample_id','condition_id','-v7');
writetable(samples,fullfile(outputDir,'samples.csv'));
writeJson(fullfile(outputDir,'split.json'),struct('seed',splitSeed, ...
    'group_key','condition_id','assignments',table2struct(partition)));
plotExample(outputDir,freq_hz,H_est_db(:,1),exampleH,Z_in(:,1),samples(1,:));

observations = load(fullfile(outputDir,'observations.mat'));
labels = load(fullfile(outputDir,'labels.mat'));
storedSamples = readtable(fullfile(outputDir,'samples.csv'),TextType="string");
storedSplit = jsondecode(fileread(fullfile(outputDir,'split.json')));
storedPartition = struct2table(storedSplit.assignments);
storedPartition.split = string(storedPartition.split);
assert(isequal(sort(fieldnames(observations)),sort({'H_est';'H_est_db';'freq_hz'; ...
    'bin_zero_based';'sample_id';'condition_id'})));
assert(isequal(labels.freq_hz,observations.freq_hz,freq_hz) && ...
    isequal(labels.bin_zero_based,observations.bin_zero_based,bin_zero_based) && ...
    isequal(labels.sample_id,observations.sample_id,sample_id) && ...
    isequal(labels.condition_id,observations.condition_id,condition_id) && ...
    strcmp(labels.z_unit,'ohm'));
assert(isequal(observations.H_est,H_est) && isequal(observations.H_est_db,H_est_db) && ...
    isequal(labels.Z_in,Z_in),'MAT round-trip changed numeric contents.');
assert(isequal(storedPartition,partition) && storedSplit.seed==splitSeed);
validateBundle(observations.H_est,observations.H_est_db,labels.Z_in,observations.freq_hz, ...
    observations.bin_zero_based,observations.sample_id,observations.condition_id, ...
    storedSamples,storedPartition,magnitudeFloor,experiment);

summary = struct('schema_version',1,'all_checks_pass',true, ...
    'model','layered_v2','parameter_source','E_ref_L_v2_layered_bessel_and_radial_admittance', ...
    'rlgc_file','results/matlab/cable_parameters/health_v1_v2/v2_rlgc.csv', ...
    'rlgc_sha256',parameterHash,'matlab_version',version, ...
    'active_ofdm_bins',numel(activeFreqHz),'data_shape',size(H_est), ...
    'frequency_range_hz',freq_hz([1,end])','frequency_step_hz',diff(freq_hz(1:2)), ...
    'condition_count',sampleCount,'samples_per_condition',1, ...
    'split_counts',struct('train',21,'validation',5,'test',4), ...
    'length_range_m',lengthRange,'load_range_ohm',loadRange, ...
    'sampled_length_range_m',[min(lengthM),max(lengthM)], ...
    'sampled_load_range_ohm',[min(loadOhm),max(loadOhm)], ...
    'sampling','Independent continuous uniform length and resistive load', ...
    'source_ohm',sourceOhm,'target_rx_snr_db',targetSnrDb,'num_symbols',experiment.nsymbols, ...
    'fft_size',experiment.nfft,'sample_rate_hz',experiment.fs_hz,'rng','mt19937ar', ...
    'condition_seed',conditionSeed,'split_seed',splitSeed,'pilot_seed',experiment.seed, ...
    'noise_seed_base',noiseSeedBase,'magnitude_floor',magnitudeFloor, ...
    'floor_count',nnz(abs(H_est)<magnitudeFloor), ...
    'measured_rx_snr_db_range',[min(measuredSnr),max(measuredSnr)], ...
    'rlgc_max_relative_error_RLGC',rlgcError,'max_noiseless_ls_relative_error',max(noiselessError), ...
    'max_ls_replay_abs_error',max(lsReplayError),'max_z_formula_abs_error_ohm',max(labelError), ...
    'checks',struct('same_frequency_order',true,'finite_and_expected_shapes',true, ...
    'aligned_sample_and_condition_ids',true,'condition_splits_disjoint',true, ...
    'mat_csv_json_readback',true), ...
    'scope','Healthy synthetic pilot using ideal circular OFDM and receive-side AWGN.');
writeJson(fullfile(outputDir,'validation.json'),summary);
fprintf('Verified %d samples x %d bins. Train 21, validation 5, test 4.\n', ...
    sampleCount,numel(freq_hz));
end

function validateBundle(h,hDb,z,f,bins,ids,conditions,samples,partition,floorValue,cfg)
assert(isequal(size(h),[928,30],size(hDb),size(z)) && ...
    ~isreal(h) && ~isreal(z) && isreal(hDb));
assert(all(isfinite(h),'all') && all(isfinite(hDb),'all') && all(isfinite(z),'all'));
assert(isequal(hDb,20*log10(max(abs(h),floorValue))));
assert(isequal(bins,(64:2:1918)') && isequal(f,bins*(cfg.fs_hz/cfg.nfft)));
assert(isequal(ids,samples.sample_id,(1:30)') && isequal(conditions,samples.condition_id));
assert(all(samples.num_symbols==cfg.nsymbols),'The saved symbol count differs from the simulation.');
assert(numel(unique(partition.condition_id))==30 && ...
    isequal(sort(unique(conditions)),sort(partition.condition_id)));
[found,rows] = ismember(conditions,partition.condition_id);
assert(all(found) && isequal(samples.split,partition.split(rows)));
assert(isequal([nnz(samples.split=="train"),nnz(samples.split=="validation"), ...
    nnz(samples.split=="test")],[21,5,4]));
assert(isequal([nnz(partition.split=="train"),nnz(partition.split=="validation"), ...
    nnz(partition.split=="test")],[21,5,4]));
end

function writeJson(file,value)
fid = fopen(file,'w','n','UTF-8');
assert(fid>=0,'Could not open %s.',file);
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,PrettyPrint=true));
end

function hash = sha256File(file)
fid = fopen(file,'rb');
assert(fid>=0,'Could not open %s.',file);
closeFile = onCleanup(@() fclose(fid));
bytes = fread(fid,Inf,'*uint8');
digest = java.security.MessageDigest.getInstance('SHA-256');
digest.update(typecast(bytes,'int8'));
hash = lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
end

function plotExample(outputDir,freqHz,hDb,hTruth,z,sample)
fig = figure('Visible','off','Color','w','Position',[100,100,850,650]);
closeFigure = onCleanup(@() close(fig));
layout = tiledlayout(fig,2,1,'TileSpacing','compact','Padding','compact');
ink = [0.13,0.17,0.22];
navy = [0.06,0.28,0.47];
teal = [0.00,0.43,0.42];
orange = [0.65,0.30,0.08];
title(layout,sprintf('Healthy v2 | Sample %02d | %.1f m | %.1f ohm load', ...
    sample.sample_id,sample.length_m,sample.load_ohm),'Color',ink);
subtitle(layout,sprintf('%d-symbol LS average | %g dB target receive SNR', ...
    sample.num_symbols,sample.target_rx_snr_db),'Color',ink);
fMHz = freqHz/1e6;
axH = nexttile(layout);
plot(axH,fMHz,hDb,'Color',navy,'LineWidth',0.7);
hold(axH,'on');
plot(axH,fMHz,20*log10(abs(hTruth)),'Color',orange,'LineWidth',1.3);
ylabel(axH,'Channel magnitude (dB)','Color',ink);
legend(axH,{'Observed H_{est}','Clean model H'},'Location','southwest', ...
    'Color','w','TextColor',ink);
axZ = nexttile(layout);
plot(axZ,fMHz,real(z),'Color',teal,'LineWidth',1.1);
hold(axZ,'on');
plot(axZ,fMHz,imag(z),'Color',orange,'LineWidth',1.1);
ylabel(axZ,'Input impedance (ohm)','Color',ink);
xlabel(axZ,'OFDM pilot frequency (MHz)','Color',ink);
legend(axZ,{'Real Z_{in}','Imaginary Z_{in}'},'Location','east', ...
    'Color','w','TextColor',ink);
set([axH,axZ],'Color','w','XColor',ink,'YColor',ink,'GridColor',ink);
grid(axH,'on');
grid(axZ,'on');
linkaxes([axH,axZ],'x');
xlim(axH,fMHz([1,end]));
exportgraphics(layout,fullfile(outputDir,'sample_01_channel_and_impedance.png'), ...
    'Resolution',150,'BackgroundColor','white');
end

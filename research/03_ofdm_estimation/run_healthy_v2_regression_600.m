function summary = run_healthy_v2_regression_600(outputDir)
% RUN_HEALTHY_V2_REGRESSION_600 Generate and verify the formal healthy batch.
% Each call uses the frozen design. Pass a new directory for an independent rerun.
arguments
    outputDir (1,1) string = ""
end
root = fileparts(mfilename('fullpath'));
repo = fileparts(fileparts(root));
if strlength(outputDir)==0
    outputDir = fullfile(root,'results_healthy_v2_regression_600_32sym');
end
destination = java.io.File(char(outputDir));
outputDir = string(char(destination.getCanonicalPath()));
parent = fileparts(outputDir);
assert(isfolder(parent),'Output parent must exist: %s',parent);
assert(~isfolder(outputDir) && ~isfile(outputDir),'Choose a new output directory: %s',outputDir);

oldPath = path;
oldRng = rng;
restorePath = onCleanup(@() path(oldPath));
restoreRng = onCleanup(@() rng(oldRng));
addpath(root,fullfile(repo,'research','01_cable_parameters'), ...
    fullfile(repo,'research','02_channel_model'));

experiment = struct('fs_hz',64e6,'nfft',4096,'fmin_hz',1e6,'fmax_hz',30e6, ...
    'nsymbols',32,'seed',20261103);
design = struct('families',300,'family_split_counts',[210,45,45], ...
    'length_range_m',[500,1000],'load_range_ohm',[25,100],'source_ohm',50, ...
    'target_rx_snr_db',20,'condition_seed',20261005,'split_seed',20261006, ...
    'noise_seed_base',2026100500,'magnitude_floor',1e-12);
fftStepHz = experiment.fs_hz/experiment.nfft;
activeBins = (64:1920)';
activeFreqHz = activeBins*fftStepHz;
bin_zero_based = (64:2:1918)';
freq_hz = bin_zero_based*fftStepHz;
[parameters,parameterFile] = load_layered_v2_ofdm_parameters(activeFreqHz);
rlgcFile = 'research/01_cable_parameters/results/health_v1_v2/v2_rlgc.csv';
parameterHash = sha256File(parameterFile);
sources = {'run_healthy_v2_regression_600','load_layered_v2_ofdm_parameters', ...
    'layered_channel_model','simulate_ofdm_case','receiver_ls','impedance_config', ...
    'impedance_config_v2','solve_impedance','solve_admittance'};
sourcePaths = string(cellfun(@which,sources,'UniformOutput',false));
assert(all(startsWith(sourcePaths,[repo,filesep],IgnoreCase=ispc)), ...
    'Expected all model and OFDM functions to resolve inside this project.');
sourceHashes = arrayfun(@sha256File,sourcePaths,UniformOutput=false);
relativePaths = replace(extractAfter(sourcePaths,strlength(repo)+1),filesep,'/');

% Check the sweep against the current v2 physics at all 1,857 active bins.
v2 = impedance_config_v2;
assert(isequal(v2.frequency_hz,activeFreqHz),'Unexpected v2 OFDM grid.');
z = solve_impedance(activeFreqHz,v2,'bessel');
y = solve_admittance(activeFreqHz,v2);
omega = 2*pi*activeFreqHz;
computed = [real(z(:,3)),imag(z(:,3))./omega,real(y),imag(y)./omega];
saved = parameters{:,{'R_ohm_per_m','L_h_per_m','G_s_per_m','C_f_per_m'}};
rlgcError = max(abs(computed-saved)./abs(saved),[],1);
assert(all(rlgcError<1e-10),'Current v2 configuration differs from the saved RLGC sweep.');

[samples,partition] = selectConditions(design,experiment);
[H_est,Z_in,metrics,exampleH] = simulateBatch(samples,parameters,experiment, ...
    activeBins,activeFreqHz,bin_zero_based,design,true);
samples.measured_rx_snr_db = metrics.measured_rx_snr_db;
H_est_db = 20*log10(max(abs(H_est),design.magnitude_floor));
sample_id = samples.sample_id;
condition_id = samples.condition_id;
family_id = samples.family_id;
z_unit = 'ohm';

% Publish only after validating the files from disk. Existing runs stay intact.
stage = tempname(parent);
[created,message] = mkdir(stage);
assert(created,'Could not create staging directory: %s',message);
save(fullfile(stage,'observations.mat'),'H_est','H_est_db','freq_hz', ...
    'bin_zero_based','sample_id','condition_id','family_id','-v7');
save(fullfile(stage,'labels.mat'),'Z_in','z_unit','freq_hz','bin_zero_based', ...
    'sample_id','condition_id','family_id','-v7');
writeSamples(fullfile(stage,'samples.csv'),samples);
writeJson(fullfile(stage,'split.json'),struct('seed',design.split_seed, ...
    'group_key','family_id','assignments',table2struct(partition)));
plotExample(stage,freq_hz,H_est_db(:,1),exampleH,Z_in(:,1),samples(1,:));

obs = load(fullfile(stage,'observations.mat'));
labels = load(fullfile(stage,'labels.mat'));
stored = readtable(fullfile(stage,'samples.csv'),TextType="string");
splitFile = jsondecode(fileread(fullfile(stage,'split.json')));
storedPartition = struct2table(splitFile.assignments);
storedPartition.split = string(storedPartition.split);
assert(strcmp(splitFile.group_key,'family_id') && splitFile.seed==design.split_seed);
assert(isequal(storedPartition,partition));
assert(isequal(stored.Properties.VariableNames,samples.Properties.VariableNames));
physicalColumns = {'length_m','load_ohm','measured_rx_snr_db'};
discreteColumns = setdiff(samples.Properties.VariableNames,physicalColumns,'stable');
assert(isequal(stored(:,discreteColumns),samples(:,discreteColumns)));
assert(isequal(stored{:,physicalColumns},samples{:,physicalColumns}), ...
    'CSV precision lost on readback.');
assert(isequal(sort(fieldnames(obs)),sort({'H_est';'H_est_db';'freq_hz'; ...
    'bin_zero_based';'sample_id';'condition_id';'family_id'})));
assert(isequal(obs.H_est,H_est) && isequal(obs.H_est_db,H_est_db) && ...
    isequal(labels.Z_in,Z_in) && strcmp(labels.z_unit,'ohm'));
assert(isequal(obs.freq_hz,labels.freq_hz,freq_hz) && ...
    isequal(obs.bin_zero_based,labels.bin_zero_based,bin_zero_based));
assert(isequal(obs.sample_id,labels.sample_id,stored.sample_id) && ...
    isequal(obs.condition_id,labels.condition_id,stored.condition_id) && ...
    isequal(obs.family_id,labels.family_id,stored.family_id));
assert(isequal(size(obs.H_est),[928,600],size(obs.H_est_db),size(labels.Z_in)) && ...
    ~isreal(obs.H_est) && isreal(obs.H_est_db) && ~isreal(labels.Z_in));
assert(all(isfinite(obs.H_est),'all') && all(isfinite(obs.H_est_db),'all') && ...
    all(isfinite(labels.Z_in),'all') && all(isfinite(stored.measured_rx_snr_db)));
assert(isequal(obs.H_est_db,20*log10(max(abs(obs.H_est),design.magnitude_floor))));
sampleSplitCounts = checkGroups(stored,storedPartition,design);

% Recreate the design from its seeds, then replay from the written CSV.
[replaySamples,replayPartition] = selectConditions(design,experiment);
assert(isequal(replaySamples,samples(:,1:width(replaySamples))) && ...
    isequal(replayPartition,storedPartition),'Frozen design was not reproduced.');
[replayH,replayZ] = simulateBatch(stored,parameters,experiment, ...
    activeBins,activeFreqHz,bin_zero_based,design,false);
assert(isequal(replayH,obs.H_est) && isequal(replayZ,labels.Z_in), ...
    'Full deterministic replay differs from the written MAT contents.');
assert(strcmp(parameterHash,sha256File(parameterFile)) && ...
    isequal(sourceHashes,arrayfun(@sha256File,sourcePaths,UniformOutput=false)), ...
    'The model, OFDM source or RLGC sweep changed during the run.');

summary = struct('schema_version',2,'all_checks_pass',true,'model','layered_v2', ...
    'parameter_source','E_ref_L_v2_layered_bessel_and_radial_admittance', ...
    'rlgc_file',rlgcFile,'rlgc_sha256',parameterHash,'matlab_version',version, ...
    'code_sources',struct('path',cellstr(relativePaths),'sha256',sourceHashes), ...
    'active_ofdm_bins',numel(activeBins),'active_bin_range_zero_based',[64,1920], ...
    'data_shape',size(obs.H_est),'frequency_range_hz',freq_hz([1,end])', ...
    'frequency_step_hz',2*fftStepHz,'family_count',design.families, ...
    'condition_count',height(samples),'samples_per_condition',1, ...
    'family_split_counts',splitCountsStruct(design.family_split_counts), ...
    'split_counts',splitCountsStruct(sampleSplitCounts), ...
    'length_range_m',design.length_range_m,'load_range_ohm',design.load_range_ohm, ...
    'sampled_length_range_m',[min(stored.length_m),max(stored.length_m)], ...
    'sampled_load_range_ohm',[min(stored.load_ohm),max(stored.load_ohm)], ...
    'sampling','MATLAB continuous uniform: one length and two distinct resistive loads per family', ...
    'source_ohm',design.source_ohm,'target_rx_snr_db',design.target_rx_snr_db, ...
    'num_symbols',experiment.nsymbols,'fft_size',experiment.nfft, ...
    'sample_rate_hz',experiment.fs_hz,'rng','mt19937ar','condition_seed',design.condition_seed, ...
    'split_seed',design.split_seed,'pilot_seed',experiment.seed,'noise_seed_base',design.noise_seed_base, ...
    'magnitude_floor',design.magnitude_floor,'floor_count',nnz(abs(obs.H_est)<design.magnitude_floor), ...
    'measured_rx_snr_db_range',[min(stored.measured_rx_snr_db),max(stored.measured_rx_snr_db)], ...
    'rlgc_max_relative_error_RLGC',rlgcError, ...
    'max_noiseless_ls_relative_error',max(metrics.noiseless_relative_error), ...
    'max_ls_replay_abs_error',max(metrics.ls_replay_abs_error), ...
    'max_z_formula_abs_error_ohm',max(metrics.z_formula_abs_error_ohm), ...
    'checks',struct('same_frequency_order',true,'finite_and_expected_shapes',true, ...
    'aligned_sample_condition_and_family_ids',true,'family_splits_disjoint',true, ...
    'mat_csv_json_readback',true,'full_replay_exact_match',true), ...
    'scope','Healthy synthetic batch using ideal circular OFDM and receive-side AWGN.');
writeJson(fullfile(stage,'validation.json'),summary);
assert(~isfolder(outputDir) && ~isfile(outputDir),'Output directory appeared during generation.');
[moved,message] = movefile(stage,outputDir);
assert(moved,'Could not publish validated bundle: %s',message);
fprintf('Verified %d x %d. Train %d, validation %d, test %d.\n', ...
    size(obs.H_est,1),size(obs.H_est,2),sampleSplitCounts);
end

function [samples,partition] = selectConditions(design,experiment)
family = (1:design.families)';
conditionStream = RandStream('mt19937ar','Seed',design.condition_seed);
lengths = design.length_range_m(1) + diff(design.length_range_m)*rand(conditionStream,design.families,1);
loads = design.load_range_ohm(1) + diff(design.load_range_ohm)*rand(conditionStream,design.families,2);
for i = find(loads(:,1)==loads(:,2))'
    while loads(i,1)==loads(i,2)
        loads(i,2) = design.load_range_ohm(1) + diff(design.load_range_ohm)*rand(conditionStream);
    end
end
splitStream = RandStream('mt19937ar','Seed',design.split_seed);
order = randperm(splitStream,design.families);
familySplit = strings(design.families,1);
ends = cumsum(design.family_split_counts);
familySplit(order(1:ends(1))) = "train";
familySplit(order(ends(1)+1:ends(2))) = "validation";
familySplit(order(ends(2)+1:ends(3))) = "test";
partition = table(family,familySplit,'VariableNames',{'family_id','split'});

sampleCount = 2*design.families;
sample_id = (1:sampleCount)';
condition_id = sample_id;
family_id = repelem(family,2);
load_index = repmat([0;1],design.families,1);
length_m = lengths(family_id);
load_ohm = reshape(loads.',[],1);
fixed = @(value) repmat(value,sampleCount,1);
samples = table(sample_id,condition_id,family_id,load_index,length_m,load_ohm, ...
    fixed(design.source_ohm),fixed(design.target_rx_snr_db),fixed(experiment.nsymbols), ...
    fixed(design.condition_seed),fixed(experiment.seed),design.noise_seed_base+sample_id, ...
    familySplit(family_id),'VariableNames',{'sample_id','condition_id','family_id','load_index', ...
    'length_m','load_ohm','source_ohm','target_rx_snr_db','num_symbols','condition_seed', ...
    'pilot_seed','noise_seed','split'});
end

function [H,Z,metrics,exampleH] = simulateBatch(samples,parameters,experiment,activeBins, ...
    activeFreqHz,exportBins,design,reportProgress)
n = height(samples);
H = complex(zeros(numel(exportBins),n));
Z = complex(zeros(size(H)));
rows = exportBins-activeBins(1)+1;
metrics = array2table(zeros(n,4),'VariableNames',{'measured_rx_snr_db', ...
    'noiseless_relative_error','ls_replay_abs_error','z_formula_abs_error_ohm'});
for i = 1:n
    experiment.seed = samples.pilot_seed(i);
    channel = layered_channel_model(parameters,samples.length_m(i),samples.load_ohm(i));
    [result,t] = simulate_ofdm_case(channel,experiment,samples.target_rx_snr_db(i),samples.noise_seed(i));
    assert(isequal(t.k,activeBins) && isequal(t.freqHz,channel.f,activeFreqHz), ...
        'LS and label frequencies or their order differ at sample %d.',samples.sample_id(i));
    assert(t.cfg.source_ohm==design.source_ohm && t.cfg.nsymbols==samples.num_symbols(i));
    H(:,i) = t.Hhat_mean(rows);
    Z(:,i) = channel.Zinput_ohm(rows);
    directLs = mean(t.Ygrid(exportBins+1,:)./t.pilots(rows,:),2);
    T = tanh(channel.gamma*samples.length_m(i));
    zReference = channel.Zc.*(samples.load_ohm(i)+channel.Zc.*T) ./ ...
        (channel.Zc+samples.load_ohm(i)*T);
    metrics{i,:} = [result.metrics.measured_time_snr_db,result.checks.noiseless_relative_error, ...
        max(abs(H(:,i)-directLs)),max(abs(Z(:,i)-zReference(rows)))];
    if i==1
        exampleH = t.Htrue(rows);
    end
    if reportProgress && mod(i,100)==0
        fprintf('Simulated %d/%d observations.\n',i,n);
    end
end
assert(max(metrics.ls_replay_abs_error)<1e-12 && max(metrics.z_formula_abs_error_ohm)<1e-9);
end

function counts = checkGroups(samples,partition,design)
families = (1:design.families)';
sampleIds = (1:2*design.families)';
assert(isequal(samples.sample_id,sampleIds) && isequal(samples.condition_id,sampleIds));
assert(isequal(partition.family_id,families) && isequal(samples.family_id,repelem(families,2)));
assert(isequal(samples.load_index,repmat([0;1],design.families,1)));
assert(all(samples.length_m(1:2:end)==samples.length_m(2:2:end)) && ...
    all(samples.load_ohm(1:2:end)~=samples.load_ohm(2:2:end)));
assert(all(samples.length_m>=design.length_range_m(1) & samples.length_m<=design.length_range_m(2)) && ...
    all(samples.load_ohm>=design.load_range_ohm(1) & samples.load_ohm<=design.load_range_ohm(2)));
assert(height(unique(samples(:,{'length_m','load_ohm'})))==numel(sampleIds));
assert(isequal(samples.noise_seed,design.noise_seed_base+sampleIds));
assert(isequal(samples.split,partition.split(samples.family_id)));
names = ["train","validation","test"];
assert(isequal(sum(partition.split==names,1),design.family_split_counts));
counts = sum(samples.split==names,1);
assert(isequal(counts,2*design.family_split_counts));
end

function counts = splitCountsStruct(values)
counts = struct('train',values(1),'validation',values(2),'test',values(3));
end

function hash = sha256File(file)
fid = fopen(file,'rb');
assert(fid>=0,'Could not open %s.',file);
closeFile = onCleanup(@() fclose(fid));
digest = java.security.MessageDigest.getInstance('SHA-256');
digest.update(typecast(fread(fid,Inf,'*uint8'),'int8'));
hash = lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
end

function writeJson(file,value)
fid = fopen(file,'w','n','UTF-8');
assert(fid>=0,'Could not open %s.',file);
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,PrettyPrint=true));
end

function writeSamples(file,samples)
fid = fopen(file,'w','n','UTF-8');
assert(fid>=0,'Could not open %s.',file);
closeFile = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',strjoin(samples.Properties.VariableNames,','));
% Seventeen significant digits preserve the sampled IEEE double values.
for i = 1:height(samples)
    fprintf(fid,'%d,%d,%d,%d,%.17g,%.17g,%d,%d,%d,%d,%d,%d,%s,%.17g\n', ...
        samples{i,1:12},samples.split(i),samples.measured_rx_snr_db(i));
end
end

function plotExample(folder,freqHz,hDb,hTruth,z,sample)
fig = figure('Visible','off','Color','w','Position',[100,100,880,640]);
closeFigure = onCleanup(@() close(fig));
layout = tiledlayout(fig,2,1,'TileSpacing','compact','Padding','loose');
ink = [0.13,0.17,0.22];
navy = [0.06,0.28,0.47];
orange = [0.65,0.30,0.08];
title(layout,sprintf('Healthy v2 | Sample %d | Family %d | %.2f m | %.2f ohm load', ...
    sample.sample_id,sample.family_id,sample.length_m,sample.load_ohm),Color=ink);
subtitle(layout,sprintf('%d-symbol LS average | %.0f dB target receive SNR', ...
    sample.num_symbols,sample.target_rx_snr_db),Color=ink);
fMHz = freqHz/1e6;
axH = nexttile(layout);
plot(axH,fMHz,hDb,Color=navy,LineWidth=0.9);
hold(axH,'on');
plot(axH,fMHz,20*log10(abs(hTruth)),'--',Color=orange,LineWidth=1);
ylabel(axH,'Channel magnitude (dB)',Color=ink);
legend(axH,{'Observed H_{est}','Clean model H'},Location='southwest',Color='w',TextColor=ink);
grid(axH,'on');
axZ = nexttile(layout);
plot(axZ,fMHz,real(z),Color=navy,LineWidth=1);
hold(axZ,'on');
plot(axZ,fMHz,imag(z),Color=orange,LineWidth=1);
ylabel(axZ,'Input impedance (ohm)',Color=ink);
xlabel(axZ,'OFDM pilot frequency (MHz)',Color=ink);
legend(axZ,{'Real Z_{in}','Imaginary Z_{in}'},Location='east',Color='w',TextColor=ink);
set([axH,axZ],'Color','w','XColor',ink,'YColor',ink,'GridColor',ink);
grid(axZ,'on');
linkaxes([axH,axZ],'x');
xlim(axH,fMHz([1,end]));
exportgraphics(layout,fullfile(folder,'sample_01_channel_and_impedance.png'), ...
    Resolution=150,BackgroundColor='white');
end

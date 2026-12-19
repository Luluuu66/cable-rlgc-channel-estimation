function generate_mechanism
% GENERATE_MECHANISM Exploratory paired pilot, separate from any future holdout.
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
priorPath=path; priorRng=rng;
restorePath=onCleanup(@() path(priorPath));
restoreRng=onCleanup(@() rng(priorRng));
addpath(genpath(fullfile(root,'matlab')));
folder=fullfile(root,'datasets','processed');
out=fullfile(root,'results','15_band_mechanism','data.mat');
ref=load(fullfile(folder,'vmd.mat'),'settings');
settings=ref.settings; settings.MaxIterations=8000;
options=namedargs2cell(settings);
params=load_layered_v2_ofdm_parameters((64:1920)'*15625);
cfg=struct('fs_hz',64e6,'nfft',4096,'fmin_hz',1e6,'fmax_hz',30e6, ...
    'nsymbols',32,'seed',20261103);
snr=20;
design_seed=20261220;
stream=RandStream('mt19937ar','Seed',design_seed);
% 210 training and 45 validation lengths, then 45 pairs straddling 900 m.
length_m=repelem([500+400*rand(stream,255,1);800+100*rand(stream,45,1); ...
    900+100*rand(stream,45,1)],2);
group_id=repelem([1:300,256:300]',2);
loads=25+75*rand(stream,300,2);
load_ohm=reshape(loads([1:300,256:300],:).',[],1);
n=numel(length_m);
noise_seed=2110000000+(1:n)';
rows=(1:2:1855)';
freq_hz=params.frequency_hz(rows);
H=complex(zeros(numel(rows),n)); Z=H;
features=zeros(n,8); diagnostics=zeros(n,3); measured=zeros(n,1);
for i=1:n
    if mod(i,100)==0, fprintf("%d samples\n",i); end
    channel=layered_channel_model(params,length_m(i),load_ohm(i));
    [result,t]=simulate_ofdm_case(channel,cfg,snr,noise_seed(i));
    assert(isequal(t.freqHz(rows),freq_hz));
    measured(i)=result.metrics.measured_time_snr_db;
    H(:,i)=t.Hhat_mean(rows);
    Z(:,i)=channel.Zinput_ohm(rows);
    x=20*log10(max(abs(H(:,i)),1e-12));
    [features(i,:),diagnostics(i,:)]=vmd_features(x,options);
end
disp(find(diagnostics(:,1)~=1)); disp(max(abs(measured-snr)));
save(out,'H','Z','freq_hz','features','diagnostics','length_m','load_ohm', ...
    'group_id','cfg','design_seed','noise_seed','measured','snr','settings','-v7');
assert(all(diagnostics(:,1)==1) && max(abs(measured-snr))<0.1);
fprintf('Verified %d pilot spectra, %d VMD converged.\n',n,nnz(diagnostics(:,1)==1));
end



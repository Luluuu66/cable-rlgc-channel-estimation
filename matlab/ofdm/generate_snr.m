function generate_snr(levels)
% GENERATE_SNR Recreate independent noise streams for the original 600 samples.
if nargin==0, levels=[20 0 5 10 15 25 30]; end
root=fileparts(mfilename('fullpath'));
p=fileparts(root);
old=path; state=rng;
restore=onCleanup(@() path(old)); reset=onCleanup(@() rng(state));
src=fullfile(p,'ofdm');
addpath(src,fullfile(p,'cable_parameters'),fullfile(p,'channel_model'),fullfile(p,'vmd'));
d=fullfile(p,'..','datasets','healthy','v2_600_32sym');
s=readtable(fullfile(d,'samples.csv'));
obs=load(fullfile(d,'observations.mat'));
labels=load(fullfile(d,'labels.mat'));
ref=load(fullfile(p,'..','datasets','processed','vmd.mat'));
settings=ref.settings;
assert(isequal(ref.obs.sample_id,obs.sample_id) && isequal(ref.obs.H_est_db,obs.H_est_db), ...
    'vmd:StaleInput','The 20 dB features do not match the current observations.');
opts=namedargs2cell(settings);
out=fullfile(root,'..','..','datasets','processed','snr');
if ~isfolder(out), mkdir(out); end
cfg=struct('fs_hz',64e6,'nfft',4096,'fmin_hz',1e6,'fmax_hz',30e6,'nsymbols',32,'seed',20261103);
params=load_layered_v2_ofdm_parameters((64:1920)'*15625);
sample_id=s.sample_id;
freq_hz=obs.freq_hz;
rows=obs.bin_zero_based-63;
assert(isequal(sample_id,obs.sample_id,labels.sample_id));
grid=0:5:30;
assert(isvector(levels) && all(ismember(levels,grid)) && numel(unique(levels))==numel(levels));
seeds=double(s.noise_seed)+1000*((grid-20)/5);
assert(numel(unique(seeds))==numel(seeds));
for snr=levels(:).'
    noise_seed=seeds(:,grid==snr);
    H_reference=complex(zeros(size(obs.H_est)));
    H=complex(zeros(size(obs.H_est)));
    features=zeros(height(s),8); diagV=zeros(height(s),3); measured=zeros(height(s),1);
    for i=1:height(s)
        channel=layered_channel_model(params,s.length_m(i),s.load_ohm(i));
        cfg.seed=s.pilot_seed(i);
        [result,t]=simulate_ofdm_case(channel,cfg,snr,noise_seed(i));
        assert(isequal(t.freqHz(rows),freq_hz) && max(abs(channel.Zinput_ohm(rows)-labels.Z_in(:,i)))<1e-9);
        measured(i)=result.metrics.measured_time_snr_db;
        H(:,i)=t.Hhat_mean(rows);
        H_reference(:,i)=t.Htrue(rows);
        if snr==20
            features(i,:)=ref.features(i,:); diagV(i,:)=ref.diagnostics(i,:);
        else
            x=20*log10(max(abs(H(:,i)),1e-12));
            [features(i,:),diagV(i,:)]=vmd_features(x,opts);
        end
    end
    if snr==20, assert(max(abs(H-obs.H_est),[],'all')<1e-12); end
    assert(all(isfinite(features),'all') && all(diagV(:,1)==1) && max(abs(measured-snr))<0.1);
    save(fullfile(out,sprintf('data_%02d.mat',snr)),'snr','sample_id','freq_hz','H','features','diagV','measured','settings','noise_seed','-v7');
    if snr==20, save(fullfile(out,'noise_audit.mat'),'H_reference','-v7'); end
    fprintf('%d dB, converged %d/600\n',snr,nnz(diagV(:,1)==1));
end
end

function prepare_vmd
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'matlab','ofdm'),fullfile(root,'matlab','channel_model'),fullfile(root,'matlab','cable_parameters'),fullfile(root,'matlab','vmd'));
src=fullfile(root,'datasets','healthy','v2_3600_32sym');
out=fullfile(root,'results','14_fair_comparison');
ref=load(fullfile(root,'datasets','processed','vmd.mat'),'settings');
settings=ref.settings; opts=namedargs2cell(settings);
s=readtable(fullfile(src,'samples.csv'),TextType="string");
assert(height(s)==3600);
levels=0:5:30; clock=tic;
for snr=levels
    file=fullfile(out,sprintf('vmd_%02d.mat',snr));
    if isfile(file), continue; end
    name=sprintf('data_%02d.mat',snr);
    old=load(fullfile(root,'datasets','processed','snr',name));
    data=load(fullfile(src,name));
    assert(isequal(data.H(:,1:600),old.H));
    v=zeros(3600,8); diagV=zeros(3600,3);
    v(1:600,:)=old.features; diagV(1:600,:)=old.diagV;
    for i=[1,601:3600]
        db=20*log10(max(abs(data.H(:,i)),1e-12));
        [v(i,:),diagV(i,:)]=vmd_features(db,opts);
        if i==1, assert(max(abs(v(i,:)-old.features(i,:)))<1e-8); end
        if mod(i,500)==0, fprintf('%d dB %d time %.1f\n',snr,i,toc(clock)); end
    end
    save(file,'v','diagV','snr','settings','-v7');
    fprintf('Finished %d dB, failures %d at %.1f\n',snr,nnz(diagV(:,1)~=1),toc(clock));
end
% Independent families. These labels never enter development.
rng0=RandStream('mt19937ar','Seed',20261219);
len=repelem(500+500*rand(rng0,150,1),2);
loadR=25+75*rand(rng0,300,1);
assert(numel(unique([s.length_m;len]))==1950);
cfg=struct('fs_hz',64e6,'nfft',4096,'fmin_hz',1e6,'fmax_hz',30e6,'nsymbols',32,'seed',20261103);
params=load_layered_v2_ofdm_parameters((64:1920)'*15625);
rows=(1:2:1855)'; freq_hz=params.frequency_hz(rows);
Z=complex(zeros(928,300));
for snr=levels
    file=fullfile(out,sprintf('blind_%02d.mat',snr));
    H=complex(zeros(928,300)); v=zeros(300,8); diagV=zeros(300,3);
    seeds=2050000000+(1:300)'+1000*snr/5;
    for i=1:300
        ch=layered_channel_model(params,len(i),loadR(i));
        [r,t]=simulate_ofdm_case(ch,cfg,snr,seeds(i));
        assert(abs(r.metrics.measured_time_snr_db-snr)<0.1);
        H(:,i)=t.Hhat_mean(rows);
        if snr==0, Z(:,i)=ch.Zinput_ohm(rows); else, assert(isequal(Z(:,i),ch.Zinput_ohm(rows))); end
        [v(i,:),diagV(i,:)]=vmd_features(20*log10(max(abs(H(:,i)),1e-12)),opts);
    end
    save(file,'H','v','diagV','snr','seeds','freq_hz','-v7');
    fprintf('Blind features %d dB failures %d at %.1f\n',snr,nnz(diagV(:,1)~=1),toc(clock));
end
save(fullfile(out,'blind_labels.mat'),'Z','len','loadR','freq_hz','-v7');
end

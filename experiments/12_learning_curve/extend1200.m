function extend1200
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'matlab','ofdm'),fullfile(root,'matlab','channel_model'),fullfile(root,'matlab','cable_parameters'));
old=fullfile(root,'datasets','healthy','v2_600_32sym');
out=fullfile(root,'datasets','healthy','v2_1200_32sym');
assert(~isfolder(out)); mkdir(out);
s=readtable(fullfile(old,'samples.csv'),TextType="string");
a=load(fullfile(old,'labels.mat'));
freq_hz=a.freq_hz;
rows=a.bin_zero_based-63;
cfg=struct('fs_hz',64e6,'nfft',4096,'fmin_hz',1e6,'fmax_hz',30e6,'nsymbols',32,'seed',20261103);
params=load_layered_v2_ofdm_parameters((64:1920)'*15625);
stream=RandStream('mt19937ar','Seed',20261005);
for batch=1:2
    lengths=500+500*rand(stream,300,1);
    loads=25+75*rand(stream,300,2);
    if batch==1
        assert(isequal(repelem(lengths,2),s.length_m) && isequal(reshape(loads.',[],1),s.load_ohm));
    end
end
b=s;
b.sample_id=s.sample_id+600; b.condition_id=b.sample_id; b.family_id=s.family_id+300;
b.length_m=repelem(lengths,2); b.load_ohm=reshape(loads.',[],1);
b.split(:)="train"; b.noise_seed=s.noise_seed+10000;
s=[s;b]; sample_id=s.sample_id; family_id=s.family_id;
assert(numel(unique(s.length_m))==600 && all(loads(:,1)~=loads(:,2)));
levels=0:5:30;
seeds=s.noise_seed+1000*((levels-20)/5);
assert(numel(unique(seeds))==numel(seeds));
Z_in=[a.Z_in,zeros(928,600)];
for snr=levels
    name=sprintf('data_%02d.mat',snr);
    ref=load(fullfile(root,'datasets','processed','snr',name));
    noise_seed=seeds(:,levels==snr);
    assert(isequal(ref.noise_seed,noise_seed(1:600)) && isequal(ref.freq_hz,freq_hz));
    H=[ref.H,zeros(928,600)]; measured=[ref.measured;zeros(600,1)];
    for i=[1,601:1200]
        ch=layered_channel_model(params,s.length_m(i),s.load_ohm(i));
        [r,t]=simulate_ofdm_case(ch,cfg,snr,noise_seed(i));
        assert(isequal(t.freqHz(rows),freq_hz));
        if i==1 || snr>0
            assert(max(abs(ch.Zinput_ohm(rows)-Z_in(:,i)))<1e-9);
        else
            Z_in(:,i)=ch.Zinput_ohm(rows);
        end
        if i==1
            assert(max(abs(t.Hhat_mean(rows)-H(:,1)))<1e-12);
            continue
        end
        H(:,i)=t.Hhat_mean(rows); measured(i)=r.metrics.measured_time_snr_db;
    end
    assert(all(isfinite(H),'all') && max(abs(measured-snr))<0.1);
    if snr==20, s.measured_rx_snr_db=measured; end
    save(fullfile(out,name),'H','snr','sample_id','family_id','freq_hz','noise_seed','measured','-v7');
    fprintf('Completed %d dB\n',snr);
end
writetable(s,fullfile(out,'samples.csv'));
save(fullfile(out,'labels.mat'),'Z_in','sample_id','family_id','freq_hz','-v7');
end

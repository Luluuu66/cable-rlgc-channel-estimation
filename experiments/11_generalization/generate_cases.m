function generate_cases
% Generate paired length and load perturbations on the frozen test families.
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
old=path; state=rng;
restore=onCleanup(@() path(old)); reset=onCleanup(@() rng(state));
addpath(fullfile(root,'matlab','ofdm'),fullfile(root,'matlab','channel_model'));
readcfg=@(name) jsondecode(fileread(fullfile(root,'configs',[name '.yaml'])));
c=readcfg('generalization'); d=readcfg('dataset');
s=readtable(fullfile(root,'datasets',d.healthy,'samples.csv'));
s=s(strcmp(s.split,'test'),:);
obs=load(fullfile(root,'datasets',d.healthy,'observations.mat'));
rows=obs.bin_zero_based-63;
p=load_layered_v2_ofdm_parameters((64:1920)'*15625);
cfg=struct('fs_hz',64e6,'nfft',4096,'fmin_hz',1e6,'fmax_hz',30e6,'nsymbols',32);
out=fullfile(root,'datasets','processed','generalization');
if ~isfolder(out), mkdir(out); end
snrs=d.snr_db(:)'; ids=s.sample_id; families=s.family_id;
seeds=double(s.noise_seed)+1000*((snrs-20)/5);
assert(numel(unique(seeds))==numel(seeds) && all(s.source_ohm==50));
u=(s.length_m-c.length_m(1))/diff(c.length_m);
v=(s.load_ohm-c.load_ohm(1))/diff(c.load_ohm);
assert(all([u;v]>0 & [u;v]<1));
for name=["control","short","long","low","high","RL","RC"]
    len=s.length_m; R=s.load_ohm;
    switch name
        case "short", len=c.length_m(1)-(1-u)*c.length_extension_m;
        case "long", len=c.length_m(2)+u*c.length_extension_m;
        case "low", R=c.load_ohm(1)-(1-v)*c.load_extension_ohm;
        case "high", R=c.load_ohm(2)+v*c.load_extension_ohm;
    end
    f=p.frequency_hz; X=zeros(size(f));
    if name=="RL", X=c.reactance_ohm*f/c.reference_hz; end
    if name=="RC", X=-c.reactance_ohm*c.reference_hz./f; end
    H=complex(zeros(numel(rows),height(s),numel(snrs)));
    Z=complex(zeros(numel(rows),height(s)));
    audit=zeros(height(s),3); measured=zeros(size(seeds));
    for i=1:height(s)
        z=R(i)+1i*X;
        a=layered_channel_model(p,len(i),z);
        b=a.Zc; g=exp(-a.gamma*len(i));
        r=(z-b)./(z+b); q=(50-b)./(50+b);
        href=b./(50+b).*(1+r).*g./(1-r.*q.*g.^2);
        zref=b.*(1+r.*g.^2)./(1-r.*g.^2);
        audit(i,:)=[max(abs(href-a.Hpos)),max(abs(zref-a.Zinput_ohm)),min(real(a.Zinput_ohm))];
        assert(audit(i,1)<1e-11 && audit(i,2)<1e-9 && audit(i,3)>0);
        a.checks.reflection_formula_error=audit(i,1);
        Z(:,i)=a.Zinput_ohm(rows);
        cfg.seed=s.pilot_seed(i);
        for j=1:numel(snrs)
            [result,t]=simulate_ofdm_case(a,cfg,snrs(j),seeds(i,j));
            assert(isequal(t.freqHz(rows),obs.freq_hz));
            H(:,i,j)=t.Hhat_mean(rows);
            measured(i,j)=result.metrics.measured_time_snr_db;
        end
    end
    assert(max(abs(measured-snrs),[],'all')<0.1);
    save(fullfile(out,name+".mat"),'ids','families','len','R','f','X','rows','Z','H','snrs','seeds','audit','measured','c','-v7');
    disp(name)
end
end

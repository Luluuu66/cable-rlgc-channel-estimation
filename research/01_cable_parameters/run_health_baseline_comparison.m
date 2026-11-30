function result = run_health_baseline_comparison
% RUN_HEALTH_BASELINE_COMPARISON Compare the supplied E_ref-L v1/v2 cases.
root=fileparts(mfilename('fullpath'));
oldPath=path; restorePath=onCleanup(@()path(oldPath));
addpath(fullfile(root,'..','02_channel_model'));
outDir=fullfile(root,'results','health_v1_v2');
f=(1e6:625:30e6).'; omega=2*pi*f;
v1=impedance_config;
ofdmF=v1.frequency_hz;
v1.frequency_hz=f;
v2=v1; % Shared Config 607 radii, including estimated semiconductor thicknesses.
v2.rho_al=2.70e-8; v2.rho_cu=1.72e-8;
v2.epsr_xlpe=2.25-1i*0.001;
% Mugala et al. (2004), eq. 4, Table 2, gold-electrode Cable 1 con / ins.
v2.mugala=[0.5,300e-9,105,0.3,0.68e-9,50,4,0.15e-3; ...
           0.3,100e-9,95,0.5,4e-9,90,2,2.7e-3];
configs={v1,v2};
[isOnGrid,ofdmRows]=ismember(ofdmF,f);
assert(all(isOnGrid) && numel(f)==46401 && numel(ofdmRows)==1857);
lengths=[500;1000;500]; loads=[50;50;100];
rlgc=cell(1,2); channels=cell(3,2);
crossError=zeros(2,3); refinement=zeros(2,1); boundaryResidual=zeros(2,1);
for model=1:2
    cfg=configs{model};
    [z,besselInfo]=solve_impedance(f,cfg,'bessel');
    boundaryResidual(model)=besselInfo.max_boundary_solve_residual;
    assert(boundaryResidual(model)<1e-10);
    [y,~]=solve_admittance(f,cfg);
    rlgc{model}=table(f,real(z(:,3)),imag(z(:,3))./omega,real(y),imag(y)./omega, ...
        'VariableNames',{'frequency_hz','R_ohm_per_m','L_h_per_m','G_s_per_m','C_f_per_m'});
    [rk4,refinement(model)]=converged_rk4(f(ofdmRows),cfg);
    zActive=z(ofdmRows,:);
    delta=abs(zActive-rk4);
    crossError(model,:)=max(delta./abs(zActive),[],1);
    assert(all(delta<=cfg.atol+cfg.cross_rtol*abs(zActive),'all'), ...
        'Bessel and RK4 differ beyond tolerance.');
    for scenario=1:3
        channels{scenario,model}=layered_channel_model(rlgc{model},lengths(scenario),loads(scenario));
        if model==2
            channels{scenario,model}.parameter_source='E_ref_L_v2_layered_bessel_and_radial_admittance';
        end
    end
end

% Compare against the previously saved v1 table to detect changes in the legacy path.
previousV1=readtable(fullfile(root,'results','rlgc_parameters.csv'));
assert(isequal(previousV1.frequency_hz,f(ofdmRows)));
baselineError=max(abs(rlgc{1}{ofdmRows,2:5}-previousV1{:,2:5})./previousV1{:,2:5},[],'all');
assert(baselineError<1e-10,'V1 changed relative to the previous implementation.');

% Isolate the influence of the nominal real XLPE permittivity.
alternate=v2; alternate.epsr_xlpe=2.30-1i*0.001;
yAlternate=solve_admittance(f,alternate);
alternateTable=rlgc{2};
alternateTable.G_s_per_m=real(yAlternate);
alternateTable.C_f_per_m=imag(yAlternate)./omega;
alt=layered_channel_model(alternateTable,500,50);
v2A=channels{1,2};
velocityChange=100*(imag(v2A.gamma)./imag(alt.gamma)-1);

probes=[1e6;8e6;30e6];
[~,probeRows]=ismember(probes,f);
[~,probeAdmittance]=solve_admittance(probes,v2);
radialLoss=real(probeAdmittance.layer_radial_impedance_ohm_m);
semiLossShare=sum(radialLoss(:,[1,3]),2)./sum(radialLoss,2);
if ~exist(outDir,'dir'), mkdir(outDir); end
for model=1:2
    tab=rlgc{model};
    writetable(tab,fullfile(outDir,sprintf('v%d_rlgc.csv',model)));
    for scenario=1:3
        chan=channels{scenario,model};
        response=table(f,real(chan.Hpos),imag(chan.Hpos),20*log10(abs(chan.Hpos)), ...
            unwrap(angle(chan.Hpos)),real(chan.gamma)*20/log(10)*1000, ...
            omega./imag(chan.gamma),real(chan.Zinput_ohm),imag(chan.Zinput_ohm), ...
            'VariableNames',{'frequency_hz','H_real','H_imag','gain_dB','phase_rad', ...
            'attenuation_dB_per_km','phase_velocity_m_per_s','Zinput_real_ohm','Zinput_imag_ohm'});
        writetable(response,fullfile(outDir,sprintf('v%d_channel_%c.csv',model,'A'+scenario-1)));
    end
end
a1=channels{1,1}; a2=channels{1,2};
gainDiff=20*log10(abs(a2.Hpos)./abs(a1.Hpos));
alphaChange=(real(a2.gamma)-real(a1.gamma))*20/log(10)*1000;
result=struct('date','2026-11-30','matlab_version',version,'dense_frequency_count',numel(f), ...
    'step_hz',625,'rk4_ofdm_frequency_count',numel(ofdmRows), ...
    'rk4_refinement_v1_v2',refinement,'max_relative_cross_method_inner_outer_total',crossError, ...
    'bessel_boundary_residual',boundaryResidual,'v1_legacy_max_relative_error',baselineError, ...
    'sample_frequency_hz',probes,'sample_v1_rlgc',rlgc{1}{probeRows,2:5}, ...
    'sample_v2_rlgc',rlgc{2}{probeRows,2:5}, ...
    'sample_v1_channel_A_gain_dB',20*log10(abs(a1.Hpos(probeRows))), ...
    'sample_v2_channel_A_gain_dB',20*log10(abs(a2.Hpos(probeRows))), ...
    'sample_v2_minus_v1_attenuation_dB_per_km',alphaChange(probeRows), ...
    'sample_v1_phase_velocity_m_per_s',omega(probeRows)./imag(a1.gamma(probeRows)), ...
    'sample_v2_phase_velocity_m_per_s',omega(probeRows)./imag(a2.gamma(probeRows)), ...
    'sample_v2_semiconductor_shunt_loss_fraction',semiLossShare, ...
    'channel_A_gain_difference_dB_range',[min(gainDiff),max(gainDiff)], ...
    'v2_only_eps_xlpe_2p25_to_2p30_phase_velocity_pct_range',[min(velocityChange),max(velocityChange)]);
save(fullfile(outDir,'comparison.mat'),'configs','rlgc','channels','result');
fid=fopen(fullfile(outDir,'summary.json'),'w','n','UTF-8'); assert(fid>=0);
closeFile=onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(result,PrettyPrint=true)); clear closeFile
make_plot(f,rlgc,channels,outDir);
disp(result);
end

function [fine,level] = converged_rk4(f,cfg)
coarse=solve_impedance(f,cfg,'rk4',0);
consecutive=0;
for level=1:cfg.max_refinements
    fine=solve_impedance(f,cfg,'rk4',level);
    if all(abs(fine-coarse)<=cfg.atol+cfg.rtol*abs(fine),'all')
        consecutive=consecutive+1;
        if consecutive==2, return; end
    else
        consecutive=0;
    end
    coarse=fine;
end
error('RK4 refinement did not converge.');
end

function make_plot(f,rlgc,channels,outDir)
fig=figure('Visible','off','Color','w','Position',[100,100,1200,920]);
closeFigure=onCleanup(@()close(fig));
tiledlayout(fig,3,2,'TileSpacing','compact','Padding','compact');
labels={'R (ohm/m)','L (microH/m)','G (microS/m)','C (pF/m)'};
scale=[1,1e6,1e6,1e12];
for j=1:4
    nexttile;
    plot(f/1e6,[rlgc{1}{:,j+1},rlgc{2}{:,j+1}]*scale(j),'LineWidth',1.4);
    xlabel('Frequency (MHz)'); ylabel(labels{j}); grid on; xlim([1,30]);
    if j==1, legend('E ref-L v1','E ref-L v2','Location','best'); end
end
a1=channels{1,1}; a2=channels{1,2};
nexttile;
plot(f/1e6,20*log10(abs([a1.Hpos,a2.Hpos])),'LineWidth',1.25);
xlabel('Frequency (MHz)'); ylabel('|H| (dB)'); title('500 m, 50 ohm source and load');
grid on; xlim([1,30]);
nexttile;
plot(f/1e6,(2*pi*f./imag([a1.gamma,a2.gamma]))/1e6,'LineWidth',1.4);
xlabel('Frequency (MHz)'); ylabel('Phase velocity (Mm/s)'); grid on; xlim([1,30]);
set(findall(fig,'Type','axes'),'Color','w','XColor','k','YColor','k');
set(findall(fig,'Type','text'),'Color','k');
set(findall(fig,'Type','legend'),'Color','w','TextColor','k');
exportgraphics(fig,fullfile(outDir,'v1_v2_comparison.png'),'Resolution',160);
end

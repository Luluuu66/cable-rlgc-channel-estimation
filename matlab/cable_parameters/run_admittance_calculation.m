function summary = run_admittance_calculation
% RUN_ADMITTANCE_CALCULATION Compute GC, check limits and export RLGC.
root=fileparts(mfilename('fullpath'));
cfg=impedance_config; f=cfg.frequency_hz; omega=2*pi*f;
[y,info]=solve_admittance(f,cfg);
existing=readtable(fullfile(root,'..','..','results','matlab','ofdm','results_rlgc', ...
    'example_A_subcarriers.csv'));
assert(isequal(f,existing.freq_hz),'Frequency grid differs from saved OFDM.');

% Homogeneous lossless dielectric: interfaces must disappear exactly.
uniformCfg=cfg;
uniformCfg.sigma_semi=0;
uniformCfg.epsr_semi=real(cfg.epsr_xlpe);
uniformCfg.epsr_xlpe=real(cfg.epsr_xlpe);
uniformY=solve_admittance(f,uniformCfg);
uniformReference=1i*omega*cfg.eps0*real(cfg.epsr_xlpe)* ...
    (2*pi/log(cfg.r(4)/cfg.r(1)));
uniformError=max(abs(uniformY-uniformReference)./abs(uniformReference));

% Ideal semiconductor limit: only XLPE radial impedance remains.
idealCfg=cfg; idealCfg.sigma_semi=1e12;
idealY=solve_admittance(f,idealCfg);
xlpeReference=1i*omega*cfg.eps0*cfg.epsr_xlpe* ...
    (2*pi/log(cfg.r(3)/cfg.r(2)));
idealError=max(abs(idealY-xlpeReference)./abs(xlpeReference));

% Independent voltage-drop reconstruction for a one-metre section.
layerVoltage=y.*info.layer_radial_impedance_ohm_m;
voltageError=max(abs(sum(layerVoltage,2)-1));
saved=load(fullfile(root,'..','..','results','matlab','cable_parameters','impedance_comparison.mat'),'cfg','f','zb');
assert(isequal(saved.f,f) && isequaln(saved.cfg,cfg), ...
    'Saved series result uses different parameters; rerun impedance comparison.');
z=saved.zb(:,3);
checks=struct('frequency_matches_saved_ofdm',isequal(f,existing.freq_hz), ...
    'finite_passive_GC',all(isfinite(y)) && all(real(y)>=0) && all(imag(y)>0), ...
    'homogeneous_dielectric_limit',uniformError<1e-12, ...
    'ideal_semiconductor_limit',idealError<1e-10, ...
    'layer_voltage_sum',voltageError<1e-12);
assert(all(structfun(@(v)logical(v),checks)),'Shunt checks failed.');
summary=struct('date','2026-11-13','matlab_version',version, ...
    'scope','Idealized layered GC and RLGC table; no OFDM reintegration or measurement validation', ...
    'frequency_count',numel(f),'checks',checks,'all_checks_pass',true, ...
    'homogeneous_relative_error',uniformError,'ideal_semiconductor_relative_error',idealError, ...
    'layer_voltage_sum_error',voltageError, ...
    'G_range_s_per_m',[min(real(y)),max(real(y))], ...
    'C_range_f_per_m',[min(info.C_f_per_m),max(info.C_f_per_m)]);
outDir=fullfile(root,'..','..','results','matlab','cable_parameters');
gc=table(f,real(y),imag(y),info.C_f_per_m, ...
    'VariableNames',{'frequency_hz','G_s_per_m','B_s_per_m','C_f_per_m'});
writetable(gc,fullfile(outDir,'admittance.csv'));
rlgc=table(f,real(z),imag(z)./omega,real(y),info.C_f_per_m, ...
    'VariableNames',{'frequency_hz','R_ohm_per_m','L_h_per_m','G_s_per_m','C_f_per_m'});
writetable(rlgc,fullfile(outDir,'rlgc_parameters.csv'));
save(fullfile(outDir,'admittance.mat'),'cfg','f','y','info','summary','rlgc');
fid=fopen(fullfile(outDir,'admittance_summary.json'),'w','n','UTF-8'); assert(fid>=0);
cleaner=onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(summary,PrettyPrint=true)); clear cleaner
fig=figure('Visible','off','Color','w','Position',[100,100,1050,430]);
cleanupFig=onCleanup(@()close(fig));
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
nexttile; plot(f/1e6,real(y)*1e6,'LineWidth',1.5); grid on;
xlabel('Frequency (MHz)'); ylabel('G (microS/m)'); title('Shunt conductance');
nexttile; plot(f/1e6,info.C_f_per_m*1e12,'LineWidth',1.5); grid on;
xlabel('Frequency (MHz)'); ylabel('C (pF/m)'); title('Effective shunt capacitance');
capMid=mean(info.C_f_per_m)*1e12;
ylim(capMid*[0.98,1.02]); % Avoid visually exaggerating near-constant C.
set(findall(fig,'Type','axes'),'Color','w','XColor','k','YColor','k');
set(findall(fig,'Type','text'),'Color','k');
exportgraphics(fig,fullfile(outDir,'admittance.png'),'Resolution',160);
disp(summary);
end

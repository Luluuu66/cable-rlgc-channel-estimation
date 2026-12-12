function summary=run_impedance_comparison(mode)
% RUN_IMPEDANCE_COMPARISON Full 1857-frequency comparison, checks and plots.
% Use run_impedance_comparison('plots') to redraw saved data without solving.
root=fileparts(mfilename('fullpath'));
outDir=fullfile(root,'..','..','results','matlab','cable_parameters');
if ~exist(outDir,'dir'), mkdir(outDir); end
if nargin>0 && strcmp(mode,'plots')
    saved=load(fullfile(outDir,'impedance_comparison.mat'));
    make_plots(saved.f,saved.zb,saved.zr,saved.allZ, ...
        saved.summary.final_refinement_level,outDir);
    summary=saved.summary;
    return
end
cfg=impedance_config;
f=cfg.frequency_hz; w=2*pi*f;
existing=readtable(fullfile(root,'..','..','results','matlab','ofdm','results_rlgc', ...
    'example_A_subcarriers.csv'));
assert(isequal(f,existing.freq_hz),'Frequency grid differs from saved OFDM run.');
[zb,bInfo]=solve_impedance(f,cfg,'bessel');
[coarse,~]=solve_impedance(f,cfg,'rk4',0);
history=struct('level',{},'max_relative_change',{},'max_tolerance_ratio',{}, ...
    'all_pass',{},'seconds',{},'steps',{});
allZ=coarse; consecutive=0; converged=false;
for lev=1:cfg.max_refinements
    timer=tic;
    [fine,rInfo]=solve_impedance(f,cfg,'rk4',lev);
    elapsed=toc(timer);
    delta=abs(fine-coarse);
    ratio=delta./(cfg.atol+cfg.rtol*abs(fine));
    passed=all(ratio(:)<=1);
    if passed, consecutive=consecutive+1; else, consecutive=0; end
    relative=delta./max(abs(fine),realmin);
    history(lev)=struct('level',lev,'max_relative_change',max(relative(:)), ...
        'max_tolerance_ratio',max(ratio(:)),'all_pass',passed, ...
        'seconds',elapsed,'steps',rInfo.steps);
    allZ(:,:,lev+1)=fine;
    fprintf('Refinement %d: max relative change %.3g, tolerance ratio %.3g\n', ...
        lev,max(relative(:)),max(ratio(:)));
    coarse=fine;
    if consecutive>=2, converged=true; break; end
end
zr=coarse; finalLevel=lev;
[halfStart,~]=solve_impedance(f,cfg,'rk4',finalLevel,0.5);
startRatio=abs(halfStart-zr)./(cfg.atol+cfg.rtol*abs(zr));
crossAbs=abs(zr-zb);
crossRel=crossAbs./max(abs(zb),realmin);
crossRatio=crossAbs./(cfg.atol+cfg.cross_rtol*abs(zb));

% Physically meaningful regression checks, separate from the fitted model.
% No semi layers: compare against explicit single-cylinder + tube formulas.
bareCfg=cfg; bareCfg.r(2)=bareCfg.r(1); bareCfg.r(3)=bareCfg.r(4);
probe=[1e6;8e6;30e6];
[bareB,~]=solve_impedance(probe,bareCfg,'bessel');
[bareR,~]=solve_impedance(probe,bareCfg,'rk4',finalLevel);
bareExact=bare_reference(probe,bareCfg);
bareRel=abs(bareB-bareExact)./abs(bareExact);
bareRKrel=abs(bareR-bareExact)./abs(bareExact);

% Low-frequency limits verify signs and the 2*pi*r normalization.
lowCfg=bareCfg;
[lowZ,~]=solve_impedance(1,lowCfg,'bessel');
r=cfg.r;
rdcAl=cfg.rho_al/(pi*r(1)^2);
rdcCu=cfg.rho_cu/(pi*(r(5)^2-r(4)^2));
dcRel=abs(real(lowZ(1:2))-[rdcAl,rdcCu])./[rdcAl,rdcCu];
checks=struct('frequency_matches_saved_ofdm',true,'rk4_converged',converged, ...
    'center_start_halving_pass',all(startRatio(:)<=1), ...
    'cross_method_pass',all(crossRatio(:)<=1), ...
    'nonnegative_component_R',all(real(zr(:))>=0) && all(real(zb(:))>=0), ...
    'nonnegative_total_L',all(imag(zr(:,3))>0) && all(imag(zb(:,3))>0), ...
    'bare_bessel_formula_pass',max(bareRel(:))<1e-9, ...
    'bare_rk4_formula_pass',max(bareRKrel(:))<1e-6, ...
    'dc_limit_pass',max(dcRel)<1e-4, ...
    'bessel_boundary_residual_pass',bInfo.max_boundary_solve_residual<1e-10);

% Warm both full solvers, then time the same output scope with no I/O/plots.
solve_impedance(f,cfg,'bessel'); solve_impedance(f,cfg,'rk4',finalLevel);
timing=zeros(3,2);
for rep=1:3
    timer=tic; solve_impedance(f,cfg,'bessel'); timing(rep,1)=toc(timer);
    timer=tic; solve_impedance(f,cfg,'rk4',finalLevel); timing(rep,2)=toc(timer);
end
timingMedian=median(timing,1);
[maxRel,idx]=max(crossRel(:,3));
jsonCfg=cfg;
jsonCfg.epsr_xlpe=struct('real',real(cfg.epsr_xlpe),'imag',imag(cfg.epsr_xlpe));
summary=struct('date','2026-11-13','matlab_version',version,'computer',computer, ...
    'scope','Idealized cylindrical cable z only; no measurement or OFDM reintegration', ...
    'analytic_route','Scaled Bessel boundary-field solution, not a literal transcription of Li equations', ...
    'config',jsonCfg,'frequency_count',numel(f),'frequency_spacing_hz',f(2)-f(1), ...
    'final_refinement_level',finalLevel,'final_steps',rInfo.steps, ...
    'checks',checks,'all_checks_pass',all(structfun(@(v)logical(v),checks)), ...
    'convergence',history,'max_total_relative_difference',maxRel, ...
    'max_total_relative_difference_frequency_hz',f(idx), ...
    'max_component_relative_differences',max(crossRel,[],1), ...
    'max_R_relative_difference',max(abs(real(zr(:,3))-real(zb(:,3)))./abs(real(zb(:,3)))), ...
    'max_L_relative_difference',max(abs(imag(zr(:,3))-imag(zb(:,3)))./abs(imag(zb(:,3)))), ...
    'max_center_start_tolerance_ratio',max(startRatio(:)), ...
    'bare_formula_relative_differences',bareRel,'bare_rk4_relative_differences',bareRKrel, ...
    'dc_R_relative_differences',dcRel,'bessel_boundary_info',bInfo, ...
    'timing_bessel_rk4_seconds',timing,'median_bessel_seconds',timingMedian(1), ...
    'median_rk4_seconds',timingMedian(2),'rk4_over_bessel_time_ratio',timingMedian(2)/timingMedian(1));
T=table(f,real(zb(:,3)),imag(zb(:,3)),imag(zb(:,3))./w, ...
    real(zr(:,3)),imag(zr(:,3)),imag(zr(:,3))./w, ...
    real(zb(:,1)),imag(zb(:,1)),real(zr(:,1)),imag(zr(:,1)), ...
    real(zb(:,2)),imag(zb(:,2)),real(zr(:,2)),imag(zr(:,2)), ...
    crossAbs(:,3),crossRel(:,3),crossRel(:,1),crossRel(:,2), ...
    'VariableNames',{'frequency_hz','R_bessel_ohm_m','X_bessel_ohm_m','L_bessel_H_m', ...
    'R_rk4_ohm_m','X_rk4_ohm_m','L_rk4_H_m','inner_bessel_real','inner_bessel_imag', ...
    'inner_rk4_real','inner_rk4_imag','outer_bessel_real','outer_bessel_imag', ...
    'outer_rk4_real','outer_rk4_imag','absolute_difference_ohm_m', ...
    'total_relative_difference','inner_relative_difference','outer_relative_difference'});
writetable(T,fullfile(outDir,'impedance_comparison.csv'));
save(fullfile(outDir,'impedance_comparison.mat'),'cfg','f','zb','zr','allZ','summary');
fid=fopen(fullfile(outDir,'summary.json'),'w','n','UTF-8'); assert(fid>=0);
cleaner=onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(summary,PrettyPrint=true)); clear cleaner
make_plots(f,zb,zr,allZ,finalLevel,outDir);
disp(checks);
fprintf('Maximum total relative difference %.6g at %.6g MHz\n',maxRel,f(idx)/1e6);
fprintf('Median seconds: Bessel %.6g; RK4 %.6g\n',timingMedian);
assert(summary.all_checks_pass,'Comparison completed with failed checks; inspect summary.json.');
end

function z=bare_reference(f,cfg)
% Explicit tube identity evaluated with scaled products; independent of the
% 2x2 field-boundary solver used by the main Bessel route.
w=2*pi*f; r=cfg.r;
ka=sqrt(1i*w*cfg.mu/cfg.rho_al);
zInner=cfg.rho_al*ka/(2*pi*r(1)).* ...
    (besseli(0,ka*r(1),1)./besseli(1,ka*r(1),1));
k=sqrt(1i*w*cfg.mu/cfg.rho_cu); a=k*r(4); b=k*r(5);
% Ratio of product scalings for I(a)K(b) relative to K(a)I(b).
t=exp(abs(real(a))-abs(real(b))+a-b);
num=besseli(0,a,1).*besselk(1,b,1).*t+ ...
    besselk(0,a,1).*besseli(1,b,1);
den=besselk(1,a,1).*besseli(1,b,1)- ...
    besseli(1,a,1).*besselk(1,b,1).*t;
zOuter=cfg.rho_cu*k/(2*pi*r(4)).*num./den;
zGap=1i*w*cfg.mu/(2*pi)*log(r(4)/r(1));
zSeries=zInner+zOuter+zGap;
z=[zInner,zOuter,zSeries];
end

function make_plots(f,zb,zr,allZ,finalLevel,outDir)
freq=f/1e6; w=2*pi*f;
fig=figure('Visible','off','Color','w','Position',[100,100,1250,850]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
nexttile; plot(freq,real(zb(:,3)),'b-','LineWidth',1.8); hold on;
sel=1:60:numel(f); plot(freq(sel),real(zr(sel,3)),'ro','MarkerSize',4);
xlabel('頻率 (MHz)'); ylabel('R (ohm/m)'); title('串聯電阻：兩種方法幾乎重合');
legend('Bessel 解析式','RK4 取樣標記','Location','northwest'); grid on;
nexttile; plot(freq,imag(zb(:,3))./w*1e6,'b-','LineWidth',1.8); hold on;
plot(freq(sel),imag(zr(sel,3))./w(sel)*1e6,'ro','MarkerSize',4);
xlabel('頻率 (MHz)'); ylabel('L (μH/m)'); title('串聯電感：兩種方法幾乎重合');
legend('Bessel 解析式','RK4 取樣標記','Location','northeast'); grid on;
nexttile; colororder([0,0.35,0.65;0.8,0.3,0.05;0.35,0.1,0.55]);
semilogy(freq,max(abs(zr-zb)./abs(zb),eps),'LineWidth',1.3);
xlabel('頻率 (MHz)'); ylabel('相對差異');
title('方法間數值差異，非實物量測誤差');
legend('內側複合阻抗','外側回流阻抗','總串聯阻抗','Location','best'); grid on;
nexttile; plot(freq,real(zb(:,1:2)),'LineWidth',1.5); grid on;
xlabel('頻率 (MHz)'); ylabel('電阻貢獻 (ohm/m)');
title('電阻的內、外側貢獻'); legend('芯線＋內半導電層','屏蔽＋外半導電層','Location','northwest');
sgtitle('理想化五層電纜：相同 1,857 個頻率點比較','Color','k');
set(findall(fig,'-property','FontName'),'FontName','Microsoft JhengHei');
print_style(fig);
exportgraphics(fig,fullfile(outDir,'comparison.png'),'Resolution',180); close(fig);
fig=figure('Visible','off','Color','w','Position',[100,100,1100,650]);
axes('Parent',fig); colororder([0,0.35,0.65;0.8,0.3,0.05;0.35,0.1,0.55]);
rows=[1,449,1857]; levels=0:finalLevel;
for jj=1:numel(rows)
    row=rows(jj);
    err=squeeze(abs(allZ(row,3,:)-zb(row,3)))/abs(zb(row,3));
    semilogy(levels,max(err,eps),'-o','LineWidth',1.4); hold on;
end
grid on; xlabel('加密層級：每增加一層，徑向步長減半');
ylabel('總阻抗相對於 Bessel 的差異');
title('RK4 步長收斂：1、8、30 MHz');
legend('1 MHz','8 MHz','30 MHz','Location','best');
set(findall(fig,'-property','FontName'),'FontName','Microsoft JhengHei');
xticks(levels);
print_style(fig);
exportgraphics(fig,fullfile(outDir,'convergence.png'),'Resolution',180); close(fig);
end

function print_style(fig)
% Make exported scientific figures readable regardless of desktop theme.
set(findall(fig,'Type','axes'),'Color','w','XColor','k','YColor','k', ...
    'GridColor',[0.65,0.65,0.65],'MinorGridColor',[0.8,0.8,0.8]);
set(findall(fig,'Type','text'),'Color','k');
set(findall(fig,'Type','legend'),'Color','w','TextColor','k','EdgeColor',[0.4,0.4,0.4]);
end

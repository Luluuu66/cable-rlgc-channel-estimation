function summary = run_v2_method_comparison(outDir)
% RUN_V2_METHOD_COMPARISON Recompute the v2 Bessel/RK4 CSV, summary and plot.
% Run in this folder. The default output is v2_method_results beside this file.
if nargin == 0
    outDir = fullfile(fileparts(mfilename('fullpath')),'..','..','results','matlab','v2_method_results');
end

cfg = impedance_config_v2;
f = cfg.frequency_hz;
omega = 2*pi*f;
[bessel, besselInfo] = solve_impedance(f, cfg, 'bessel');
previous = solve_impedance(f, cfg, 'rk4', 0);
changes = zeros(cfg.max_refinements, 1);
passingRounds = 0;
for level = 1:cfg.max_refinements
    [rk4, rk4Info] = solve_impedance(f, cfg, 'rk4', level);
    change = abs(rk4 - previous);
    changes(level) = max(change./abs(rk4), [], 'all');
    if all(change <= cfg.atol + cfg.rtol*abs(rk4), 'all')
        passingRounds = passingRounds + 1;
        if passingRounds == 2
            break
        end
    else
        passingRounds = 0;
    end
    previous = rk4;
end
assert(passingRounds == 2, 'RK4 did not pass two successive refinements.');
assert(besselInfo.max_boundary_solve_residual < 1e-10, 'Bessel boundary check failed.');
assert(all(real(bessel) >= 0 & real(rk4) >= 0, 'all'), 'Negative resistance.');
delta = abs(rk4 - bessel);
assert(all(delta <= cfg.atol + cfg.cross_rtol*abs(bessel), 'all'), 'Method agreement check failed.');
relative = delta./abs(bessel);
[maxRelative, maxRow] = max(relative(:,3));

% Both solvers have already run. Time three more full-grid solves each,
% using the established RK4 step size and excluding files and plotting.
seconds = zeros(3, 2);
for n = 1:3
    timer = tic;
    solve_impedance(f, cfg, 'bessel');
    seconds(n,1) = toc(timer);
    timer = tic;
    solve_impedance(f, cfg, 'rk4', level);
    seconds(n,2) = toc(timer);
end

rb = real(bessel(:,3));
rr = real(rk4(:,3));
lb = imag(bessel(:,3))./omega;
lr = imag(rk4(:,3))./omega;
medians = median(seconds, 1);
summary = struct('model', 'E_ref-L v2', 'matlab_version', version, ...
    'frequency_count', numel(f), 'frequency_range_hz', [f(1), f(end)], ...
    'frequency_spacing_hz', f(2)-f(1), 'rk4_refinement_level', level, ...
    'rk4_steps', rk4Info.steps, 'rk4_relative_changes', changes(1:level), ...
    'bessel_boundary_residual', besselInfo.max_boundary_solve_residual, ...
    'max_relative_inner_outer_total', max(relative, [], 1), ...
    'max_absolute_inner_outer_total_ohm_per_m', max(delta, [], 1), ...
    'max_total_relative_frequency_hz', f(maxRow), ...
    'max_R_relative_difference', max(abs(rr-rb)./abs(rb)), ...
    'max_L_relative_difference', max(abs(lr-lb)./abs(lb)), ...
    'timing_bessel_rk4_seconds', seconds, 'median_bessel_rk4_seconds', medians, ...
    'rk4_over_bessel_time_ratio', medians(2)/medians(1));

if ~isfolder(outDir)
    mkdir(outDir);
end
data = table(f, rb, lb, rr, lr, relative(:,1), relative(:,2), relative(:,3), ...
    'VariableNames', {'f_Hz','R_Bessel','L_Bessel','R_RK4','L_RK4', ...
    'rel_inner','rel_outer','rel_total'});
% Keep the original columns and include the complex impedance components,
% represented as real and imaginary columns for Excel and other CSV readers.
data.X_Bessel = imag(bessel(:,3));
data.X_RK4 = imag(rk4(:,3));
data.inner_real_Bessel = real(bessel(:,1));
data.inner_imag_Bessel = imag(bessel(:,1));
data.inner_real_RK4 = real(rk4(:,1));
data.inner_imag_RK4 = imag(rk4(:,1));
data.outer_real_Bessel = real(bessel(:,2));
data.outer_imag_Bessel = imag(bessel(:,2));
data.outer_real_RK4 = real(rk4(:,2));
data.outer_imag_RK4 = imag(rk4(:,2));
data.abs_total_difference_ohm_per_m = delta(:,3);
writetable(data, fullfile(outDir, 'v2_data.csv'));
fid = fopen(fullfile(outDir, 'v2_results.json'), 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Could not open the summary file for writing.');
closeFile = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(summary, 'PrettyPrint', true));
clear closeFile
plot_comparison(data, fullfile(outDir, 'v2_comparison_padded.png'));
fprintf('v2 comparison saved to %s (%d points; max total difference %.3g).\n', ...
    outDir, numel(f), maxRelative);
end

function plot_comparison(data, outputFile)
% Configure the canvas and axes explicitly to retain a 10% top margin.
fig = figure('Visible','off', 'Color','white', 'Position',[100,100,1080,595]);
closeFigure = onCleanup(@() close(fig)); %#ok<NASGU>
fMHz = data.f_Hz/1e6;
marks = unique([1:100:height(data), height(data)]);
fontName = get(groot, 'defaultAxesFontName');
labels = {'Frequency (MHz)', 'Relative difference', 'RK4 samples', ...
    'Inner', 'Outer', 'Total series impedance'};
if any(strcmpi('Microsoft JhengHei', listfonts))
    fontName = 'Microsoft JhengHei';
    labels = {'頻率 (MHz)', '相對差異', 'RK4 取樣標記', '內側', '外側', '總串聯阻抗'};
end

chart1 = axes('Parent',fig,'Position',[0.075,0.555,0.400,0.345]);
compare_curves(chart1, fMHz, data.R_Bessel, data.R_RK4, marks);
ylabel(chart1, 'R (\Omega/m)');
legend(chart1, 'Bessel', labels{3}, 'Location','southeast');
ylim(chart1,[0,0.083]);

chart2 = axes('Parent',fig,'Position',[0.575,0.555,0.400,0.345]);
compare_curves(chart2, fMHz, data.L_Bessel*1e6, data.L_RK4*1e6, marks);
ylabel(chart2, 'L (\muH/m)');
legend(chart2, 'Bessel', labels{3}, 'Location','northeast');
ylim(chart2,[0.1725,0.17455]);

errorChart = axes('Parent',fig,'Position',[0.075,0.095,0.900,0.345]);
errors = data{:,{'rel_inner','rel_outer','rel_total'}};
errors(errors <= 0) = NaN; % log scale omits exact zeros.
semilogy(errorChart, fMHz, errors, 'LineWidth',0.8);
colororder(errorChart,[0.05,0.29,0.49;0.76,0.28,0.13;0.39,0.24,0.47]);
ylabel(errorChart, labels{2});
legend(errorChart, labels{4:6}, 'Location','northeast');
ylim(errorChart,[1e-18,1e-12]);
yticks(errorChart,10.^(-18:-12));

for ax = [chart1,chart2,errorChart]
    xlabel(ax, labels{1});
    xlim(ax,[1,30]);
    xticks(ax,[1,5,10,15,20,25,30]);
    grid(ax,'on');
    box(ax,'on');
end
set(findall(fig,'Type','axes'),'Color','white','XColor','black','YColor','black', ...
    'YMinorGrid','off');
set(findall(fig,'Type','legend'),'Color','white','TextColor','black');
set(findall(fig,'Type','text'),'Color','black');
set(findall(fig,'-property','FontName'),'FontName',fontName);
set(fig,'PaperPositionMode','auto','InvertHardcopy','off');
print(fig, outputFile, '-dpng', '-r200');
end

function compare_curves(ax, f, bessel, rk4, marks)
plot(ax, f, bessel, 'Color',[0.05,0.29,0.49], 'LineWidth',1.7);
hold(ax,'on');
plot(ax, f(marks), rk4(marks), 'o', 'Color',[0.76,0.28,0.13], ...
    'MarkerSize',4, 'Clipping','off');
end

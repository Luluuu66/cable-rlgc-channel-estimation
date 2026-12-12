function channel = run_channel_model(overrides,outputDir)
% RUN_CHANNEL_MODEL 計算物理通道並保存 MAT、CSV 與設定摘要。
% channel = run_channel_model;
% channel = run_channel_model(struct('length_m',1000),"results_1000m");
% 只輸出通道模型；不產生 OFDM、雜訊、LS 估計或圖形。
arguments
    overrides (1,1) struct = struct()
    outputDir (1,1) string = ""
end
root = fileparts(mfilename('fullpath'));
if strlength(outputDir)==0
    outputDir = string(fullfile(root,'..','..','results','matlab','channel_model'));
end
channel = plc_channel_demo(overrides);
if ~isfolder(outputDir)
    mkdir(outputDir);
end
save(fullfile(outputDir,'channel_data.mat'),'channel');

% 複數拆成實部與虛部，方便直接在試算表查看。
response = table(channel.f,channel.R,channel.L,channel.G,channel.C, ...
    'VariableNames',{'frequency_hz','R_ohm_per_m','L_h_per_m', ...
    'G_s_per_m','C_f_per_m'});
complexNames = {'Hpos','Zinput_ohm','Zc','gamma','A','B','Cmat','D', ...
    'zSeries_ohm_per_m','yShunt_s_per_m'};
for i = 1:numel(complexNames)
    name = complexNames{i};
    response.([name '_real']) = real(channel.(name));
    response.([name '_imag']) = imag(channel.(name));
end
writetable(response,fullfile(outputDir,'channel_response.csv'));
summary = struct('parameter_source',channel.parameter_source, ...
    'scope','Calculated physical channel only; no measurements or OFDM/LS', ...
    'config',channel.cfg,'frequency_count',numel(channel.f), ...
    'frequency_min_hz',min(channel.f),'frequency_max_hz',max(channel.f), ...
    'checks',channel.checks,'matlab_version',version);
fid = fopen(fullfile(outputDir,'summary.json'),'w','n','UTF-8');
assert(fid>=0,'Cannot write channel summary.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(summary,PrettyPrint=true));
fprintf('Channel results saved to: %s\n',outputDir);
end

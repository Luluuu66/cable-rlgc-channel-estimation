function out = run_rlgc_ofdm_ls(outputDir,showFigure,parameterModel)
% RUN_RLGC_OFDM_LS 安排實驗並執行 OFDM 收發、雜訊、LS、評分與輸出。
% 此版是理想循環區塊模型：沒有 CP、線性串流卷積或同步驗證。
% 執行 out = run_rlgc_ofdm_ls; 不覆蓋先前 FIR 實驗。
arguments
    outputDir (1,1) string = ""
    showFigure (1,1) logical = true
    parameterModel (1,1) string {mustBeMember(parameterModel,["layered","layered_v2","teaching"])} = "layered"
end
root = fileparts(mfilename('fullpath'));
channelDir = fullfile(fileparts(root),'02_channel_model');
oldPath = path; cleanup = onCleanup(@() path(oldPath));
addpath(channelDir);
if strlength(outputDir)==0
    if parameterModel=="layered_v2"
        outDir = fullfile(root,'results_layered_v2');
    elseif parameterModel=="layered"
        outDir = fullfile(root,'results_layered');
    else
        outDir = fullfile(root,'results_rlgc');
    end
else
    outDir = char(outputDir);
end
% FFT 與導頻設定屬於 OFDM 實驗，通道函數只接收頻率點。
experiment = struct('fs_hz',64e6,'nfft',4096,'fmin_hz',1e6, ...
    'fmax_hz',30e6,'nsymbols',32,'seed',20261103);
f = (0:experiment.nfft/2).' * experiment.fs_hz/experiment.nfft;
nActive = nnz(f>=experiment.fmin_hz & f<=experiment.fmax_hz);
if parameterModel~="teaching"
    parameterDir=fullfile(root,'..','01_cable_parameters','results');
    if parameterModel=="layered_v2"
        parameterFile=fullfile(parameterDir,'health_v1_v2','v2_rlgc.csv');
    else
        parameterFile=fullfile(parameterDir,'rlgc_parameters.csv');
    end
    parameters=readtable(parameterFile);
    activeF=f(f>=experiment.fmin_hz & f<=experiment.fmax_hz);
    if parameterModel=="layered_v2"
        [onGrid,rows]=ismember(activeF,parameters.frequency_hz);
        assert(all(onGrid),'V2 sweep must include every OFDM subcarrier.');
        parameters=parameters(rows,:);
    end
    assert(isequal(parameters.frequency_hz,activeF),'Layered RLGC frequency mismatch.');
    % Validate channel extremes independently before running the experiment.
    zeroChannel=layered_channel_model(parameters,0,50);
    assert(max(abs(zeroChannel.Hpos-0.5))<1e-12);
    losslessParameters=parameters;
    losslessParameters.R_ohm_per_m(:)=0;
    losslessParameters.G_s_per_m(:)=0;
    losslessParameters.L_h_per_m=50^2*losslessParameters.C_f_per_m;
    losslessChannel=layered_channel_model(losslessParameters,500,50);
    losslessReference=0.5*exp(-1i*2*pi*activeF.* ...
        sqrt(losslessParameters.L_h_per_m.*losslessParameters.C_f_per_m)*500);
    assert(max(abs(losslessChannel.Hpos-losslessReference))<1e-11);
end
if ~exist(outDir,'dir'), mkdir(outDir); end
lengths = [500;1000;500;500]; loads = [50;50;100;50]; snrs = [20;20;20;10];
ids = ["A";"B";"C";"D"];
Hcases = complex(zeros(nActive,4)); Hmeans = complex(zeros(nActive,4)); single = zeros(4,1); avg = zeros(4,1); clean = zeros(4,1);
caseResults = cell(4,1); selected = [];
for j = 1:4
    if parameterModel~="teaching"
        channel=layered_channel_model(parameters,lengths(j),loads(j));
        if parameterModel=="layered_v2"
            channel.parameter_source='E_ref_L_v2_layered_bessel_and_radial_admittance';
        end
    else
        channel = plc_channel_demo(struct('length_m',lengths(j), ...
            'load_ohm',loads(j),'frequency_hz',f));
    end
    [base,t] = simulate_ofdm_case(channel,experiment,snrs(j));
    single(j) = base.metrics.first_symbol_nmse_db;
    avg(j) = base.metrics.average_nmse_db;
    clean(j) = base.checks.noiseless_relative_error;
    Hcases(:,j) = t.Htrue; Hmeans(:,j) = t.Hhat_mean;
    caseResults{j} = base;
    % 獨立重播從已存的發送波形經 RLGC 算接收，再用純 X/Y 估計器。
    replayClean = real(ifft(t.Hgrid.*fft(t.tx,[],1),[],1));
    replayY = fft(replayClean+t.noise,[],1);
    replayEstimate = receiver_ls(replayY(t.k+1,:),t.pilots);
    assert(norm(replayEstimate-t.Hhat_each,'fro')<1e-12);
    assert(norm(replayClean-t.rx_clean,'fro')<1e-12);
    if j==1
        selected = t;
    else
        assert(isequal(t.pilots,selected.pilots),'Pilot comparison must be controlled');
        assert(isequal(t.tx,selected.tx),'TX waveforms must match');
    end
end
assert(all(clean<1e-11));
lengthChange = norm(Hcases(:,2)-Hcases(:,1))/norm(Hcases(:,1));
loadChange = norm(Hcases(:,3)-Hcases(:,1))/norm(Hcases(:,1));
assert(lengthChange>1e-3 && loadChange>1e-3,'Physical changes did not reach channel');
assert(norm(Hcases(:,4)-Hcases(:,1))==0);
assert(abs(avg(4)-avg(1)-10)<1e-9);
cases = table(ids,lengths,loads,snrs,single,avg,clean,'VariableNames', ...
    {'case_id','length_m','load_ohm','snr_db','single_nmse_db','mean_nmse_db','noiseless_relative_error'});
writetable(cases,fullfile(outDir,'cases.csv'));
t = selected; cfg = t.cfg;
save(fullfile(outDir,'example_A.mat'),'t','cfg','caseResults','Hcases','Hmeans','-v7');
freq = t.freqHz; X = t.pilots(:,1); Y = t.Ygrid(t.k+1,1);
YcleanGrid = fft(t.rx_clean,[],1); Yclean = YcleanGrid(t.k+1,1);
H = t.Htrue; Hfirst = t.Hhat_each(:,1); Hmean = t.Hhat_mean;
W = Y-Yclean;
T = table(t.k,freq,real(X)>0,imag(X)>0,real(X),imag(X), ...
    real(Yclean),imag(Yclean),real(W),imag(W),real(Y),imag(Y), ...
    real(H),imag(H),real(Hfirst),imag(Hfirst),real(Hmean),imag(Hmean), ...
    'VariableNames',{'bin_k','freq_hz','bit_I','bit_Q','X_real','X_imag', ...
    'Y_clean_real','Y_clean_imag','W_real','W_imag','Y_real','Y_imag', ...
    'H_true_real','H_true_imag','H_first_real','H_first_imag','H_mean_real','H_mean_imag'});
writetable(T,fullfile(outDir,'example_A_subcarriers.csv'));
samples = (0:cfg.nfft-1).';
wave = table(samples,samples/cfg.fs_hz,t.tx(:,1),t.rx_clean(:,1),t.noise(:,1),t.rx(:,1), ...
    'VariableNames',{'sample','time_s','tx','rx_clean','noise','rx'});
writetable(wave,fullfile(outDir,'example_A_waveform.csv'));
% 指定 8 MHz，而非把第 8 個有效頻點誤認為 8 MHz。
[delta,row] = min(abs(freq-8e6)); assert(delta<1e-6);
f = freq(row);
channelRow=find(t.channel.f==f,1);
R = t.channel.R(channelRow); L = t.channel.L(channelRow);
C = t.channel.C(channelRow); G = t.channel.G(channelRow);
point = struct('frequency_hz',f,'bin_zero_based',t.k(row),'matlab_index',t.k(row)+1, ...
    'R_ohm_per_m',R,'L_h_per_m',L,'G_s_per_m',G,'C_f_per_m',C, ...
    'gamma',pair(t.gamma(channelRow)),'Zc',pair(t.Zc(channelRow)), ...
    'A',pair(t.A(channelRow)),'B',pair(t.B(channelRow)), ...
    'Cmat',pair(t.Cmat(channelRow)),'D',pair(t.D(channelRow)), ...
    'X',pair(X(row)),'Htrue',pair(H(row)), ...
    'Yclean',pair(Yclean(row)),'W',pair(W(row)),'Y',pair(Y(row)), ...
    'Hfirst',pair(Hfirst(row)),'Hmean',pair(Hmean(row)), ...
    'H_length_1000m',pair(Hcases(row,2)),'H_load_100ohm',pair(Hcases(row,3)));
assert(abs(Yclean(row)-H(row)*X(row))<1e-12);
summary = struct('matlab_version',version,'scope', ...
    'Selected RLGC drives ideal circular OFDM blocks on active bins; no CP, linear-stream or measurement validation', ...
    'parameter_model',parameterModel,'parameter_source',t.channel.parameter_source, ...
    'inactive_bin_policy','Zero transfer outside excited 1-30 MHz bins; no cable model extrapolation', ...
    'config',cfg,'cases',table2struct(cases),'point_8mhz',point, ...
    'length_channel_relative_change',lengthChange,'load_channel_relative_change',loadChange, ...
    'architecture','channel-only model; OFDM and LS owned by experiment runner', ...
    'all_checks_pass',true);
fid = fopen(fullfile(outDir,'summary.json'),'w','n','UTF-8'); assert(fid>=0);
fprintf(fid,'%s',jsonencode(summary,PrettyPrint=true)); fclose(fid);
fig = figure('Name','RLGC OFDM LS comparison','NumberTitle','off', ...
    'Visible','off','Color','w','Position',[100 100 1100 780]);
tiledlayout(fig,2,2);
nexttile;
plot(freq/1e6,20*log10(abs(Hcases(:,1:3))),'LineWidth',1.2); grid on;
xlabel('Frequency (MHz)'); ylabel('Voltage gain (dB)'); title('RLGC changes the channel');
legend('500 m / 50 ohm','1000 m / 50 ohm','500 m / 100 ohm','Location','best');
nexttile;
plot(freq/1e6,20*log10(abs(H)),'b','LineWidth',1.5); hold on;
plot(freq/1e6,20*log10(abs(Hmean)),'.','Color',[0 .5 .2],'MarkerSize',3); grid on;
xlabel('Frequency (MHz)'); ylabel('Voltage gain (dB)'); title('A: RLGC truth vs mean LS'); legend('RLGC truth','Mean LS');
nexttile; plot(freq/1e6,abs(Hfirst-H),'Color',[.8 .3 .1]); hold on;
plot(freq/1e6,abs(Hmean-H),'Color',[0 .5 .2]); grid on;
xlabel('Frequency (MHz)'); ylabel('Absolute complex error'); title('A: estimation error'); legend('One symbol','32-symbol mean');
nexttile; plot(samples(1:200)/cfg.fs_hz*1e6,[t.tx(1:200,1),t.rx_clean(1:200,1)]); grid on;
xlabel('Time in circular block (us)'); ylabel('Normalized voltage'); title('A: source and cable output'); legend('Source','Cable output');
set(findall(fig,'Type','axes'),'Color','w','XColor','k','YColor','k');
set(findall(fig,'Type','text'),'Color','k');
set(findall(fig,'Type','legend'),'Color','w','TextColor','k');
exportgraphics(fig,fullfile(outDir,'rlgc_ofdm_ls.png'),'Resolution',160);
if showFigure
    set(fig,'Visible','on');
    drawnow;
else
    close(fig);
    fig = [];
end
disp(cases); disp(point);
fprintf('RLGC integration, physical-change checks and receiver replay passed.\n');
out = struct('cases',cases,'point',point,'summary',summary,'output_dir',outDir,'figure_handle',fig);
end

function [result,t] = simulate_ofdm_case(channel,experiment,snrDb)
% 本層使用通道 H 模擬收發；LS 接收器僅使用收到的 Y 與已知導頻 X。
cfg = channel.cfg;
names = fieldnames(experiment);
for i = 1:numel(names)
    cfg.(names{i}) = experiment.(names{i});
end
cfg.snr_db = snrDb;
rng(cfg.seed,'twister');
N = cfg.nfft;
f = channel.f;
Hpos = channel.Hpos;
activeRows=find(f>=cfg.fmin_hz & f<=cfg.fmax_hz);
k = round(f(activeRows)*N/cfg.fs_hz);
assert(all(abs(f(activeRows)-k*cfg.fs_hz/N)<1e-6));
idx = k+1;
neg = N-k+1;
Htrue = Hpos(activeRows);
% 實值 OFDM 的共軛對稱頻譜屬於收發系統，並非電纜物理模型。
Hgrid = complex(zeros(N,1));
Hgrid(idx)=Htrue; Hgrid(neg)=conj(Htrue);
checks = channel.checks;

%% 已知 QPSK 導頻 → IFFT → 理想循環通道 → AWGN → FFT → LS
P = ((2*randi([0,1],numel(k),cfg.nsymbols)-1) + ...
    1j*(2*randi([0,1],numel(k),cfg.nsymbols)-1))/sqrt(2);
X = complex(zeros(N,cfg.nsymbols));
X(idx,:) = P;
X(neg,:) = conj(P);
xComplex = ifft(X,[],1);
assert(max(abs(imag(xComplex(:))))<1e-12);
x = real(xComplex);

% 此乘法對應循環卷積，僅代表理想同步、無 ISI/ICI 的區塊模型。
yCleanComplex = ifft(Hgrid.*fft(x,[],1),[],1);
assert(max(abs(imag(yCleanComplex(:))))<1e-12);
yClean = real(yCleanComplex);
signalPower = mean(yClean(:).^2);
noiseVariance = signalPower*10^(-cfg.snr_db/10);
w = sqrt(noiseVariance)*randn(size(yClean));
y = yClean+w;
Y = fft(y,[],1);
HhatEach = receiver_ls(Y(idx,:),P);
HhatMean = mean(HhatEach,2);

%% 4. 用已知答案檢查估計與物理極限
Yclean = fft(yClean,[],1);
Hclean = receiver_ls(Yclean(idx,:),P);
cleanError = Hclean-Htrue;
checks.noiseless_relative_error = norm(cleanError,'fro') / ...
    (sqrt(cfg.nsymbols)*norm(Htrue));
assert(checks.noiseless_relative_error<1e-11,'Noiseless LS failed.');

nmse = @(estimate) sum(abs(estimate-Htrue).^2)/sum(abs(Htrue).^2);
metrics.first_symbol_nmse_db = 10*log10(nmse(HhatEach(:,1)));
metrics.average_nmse_db = 10*log10(nmse(HhatMean));
metrics.first_symbol_error_pct = ...
    norm(HhatEach(:,1)-Htrue)/norm(Htrue)*100;
metrics.average_error_pct = ...
    norm(HhatMean-Htrue)/norm(Htrue)*100;
metrics.measured_time_snr_db = 10*log10(signalPower/mean(w(:).^2));
% 非 DC/Nyquist FFT bin 的雜訊複數功率為 N*noiseVariance。
metrics.expected_average_nmse_db = 10*log10( ...
    numel(k)*N*noiseVariance/cfg.nsymbols/sum(abs(Htrue).^2));

result = struct('config',cfg,'checks',checks,'metrics',metrics);
t = struct('cfg',cfg,'freqHz',f(activeRows),'k',k,'f',f,'Hpos',Hpos, ...
    'Hgrid',Hgrid,'Htrue',Htrue,'Zinput_ohm',channel.Zinput_ohm,'A',channel.A, ...
    'B',channel.B,'Cmat',channel.Cmat,'D',channel.D,'gamma',channel.gamma, ...
    'Zc',channel.Zc,'pilots',P,'Xgrid',X,'tx',x,'rx_clean',yClean, ...
    'noise',w,'rx',y,'Ygrid',Y,'Hhat_each',HhatEach,'Hhat_mean',HhatMean, ...
    'channel',channel);
end

function estimate = receiver_ls(Y,X)
% 純接收器：只有已知導頻及收到的頻譜，無法讀取電纜參數或真值。
assert(isequal(size(Y),size(X)) && all(abs(X(:))>0));
estimate = Y./X;
end

function value = pair(z)
value = struct('real',real(z),'imag',imag(z));
end

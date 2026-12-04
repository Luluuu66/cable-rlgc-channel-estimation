function [result,t] = simulate_ofdm_case(channel,experiment,snrDb,noiseSeed)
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
if nargin < 4
    % Preserve the original runner's pilot/noise sequence.
    w = sqrt(noiseVariance)*randn(size(yClean));
else
    % An independent stream keeps noise stable if the pilot generator changes.
    noiseStream = RandStream('mt19937ar','Seed',noiseSeed);
    w = sqrt(noiseVariance)*randn(noiseStream,size(yClean));
    cfg.noise_seed = noiseSeed;
end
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

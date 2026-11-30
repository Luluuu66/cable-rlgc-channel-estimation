function channel = plc_channel_demo(overrides)
% PLC_CHANNEL_DEMO 只計算單段 RLGC 電纜的頻率響應與物理檢查。
% channel = plc_channel_demo(struct('length_m',1000));
% 可指定 frequency_hz；本函數不產生 OFDM、不估計 LS、不繪圖或存檔。
% 參數為教學假設，尚未接入分層電纜模型或實際線材校正。
arguments
    overrides (1,1) struct = struct()
end

%% 1. 電纜參數與要求計算的頻率
cfg.length_m = 500;
cfg.source_ohm = 50;
cfg.load_ohm = 50;
cfg.Rdc_ohm_per_m = 0.01;
cfg.Rskin_ohm_per_m = 0.03;
cfg.L_h_per_m = 0.5e-6;
cfg.C_f_per_m = 100e-12;
cfg.Gdc_s_per_m = 1e-8;
cfg.loss_tangent = 0.002;
cfg.frequency_hz = (0:2048).'*(64e6/4096);
names = fieldnames(overrides);
for i = 1:numel(names)
    assert(isfield(cfg,names{i}), 'Unknown channel setting: %s',names{i});
    cfg.(names{i}) = overrides.(names{i});
end
validateattributes(cfg.length_m,{'numeric'},{'scalar','real','finite','nonnegative'});
positiveFields = {'source_ohm','load_ohm','Rdc_ohm_per_m', ...
    'L_h_per_m','C_f_per_m','Gdc_s_per_m'};
for i = 1:numel(positiveFields)
    validateattributes(cfg.(positiveFields{i}),{'numeric'}, ...
        {'scalar','real','finite','positive'});
end
validateattributes(cfg.Rskin_ohm_per_m,{'numeric'},{'scalar','real','finite','nonnegative'});
validateattributes(cfg.loss_tangent,{'numeric'},{'scalar','real','finite','nonnegative'});
validateattributes(cfg.frequency_hz,{'numeric'},{'vector','real','finite','nonnegative','nonempty'});
f = cfg.frequency_hz(:);
assert(all(diff(f)>0),'Channel frequencies must be strictly increasing.');

%% 2. RLGC → 傳播常數與特性阻抗 → ABCD → 電壓比 H
[Hpos,Zinput_ohm,A,B,Cmat,D,gamma,Zc] = line_response(f,cfg);
assert(all(isfinite(Hpos)) && all(isfinite(Zinput_ohm)));

%% 3. 僅檢查通道物理關係
zeroCfg = cfg; zeroCfg.length_m = 0;
H0 = line_response(f,zeroCfg);
checks.zero_length_error = max(abs(H0-cfg.load_ohm/(cfg.source_ohm+cfg.load_ohm)));
assert(checks.zero_length_error<1e-12,'Zero length voltage divider failed.');

% 同一 ABCD 網路：令負載等於 Zc，應得到 exp(-gamma*l)。
HmatchedPort = 1./(A+B./Zc); % 參考點在線路輸入端，不含源阻抗
checks.matched_line_error = max(abs(HmatchedPort-exp(-gamma*cfg.length_m)));
assert(checks.matched_line_error<1e-11,'Matched line identity failed.');

% 獨立的多重反射解析式核對含源阻抗的 H。
rhoL = (cfg.load_ohm-Zc)./(cfg.load_ohm+Zc);
rhoS = (cfg.source_ohm-Zc)./(cfg.source_ohm+Zc);
p = exp(-gamma*cfg.length_m);
Href = Zc./(cfg.source_ohm+Zc).*(1+rhoL).*p./(1-rhoL.*rhoS.*p.^2);
checks.reflection_formula_error = max(abs(Hpos-Href));
assert(checks.reflection_formula_error<1e-11,'Reflection formula cross-check failed.');

% 無損線、兩端匹配：H=0.5*exp(-j*omega*sqrt(LC)*length)。
fcheck = f(f>0);
if isempty(fcheck)
    fcheck = 1e6; % 僅指定 DC 時，仍以一個正頻率檢查無損解析極限。
end
g0 = 1j*2*pi*fcheck*sqrt(cfg.L_h_per_m*cfg.C_f_per_m);
z0 = sqrt(cfg.L_h_per_m/cfg.C_f_per_m);
a0 = cosh(g0*cfg.length_m); b0 = z0*sinh(g0*cfg.length_m);
c0 = sinh(g0*cfg.length_m)/z0;
h0 = 1./(a0+b0/z0+z0*(c0+a0/z0));
checks.lossless_matched_error = max(abs(h0-0.5*exp(-g0*cfg.length_m)));
assert(checks.lossless_matched_error<1e-11,'Lossless matched line failed.');

%% 4. 回傳通道資料，由呼叫者決定怎麼使用
omega = 2*pi*f;
channel = struct('cfg',rmfield(cfg,'frequency_hz'),'f',f,'Hpos',Hpos, ...
    'Zinput_ohm',Zinput_ohm,'A',A,'B',B,'Cmat',Cmat,'D',D,'gamma',gamma,'Zc',Zc, ...
    'R',cfg.Rdc_ohm_per_m+cfg.Rskin_ohm_per_m*sqrt(f/1e6), ...
    'L',cfg.L_h_per_m+zeros(size(f)), ...
    'G',cfg.Gdc_s_per_m+omega*cfg.C_f_per_m*cfg.loss_tangent, ...
    'C',cfg.C_f_per_m+zeros(size(f)),'checks',checks, ...
    'parameter_source','teaching_rlgc');
% 每公尺參數與端點阻抗分開命名，避免把模型計算當成實測。
channel.zSeries_ohm_per_m = channel.R+1j*omega.*channel.L;
channel.yShunt_s_per_m = channel.G+1j*omega.*channel.C;
end

function [H,Zinput_ohm,A,B,Cmat,D,gamma,Zc] = line_response(f,cfg)
% Zinput_ohm is calculated from this model and load, not measured.
% zSeries: ohm/m; yShunt: S/m; Zinput_ohm and Zc: ohm.
% ABCD convention: [Vin; Iin]=[A B; C D]*[Vload; Iload], Iload flows into load.
omega = 2*pi*f;
R = cfg.Rdc_ohm_per_m + cfg.Rskin_ohm_per_m*sqrt(f/1e6);
G = cfg.Gdc_s_per_m + omega*cfg.C_f_per_m*cfg.loss_tangent;
zSeries = R+1j*omega*cfg.L_h_per_m;
yShunt = G+1j*omega*cfg.C_f_per_m;
gamma = sqrt(zSeries.*yShunt);
Zc = zSeries./gamma;
A = cosh(gamma*cfg.length_m);
B = Zc.*sinh(gamma*cfg.length_m);
Cmat = sinh(gamma*cfg.length_m)./Zc;
D = A;
H = 1./(A+B/cfg.load_ohm+cfg.source_ohm*(Cmat+D/cfg.load_ohm));
Zinput_ohm = (A*cfg.load_ohm+B)./(Cmat*cfg.load_ohm+D);
end

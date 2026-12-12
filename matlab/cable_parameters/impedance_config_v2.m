function cfg = impedance_config_v2
% IMPEDANCE_CONFIG_V2 Healthy E_ref-L v2 with a fixed 1857-point OFDM grid.
cfg = impedance_config;
cfg.rho_al = 2.70e-8;
cfg.rho_cu = 1.72e-8;
cfg.epsr_xlpe = 2.25 - 1i*0.001;
% Mugala et al. (2004), eq. (4), table 2, Cable 1, gold electrode.
% Rows: inner (con), outer (ins).
% Columns: alpha1, tau1 (s), A1, alpha2, tau2 (s), A2, epsInf, sigmaDC (S/m).
cfg.mugala = [0.5, 300e-9, 105, 0.3, 0.68e-9, 50, 4, 0.15e-3; ...
              0.3, 100e-9, 95, 0.5, 4e-9, 90, 2, 2.7e-3];
end

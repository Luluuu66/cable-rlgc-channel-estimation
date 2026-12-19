function cfg = impedance_config
% IMPEDANCE_CONFIG Idealized five-layer E_ref-L v1; all quantities in SI.
cfg.mu = 4*pi*1e-7;
cfg.eps0 = 8.8541878128e-12;
cfg.r = [4.6736,4.8260,10.4140,11.0490,11.1760]*1e-3;
cfg.rho_al = 2.82e-8;
cfg.rho_cu = 1.68e-8;
cfg.sigma_semi = 100;
cfg.epsr_semi = 1000;
cfg.epsr_xlpe = 2.26-1i*0.001; % For shunt admittance, not used in z here.
cfg.frequency_hz = (64:1920).'*(64e6/4096);
cfg.rtol = 1e-6;
cfg.atol = 1e-10; % ohm/m
cfg.cross_rtol = 1e-4;
cfg.max_refinements = 10;
end

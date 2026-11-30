function [y,info] = solve_admittance(f,cfg)
% SOLVE_ADMITTANCE Shunt admittance per metre, exp(+j*omega*t).
% Complex XLPE permittivity includes loss; do not add it again as sigma.
validateattributes(f,{'numeric'},{'vector','real','finite','positive'});
validateattributes(cfg.r,{'numeric'},{'vector','numel',5,'real','finite','positive'});
assert(all(diff(cfg.r)>0),'Layer radii must be strictly increasing.');
validateattributes(cfg.eps0,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(cfg.sigma_semi,{'numeric'},{'scalar','real','finite','nonnegative'});
validateattributes(cfg.epsr_semi,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(cfg.epsr_xlpe,{'numeric'},{'scalar','finite'});
assert(real(cfg.epsr_xlpe)>0 && imag(cfg.epsr_xlpe)<=0, ...
    'Use passive permittivity eps_real - 1i*eps_loss.');
f=f(:); omega=2*pi*f; r=cfg.r(:).';
kSemi=semiconductor_kappa(omega,cfg);
kXlpe=1i*omega*cfg.eps0*cfg.epsr_xlpe;
kappa=[kSemi(:,1),kXlpe,kSemi(:,2)];
radialImpedance=log(r(2:4)./r(1:3))./(2*pi*kappa);
y=1./sum(radialImpedance,2);
info=struct('G_s_per_m',real(y),'C_f_per_m',imag(y)./omega, ...
    'layer_radial_impedance_ohm_m',radialImpedance, ...
    'layer_names',{{'inner_semiconductor','xlpe','outer_semiconductor'}}, ...
    'admittance_units','S/m','phasor_convention','exp(+j*omega*t)');
assert(all(isfinite(y)) && all(real(y)>=0) && all(imag(y)>0), ...
    'Nonfinite or nonpassive shunt result.');
end

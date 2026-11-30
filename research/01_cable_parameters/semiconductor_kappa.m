function kappa = semiconductor_kappa(omega,cfg)
% Columns are consistently inner (con) and outer (ins), in S/m.
omega=omega(:);
if isfield(cfg,'mugala')
    % Columns: alpha1, tau1 [s], A1, alpha2, tau2 [s], A2, epsInf, sigmaDC [S/m].
    fit=cfg.mugala;
    permittivity=fit(:,7).' ...
        +fit(:,3).'./(1+(1i*omega.*fit(:,2).').^(1-fit(:,1).')) ...
        +fit(:,6).'./(1+(1i*omega.*fit(:,5).').^(1-fit(:,4).'));
    % Equivalent to j*omega*eps0*eps_r_complex, including DC loss once.
    kappa=fit(:,8).'+1i*omega*cfg.eps0.*permittivity;
else
    common=cfg.sigma_semi+1i*omega*cfg.eps0*cfg.epsr_semi;
    kappa=[common,common];
end
end

function channel = layered_channel_model(parameters,lengthM,loadOhm)
% LAYERED_CHANNEL_MODEL One passive load or one complex load per frequency.
arguments
    parameters
    lengthM (1,1) double {mustBeReal,mustBeFinite,mustBeNonnegative}
    loadOhm {mustBeNumeric,mustBeFinite,mustBeVector}
end
f=parameters.frequency_hz(:); omega=2*pi*f;
assert(isscalar(loadOhm) || numel(loadOhm)==numel(f), ...
    'channel:LoadSize','Provide a scalar or one load per frequency.');
loadOhm=loadOhm(:);
assert(all(real(loadOhm)>0),'channel:LoadResistance','Load resistance must be positive.');
assert(all(isfinite(f)) && all(f>0) && all(diff(f)>0));
R=parameters.R_ohm_per_m; L=parameters.L_h_per_m;
G=parameters.G_s_per_m; C=parameters.C_f_per_m;
R=R(:); L=L(:); G=G(:); C=C(:);
values=[R,L,G,C];
assert(isreal(values) && size(values,1)==numel(f),'channel:RLGCSize','Expected one real RLGC row per frequency.');
assert(all(isfinite(values(:))) && all(R>=0) && all(G>=0) && all(L>0) && all(C>0), ...
    'RLGC must be finite, with nonnegative R,G and positive L,C.');
z=R+1i*omega.*L; y=G+1i*omega.*C;
gamma=sqrt(z.*y); Zc=z./gamma;
A=cosh(gamma*lengthM); B=Zc.*sinh(gamma*lengthM);
Cmat=sinh(gamma*lengthM)./Zc; D=A;
sourceOhm=50;
H=1./(A+B./loadOhm+sourceOhm*(Cmat+D./loadOhm));
Zinput=(A.*loadOhm+B)./(Cmat.*loadOhm+D);
prop=exp(-gamma*lengthM);
rhoL=(loadOhm-Zc)./(loadOhm+Zc);
rhoS=(sourceOhm-Zc)./(sourceOhm+Zc);
reference=Zc./(sourceOhm+Zc).*(1+rhoL).*prop./(1-rhoL.*rhoS.*prop.^2);
checks=struct('matched_line_error',max(abs(1./(A+B./Zc)-prop)), ...
    'reflection_formula_error',max(abs(H-reference)), ...
    'abcd_determinant_error',max(abs(A.*D-B.*Cmat-1)));
assert(all(isfinite(H)) && all(isfinite(Zinput)));
assert(checks.matched_line_error<1e-11 && checks.reflection_formula_error<1e-11);
assert(checks.abcd_determinant_error<1e-8,'ABCD reciprocity failed.');
cfg=struct('length_m',lengthM,'source_ohm',sourceOhm,'load_ohm',loadOhm);
source='E_ref_L_v1_layered_bessel_and_radial_admittance';
if istable(parameters) && isfield(parameters.Properties.UserData,'parameter_source')
    source=parameters.Properties.UserData.parameter_source;
end
channel=struct('cfg',cfg,'f',f,'Hpos',H,'Zinput_ohm',Zinput, ...
    'A',A,'B',B,'Cmat',Cmat,'D',D,'gamma',gamma,'Zc',Zc, ...
    'R',R,'L',L,'G',G,'C',C,'checks',checks, ...
    'zSeries_ohm_per_m',z,'yShunt_s_per_m',y, ...
    'parameter_source',source);
end

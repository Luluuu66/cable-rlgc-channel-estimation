function [zComponents,info] = solve_impedance(frequencyHz,cfg,method,refinement,startScale)
% SOLVE_IMPEDANCE Independent radial RK4 / scaled cylindrical Bessel routes.
% zComponents columns: [zInner, zOuter, zSeries], all in ohm/m.
% These are per-unit-length terms, not terminal input impedance (ohm).
% Phasors use exp(+j*w*t). No external neutral or earth-return current.
if nargin<4, refinement=0; end
if nargin<5, startScale=1; end
frequencyHz=frequencyHz(:);
assert(all(isfinite(frequencyHz) & frequencyHz>0));
r=cfg.r; assert(all(diff(r)>=0) && r(1)>0);
w=2*pi*frequencyHz;
kapAl=ones(size(w))/cfg.rho_al;
kapCu=ones(size(w))/cfg.rho_cu;
kapSemi=semiconductor_kappa(w,cfg);
zGap=1i*w*cfg.mu/(2*pi)*log(r(3)/r(2));
info=struct;
switch lower(method)
    case 'rk4'
        limits=[32,0.1]; % Minimum per layer and maximum h*abs(k).
        if isfield(cfg,'rk4_step_limits'), limits=cfg.rk4_step_limits; end
        % Independent regular-center series; no Bessel calls in this branch.
        coreK=sqrt(1i*w*cfg.mu.*kapAl);
        rStart=startScale*1e-6*min(r(1),1/max(abs(coreK)));
        u=pi*kapAl*rStart^2.*(1-coreK.^2*rStart^2/8);
        [u,n1]=integrate_ratio(u,rStart,r(1),kapAl,w,cfg.mu, ...
            false,refinement,limits);
        [zInner,n2]=integrate_ratio(1./u,r(1),r(2),kapSemi(:,1),w,cfg.mu, ...
            true,refinement,limits);
        [u,n3]=integrate_ratio(complex(zeros(size(w))),r(5),r(4), ...
            kapCu,w,cfg.mu,false,refinement,limits);
        % Switch to q after the metallic screen. In the semi layer u can
        % change rapidly even when |k| is small; q is well conditioned here.
        [qout,n4]=integrate_ratio(1./u,r(4),r(3),kapSemi(:,2),w,cfg.mu, ...
            true,refinement,limits);
        zOuter=-qout;
        info.steps=[n1,n2,n3,n4];
        info.start_radius_m=rStart;
    case 'bessel'
        coreK=sqrt(1i*w*cfg.mu.*kapAl);
        zInner=coreK./(2*pi*r(1)*kapAl).* ...
            (besseli(0,coreK*r(1),1)./besseli(1,coreK*r(1),1));
        zOuter=complex(zeros(size(w)));
        residual=zeros(numel(w),1);
        for ii=1:numel(w)
            % General cylindrical field solution: E=A*I0+B*K0,
            % J=2*pi*r*kappa/k * (A*I1-B*K1).
            [state,e1]=propagate([zInner(ii);1],r(1),r(2), ...
                kapSemi(ii,1),w(ii),cfg.mu);
            zInner(ii)=state(1)/state(2);
            % H_phi(r5)=0 -> J(r5)=0; E normalization is arbitrary.
            [state,e2]=propagate([1;0],r(5),r(4), ...
                kapCu(ii),w(ii),cfg.mu);
            state=state/max(abs(state));
            [state,e3]=propagate(state,r(4),r(3), ...
                kapSemi(ii,2),w(ii),cfg.mu);
            zOuter(ii)=-state(1)/state(2);
            residual(ii)=max([e1,e2,e3]);
        end
        info.max_boundary_solve_residual=max(residual);
    otherwise
        error('impedance:method','Method must be rk4 or bessel.');
end
zSeries=zInner+zOuter+zGap;
zComponents=[zInner,zOuter,zSeries];
info.column_names={'zInner','zOuter','zSeries'};
info.units='ohm/m';
assert(all(isfinite(zComponents(:))),'impedance:nonfinite', ...
    'Nonfinite impedance: inspect stability/poles.');
end

function [value,nSteps]=integrate_ratio(value,ra,rb,kap,w,mu,isQ,level,limits)
d=abs(rb-ra);
if d==0, nSteps=0; return; end
wave=sqrt(1i*w*mu.*kap);
if isequal(limits,[32,0.1])
    maxStep=min(d/32,1/(10*max(abs(wave))));
    nSteps=ceil(d/maxStep)*2^level;
else
    nSteps=max(limits(1),ceil(d*max(abs(wave))/limits(2)))*2^level;
end
step=(rb-ra)/nSteps;
for jj=1:nSteps
    rr=ra+(jj-1)*step;
    a=ratio_rhs(rr,value,kap,w,mu,isQ);
    b=ratio_rhs(rr+step/2,value+step*a/2,kap,w,mu,isQ);
    c=ratio_rhs(rr+step/2,value+step*b/2,kap,w,mu,isQ);
    d4=ratio_rhs(rr+step,value+step*c,kap,w,mu,isQ);
    value=value+step*(a+2*b+2*c+d4)/6;
end
end

function dydr=ratio_rhs(rr,y,kap,w,mu,isQ)
if isQ
    dydr=1i*w*mu/(2*pi*rr)-2*pi*rr*kap.*y.^2;
else
    dydr=2*pi*rr*kap-1i*w*mu.*y.^2/(2*pi*rr);
end
end

function [state,residual]=propagate(initial,ra,rb,kap,w,mu)
if ra==rb, state=initial; residual=0; return; end
wave=sqrt(1i*w*mu*kap);
lo=min(ra,rb); hi=max(ra,rb);
matA=field_basis(ra,lo,hi,wave,kap);
matB=field_basis(rb,lo,hi,wave,kap);
coeff=matA\initial;
residual=norm(matA*coeff-initial)/max(norm(initial),realmin);
state=matB*coeff;
end

function mat=field_basis(rr,lo,hi,wave,kap)
% Constant column scaling over this layer, not an r-dependent field change.
% I_scaled=I*exp(-abs(real(x))); K_scaled=K*exp(x).
x=wave*rr;
fi=exp(abs(real(x))-real(wave*hi));
fk=exp(-wave*(rr-lo));
i0=besseli(0,x,1)*fi; i1=besseli(1,x,1)*fi;
k0=besselk(0,x,1)*fk; k1=besselk(1,x,1)*fk;
mat=[i0,k0;2*pi*rr*kap/wave*[i1,-k1]];
end

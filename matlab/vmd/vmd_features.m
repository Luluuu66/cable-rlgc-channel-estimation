function [features,diagnostics] = vmd_features(magnitudeDb,options)
% VMD_FEATURES Compute sorted modal ranges and centers for one CFR in dB.
arguments
    magnitudeDb (:,1) double {mustBeReal,mustBeFinite}
    options cell
end
[u,residual,info]=vmd(magnitudeDb,options{:});
[centers,order]=sort(reshape(info.CentralFrequencies,1,[]));
features=[max(u(:,order))-min(u(:,order)),centers];
scale=max(norm(magnitudeDb),eps);
diagnostics=[info.ExitFlag,info.NumIterations,norm(residual)/scale];
assert(all(isfinite([features,diagnostics])) && ...
    norm(magnitudeDb-sum(u,2)-residual)<=1e-10*scale,'vmd:InvalidRecord', ...
    'Nonfinite features or inconsistent VMD reconstruction.');
end

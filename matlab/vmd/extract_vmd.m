function extract_vmd()
% Per-record features only. No labels or split-dependent transforms.
root = fileparts(mfilename('fullpath'));
dataDir = fullfile(root,'..','..','datasets','healthy','v2_600_32sym');
obs = load(fullfile(dataDir,'observations.mat'),'H_est_db','sample_id');
out = fullfile(root,'..','..','datasets','processed');
if ~isfolder(out), mkdir(out); end
settings = struct('NumIMFs',4,'PenaltyFactor',1000,'InitializeMethod','grid',...
    'LMUpdateRate',0.0001,'AbsoluteTolerance',5e-6,'RelativeTolerance',5e-3,...
    'MaxIterations',2000);
opts = namedargs2cell(settings);
n = numel(obs.sample_id);
features = zeros(n,8);
diagnostics = zeros(n,3);
for k = 1:n
    x = obs.H_est_db(:,k);
    [u,r,info] = vmd(x,opts{:});
    [freq,idx] = sort(info.CentralFrequencies(:)');
    features(k,:) = [max(u(:,idx))-min(u(:,idx)),freq];
    diagnostics(k,:) = [info.ExitFlag,info.NumIterations,norm(r)/norm(x)];
    assert(norm(x-sum(u,2)-r) <= 1e-10*norm(x) && all(isfinite(features(k,:))));
end
fprintf('Converged %d/%d, median iterations %.1f\n',nnz(diagnostics(:,1)==1),n,median(diagnostics(:,2)));
save(fullfile(out,'vmd.mat'),'obs','features','diagnostics','settings','-v7');
end

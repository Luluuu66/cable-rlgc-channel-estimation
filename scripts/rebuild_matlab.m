function rebuild_matlab(stage)
% Run in dependency order. A stage can be resumed without replacing a data set.
if nargin==0, stage="all"; end
stage=string(validatestring(stage,{'all','physics','data','snr','checks'}));
repo=fileparts(fileparts(mfilename('fullpath')));
old=path; restore=onCleanup(@() path(old));
addpath(genpath(fullfile(repo,'matlab')));
out=fullfile(repo,'results','matlab');
healthy=fullfile(repo,'datasets','healthy');
if ~isfolder(healthy), mkdir(healthy); end
if ~isfolder(out), mkdir(out); end
if any(stage==["all","physics"])
    run_channel_model();
    run_rlgc_ofdm_ls("",false,"teaching");
    run_impedance_comparison();
    run_admittance_calculation();
    run_health_baseline_comparison();
    run_rlgc_ofdm_ls("",false,"layered");
    run_rlgc_ofdm_ls("",false,"layered_v2");
end
if any(stage==["all","data"])
    original=fullfile(healthy,'v2_600_32sym');
    if isfolder(original)
        replay=tempname(out);
        fprintf('Independent replay: %s\n',replay);
        run_healthy_v2_regression_600(replay);
        for file=["observations.mat","labels.mat"]
            assert(isequaln(load(fullfile(original,file)),load(fullfile(replay,file))), ...
                'Replay differs from frozen %s. Leaving original unchanged.',file);
        end
        for file=["samples.csv","split.json"]
            assert(isequal(fileread(fullfile(original,file)),fileread(fullfile(replay,file))), ...
                'Replay differs from frozen %s. Leaving original unchanged.',file);
        end
        fprintf('Independent replay matches frozen data.\n');
    else
        run_healthy_v2_regression_600();
    end
    extract_vmd();
end
if any(stage==["all","snr"])
    generate_snr();
end
if any(stage==["all","checks"])
    run_healthy_v2_regression_batch("",8);
    run_healthy_v2_regression_batch("",32);
    run_case_a_vmd;
    run_v2_method_comparison();
    run_rk4_accuracy_timing();
end
end

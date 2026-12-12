function results = run_rk4_accuracy_timing
% Compare Bessel and reduced-step RK4 under the same error target and workload.
root=fileparts(mfilename('fullpath'));
outDir=fullfile(root,'..','..','results','matlab','cable_parameters','health_v1_v2');
stepCaps=[0.20,0.35,0.50,0.70,0.85,1.0,1.2,1.4,1.6,Inf];
tol=1e-5; % Relative error 0.001 percent.
base=impedance_config;
grids={base.frequency_hz,(1e6:625:30e6).'};
configs={base,impedance_config_v2};
results=cell(2,2);
allTrials=table();
for model=1:2
    for grid=1:2
        f=grids{grid}; cfg=configs{model};
        reference=solve_impedance(f,cfg,'bessel');
        n=numel(stepCaps);
        errors=NaN(n,3); steps=NaN(n,4); finite=false(n,1);
        pass=false(n,1); rk4Seconds=NaN(n,1);
        for j=1:n
            cfg.rk4_step_limits=[16,stepCaps(j)];
            try
                [z,info]=solve_impedance(f,cfg,'rk4');
            catch problem
                if strcmp(problem.identifier,'impedance:nonfinite'), continue; end
                rethrow(problem);
            end
            finite(j)=true; steps(j,:)=info.steps;
            errors(j,:)=[max(abs(real(z(:,3)-reference(:,3)))./abs(real(reference(:,3)))), ...
                max(abs(imag(z(:,3)-reference(:,3)))./abs(imag(reference(:,3)))), ...
                max(abs(z-reference)./abs(reference),[],'all')];
            pass(j)=all(errors(j,:)<tol);
        end
        assert(any(pass),'No reduced-step RK4 configuration met the accuracy criteria.');
        % Time the qualifying geometry with the fewest integration steps.
        qualified=find(pass);
        [~,least]=min(sum(steps(qualified,:),2));
        selected=qualified(least);
        cfg.rk4_step_limits=[16,stepCaps(selected)];
        elapsed=zeros(5,2);
        for trial=1:5
            if mod(trial,2)==1
                timer=tic; solve_impedance(f,cfg,'bessel'); elapsed(trial,1)=toc(timer);
                timer=tic; solve_impedance(f,cfg,'rk4'); elapsed(trial,2)=toc(timer);
            else
                timer=tic; solve_impedance(f,cfg,'rk4'); elapsed(trial,2)=toc(timer);
                timer=tic; solve_impedance(f,cfg,'bessel'); elapsed(trial,1)=toc(timer);
            end
        end
        timing=median(elapsed,1);
        rk4Seconds(selected)=timing(2);
        trials=table(repmat(model,n,1),repmat(numel(f),n,1),stepCaps.', ...
            finite,steps,100*errors(:,1),100*errors(:,2),100*errors(:,3),pass,rk4Seconds, ...
            'VariableNames',{'reference_version','frequency_count','max_h_abs_k','finite', ...
            'layer_steps','max_R_error_pct','max_L_error_pct','max_component_error_pct', ...
            'pass','selected_rk4_median_seconds'});
        if isempty(allTrials), allTrials=trials; else, allTrials=[allTrials;trials]; end
        results{model,grid}=struct('reference_version',model,'frequency_count',numel(f), ...
            'R_L_complex_tolerance_pct',100*tol,'selected_max_h_abs_k',stepCaps(selected), ...
            'steps_core_innersem_screen_outersem',steps(selected,:), ...
            'max_R_L_complex_error_pct',100*errors(selected,:), ...
            'fixed_16_steps_per_layer_finite',finite(end), ...
            'fixed_16_steps_per_layer_pass',pass(end), ...
            'bessel_median_seconds',timing(1),'rk4_median_seconds',timing(2), ...
            'bessel_over_rk4_time_ratio',timing(1)/timing(2),'repetitions_seconds',elapsed);
        disp(results{model,grid});
    end
end
writetable(allTrials,fullfile(outDir,'rk4_accuracy_timing_trials.csv'));
summary=struct('matlab_version',version,'computer',computer,'results',{results});
fid=fopen(fullfile(outDir,'rk4_accuracy_timing.json'),'w','n','UTF-8'); assert(fid>=0);
cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(summary,PrettyPrint=true));
end

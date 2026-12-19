function repair_vmd
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'matlab','vmd'));
out=fullfile(root,'results','14_fair_comparison');
src=fullfile(root,'datasets','healthy','v2_3600_32sym');
ref=load(fullfile(root,'datasets','processed','vmd.mat'),'settings');
fid= fopen(fullfile(out,'vmd_recovery.csv'),'w');
cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'group,snr,row,initialization,cap,status,iterations\n');
for group=["vmd" "blind"]
    for snr=0:5:30
        name=sprintf('%s_%02d.mat',group,snr);
        d=load(fullfile(out,name),'diagV','v');
        failed=find(d.diagV(:,1)~=1);
        if isempty(failed), continue; end
        if group=="vmd", h=load(fullfile(src,sprintf('data_%02d.mat',snr)),'H');
        else, h=load(fullfile(out,name),'H'); end
        settings=ref.settings;
        for attempt=1:3
            limits=[4000 8000 8000]; limit=limits(attempt);
            if attempt==3, settings.InitializeMethod='peaks'; end
            settings.MaxIterations=limit;
            opts=namedargs2cell(settings);
            for i=failed(:)'
                if d.diagV(i,1)==1, continue; end
                rng(42,'twister');
                [d.v(i,:),d.diagV(i,:)]=vmd_features(20*log10(max(abs(h.H(:,i)),1e-12)),opts);
                fprintf(fid,'%s,%d,%d,%s,%d,%d,%d\n',group,snr,i,settings.InitializeMethod,limit,d.diagV(i,1:2));
                fprintf('%s %d dB sample %d status %d iterations %d\n',group,snr,i,d.diagV(i,1:2));
            end
            if all(d.diagV(:,1)==1), break; end
        end
        assert(all(d.diagV(:,1)==1),'VMD did not converge');
        save(fullfile(out,['fixed_',name]),'-struct','d','-v7');
    end
end
clear cleanup
fid=fopen(fullfile(out,'vmd_ok.txt'),'w');
fprintf(fid,'All convergence checks passed.'); fclose(fid);
end

classdef layeredChannelTest < matlab.unittest.TestCase
    % Analytic limiting cases, independent of the saved training data.
    methods (TestClassSetup)
        function loadPaths(testCase)
            root=fileparts(fileparts(mfilename('fullpath')));
            testCase.applyFixture(matlab.unittest.fixtures.PathFixture( ...
                fullfile(root,'matlab'),IncludingSubfolders=true));
        end
    end

    methods (Test)
        function zeroLengthIsVoltageDivider(testCase)
            p=testLine();
            z=[25-20i,50,80+12i];
            a=layered_channel_model(p,0,z);
            testCase.verifyEqual(a.Zinput_ohm,z.',AbsTol=1e-12);
            testCase.verifyEqual(a.Hpos,z.'./(50+z.'),AbsTol=1e-12);
        end

        function matchedDispersiveLoad(testCase)
            p=testLine();
            omega=2*pi*p.frequency_hz;
            z=p.R_ohm_per_m+1i*omega.*p.L_h_per_m;
            y=p.G_s_per_m+1i*omega.*p.C_f_per_m;
            load=sqrt(z./y);
            a=layered_channel_model(p,700,load);
            testCase.verifyEqual(a.Zinput_ohm,load,AbsTol=1e-10);
            expected=load./(50+load).*exp(-700*sqrt(z.*y));
            testCase.verifyEqual(a.Hpos,expected,AbsTol=1e-12);
        end

        function invalidLoadCount(testCase)
            testCase.verifyError(@() layered_channel_model(testLine(),500,[25,40]), ...
                'channel:LoadSize');
        end

        function rejectActiveLoad(testCase)
            testCase.verifyError(@() layered_channel_model(testLine(),500,-1+10i), ...
                'channel:LoadResistance');
        end

        function sourceMetadata(testCase)
            p=testLine();
            p.Properties.UserData.parameter_source='test sweep';
            a=layered_channel_model(p,500,50);
            testCase.verifyEqual(a.parameter_source,'test sweep');
        end

        function noiselessPilots(testCase)
            original=rng;
            testCase.addTeardown(@() rng(original));
            a=layered_channel_model(testLine(),500,50);
            cfg=struct('fs_hz',64e6,'nfft',64,'fmin_hz',1e6, ...
                'fmax_hz',3e6,'seed',42,'nsymbols',8);
            [~,t]=simulate_ofdm_case(a,cfg,Inf,42);
            testCase.verifyEqual(t.Hhat_mean,a.Hpos,AbsTol=1e-12);
        end

        function independentRadialSolutions(testCase)
            cfg=impedance_config_v2;
            f=[1e6;10e6;30e6];
            ref=solve_impedance(f,cfg,'bessel');
            actual=solve_impedance(f,cfg,'rk4',1);
            testCase.verifyEqual(actual,ref,AbsTol=1e-9);
        end
    end
end

function p=testLine()
% Synthetic dispersive line sampled exactly on the 1 MHz test FFT grid.
p=table([1;2;3]*1e6,[0.02;0.03;0.04],repmat(250e-9,3,1), ...
    [1;2;3]*1e-6,repmat(100e-12,3,1),'VariableNames', ...
    {'frequency_hz','R_ohm_per_m','L_h_per_m','G_s_per_m','C_f_per_m'});
end

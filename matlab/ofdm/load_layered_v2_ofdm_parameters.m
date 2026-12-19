function [parameters,sourceFile] = load_layered_v2_ofdm_parameters(activeFreqHz)
% LOAD_LAYERED_V2_OFDM_PARAMETERS Select exact FFT-grid rows of the healthy v2 sweep.
root = fileparts(mfilename('fullpath'));
sourceFile = fullfile(root,'..','..','results','matlab','cable_parameters','health_v1_v2','v2_rlgc.csv');
sweep = readtable(sourceFile);
assert(iscolumn(activeFreqHz) && all(diff(activeFreqHz)>0));
assert(all(diff(sweep.frequency_hz)>0),'The v2 sweep grid must be strictly increasing.');
[onGrid,rows] = ismember(activeFreqHz,sweep.frequency_hz);
assert(all(onGrid),'The v2 sweep must include every requested OFDM subcarrier.');
parameters = sweep(rows,:);
parameters.Properties.UserData.parameter_source = 'E_ref_L_v2_layered_bessel_and_radial_admittance';
assert(isequal(parameters.frequency_hz,activeFreqHz),'Layered v2 frequency mismatch.');
end

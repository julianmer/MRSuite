function out = mrsuite_glcm(data, model, basis)
% MRSUITE_GLCM  Osprey_gLCM on one spectrum, its parameters as a plain struct.
%
%   out = mrsuite_glcm(data, model, basis)
%
% data is an Osprey struct, model the path of a model procedure JSON, basis a basis set
% container. Osprey_gLCM returns its fit object, a MATLAB class neither runtime hands back
% to Python, so what MRSuite reads comes off it here: the basis function names and which
% the last step included, the final parameters and raw CRLBs, the scale Osprey_gLCM
% divided the data by, the number of steps, the information criteria, the mean squared
% residual and the time.
%
% Part of MRSuite's own MATLAB code for Osprey's gLCM (mrsuite.bridges.osprey_glcm).
    g = Osprey_gLCM(data, model, 0, 0, 1, 0, 0, basis);
    m = g{1};
    last = m.Model{end};
    out = struct('names', {m.BasisSets.names}, 'include', m.BasisSets.includeInFit(end, :), ...
                 'parsOut', last.parsOut, 'rawCRLB', last.rawCRLB, 'scale', m.scale, ...
                 'steps', numel(m.Model), 'AIC', last.AIC, 'BIC', last.BIC, ...
                 'residual', last.fitQAnumber, 'time', last.time);
end

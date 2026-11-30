function mustBeText(value)
% MUSTBETEXT  Octave stand-in for MATLAB's mustBeText validator.
%
% Part of MRSuite's Octave compatibility shims: Osprey's gLCM plotting helpers declare
% their metabolite names with it.
    if ~(ischar(value) || iscellstr(value))
        error('mustBeText: value must be text');
    end
end

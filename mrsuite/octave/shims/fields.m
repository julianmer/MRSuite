function names = fields(varargin)
% FIELDS  Octave stand-in for MATLAB's fields, the older name of fieldnames.
%
% Part of MRSuite's Octave compatibility shims: Osprey's gLCM reads a struct's field
% names with it.
    names = fieldnames(varargin{:});
end

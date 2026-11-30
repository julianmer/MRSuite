function parts = split(str, delimiter)
% SPLIT  Octave stand-in for MATLAB's split, for text and one delimiter.
%
%   parts = split(str, delimiter)
%
% MATLAB returns a string array, which code indexes with braces as it does a cell; this
% returns the pieces as a column cellstr, which the same braces index. Whitespace is the
% delimiter when none is given, as in MATLAB.
%
% Part of MRSuite's Octave compatibility shims: Osprey's gLCM reads "Step 1" references
% in its model procedures with it.
    if nargin < 2
        parts = strsplit(strtrim(char(str)));
    else
        parts = strsplit(char(str), char(delimiter));
    end
    parts = parts(:);
end

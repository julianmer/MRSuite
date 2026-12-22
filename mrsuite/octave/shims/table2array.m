function A = table2array(T)
% TABLE2ARRAY  Octave stand-in for MATLAB's table2array, on MRSuite's table stand-in.
%
%   A = table2array(T)
%
% As MATLAB's: T's variables side by side as one array, which they must be able to form.
%
% Part of MRSuite's Octave compatibility shims: Osprey's toolbox check reads the add-ons'
% Enabled column with it.

    A = cell2mat(table2cell(T));
end

function C = table2cell(T)
% TABLE2CELL  Octave stand-in for MATLAB's table2cell, on MRSuite's table stand-in.
%
%   C = table2cell(T)
%
% As MATLAB's: a cell array as tall as T, a column per variable, a number in a cell of its
% own and text as it is.
%
% Part of MRSuite's Octave compatibility shims: Osprey's toolbox check lists the installed
% add-ons with it.

    names = T.Properties.VariableNames;
    C = cell(height(T), numel(names));
    for j = 1:numel(names)
        column = T.(names{j});
        if iscell(column), C(:, j) = column(:); else, C(:, j) = num2cell(column(:)); end
    end
end

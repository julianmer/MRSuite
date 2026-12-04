function T = array2table(A, varargin)
% ARRAY2TABLE  Octave stand-in for MATLAB's array2table, on MRSuite's table stand-in.
%
%   T = array2table(A)
%   T = array2table(A, 'VariableNames', names)
%
% As MATLAB's: column j of A becomes a variable of T, and as many names as columns are
% asked for. Variables are named Var1, Var2, ... unless named; MATLAB names them after
% A's own name where it has one (A1, A2, ...), which only display shows.
%
% Part of MRSuite's Octave compatibility shims: Osprey's gLCM tabulates its CRLBs with it
% after every model, inside a try, and a function Octave does not have costs a tenth of
% a second each time it is missed (Octave writes its "not implemented" note with makeinfo).

    k = find(cellfun(@(a) ischar(a) && strcmp(a, 'VariableNames'), varargin), 1);
    if ~isempty(k) && numel(cellstr(varargin{k + 1})) ~= size(A, 2)
        error('array2table: %d variable names for %d columns', ...
              numel(cellstr(varargin{k + 1})), size(A, 2));
    end
    cols = num2cell(A, 1);
    T = table(cols{:}, varargin{:});
end

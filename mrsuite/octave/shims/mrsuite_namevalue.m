function given = mrsuite_namevalue(pairs, names, func)
% MRSUITE_NAMEVALUE  The name-value pairs of a call, as a struct of the declared names.
%
%   given = mrsuite_namevalue(pairs, names, func)
%
% pairs is the cell of the call's remaining inputs, names the options a MATLAB arguments
% block declares, func the function's name for the errors. Names match as MATLAB matches
% them (mrsuite_isname) and come back spelled as declared; a name without a value, an
% ambiguous one, or one the block does not declare is an error, as in MATLAB.
%
% Part of MRSuite's Octave compatibility shims, for mrsuite.octave.arguments.
    given = struct();
    if mod(numel(pairs), 2) ~= 0
        error('%s: a name-value argument is missing its value', func);
    end
    for k = 1:2:numel(pairs)
        hit = mrsuite_isname(pairs{k}, names);
        if hit == 0
            if ischar(pairs{k})
                error('%s: ''%s'' is not a name-value argument it takes', func, pairs{k});
            end
            error('%s: expected the name of a name-value argument', func);
        elseif hit < 0
            error('%s: ''%s'' names more than one of its name-value arguments', func, pairs{k});
        end
        given.(names{hit}) = pairs{k + 1};
    end
end

function hit = mrsuite_isname(value, names)
% MRSUITE_ISNAME  Which name-value option of a MATLAB arguments block a call's input names.
%
%   hit = mrsuite_isname(value, names)
%
% The index into names of the option the text names, 0 when it names none, -1 when it is
% ambiguous. As MATLAB matches them: case-insensitively, and by an unambiguous leading
% part of the name (FID-A writes 'Extra' for extraIndex); a whole name wins over the
% others it starts.
%
% Part of MRSuite's Octave compatibility shims, for mrsuite.octave.arguments.
    hit = 0;
    if ~((ischar(value) && isrow(value)) || (iscellstr(value) && isscalar(value)))
        return;
    end
    text = char(value);
    whole = find(strcmpi(text, names), 1);
    if ~isempty(whole)
        hit = whole;
        return;
    end
    part = find(strncmpi(text, names, numel(text)));
    if isscalar(part)
        hit = part;
    elseif numel(part) > 1
        hit = -1;
    end
end

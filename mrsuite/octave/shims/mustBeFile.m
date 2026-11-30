function mustBeFile(value)
% MUSTBEFILE  Octave stand-in for MATLAB's mustBeFile validator.
%
% Part of MRSuite's Octave compatibility shims: FID-A's CSI loaders declare their file
% names with it.
    names = cellstr(value);
    for k = 1:numel(names)
        if exist(names{k}, 'file') ~= 2
            error('mustBeFile: ''%s'' is not a file', names{k});
        end
    end
end

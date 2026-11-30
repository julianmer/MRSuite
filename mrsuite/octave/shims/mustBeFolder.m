function mustBeFolder(value)
% MUSTBEFOLDER  Octave stand-in for MATLAB's mustBeFolder validator.
%
% Part of MRSuite's Octave compatibility shims: FID-A's DICOM CSI loader declares its
% folder with it.
    names = cellstr(value);
    for k = 1:numel(names)
        if ~isfolder(names{k})
            error('mustBeFolder: ''%s'' is not a folder', names{k});
        end
    end
end

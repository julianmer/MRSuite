function save(varargin)
% SAVE  Octave's own save, writing MATLAB's -v7 where -v7.3 is asked.
%
% Everything else passes through to the built-in, in the caller's workspace, as a call
% there would. Octave 9 does not write -v7.3 (HDF5) MAT files; MATLAB reads -v7 alike, up to
% 2 GB a variable.
%
% Part of MRSuite's Octave compatibility shims: every Osprey module saves its container with
% save(file, 'MRSCont', '-v7.3').

    args = varargin;
    args(strcmp(args, '-v7.3')) = {'-v7'};
    quoted = cellfun(@(a) ['''' strrep(a, '''', '''''') ''''], args, 'UniformOutput', false);
    evalin('caller', ['builtin(''save''' sprintf(', %s', quoted{:}) ');']);
end

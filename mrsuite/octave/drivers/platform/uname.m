function varargout = uname(varargin)
% UNAME  Stand-in for Octave's uname: SPM12's spm_platform knows a 64-bit ARM machine by the
% name Linux gives it, 'aarch64' (its 'ARM'), not by the one macOS gives it, 'arm64', and so
% refuses an Apple-silicon Mac; it alone is told 'aarch64'. Everyone else is told the truth:
% Osprey's osp_platform, for one, knows 'arm64' on a Mac and not 'aarch64'.
%
% MRSuite's driver code for the toolboxes that ask, on the path under every runtime; MATLAB
% has no uname, and neither SPM nor Osprey asks for one there.
    [varargout{1:max(nargout, 1)}] = builtin('uname', varargin{:});
    caller = dbstack('-completenames');
    if strcmp(varargout{1}.machine, 'arm64') && numel(caller) > 1 && ...
            endsWith(caller(2).file, [filesep 'spm_platform.m'])
        varargout{1}.machine = 'aarch64';
    end
end

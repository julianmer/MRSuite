function varargout = computer(varargin)
% COMPUTER  Stand-in for MATLAB's computer: the platform codes the toolboxes know
% ('GLNXA64', 'MACI64', 'PCWIN64'), instead of Octave's GNU triplet and of MATLAB's MACA64.
% MRS4Brain chooses its LCModel call by this code, and SPM12 refuses a platform it does not
% list: an Apple-silicon Mac is MACI64 to both, whose branch runs the ./lcmodel MRSuite links
% in and whose definitions are SPM's for a Mac. MATLAB's own code is told the truth: it
% finds its binaries by it (exportapp's window, for one).
%
% MRSuite's driver code for the toolboxes that ask, on the path under every runtime.
    if ~exist('OCTAVE_VERSION', 'builtin')
        caller = dbstack('-completenames');
        if numel(caller) > 1 && startsWith(caller(2).file, [matlabroot filesep])
            [varargout{1:max(nargout, 1)}] = builtin('computer', varargin{:});
            return
        end
    end
    if ispc, c = 'PCWIN64';
    elseif ismac, c = 'MACI64';
    else, c = 'GLNXA64'; end
    if nargin > 0 && strcmpi(varargin{1}, 'arch'), c = lower(c); end
    varargout = {c, 2^48 - 1, 'L'};
    varargout = varargout(1:max(nargout, 1));
end

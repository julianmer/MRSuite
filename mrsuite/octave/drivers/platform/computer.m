function [c, maxsize, endian] = computer(varargin)
% COMPUTER  Stand-in for MATLAB's computer: the platform codes the toolboxes know
% ('GLNXA64', 'MACI64', 'PCWIN64'), instead of Octave's GNU triplet and of MATLAB's MACA64.
% MRS4Brain chooses its LCModel call by this code, and SPM12 refuses a platform it does not
% list: an Apple-silicon Mac is MACI64 to both, whose branch runs the ./lcmodel MRSuite links
% in and whose definitions are SPM's for a Mac.
%
% MRSuite's driver code for the toolboxes that ask, on the path under every runtime.
    if ispc, c = 'PCWIN64';
    elseif ismac, c = 'MACI64';
    else, c = 'GLNXA64'; end
    maxsize = 2^48 - 1; endian = 'L';
    if nargin > 0 && strcmpi(varargin{1}, 'arch'), c = lower(c); end
end

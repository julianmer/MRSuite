function z = dot(x, y, varargin)
% DOT  Octave's own dot, except for single or complex input, which is summed here.
%
%   z = dot(x, y)
%   z = dot(x, y, dim)
%
% As Octave's: for two vectors the sum of conj(x) .* y, whichever way each lies; for arrays
% of one size that sum along dim, by default the first dimension that is not 1.
%
% Why this exists
% ---------------
% Octave hands these dot products to BLAS (sdot, cdotc, zdotc), which answer with a value
% and not through an argument, and an Octave built for another BLAS's way of handing a
% single or complex value back reads it wrongly. conda-forge's Octave 9.4 for Apple Silicon
% is one, whether it runs on Apple's Accelerate or on OpenBLAS: there
%
%     a = [1+2i; 3-1i];
%     dot(a, a)                      -> 0 + 4.8e-299i, or a crash     (15)
%     dot(single([3; 4]), single([3; 4]))    -> 0                     (25)
%
% while a' * a, norm, det, inv and eig are right, and so is dot of real doubles, which
% therefore stays Octave's own.
%
% Verified by tests/octave/test_shims.py.
%
% Part of MRSuite's Octave compatibility shims.

    if ~(isfloat(x) && isfloat(y)) || (isa(x, 'double') && isa(y, 'double') && isreal(x) && isreal(y))
        z = builtin('dot', x, y, varargin{:});
    elseif isempty(varargin) && isvector(x) && isvector(y)
        z = sum(conj(x(:)) .* y(:));
    elseif ~isequal(size(x), size(y))
        error('dot: sizes of X and Y must match');
    else
        z = sum(conj(x) .* y, varargin{:});
    end
end

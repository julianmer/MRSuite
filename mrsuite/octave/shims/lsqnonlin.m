function [x, resnorm, residual, exitflag, output, lambda, jacobian] = lsqnonlin(fun, x0, lb, ub, options)
% LSQNONLIN  Octave stand-in for MATLAB's Optimization Toolbox lsqnonlin.
%
%   x = lsqnonlin(fun, x0)
%   [x, resnorm, residual, exitflag, output, lambda, jacobian] = lsqnonlin(fun, x0, lb, ub, options)
%
% Minimises sum(fun(x).^2) subject to lb <= x <= ub. `fun` returns the residual vector,
% not a scalar. Bounds may be [] for unbounded.
%
% Part of MRSuite's Octave compatibility shims. Osprey calls this from its multiplex fit
% and its edited sub-spectra alignment; Octave-forge "optim" offers nonlin_residmin with
% a different signature, so a MATLAB-shaped wrapper is easier to drop in than rewriting
% the call sites.
%
% A call that names the algorithm 'levenberg-marquardt' is solved as MATLAB solves it, in
% mrsuite_matlab_lm.m (Osprey names it). One that names none runs trust-region-reflective
% in MATLAB; here it takes the damped loop in mrsuite_lm.m (Gannet's fits and OXSA's).

    if nargin < 3, lb = []; end
    if nargin < 4, ub = []; end
    if nargin < 5 || isempty(options), options = optimset('lsqnonlin'); end

    getopt = @(n, d) local_get(options, n, d);
    % optimoptions' newer names first (Osprey's gLCM sets those), then the older ones, which
    % optimset fills in with its defaults and so are always there
    maxiter   = getopt('MaxIterations', getopt('MaxIter', 400));
    tolfun    = getopt('FunctionTolerance', getopt('TolFun', 1e-8));
    tolx      = getopt('StepTolerance', getopt('TolX', 1e-8));
    derivstep = getopt('FinDiffRelStep', eps^(1/3));
    % the objective's own Jacobian, when the options say it returns one (either name)
    userjac = strcmpi(getopt('Jacobian', 'off'), 'on') || ...
              isequal(getopt('SpecifyObjectiveGradient', false), true);

    solver = @mrsuite_lm;
    algorithm = 'damped least squares (MRSuite, for trust-region-reflective)';
    if strcmpi(getopt('Algorithm', ''), 'levenberg-marquardt')
        solver = @mrsuite_matlab_lm;
        algorithm = 'levenberg-marquardt';
    end
    [x, residual, jacobian, iter, exitflag] = ...
        solver(fun, x0, lb, ub, maxiter, tolfun, tolx, derivstep, userjac);

    resnorm = sum(residual(:).^2);
    output = struct('iterations', iter, 'funcCount', NaN, ...
                    'algorithm', algorithm, ...
                    'firstorderopt', norm(jacobian' * residual(:), inf), ...
                    'message', 'MRSuite Octave shim for lsqnonlin');
    lambda = struct('lower', [], 'upper', []);
end


function v = local_get(o, name, default)
    if isstruct(o) && isfield(o, name) && ~isempty(o.(name))
        v = o.(name);
    else
        v = default;
    end
end

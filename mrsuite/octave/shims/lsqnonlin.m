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
    % optimoptions' newer names first (Osprey's gLCM sets those), then the older ones; what
    % neither sets takes MATLAB's default: its tolerances, its step for forward differences,
    % and 100 evaluations a variable (200 for levenberg-marquardt)
    lm = strcmpi(getopt('Algorithm', ''), 'levenberg-marquardt');
    maxiter   = getopt('MaxIterations', getopt('MaxIter', 400));
    maxfev    = getopt('MaxFunctionEvaluations', ...
                     getopt('MaxFunEvals', (100 + 100 * lm) * numel(x0)));
    tolfun    = getopt('FunctionTolerance', getopt('TolFun', 1e-6));
    tolx      = getopt('StepTolerance', getopt('TolX', 1e-6));
    derivstep = getopt('FinDiffRelStep', sqrt(eps));
    if ischar(maxfev)                    % MATLAB's '200*numberOfVariables'
        maxfev = str2double(regexprep(lower(maxfev), '\*numberofvariables$', '')) * numel(x0);
    end
    % the objective's own Jacobian, when the options say it returns one (either name)
    userjac = strcmpi(getopt('Jacobian', 'off'), 'on') || ...
              isequal(getopt('SpecifyObjectiveGradient', false), true);

    solver = @mrsuite_lm;
    algorithm = 'damped least squares (MRSuite, for trust-region-reflective)';
    if lm
        solver = @mrsuite_matlab_lm;
        algorithm = 'levenberg-marquardt';
    end
    [x, residual, jacobian, iter, exitflag, evals] = ...
        solver(fun, x0, lb, ub, maxiter, maxfev, tolfun, tolx, derivstep, userjac);

    resnorm = sum(residual(:).^2);
    output = struct('iterations', iter, 'funcCount', evals, ...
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

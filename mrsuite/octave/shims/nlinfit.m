function [beta, R, J, CovB, MSE, ErrorModelInfo] = nlinfit(X, y, modelfun, beta0, options)
% NLINFIT  Octave stand-in for MATLAB's Statistics Toolbox nlinfit.
%
%   beta = nlinfit(X, y, modelfun, beta0)
%   [beta, R, J, CovB, MSE] = nlinfit(X, y, modelfun, beta0, options)
%
% Fits modelfun(beta, X) to y by unconstrained nonlinear least squares, by
% Levenberg-Marquardt as MATLAB's nlinfit runs it.
%
%   beta  fitted parameters, in the shape of beta0 (MATLAB preserves orientation)
%   R     residuals, y - modelfun(beta, X)
%   J     the Jacobian the last step was taken from, as MATLAB returns it: at the
%         point before that step, not at beta
%   CovB  parameter covariance, MSE * inv(J'*J)
%   MSE   residual variance, sum(R.^2) / (n - p)
%
% Part of MRSuite's Octave compatibility shims. Osprey's frequency-referencing code and
% Gannet's peak fits call nlinfit, which is MATLAB-only; Octave-forge "statistics" has
% no equivalent.
%
% MATLAB documents the algorithm (Levenberg-Marquardt after Seber & Wild) and the
% options' defaults, and no more. The rest is how its nlinfit was seen to run, on a model
% that kept every point it was asked at (30 Dec 2026):
%
%   Jacobian   forward differences, the step DerivStep*beta(j), with its sign;
%              DerivStep*norm(beta) where beta(j) is zero, DerivStep where all are
%   step       (J'J + lambda*diag(J'J)) \ J'r, lambda from 0.01
%   accepted   when the sum of squares does not rise; lambda then falls tenfold if the
%              first try was taken, and stays if tries were rejected before it
%   rejected   lambda rises tenfold and the step is tried again on the same Jacobian
%   stopping   after an accepted step: its norm under TolX of norm(beta), tested first,
%              or the sum of squares changing by less than TolFun of itself; MaxIter,
%              by default the 200 of statset('nlinfit'), not the 100 documented
%
% Its fits end where MATLAB's end, to the digits a different BLAS leaves. What MATLAB
% was not seen to do is MRSuite's choice: lambda stops rising at 1e16, where the fit
% ends, and a parameter the model does not depend on is left where it is.

    if nargin < 5 || isempty(options)
        options = statset('nlinfit');
    end

    function v = opt(name, default)
        if isfield(options, name) && ~isempty(options.(name))
            v = options.(name);
        else
            v = default;
        end
    end

    maxiter   = opt('MaxIter',   200);
    tolfun    = opt('TolFun',    1e-8);
    tolx      = opt('TolX',      1e-8);
    derivstep = opt('DerivStep', eps^(1/3));

    shape = size(beta0);
    b  = beta0(:);
    yv = y(:);
    p  = numel(b);

    % model evaluated as a column vector, with beta restored to its original shape
    fun = @(bb) reshape(modelfun(reshape(bb, shape), X), [], 1);

    f = fun(b);
    if numel(f) ~= numel(yv)
        error('nlinfit: modelfun returned %d values but y has %d.', ...
              numel(f), numel(yv));
    end
    r = yv - f;
    S = r' * r;
    Jc = zeros(numel(yv), p);

    lambda = 0.01;
    for iter = 1:maxiter
        Jc = local_jacobian(fun, b, yv - r, derivstep);
        scale = sqrt(sum(Jc.^2, 1));
        scale(scale == 0) = 1;      % a parameter the model ignores takes no step

        first = true;
        taken = false;
        while lambda <= 1e16
            % the damped normal equations as a least-squares problem, which keeps
            % the Jacobian's conditioning rather than squaring it
            warnstate = warning('off', 'all');
            delta = [Jc; sqrt(lambda) * diag(scale)] \ [r; zeros(p, 1)];
            warning(warnstate);
            if all(isfinite(delta))
                bNew = b + delta;
                rNew = yv - fun(bNew);
                SNew = rNew' * rNew;
                if isfinite(SNew) && SNew <= S
                    taken = true;
                    break;
                end
            end
            lambda = 10 * lambda;
            first = false;
        end
        if ~taken
            break;
        end
        if first
            lambda = max(lambda / 10, eps);
        end

        dS = S - SNew;
        b = bNew; r = rNew; S = SNew;
        if norm(delta) < tolx * (sqrt(eps) + norm(b)) || dS <= tolfun * S
            break;
        end
    end

    J = Jc;
    R = r;
    n = numel(yv);
    dof = max(n - p, 1);
    MSE = (R' * R) / dof;

    warnstate = warning('off', 'all');
    CovB = MSE * pinv(J' * J);      % pinv, so a rank-deficient fit still returns
    warning(warnstate);

    beta = reshape(b, shape);
    if size(y, 2) == 1 || size(y, 1) == 1
        R = reshape(R, size(y));
    end
    ErrorModelInfo = struct('ErrorModel', 'constant', 'ErrorParameters', MSE, ...
                            'ErrorVariance', MSE, 'MSE', MSE, ...
                            'ScheffeSimPred', NaN, 'WeightFunction', false, ...
                            'FixedWeights', false, 'RobustWeightFunction', false);
end


function J = local_jacobian(fun, b, f0, derivstep)
% Forward-difference Jacobian, d fun_i / d b_j, from the model's values f0 at b: each
% step relative to its parameter, and to the whole vector where the parameter is zero.
    p = numel(b);
    J = zeros(numel(f0), p);
    for j = 1:p
        h = derivstep * b(j);
        if h == 0, h = derivstep * norm(b); end
        if h == 0, h = derivstep; end
        bp = b; bp(j) = bp(j) + h;
        J(:, j) = (fun(bp) - f0) / h;
    end
end

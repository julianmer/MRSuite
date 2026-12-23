function [x, resid, J, iter, exitflag, evals] = mrsuite_matlab_lm(resfun, x0, lb, ub, maxiter, maxfev, tolfun, tolx, derivstep, userjac)
% MRSUITE_MATLAB_LM  Bounded Levenberg-Marquardt on a residual vector, as MATLAB's steps.
%
% The lsqnonlin / lsqcurvefit shims' solver for a call that names the algorithm
% 'levenberg-marquardt'. Minimises sum(resfun(x).^2) subject to lb <= x <= ub as MATLAB
% documents that algorithm, so a fit takes about the iterations it takes there and ends
% where it ends there.
%
%   resfun     function of x returning a residual column vector, and with userjac its
%              Jacobian as a second output (MATLAB's 'Jacobian' / 'SpecifyObjectiveGradient')
%   x0         starting point
%   lb, ub     bounds; [] means unbounded on that side
%   userjac    take the Jacobian from resfun rather than by forward differences
%   exitflag   MATLAB's: 1 gradient small, 3 sum of squares settled, 4 step small,
%              0 hit maxiter or maxfev
%   evals      the evaluations, counted as MATLAB counts them: one a trial point, one a
%              variable for each difference Jacobian; maxfev of them end the fit
%
% The step solves (J'J + lambda*I) d = -J'r, MATLAB's default (ScaleProblem 'none'), from
% lambda = 0.01 (InitDamping). A step that lowers the sum of squares at the first try
% divides lambda by ten; one that does not multiplies it by ten and is tried again.
%
% Bounds: the trial point is projected into the box, as MATLAB's is. A variable on a bound
% whose gradient points out of the box is held for that step, and so is one fixed by
% lb == ub; the others are solved for alone. Left in the system they would shape a step
% the projection then cuts, and the fit crawls: Osprey's gLCM fixes its phases and
% linewidths this way while it searches its regularisation.
%
% Convergence is MATLAB's: the measure ||x - P(x - g)||inf^2 / ||g||inf of the gradient
% g = J'r, P the projection, at 1e-4*tolfun of its starting value; the sum of squares
% changing by less than tolfun of itself; a step shorter than tolx of ||x||.

    if nargin < 10, userjac = false; end
    x = x0(:);
    n = numel(x);
    % as MATLAB: missing bounds are unbounded and extra ones ignored (op_creChoFit passes
    % three bounds for seven parameters)
    lb = [lb(:); -inf(n, 1)];  lb = lb(1:n);
    ub = [ub(:);  inf(n, 1)];  ub = ub(1:n);
    lb(~isfinite(lb)) = -inf;
    ub(~isfinite(ub)) =  inf;

    clamp = @(v) min(max(v, lb), ub);
    x = clamp(x);

    if userjac
        [resid, J] = resfun(x);
        resid = resid(:);
    else
        resid = resfun(x);
        resid = resid(:);
        J = forward_jacobian(resfun, x, resid, derivstep);
    end
    evals = 1 + n * ~userjac;
    S = resid' * resid;
    g = J' * resid;
    first = optimality(x, g, clamp);

    lambda = 1e-2;
    exitflag = 0;
    iter = 0;
    capped = false;
    if first == 0, exitflag = 1; end
    while exitflag == 0 && iter < maxiter && ~capped
        free = ~((x <= lb & g > 0) | (x >= ub & g < 0));
        A = J(:, free)' * J(:, free);

        retried = false;
        while true
            delta = zeros(n, 1);
            warnstate = warning('off', 'all');
            delta(free) = -(A + lambda * eye(size(A))) \ g(free);
            warning(warnstate);
            xNew = clamp(x + delta);
            short = ~(norm(xNew - x) > tolx * (sqrt(eps) + norm(x)));

            % the Jacobian with the residual at the first try, as MATLAB asks for both;
            % a second try waits for a step that is taken
            JNew = [];
            if userjac && ~retried
                [rNew, JNew] = resfun(xNew);
            else
                rNew = resfun(xNew);
            end
            rNew = rNew(:);
            evals = evals + 1;
            SNew = rNew' * rNew;
            if isfinite(SNew) && SNew < S, break; end
            if short, exitflag = 4; break; end
            if evals >= maxfev, capped = true; break; end
            lambda = lambda * 10;
            retried = true;
        end
        if exitflag || capped, break; end

        if isempty(JNew)
            if userjac
                [~, JNew] = resfun(xNew);
            else
                JNew = forward_jacobian(resfun, xNew, rNew, derivstep);
                evals = evals + n;
            end
        end
        dS = S - SNew;
        x = xNew; resid = rNew; J = JNew; S = SNew;
        g = J' * resid;
        iter = iter + 1;
        if ~retried, lambda = lambda / 10; end

        if optimality(x, g, clamp) <= 1e-4 * tolfun * first
            exitflag = 1;
        elseif evals >= maxfev
            capped = true;
        elseif short
            exitflag = 4;
        elseif dS <= tolfun * S
            exitflag = 3;
        end
    end

    x = reshape(x, size(x0));
end


function v = optimality(x, g, clamp)
% MATLAB's first-order optimality with bounds; the gradient's largest entry without them
    v = norm(g, inf);
    if v > 0, v = norm(x - clamp(x - g), inf)^2 / v; end
end


function J = forward_jacobian(resfun, x, f0, derivstep)
    p = numel(x);
    J = zeros(numel(f0), p);
    for j = 1:p
        h = derivstep * max(abs(x(j)), 1);
        xp = x; xp(j) = xp(j) + h;
        fj = resfun(xp);
        J(:, j) = (fj(:) - f0) / h;
    end
end

function [x, resid, J, iter, exitflag, evals] = mrsuite_matlab_trr(resfun, x0, lb, ub, maxiter, maxfev, tolfun, tolx, derivstep, userjac)
% MRSUITE_MATLAB_TRR  Trust-region-reflective least squares on a residual vector.
%
% The lsqnonlin / lsqcurvefit shims' solver for a call that names no algorithm, as MATLAB
% then runs its default, trust-region-reflective. Minimises sum(resfun(x).^2) subject to
% lb <= x <= ub by the method MATLAB documents for it (Coleman & Li, SIAM J Optim 1996;
% Branch, Coleman & Li, SIAM J Sci Comput 1999), so a fit with a variable on a bound ends
% where MATLAB's ends.
%
%   resfun     function of x returning a residual column vector, and with userjac its
%              Jacobian as a second output (MATLAB's 'Jacobian' / 'SpecifyObjectiveGradient')
%   x0         starting point; outside the box or on a bound, it is moved inside, as MATLAB
%              resets it to the interior
%   lb, ub     bounds; [] means unbounded on that side; lb == ub holds a variable fixed
%   userjac    take the Jacobian from resfun rather than by forward differences
%   exitflag   1 scaled gradient small, 2 step small, 3 sum of squares settled, 0 hit
%              maxiter or maxfev
%   evals      one a trial point, one a variable for each difference Jacobian
%
% Every iterate lies strictly inside the box. The scaling is MATLAB's: v_i the distance to
% the bound the gradient points towards (1 where that side is unbounded), D = diag(|v|^-1/2),
% and the scaled model gh's + s'(Jh'Jh + diag(g.*Jv))s/2 with gh = D^-1 g and Jh = J D^-1,
% Jv the derivative of |v|. Its trust-region step is taken in the two-dimensional subspace
% of the scaled gradient and the scaled Gauss-Newton direction. A step that would leave the
% box is cut a fraction theta short of the first bound it meets; that step, its reflection
% off that bound and the scaled gradient step are compared on the model, and the best is
% tried. A trial that lowers the sum of squares is taken. The radius shrinks to a quarter
% of the step when the model predicts the reduction badly (ratio < 0.25) and doubles when
% it predicts it well (> 0.75) at the radius.
%
% Stopping, as MATLAB's tolerance page states the tests: the sum of squares changing by
% less than tolfun*(1 + S), a step shorter than tolx*(1 + ||x||), or the scaled gradient
% ||v.*g||inf at 1e-4*tolfun of its starting value. MATLAB's documentation does not state
% its radius thresholds or the exact form of its tests; those here are the papers'.

    if nargin < 10, userjac = false; end
    full = x0(:);
    n = numel(full);
    % as MATLAB: missing bounds are unbounded and extra ones ignored
    lb = [lb(:); -inf(n, 1)];  lb = lb(1:n);
    ub = [ub(:);  inf(n, 1)];  ub = ub(1:n);
    lb(~isfinite(lb)) = -inf;
    ub(~isfinite(ub)) =  inf;

    % variables fixed by equal bounds are held, and the rest solved for alone
    fixed = lb == ub;
    full(fixed) = lb(fixed);
    free = find(~fixed);
    lb = lb(free); ub = ub(free);
    expand = @(z) setfree(full, free, z);
    fun = @(z) evaluate(resfun, expand(z), free, userjac);

    x = interior(full(free), lb, ub);
    m = numel(free);
    if userjac
        [resid, J] = fun(x);
    else
        resid = fun(x);
        J = forward_jacobian(fun, x, resid, derivstep, ub);
    end
    evals = 1 + m * ~userjac;
    S = resid' * resid;
    g = J' * resid;
    [v, dv] = scaling(x, g, lb, ub);
    Delta = norm(x ./ sqrt(v));
    if Delta == 0, Delta = 1; end
    first = norm(v .* g, inf);

    exitflag = 0;
    iter = 0;
    if m == 0 || first == 0, exitflag = 1; end
    while exitflag == 0 && iter < maxiter && evals < maxfev
        d = sqrt(v);
        Jh = J .* d';
        gh = d .* g;
        M = Jh' * Jh + diag(g .* dv);
        theta = max(0.995, 1 - norm(gh, inf));

        taken = false;
        while ~taken
            ph = subspace_step(M, gh, Delta);
            [sh, predicted] = into_box(x, d, ph, gh, M, Delta, lb, ub, theta);
            xNew = interior(x + d .* sh, lb, ub);
            JNew = [];
            if userjac
                [rNew, JNew] = fun(xNew);
            else
                rNew = fun(xNew);
            end
            evals = evals + 1;
            SNew = rNew' * rNew;
            stepNorm = norm(sh);
            if ~isfinite(SNew)
                Delta = 0.25 * stepNorm;
            else
                actual = (S - SNew) / 2;            % the model is of half the sum of squares
                ratio = 0;
                if predicted > 0
                    ratio = actual / predicted;
                elseif predicted == 0 && actual == 0
                    ratio = 1;
                end
                if ratio < 0.25
                    Delta = 0.25 * stepNorm;
                elseif ratio > 0.75 && stepNorm >= 0.95 * Delta
                    Delta = 2 * Delta;
                end
                taken = SNew < S;
            end
            short = norm(xNew - x) < tolx * (1 + norm(x));
            if ~taken && (short || evals >= maxfev)
                if short, exitflag = 2; end
                break;
            end
        end
        if ~taken, break; end

        if isempty(JNew)
            if userjac
                [~, JNew] = fun(xNew);
            else
                JNew = forward_jacobian(fun, xNew, rNew, derivstep, ub);
                evals = evals + m;
            end
        end
        dS = S - SNew;
        x = xNew; resid = rNew; J = JNew; S = SNew;
        g = J' * resid;
        [v, dv] = scaling(x, g, lb, ub);
        iter = iter + 1;

        if norm(v .* g, inf) <= 1e-4 * tolfun * first
            exitflag = 1;
        elseif dS < tolfun * (1 + S)
            exitflag = 3;
        elseif short
            exitflag = 2;
        end
    end

    full(free) = x;
    x = reshape(full, size(x0));
    Jfull = zeros(numel(resid), n);
    Jfull(:, free) = J;
    J = Jfull;
end


function full = setfree(full, free, z)
    full(free) = z;
end


function [r, J] = evaluate(resfun, x, free, userjac)
% the residual at the full point, and its Jacobian in the free variables
    if nargout > 1 && userjac
        [r, J] = resfun(x);
        J = J(:, free);
    else
        r = resfun(x);
    end
    r = r(:);
end


function x = interior(x, lb, ub)
% strictly inside the box: a point on or past a bound is moved just inside it
    step = 1e-10 * max(1, abs([lb, ub]));
    room = (ub - lb) / 2;
    low = x <= lb;
    high = x >= ub;
    x(low) = lb(low) + min(step(low, 1), room(low));
    x(high) = ub(high) - min(step(high, 2), room(high));
end


function [v, dv] = scaling(x, g, lb, ub)
% MATLAB's v: the distance to the bound the gradient points towards, 1 where unbounded;
% dv the derivative of |v|, the diagonal of its Jv
    v = ones(size(x));
    dv = zeros(size(x));
    up = g < 0 & isfinite(ub);
    down = g >= 0 & isfinite(lb);
    v(up) = ub(up) - x(up);     dv(up) = -1;
    v(down) = x(down) - lb(down);  dv(down) = 1;
end


function s = subspace_step(M, g, Delta)
% the minimum of g's + s'Ms/2 with ||s|| <= Delta over the span of the gradient and the
% Gauss-Newton direction
    warnstate = warning('off', 'all');
    newton = -(M \ g);
    warning(warnstate);
    if ~all(isfinite(newton)), newton = -pinv(M) * g; end
    if norm(newton) <= Delta
        s = newton;
        return;
    end
    [Q, R] = qr([g, newton], 0);
    Q = Q(:, abs(diag(R)) > 1e-12 * max(abs(diag(R))));
    B = Q' * M * Q;
    b = Q' * g;
    s = Q * trust_region_small(B, b, Delta);
end


function y = trust_region_small(B, b, Delta)
% the minimum of b'y + y'By/2 on ||y|| <= Delta for a symmetric B of one or two rows:
% y = -(B + lambda I)^-1 b, lambda >= max(0, -min eig) found on ||y|| = Delta
    B = (B + B') / 2;
    [V, E] = eig(B);
    e = diag(E);
    c = V' * b;
    len = @(lambda) norm(c ./ (e + lambda));
    low = max(0, -min(e));
    if low == 0 && all(e > 0) && len(0) <= Delta
        y = -V * (c ./ e);
        return;
    end
    high = low + norm(b) / Delta;             % there every e + lambda >= ||b|| / Delta
    while len(high) > Delta, high = 2 * high; end
    lowk = low + eps(max(1, low));
    if len(lowk) <= Delta                     % the hard case: along the lowest eigenvector
        y = -V * (c ./ (e + lowk));
        k = find(e == min(e), 1);
        rest = sqrt(max(Delta^2 - norm(y)^2, 0));
        y = y + rest * V(:, k);
        return;
    end
    for k = 1:100                             % bisection on the secular equation
        mid = (lowk + high) / 2;
        if len(mid) > Delta, lowk = mid; else, high = mid; end
        if high - lowk <= 1e-12 * max(1, high), break; end
    end
    y = -V * (c ./ (e + high));
end


function [sh, predicted] = into_box(x, d, ph, gh, M, Delta, lb, ub, theta)
% the scaled step to try and the reduction the model predicts for it: the subspace step
% when it stays inside the box; otherwise the best on the model of that step cut theta
% short of the first bound, its reflection off that bound, and the scaled gradient step
    model = @(s) gh' * s + 0.5 * s' * M * s;
    p = d .* ph;
    if all(x + p > lb & x + p < ub)
        sh = ph;
        predicted = -model(sh);
        return;
    end
    [t, hit] = to_bound(x, p, lb, ub);

    % reflected: from the point on the bound, the hit components turned back
    rh = ph;  rh(hit) = -rh(hit);
    base = t * ph;
    edge = to_sphere(base, rh, Delta);
    [tb, ~] = to_bound(x + d .* base, d .* rh, lb, ub);
    upper = min(edge, theta * tb);
    reflected = [];
    if upper > 0                      % a little way off the bound it starts on
        reflected = base + along(model, base, rh, (1 - theta) * upper, upper) * rh;
    end

    % the scaled gradient step, within the radius and theta short of the box
    ah = -gh;
    reach = Delta / max(norm(ah), realmin);
    [tg, ~] = to_bound(x, d .* ah, lb, ub);
    if tg < reach, reach = theta * tg; end
    gradient = along(model, zeros(size(ah)), ah, 0, reach) * ah;

    candidates = {theta * t * ph, gradient};
    if ~isempty(reflected), candidates{end + 1} = reflected; end
    values = cellfun(model, candidates);
    [~, k] = min(values);
    sh = candidates{k};
    predicted = -values(k);
end


function [t, hit] = to_bound(x, p, lb, ub)
% how far along p from x the box goes on, and the components that meet it first
    reach = inf(size(x));
    up = p > 0;  down = p < 0;
    reach(up) = (ub(up) - x(up)) ./ p(up);
    reach(down) = (lb(down) - x(down)) ./ p(down);
    t = min(reach);
    hit = reach <= t * (1 + 1e-12);
    if ~isfinite(t), hit = false(size(x)); end
end


function tau = to_sphere(a, b, Delta)
% the largest tau >= 0 with ||a + tau b|| <= Delta
    bb = b' * b;
    if bb == 0, tau = 0; return; end
    ab = a' * b;
    disc = ab^2 - bb * (a' * a - Delta^2);
    tau = max(0, (-ab + sqrt(max(disc, 0))) / bb);
end


function tau = along(model, a, b, lower, upper)
% the tau in [lower, upper] that minimises the model on a + tau b
    candidates = [lower, upper];
    f = @(t) model(a + t * b);
    slope = f(1) - f(0);                       % the model is quadratic in tau:
    curve = f(1) + f(-1) - 2 * f(0);           % f(t) = f(0) + (slope - curve/2) t + curve t^2/2
    if curve > 0
        t = -(slope - curve / 2) / curve;
        if t > lower && t < upper, candidates(end + 1) = t; end
    end
    [~, k] = min(arrayfun(f, candidates));
    tau = candidates(k);
end


function J = forward_jacobian(fun, x, f0, derivstep, ub)
% forward differences, stepping back instead where the step forward would leave the box
    p = numel(x);
    J = zeros(numel(f0), p);
    for j = 1:p
        h = derivstep * max(abs(x(j)), 1);
        if x(j) + h > ub(j), h = -h; end
        xp = x; xp(j) = xp(j) + h;
        fj = fun(xp);
        J(:, j) = (fj(:) - f0) / h;
    end
end

function [x, resnorm, residual, exitflag, output, lambda, jacobian] = lsqcurvefit(fun, x0, xdata, ydata, lb, ub, options)
% LSQCURVEFIT  Octave stand-in for MATLAB's Optimization Toolbox lsqcurvefit.
%
%   x = lsqcurvefit(fun, x0, xdata, ydata, lb, ub, options)
%
% Fits fun(x, xdata) to ydata in the least-squares sense. This is lsqnonlin on the
% residual fun(x,xdata) - ydata, which is exactly how MATLAB defines it, so the two
% shims share one solver rather than duplicating the algorithm.
%
% Part of MRSuite's Octave compatibility shims; Osprey uses it for frequency referencing
% (osp_CrChoReferencing, osp_XReferencing).

    if nargin < 5, lb = []; end
    if nargin < 6, ub = []; end
    if nargin < 7, options = []; end

    yv = ydata(:);
    resfun = @(p) curve_residual(fun, p, xdata, yv);

    [x, resnorm, residual, exitflag, output, lambda, jacobian] = ...
        lsqnonlin(resfun, x0, lb, ub, options);
end


function [r, J] = curve_residual(fun, p, xdata, yv)
% the residual, and asked for a second output the model's own Jacobian, which is the
% residual's: lsqnonlin takes it when the options say 'Jacobian' (OXSA's AMARES does)
    if nargout > 1
        [m, J] = fun(p, xdata);
    else
        m = fun(p, xdata);
    end
    r = reshape(m, [], 1) - yv;
end

####################################################################################################
#                                          test_shims.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-08                                                                              #
#                                                                                                  #
# Purpose: The Octave shims standing in for MATLAB-only functions Osprey calls. These run          #
#          Octave directly rather than through oct2py, since what matters is that Octave           #
#          itself resolves and executes the .m files.                                              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import numpy as np
import pytest

from mrsuite.octave import shim_path
from tests.conftest import needs_octave
from tests.octave.conftest import run_octave

pytestmark = needs_octave

# the shape Osprey's frequency referencing actually fits, from the guess it actually uses
LORENTZIAN = """
    ppm = linspace(-2,2,400)';
    L = @(p,x) p(1).*(p(2)^2)./((x-p(3)).^2 + p(2)^2) + p(4);
    truth = [5, 0.12, 0.35, 0.2];
"""


#*************#
#   statset   #
#*************#
def test_statset_defaults_and_overrides():
    out = run_octave("""
        o = statset('nlinfit');
        o2 = statset(o, 'MaxIter', 1e4, 'TolX', 1e-10);
        out = struct('maxiter', o.MaxIter, 'maxiter2', o2.MaxIter, ...
                     'tolx2', o2.TolX, 'tolfun2', o2.TolFun);
    """)

    assert out["maxiter"] == 200                    # default preserved
    assert out["maxiter2"] == 10000                 # override applied
    assert out["tolx2"] == 1e-10
    assert out["tolfun2"] == 1e-8                   # untouched field survives


#************************************#
#   optimset sets what it is given   #
#************************************#
def test_optimset_sets_what_it_is_given():
    """As MATLAB's: the options not given are left to the solver (they were filled with
    tolerances of 1e-8, which Octave's own fminsearch then took for Oryx's fits), a solver
    named gives MATLAB's defaults for it, and a name is matched whatever its case (Gannet's
    FitCr sets 'Tolx', which was stored beside TolX and never read)."""
    out = run_octave("""
        given = optimset('TolX', 1e-8, 'MaxFunEvals', 1e8);
        named = optimset('lsqcurvefit');
        cased = optimset(named, 'Display', 'off', 'Tolx', 1e-10);
        handle = optimoptions(@lsqnonlin);
        out = struct('given', {fieldnames(given)'}, 'tolfun', named.TolFun, ...
                     'tolx', named.TolX, 'check', named.FunValCheck, 'cased', cased.TolX, ...
                     'stray', isfield(cased, 'Tolx'), 'handle', handle.TolFun);
    """)

    assert sorted(out["given"]) == ["MaxFunEvals", "TolX"]
    assert out["tolfun"] == out["tolx"] == out["handle"] == 1e-6 and out["check"] == "off"
    assert out["cased"] == 1e-10 and not out["stray"]


#************************************************#
#   lsqnonlin stops at the evaluations allowed   #
#************************************************#
def test_lsqnonlin_stops_at_the_evaluations_allowed():
    """MaxFunEvals was ignored: MATLAB stops at it, by default 100 a variable (200 for
    levenberg-marquardt), counting a trial point as one and a difference Jacobian as one a
    variable."""
    out = run_octave("""
        f = @(x) [x(1) - 1; 10 * (x(2) - x(1)^2)];
        runs = {optimset('MaxFunEvals', 7), ...
                optimset('Algorithm', 'levenberg-marquardt', 'MaxFunEvals', 7), ...
                optimoptions('lsqnonlin', 'MaxFunctionEvaluations', '3*numberOfVariables')};
        flags = zeros(1, 3); counts = zeros(1, 3);
        for k = 1:3
            [~, ~, ~, flags(k), info] = lsqnonlin(f, [-1.2; 1], [], [], runs{k});
            counts(k) = info.funcCount;
        end
        [~, ~, ~, ~, free] = lsqnonlin(f, [-1.2; 1], [], [], optimset('lsqnonlin'));
        out = struct('flags', flags, 'counts', counts, 'free', free.funcCount);
    """)

    assert list(out["flags"]) == [0, 0, 0]
    assert all(cap <= count <= cap + 2 for cap, count in zip((7, 7, 6), out["counts"]))
    assert out["free"] > 7, "uncapped, it goes on to converge"


#*********************************************#
#   lsqnonlin takes optimoptions' own names   #
#*********************************************#
def test_lsqnonlin_takes_the_options_optimoptions_names():
    """Osprey's gLCM sets MaxIterations and FunctionTolerance; optimset's own MaxIter and
    TolFun, always filled in, were read first and the gLCM's never."""
    out = run_octave("""
        t = (0:0.05:4)'; y = 3.0*exp(-0.8*t);
        f = @(p) p(1)*exp(-p(2)*t) - y;
        o = optimoptions('lsqnonlin', 'Algorithm', 'levenberg-marquardt', 'MaxIterations', 2);
        [~, ~, ~, ~, capped] = lsqnonlin(f, [1; 0.1], [], [], o);
        o = optimoptions('lsqnonlin', 'Algorithm', 'levenberg-marquardt');
        o.FunctionTolerance = 1e-1;
        [~, ~, ~, ~, loose] = lsqnonlin(f, [1; 0.1], [], [], o);
        [~, ~, ~, ~, full] = lsqnonlin(f, [1; 0.1], [], [], optimoptions('lsqnonlin'));
        out = struct('capped', capped.iterations, 'loose', loose.iterations, ...
                     'full', full.iterations);
    """)

    assert out["capped"] <= 2 < out["full"]
    assert out["loose"] < out["full"]


#*********************************************#
#   lsqnonlin holds what a bound holds back   #
#*********************************************#
def test_lsqnonlin_holds_the_variables_a_bound_holds():
    """A linear fit with one variable fixed by equal bounds, as Osprey's gLCM fixes its phases
    and linewidths, and others pressed against a bound. Left in the step they shaped one the
    projection then cut, and the fit crawled (the gLCM took 712 iterations where MATLAB takes
    12). Held, it ends in a few iterations at the constrained minimum: no gradient left on
    the free variables, and on the bounded ones it points out of the box."""
    out = run_octave("""
        C = reshape(mod((1:60) .* (7:66), 11), 12, 5) - 5; d = mod((1:12)'.^2, 5) - 2;
        lb = [-inf; 0; 0.3; -inf; 0]; ub = [inf; inf; 0.3; 0.2; inf];
        o = optimoptions('lsqnonlin', 'Algorithm', 'levenberg-marquardt');
        o.FunctionTolerance = 1e-10; o.StepTolerance = 1e-10;
        [x, ~, ~, ~, info] = lsqnonlin(@(x) C*x - d, [0.5; 0.1; 0.3; 0.1; 0.4], lb, ub, o);
        g = C' * (C*x - d);
        out = struct('x', x', 'g', g', 'iterations', info.iterations);
    """)

    x, g = np.ravel(out["x"]), np.ravel(out["g"])
    low = x <= np.array([-np.inf, 0, 0.3, -np.inf, 0])
    high = x >= np.array([np.inf, np.inf, 0.3, 0.2, np.inf])
    assert low.sum() + high.sum() - 2 >= 1, "a bound beside the fixed variable's is in play"
    assert np.abs(g[~low & ~high]).max() < 1e-5, g
    assert (g[low & ~high] > 0).all() and (g[high & ~low] < 0).all(), g
    assert out["iterations"] <= 6, out


#*****************************************#
#   lsqnonlin takes the algorithm named   #
#*****************************************#
def test_lsqnonlin_takes_the_algorithm_named():
    """Named, 'levenberg-marquardt' is solved as MATLAB solves it; a call that names none
    by MATLAB's default, trust-region-reflective."""
    out = run_octave("""
        t = (0:0.05:4)'; y = 3.0*exp(-0.8*t);
        f = @(p) p(1)*exp(-p(2)*t) - y;
        [~, ~, ~, ~, plain] = lsqnonlin(f, [1; 0.1], [], [], optimset('lsqnonlin'));
        o = optimset(optimset('lsqnonlin'), 'Algorithm', 'levenberg-marquardt');
        [~, ~, ~, ~, named] = lsqnonlin(f, [1; 0.1], [], [], o);
        out = struct('default', optimset('lsqnonlin').Algorithm, 'plain', plain.algorithm, ...
                     'named', named.algorithm);
    """)

    assert out["default"] == "trust-region-reflective", "MATLAB's own default"
    assert out["named"] == "levenberg-marquardt"
    assert out["plain"] == "trust-region-reflective"


#**********************************************************#
#   lsqnonlin by default ends at the constrained minimum   #
#**********************************************************#
def test_lsqnonlin_by_default_ends_at_the_constrained_minimum():
    """The linear fit above with no algorithm named: trust-region-reflective keeps every
    iterate inside the box and still ends at the constrained minimum, with no gradient left
    on the free variables and, on those at a bound, a gradient pointing out of the box."""
    out = run_octave("""
        C = reshape(mod((1:60) .* (7:66), 11), 12, 5) - 5; d = mod((1:12)'.^2, 5) - 2;
        lb = [-inf; 0; 0.3; -inf; 0]; ub = [inf; inf; 0.3; 0.2; inf];
        o = optimset('lsqnonlin'); o.TolFun = 1e-12; o.TolX = 1e-12;
        [x, ~, ~, flag, info] = lsqnonlin(@(x) C*x - d, [0.5; 0.1; 0.3; 0.1; 0.4], lb, ub, o);
        g = C' * (C*x - d);
        out = struct('x', x', 'g', g', 'flag', flag, 'iterations', info.iterations);
    """)

    x, g = np.ravel(out["x"]), np.ravel(out["g"])
    lb = np.array([-np.inf, 0, 0.3, -np.inf, 0])
    ub = np.array([np.inf, np.inf, 0.3, 0.2, np.inf])
    assert x[2] == 0.3 and (x >= lb).all() and (x <= ub).all(), x
    near = (np.abs(x - lb) < 1e-6) | (np.abs(x - ub) < 1e-6)
    near[2] = False
    assert near.any(), "a bound is in play"
    free = ~near
    free[2] = False
    assert np.abs(g[free]).max() < 1e-5, g
    assert all(g[i] > 0 if abs(x[i] - lb[i]) < 1e-6 else g[i] < 0 for i in np.flatnonzero(near)), g
    assert out["flag"] > 0 and out["iterations"] < 50, out


#************#
#   linear   #
#************#
def test_nlinfit_recovers_linear_coefficients():
    out = run_octave("""
        X = (0:0.1:5)'; truth = [2.5; -1.3];
        y = truth(1)*X + truth(2);
        b = nlinfit(X, y, @(p,x) p(1)*x + p(2), [0;0]);
        out = struct('err', max(abs(b - truth)));
    """)

    assert out["err"] < 1e-8


#*****************#
#   exponential   #
#*****************#
def test_nlinfit_recovers_exponential_decay():
    out = run_octave("""
        t = (0:0.05:4)'; truth = [3.0; 0.8];
        y = truth(1)*exp(-truth(2)*t);
        b = nlinfit(t, y, @(p,x) p(1)*exp(-p(2)*x), [1;0.1]);
        out = struct('err', max(abs(b - truth)));
    """)

    assert out["err"] < 1e-6


#*************************#
#   nlinfit as matlab's   #
#*************************#
def test_nlinfit_ends_where_matlabs_ends():
    """MATLAB documents nlinfit's algorithm by name alone; its steps were read off a model
    that kept every point it was asked at, and the stand-in takes the same. Here the values
    MATLAB gives (30 Dec 2026) on a decay with its default options and on a Gaussian from
    three starts with Gannet's: two of those end, after 14 and 9 rejected steps, in a
    minimum that is not the peak's, where only the same steps lead."""
    out = run_octave("""
        t = (0:0.05:4)'; y = 3 * exp(-0.8 * t) + 0.2 + 0.01 * sin(37 * t.^2);
        [decay, R] = nlinfit(t, y, @(p, x) p(1) * exp(-p(2) * x) + p(3), [1; 0.1; 0]);
        out = struct('decay', decay', 'decay_sse', R' * R);
        x = (-3:0.05:3)'; y = 2 * exp(-((x - 0.7) / 0.4).^2) + 0.1 + 0.02 * cos(11 * x);
        g = @(p, x) p(1) * exp(-((x - p(2)) / p(3)).^2) + p(4);
        o = statset(statset('nlinfit'), 'MaxIter', 400, 'TolX', 1e-6, 'TolFun', 1e-6);
        starts = {[1; -1; 1; 0], [0.5; 2.5; 0.3; 0], [1; -0.5; 2; 0]};
        for k = 1:3
            [b, R] = nlinfit(x, y, g, starts{k}, o);
            out.(sprintf('peak%d', k)) = b'; out.(sprintf('sse%d', k)) = R' * R;
        end
    """)

    assert np.ravel(out["decay"]) == pytest.approx(
        [2.99916807079918, 0.801676000301249, 0.203415350624916], rel=1e-7)
    assert out["decay_sse"] == pytest.approx(0.00387256714444384, rel=1e-7)
    matlab = (([-0.517695010676603, -1.80730309692883, 1.31847938918282, 0.515749953216842],
               28.8248943833869),
              ([-0.382617019145104, 2.35297787511717, 0.678201436066015, 0.405067621238676],
               31.5536872519316),
              ([1.99977481218936, 0.69980415185809, 0.39963960149307, 0.100821112714046],
               0.0239185710117399))
    for k, (b, sse) in enumerate(matlab, 1):
        assert np.ravel(out[f"peak{k}"]) == pytest.approx(b, rel=1e-6), k
        assert out[f"sse{k}"] == pytest.approx(sse, rel=1e-7), k


#****************#
#   lorentzian   #
#****************#
def test_nlinfit_fits_a_lorentzian_exactly():
    """Compared on |p2|, not p2: the model uses p(2)^2, so the width's sign is
    unidentifiable and both signs are exact optima. See the degeneracy test below.
    """
    out = run_octave(LORENTZIAN + """
        y = L(truth, ppm);
        o = statset(statset('nlinfit'), 'MaxIter', 1e4, 'TolX', 1e-10, 'TolFun', 1e-10);
        [b, R] = nlinfit(ppm, y, L, [1, 1/pi, 0.0, 0], o);
        out = struct('resid', norm(R), 'row', isequal(size(b), [1 4]), ...
                     'err', max(abs([b(1) abs(b(2)) b(3) b(4)] - truth)));
    """)

    assert out["resid"] < 1e-10                     # exact fit
    assert out["err"] < 1e-6                        # parameters recovered
    assert out["row"], "beta should keep beta0's orientation"


#****************#
#   degeneracy   #
#****************#
def test_lorentzian_width_sign_is_degenerate():
    """Guards a real hazard rather than a shim defect.

    Osprey computes refFWHM = 2*param(2)*dppm from the raw fitted value. Because the
    model squares p(2), a fit is free to return the negative root: identical residual,
    but it would flip the sign of the reported linewidth. Anything consuming this fit
    has to take abs() on the width.
    """
    out = run_octave(LORENTZIAN + """
        out = struct('diff', norm(L(truth, ppm) - L([5, -0.12, 0.35, 0.2], ppm)));
    """)

    assert out["diff"] < 1e-12


#*************#
#   hilbert   #
#*************#
def test_hilbert_builds_the_analytic_signal():
    """Checked against the closed form rather than another implementation.

    For a frequency sitting exactly on the FFT grid, the analytic signal of a cosine is
    cos + i*sin, so the shim can be held to an exact answer with no reference engine.
    """
    out = run_octave("""
        n = 256; t = (0:n-1)'/n;
        y = hilbert(cos(2*pi*8*t));
        out = struct('re', max(abs(real(y) - cos(2*pi*8*t))), ...
                     'im', max(abs(imag(y) - sin(2*pi*8*t))), ...
                     'row', isrow(hilbert(t')));
    """)

    assert out["re"] < 1e-12, "the real part must be the input, untouched"
    assert out["im"] < 1e-12
    assert out["row"], "a row vector must come back as a row"


#****************#
#   covariance   #
#****************#
def test_nlinfit_covariance_is_usable_under_noise():
    out = run_octave(LORENTZIAN + """
        randn('seed', 42);
        y = L(truth, ppm) + 0.02*randn(size(ppm));
        o = statset(statset('nlinfit'), 'MaxIter', 1e4, 'TolX', 1e-10, 'TolFun', 1e-10);
        [b, R, J, CovB, MSE] = nlinfit(ppm, y, L, [1, 1/pi, 0.0, 0], o);
        se = sqrt(diag(CovB));
        out = struct('centre', b(3), 'se', se(3), 'mse', MSE, ...
                     'sepos', all(se > 0), 'rshape', isequal(size(R), size(y)));
    """)

    assert abs(out["centre"] - 0.35) < 4 * out["se"]    # within four standard errors
    assert 0 < out["mse"] < 1e-2                        # close to the 4e-4 noise variance
    assert out["sepos"] and out["rshape"]


#**************#
#   fftshift   #
#**************#
def test_fftshift_is_octaves_own_bit_for_bit():
    """The shim exists for speed, so it is held to Octave's own fftshift exactly, in every
    call form Osprey uses: a matrix along dim 1, both axes, row and column vectors, 3-D."""
    out = run_octave(f"""
        shims = '{shim_path()}';
        m = complex(reshape(1:4001*5, 4001, 5), -reshape(1:4001*5, 4001, 5) / 3);
        x = reshape(1:2*3*5, 2, 3, 5); v = 1:7;
        cases = {{ {{m, 1}}, {{m, 2}}, {{m}}, {{m(:, 1)}}, {{v}}, {{v.'}}, ...
                  {{x, 1}}, {{x, 3}}, {{x}} }};
        same = true;
        for c = 1:numel(cases)
            a = fftshift(cases{{c}}{{:}});
            rmpath(shims); b = fftshift(cases{{c}}{{:}}); addpath(shims);
            same = same && isequal(a, b) && isequal(size(a), size(b)) ...
                   && strcmp(class(a), class(b)) && iscomplex(a) == iscomplex(b);
        end
        out = struct('same', same, 'shim', strcmp(fileparts(which('fftshift')), shims));
    """)

    assert out["shim"], "the shim must be the fftshift Octave resolves"
    assert out["same"]


#*********#
#   dot   #
#*********#
def test_dot_of_single_or_complex_input_is_summed_and_of_real_doubles_octaves_own():
    """conda-forge's Octave for Apple Silicon reads the single and complex dot products BLAS
    hands back wrongly (0, or a crash); the shim sums them, in every form of the call, and
    leaves real doubles to Octave's own, bit for bit."""
    out = run_octave(f"""
        shims = '{shim_path()}';
        a = [1+2i; 3-1i]; b = [2-1i; 1i]; s = single([3; 4]); m = [1+1i 2; 3 4-2i];
        r = reshape(1:12, 3, 4) / 7; q = flipud(r);
        own = dot(r, q, 2); rmpath(shims); theirs = dot(r, q, 2); addpath(shims);
        refused = false;
        try, dot(a, [a; a]); catch, refused = true; end
        out = struct('shim', strcmp(fileparts(which('dot')), shims), ...
                     'complex', dot(a, a), 'single', dot(s, s), 'kind', class(dot(s, s)), ...
                     'mixed', isequal(dot(a, b), -1-2i) && isequal(dot(a.', b), -1-2i) ...
                              && isequal(dot(single(a), single(b)), single(-1-2i)), ...
                     'columns', dot(m, m), 'rows', dot(m, m, 2), ...
                     'real', isequal(own, theirs), 'refused', refused);
    """)

    assert out["shim"], "the shim must be the dot Octave resolves"
    assert out["complex"] == 15 and out["single"] == 25 and out["kind"] == "single"
    assert out["mixed"], "conj(a) . b, whichever way a lies, single or double"
    np.testing.assert_array_equal(np.ravel(out["columns"]), [11, 24])
    np.testing.assert_array_equal(np.ravel(out["rows"]), [6, 29])
    assert out["real"] and out["refused"]


#*********************#
#   fftshift errors   #
#*********************#
def test_fftshift_refuses_what_octaves_own_refuses():
    """A call Octave would stop on is not quietly run by the shim: refused too, in its own
    words."""
    out = run_octave(f"""
        shims = '{shim_path()}';
        cases = {{ {{{{1, 2, 3}}}}, {{struct('a', 1)}}, {{magic(4), 0}}, {{magic(4), 1.5}}, ...
                  {{magic(4), [1 2]}}, {{magic(4), 3}}, {{1:5, 3}} }};
        same = true;
        for c = 1:numel(cases)
            a = ''; b = '';
            try, fftshift(cases{{c}}{{:}}); catch err, a = err.message; end
            rmpath(shims);
            try, fftshift(cases{{c}}{{:}}); catch err, b = err.message; end
            addpath(shims);
            same = same && ~isempty(a) && ~isempty(b);
        end
        out = struct('same', same);
    """)

    assert out["same"]


#**************#
#   padarray   #
#**************#
# (Octave arguments, numpy's pad widths per dimension, constant): op_zeropad's form first
PADS = [("m, 3, 'post'", [(0, 3), (0, 0)], 0), ("m, [1 2]", [(1, 1), (2, 2)], 0),
        ("m, [2 1], 'pre'", [(2, 0), (1, 0)], 0), ("m, [1 1], 5, 'post'", [(0, 1), (0, 1)], 5),
        ("m, [1 1], 'post', 5", [(0, 1), (0, 1)], 5), ("m, [1 0 1]", [(1, 1), (0, 0), (1, 1)], 0),
        ("x, [0 0 2]", [(0, 0), (0, 0), (2, 2)], 0),
        ("v, [0 2], 'zeros', 'pre'", [(0, 0), (2, 0)], 0), ("m, 0", [(0, 0), (0, 0)], 0)]


#*********************************#
#   padarray pads as numpy does   #
#*********************************#
def test_padarray_pads_as_numpy_does():
    """Held to numpy's constant pad in every call form, with no reference engine."""
    out = run_octave(f"""
        m = complex(reshape(1:12, 4, 3), -reshape(12:-1:1, 4, 3));
        x = reshape(1:12, 2, 3, 2); v = 1:4;
        calls = {{ {', '.join('@() padarray(' + call + ')' for call, _, _ in PADS)} }};
        for c = 1:numel(calls)
            b = calls{{c}}();
            got{{c}} = struct('size', size(b), 're', real(b(:)).', 'im', imag(b(:)).');
        end
        out = struct('got', {{got}}, 'int', strcmp(class(padarray(int16(v), 1)), 'int16'), ...
                     'shim', strcmp(fileparts(which('padarray')), '{shim_path()}'));
    """)
    m = (np.arange(1, 13).reshape(4, 3, order="F")
         - 1j * np.arange(12, 0, -1).reshape(4, 3, order="F"))
    inputs = {"m": m, "x": np.arange(1, 13).reshape(2, 3, 2, order="F"),
              "v": np.arange(1, 5).reshape(1, 4)}

    assert out["shim"], "the shim must be the padarray Octave resolves"
    assert out["int"], "the class is kept"
    for (call, widths, value), got in zip(PADS, out["got"]):
        a = inputs[call[0]]
        a = a.reshape(a.shape + (1,) * (len(widths) - a.ndim))
        want = np.pad(a, widths, constant_values=value)
        assert list(want.shape) == got["size"], call
        assert np.array_equal(np.ravel(want, order="F"),
                              np.array(got["re"]) + 1j * np.array(got["im"])), call


#**************************************************************#
#   padarray is the image packages own where it is installed   #
#**************************************************************#
def test_padarray_is_the_image_packages_own_where_it_is_installed():
    """Where Octave's image package is installed, the shim gives what its padarray gives,
    bit for bit, and refuses what it cannot do instead of padding wrongly."""
    out = run_octave(f"""
        shims = '{shim_path()}';
        out = struct('have', true);
        try, pkg load image; catch, out.have = false; end
        if out.have
            m = complex(reshape(1:4001*2, 4001, 2), 1 ./ reshape(1:4001*2, 4001, 2));
            cases = {{ {{m, 4001, 'post'}}, {{m, [3 2]}}, {{m, [1 0 2], -1, 'pre'}}, ...
                      {{int8(magic(3)), [1 1], 'both', 7}}, {{single(1:5), [0 3], 'zeros'}} }};
            same = true;
            for c = 1:numel(cases)
                a = padarray(cases{{c}}{{:}});
                rmpath(shims); b = padarray(cases{{c}}{{:}}); addpath(shims);
                same = same && isequal(a, b) && isequal(size(a), size(b)) ...
                       && strcmp(class(a), class(b)) && iscomplex(a) == iscomplex(b);
            end
            refused = false;
            try, padarray(m, 2, 'symmetric'); catch, refused = true; end
            out = struct('have', true, 'same', same, 'refused', refused);
        end
    """)
    if not out["have"]:
        pytest.skip("Octave's image package is not installed here")

    assert out["same"]
    assert out["refused"], "a pattern pad is refused, not done as a constant one"

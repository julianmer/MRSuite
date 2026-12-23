####################################################################################################
#                                      test_matlab_parity.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-08                                                                              #
#                                                                                                  #
# Purpose: MRSuite's Octave shims against the MATLAB functions they replace. The shims are         #
#          independent implementations, not reproductions, so the question here is whether         #
#          the substitution changes the numbers.                                                   #
#                                                                                                  #
#          MATLAB is optional: without it the Octave half still runs against a known               #
#          analytic answer. Put `matlab` on PATH to run the comparison proper.                     #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from tests.conftest import needs_matlab, needs_octave
from tests.octave.conftest import run_matlab, run_octave

# abs() on the width throughout: the model squares p(2), so its sign is unidentifiable
# and either root is an exact optimum. Comparing the raw value would flag a sign flip as
# a parity failure when the two fits are identical.
LORENTZ = """
    d = load(DATAFILE);
    ppm = d(:,1); y = d(:,2);
    L = @(p,x) p(1).*(p(2)^2)./((x-p(3)).^2 + p(2)^2) + p(4);
"""

NLINFIT_CASE = LORENTZ + """
    o = statset(statset('nlinfit'), 'MaxIter', 1e4, 'TolX', 1e-10, 'TolFun', 1e-10);
    [b, R, J, CovB, MSE] = nlinfit(ppm, y, L, [1, 1/pi, 0.0, 0], o);
    se = sqrt(diag(CovB));
    out = struct('beta', [b(1) abs(b(2)) b(3) b(4)], 'mse', MSE, 'se', se(:)');
"""

# unbounded, and driven through optimoptions the way Osprey's multiplex fit does
LSQNONLIN_CASE = LORENTZ + """
    o = optimoptions(optimoptions(@lsqnonlin), 'Display', 'off', ...
                     'Algorithm', 'levenberg-marquardt');
    [x, resnorm] = lsqnonlin(@(p) L(p, ppm) - y, [1, 1/pi, 0.0, 0], [], [], o);
    out = struct('beta', [x(1) abs(x(2)) x(3) x(4)], 'resnorm', resnorm);
"""

# bounded, mirroring osp_CrChoReferencing's actual lsqcurvefit call shape
LSQCURVEFIT_CASE = LORENTZ + """
    o = optimset(optimset('lsqnonlin'), 'Display', 'off', 'Algorithm', 'levenberg-marquardt');
    lo = [1 0 -1 -1]; hi = [10 2 1 1];
    [x, resnorm] = lsqcurvefit(L, [1, 1/pi, 0.0, 0], ppm, y, lo, hi, o);
    out = struct('beta', [x(1) abs(x(2)) x(3) x(4)], 'resnorm', resnorm, ...
                 'inbounds', all(x >= lo - 1e-9) && all(x <= hi + 1e-9));
"""

# fewer lower bounds than parameters, as op_creChoFit passes them, and more upper ones:
# MATLAB leaves the missing free and ignores the extra. The offset puts the free
# parameter's optimum below zero, so a bound wrongly filled in would show.
SHORT_BOUNDS_CASE = LORENTZ + """
    o = optimset(optimset('lsqnonlin'), 'Display', 'off', 'Algorithm', 'levenberg-marquardt');
    [x, resnorm] = lsqcurvefit(@(p, x) L(p, x) + 0.5, [1, 1/pi, 0.0, 0], ppm, y, ...
                               [1 0 -1], [10 2 1 1 9], o);
    out = struct('beta', [x(1) abs(x(2)) x(3) x(4)], 'resnorm', resnorm);
"""

# a variable fixed by equal bounds, as Osprey's gLCM fixes its phases and linewidths, and
# the offset's optimum above its upper bound; the tolerances set, as the gLCM sets them, so
# that both stop at the same point
FIXED_BOUND_CASE = LORENTZ + """
    o = optimset(optimset('lsqnonlin'), 'Display', 'off', 'Algorithm', 'levenberg-marquardt', ...
                 'TolFun', 1e-10, 'TolX', 1e-10);
    lo = [1 0.2 -1 -1]; hi = [10 0.2 1 0.02];
    [x, resnorm, ~, ~, info] = lsqcurvefit(L, [1, 0.2, 0.0, 0], ppm, y, lo, hi, o);
    out = struct('beta', x, 'resnorm', resnorm, 'iterations', info.iterations);
"""

# stopped by its evaluations: the count, the iterations and where it stops, as MATLAB's
CAPPED_CASE = """
    f = @(x) [x(1) - 1; 10 * (x(2) - x(1)^2)];
    o = optimoptions('lsqnonlin', 'Display', 'off', 'Algorithm', 'levenberg-marquardt', ...
                     'MaxFunctionEvaluations', 7);
    [x, ~, ~, flag, info] = lsqnonlin(f, [-1.2; 1], [], [], o);
    out = struct('x', x', 'flag', flag, 'count', info.funcCount, 'iterations', info.iterations);
"""

# as op_robustSpecReg calls it, on a matrix by columns, and the other shapes it accepts
NANMEDIAN_CASE = """
    D = [1 NaN 3; 4 5 NaN; 2 8 6; NaN 7 9];
    out = struct('cols', nanmedian(D), 'rows', nanmedian(D, 2)', ...
                 'vec', nanmedian([3 NaN 1 2]), 'allnan', isnan(nanmedian([NaN; NaN])));
"""

# deterministic input, so no seeded RNG has to agree across the two engines. The shapes
# cover every branch the shim has: even and odd length, several columns, a row vector,
# and an explicit n that both pads and truncates.
HILBERT_CASE = """
    t = (0:399)'/400;
    x = sin(2*pi*3*t) + 0.5*cos(2*pi*7*t) - 0.2*t.^2;
    even = hilbert(x);
    odd  = hilbert(x(1:399));
    mat  = hilbert([x, flipud(x)]);
    row  = hilbert(x(1:16)');
    padd = hilbert(x(1:16), 32);
    trun = hilbert(x, 100);
    out = struct('even_re', real(even)', 'even_im', imag(even)', ...
                 'odd_im', imag(odd)', 'mat_im', imag(mat(:,2))', ...
                 'row_im', imag(row), 'row_isrow', isrow(row), ...
                 'pad_im', imag(padd)', 'trun_im', imag(trun)');
"""

# headers and outright junk, which MATLAB does report as errors and the shim must leave
# alone; and clean numeric lines with trailing whitespace, which it must clear
SSCANF_CASE = """
    lines = {' $SEQPAR$', ' 997.  997.  997.,', ' 1.5  2.5  3.5', 'not a number', ...
             sprintf(' 0.61690E-01  0.15881E+01\\n'), ...
             sprintf(' 1.5  2.5   \\n'), ' 1.5  2.5 junk'};
    counts = zeros(1, numel(lines));
    errs   = zeros(1, numel(lines));
    for k = 1:numel(lines)
        [~, c, e] = sscanf(lines{k}, '%f', inf);
        counts(k) = c;
        errs(k)   = ~isempty(e);
    end
    out = struct('counts', counts, 'anyerr', errs);
"""


#**************#
#   relative   #
#**************#
def _worst(a, b):
    """Largest relative deviation between two parameter vectors."""
    return max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(a, b))


#***********#
#   truth   #
#***********#
@needs_octave
def test_octave_shim_recovers_truth(lorentz_data):
    """Runs with or without MATLAB: the shim must find the right answer regardless."""
    got = run_octave(NLINFIT_CASE, lorentz_data)

    for val, truth, tol in zip(got["beta"], [5, 0.12, 0.35, 0.2],
                               [0.05, 0.005, 0.005, 0.02]):
        assert abs(val - truth) < tol, f"{val} vs {truth}"
    assert 0 < got["mse"] < 1e-3


#*************#
#   nlinfit   #
#*************#
@needs_matlab
@needs_octave
def test_nlinfit_shim_matches_matlab(lorentz_data):
    """The parity check proper: same case, both engines, compared elementwise."""
    oct_out = run_octave(NLINFIT_CASE, lorentz_data)
    mat_out = run_matlab(NLINFIT_CASE, lorentz_data)

    # measured agreement on identical input is ~1e-8 relative; the gate sits just above
    # that, so a real regression trips it rather than being absorbed by slack
    worst = _worst(oct_out["beta"], mat_out["beta"])
    assert worst < 1e-6, (f"nlinfit shim diverges from MATLAB by {worst:.2e} relative\n"
                          f"  octave: {oct_out['beta']}\n  matlab: {mat_out['beta']}")

    # MSE feeds CRLB-style error bars, and matches to ~1e-11 on identical input
    rel = abs(oct_out["mse"] - mat_out["mse"]) / max(abs(mat_out["mse"]), 1e-12)
    assert rel < 1e-8, f"MSE differs by {rel:.2e}: {oct_out['mse']} vs {mat_out['mse']}"


#***************#
#   lsqnonlin   #
#***************#
@needs_matlab
@needs_octave
def test_lsqnonlin_shim_matches_matlab(lorentz_data):
    oct_out = run_octave(LSQNONLIN_CASE, lorentz_data)
    mat_out = run_matlab(LSQNONLIN_CASE, lorentz_data)

    worst = _worst(oct_out["beta"], mat_out["beta"])
    assert worst < 1e-5, (f"lsqnonlin diverges by {worst:.2e}\n"
                          f"  octave: {oct_out['beta']}\n  matlab: {mat_out['beta']}")

    rel = abs(oct_out["resnorm"] - mat_out["resnorm"]) / max(abs(mat_out["resnorm"]), 1e-12)
    assert rel < 1e-6, f"resnorm differs by {rel:.2e}"


#*****************#
#   lsqcurvefit   #
#*****************#
@needs_matlab
@needs_octave
def test_lsqcurvefit_shim_matches_matlab_with_bounds(lorentz_data):
    """Bounds are the part most likely to diverge, so they are exercised explicitly."""
    oct_out = run_octave(LSQCURVEFIT_CASE, lorentz_data)
    mat_out = run_matlab(LSQCURVEFIT_CASE, lorentz_data)

    assert oct_out["inbounds"] and mat_out["inbounds"], "a solver left the box"
    worst = _worst(oct_out["beta"], mat_out["beta"])
    assert worst < 1e-5, (f"lsqcurvefit diverges by {worst:.2e}\n"
                          f"  octave: {oct_out['beta']}\n  matlab: {mat_out['beta']}")


#******************#
#   short bounds   #
#******************#
@needs_matlab
@needs_octave
def test_lsqcurvefit_shim_takes_short_bounds_as_matlab(lorentz_data):
    oct_out = run_octave(SHORT_BOUNDS_CASE, lorentz_data)
    mat_out = run_matlab(SHORT_BOUNDS_CASE, lorentz_data)

    worst = _worst(oct_out["beta"], mat_out["beta"])
    assert worst < 1e-5, (f"lsqcurvefit diverges by {worst:.2e}\n"
                          f"  octave: {oct_out['beta']}\n  matlab: {mat_out['beta']}")


#***********************#
#   fixed and bounded   #
#***********************#
@needs_matlab
@needs_octave
def test_lsqcurvefit_shim_holds_fixed_and_bounded_variables_as_matlab(lorentz_data):
    """The width fixed and the offset ending on its bound: the same fit, in about as many
    iterations as MATLAB takes."""
    oct_out = run_octave(FIXED_BOUND_CASE, lorentz_data)
    mat_out = run_matlab(FIXED_BOUND_CASE, lorentz_data)

    assert mat_out["beta"][1] == 0.2 and mat_out["beta"][3] == 0.02, mat_out["beta"]
    worst = _worst(oct_out["beta"], mat_out["beta"])
    assert worst < 1e-5, (f"lsqcurvefit diverges by {worst:.2e}\n"
                          f"  octave: {oct_out['beta']}\n  matlab: {mat_out['beta']}")
    assert oct_out["iterations"] <= 2 * mat_out["iterations"], (oct_out, mat_out)


#************************#
#   evaluations capped   #
#************************#
@needs_matlab
@needs_octave
def test_lsqnonlin_shim_stops_at_the_evaluations_matlab_allows():
    oct_out = run_octave(CAPPED_CASE)
    mat_out = run_matlab(CAPPED_CASE)

    assert mat_out["flag"] == oct_out["flag"] == 0, (oct_out, mat_out)
    assert (oct_out["count"], oct_out["iterations"]) == (mat_out["count"], mat_out["iterations"])
    assert _worst(oct_out["x"], mat_out["x"]) < 1e-6, (oct_out, mat_out)


#***************#
#   nanmedian   #
#***************#
@needs_matlab
@needs_octave
def test_nanmedian_shim_matches_matlab():
    oct_out = run_octave(NANMEDIAN_CASE)
    mat_out = run_matlab(NANMEDIAN_CASE)

    assert oct_out == mat_out


#*************#
#   hilbert   #
#*************#
@needs_matlab
@needs_octave
def test_hilbert_shim_matches_matlab():
    """The shim reimplements a Signal Processing Toolbox function from its spec, so
    every shape it can be handed is compared elementwise against the real thing.
    """
    oct_out = run_octave(HILBERT_CASE)
    mat_out = run_matlab(HILBERT_CASE)

    assert oct_out["row_isrow"] == mat_out["row_isrow"], "row/column orientation differs"
    for key in ("even_re", "even_im", "odd_im", "mat_im", "row_im", "pad_im", "trun_im"):
        worst = max(abs(o - m) for o, m in zip(oct_out[key], mat_out[key]))
        assert worst < 1e-12, f"hilbert '{key}' diverges from MATLAB by {worst:.2e}"


#************#
#   sscanf   #
#************#
@needs_matlab
@needs_octave
def test_sscanf_shim_matches_matlab_on_partial_scans():
    """Adjudicates the one shim that shadows a built-in.

    It clears errmsg only when the scan stopped on trailing whitespace, which is where
    the two engines genuinely disagree: Octave flags a trailing newline as a failed
    conversion, MATLAB does not, and fgets supplies that newline on every line.
    """
    oct_out = run_octave(SSCANF_CASE)
    mat_out = run_matlab(SSCANF_CASE)

    assert oct_out["counts"] == mat_out["counts"], (
        f"conversion counts differ — octave {oct_out['counts']} vs matlab {mat_out['counts']}")
    assert oct_out["anyerr"] == mat_out["anyerr"], (
        "errmsg behaviour differs from MATLAB; the sscanf shim's premise is wrong\n"
        f"  octave errmsg set: {oct_out['anyerr']}\n"
        f"  matlab errmsg set: {mat_out['anyerr']}")


#***************#
#   toolboxes   #
#***************#
@needs_matlab
def test_matlab_has_the_required_toolboxes():
    """Fails loudly if the install is missing what Osprey needs, rather than later."""
    out = run_matlab("""
        out = struct('optim',  license('test','Optimization_Toolbox'), ...
                     'stats',  license('test','Statistics_Toolbox'), ...
                     'signal', license('test','Signal_Toolbox'));
    """)

    assert out["stats"], "Statistics and Machine Learning Toolbox missing (nlinfit/statset)"
    assert out["optim"], "Optimization Toolbox missing (lsqnonlin/lsqcurvefit)"

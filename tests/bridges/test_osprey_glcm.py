####################################################################################################
#                                       test_osprey_glcm.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. M.                                                                                   #
#                                                                                                  #
# Created: 26/11/26                                                                                #
#                                                                                                  #
# Purpose: Osprey's generalized linear-combination model through its own bridge: its model         #
#          procedures found and fitted to the basis set at hand, a fit of the challenge spectrum   #
#          as a uniform result in Octave, and the same fit in MATLAB where there is one; and the   #
#          fit against Osprey 3.0's own job pipeline in MATLAB.                                    #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import numpy as np
import pytest

from mrsuite import externals
from tests.conftest import CHALLENGE_BASIS, needs_matlab, needs_octave

pytestmark = pytest.mark.skipif(not externals.path("osprey-3").exists(),
                                reason="osprey-3 not fetched")

CHALLENGE_NAMES = ['Ala', 'Asc', 'Asp', 'Cr', 'GABA', 'GPC', 'GSH', 'Glc', 'Gln', 'Glu', 'Gly',
                   'Ins', 'Lac', 'Mac', 'NAA', 'NAAG', 'PCho', 'PCr', 'PE', 'Tau', 'sIns']


#********************************#
#   the procedures are osprey's   #
#********************************#
def test_the_procedures_are_ospreys_own():
    from mrsuite.bridges import osprey_glcm

    found = osprey_glcm.procedures()
    assert osprey_glcm.DEFAULT in found and "1Step_water" in found
    steps = osprey_glcm.procedure()
    assert [s["module"] for s in steps["Steps"]] == ["OptimReg", "OptimReg", "Model"]
    assert steps["basisset"]["mmdef"][0].startswith("which(")


#********************************************#
#   a procedure is fitted to the basis set    #
#********************************************#
def test_a_procedure_is_fitted_to_the_basis_set():
    """Osprey's include lists name Osprey's default metabolites, so the challenge basis set's
    Ins or Ala would be left out; the adapted steps fit every function the basis has, all but
    water, and the macromolecules only where the step itself fits them; a soft constraint
    stays only when the basis has every function it names."""
    from mrsuite.bridges import osprey_glcm

    original = osprey_glcm.procedure()
    steps = osprey_glcm.adapted(original, CHALLENGE_NAMES + ["H2O", "MM09", "Lip13a"])

    first, second, third = steps["Steps"]
    assert first["basisset"]["include"] == CHALLENGE_NAMES, "step 1: no MM or Lip, no water"
    assert second["basisset"]["include"] == CHALLENGE_NAMES + ["MM09", "Lip13a"]
    sc = third["parametrizations"]["metAmpl"]["sc"]
    assert sc["adj"] == [["NAAG"]] and sc["fix"] == [["NAA"]] and sc["ex"] == [[0.15]]
    assert len(original["Steps"][0]["basisset"]["include"]) == 18, "the original untouched"
    assert "sc" not in osprey_glcm.adapted(original, ["Cr", "NAA"])["Steps"][2][
        "parametrizations"]["metAmpl"], "no constraint left: none"


#****************************************************************#
#   a procedure the basis set holds is fitted as it is written   #
#****************************************************************#
def test_a_procedure_the_basis_set_holds_is_fitted_as_it_is_written():
    """Osprey's own basis sets hold more than its procedures list (Ala, Cit, Gly, ...);
    fitted too, they moved Cr and PCr by half on Osprey's PRESS example. Where the basis set
    holds every function the steps list, the procedure is Osprey's as written; one missing,
    and every step is fitted to the basis set's names."""
    from mrsuite.bridges import osprey_glcm

    original = osprey_glcm.procedure()
    listed = original["Steps"][1]["basisset"]["include"]
    assert osprey_glcm.adapted(original, ["Ala", "H2O", *listed, "Gly"]) == original

    steps = osprey_glcm.adapted(original, ["Ala", "H2O", *listed[1:]])
    assert steps["Steps"][0]["basisset"]["include"][0] == "Ala", "adapted, as without Asc"


#**************************************************#
#   constraints written flat are adapted as well   #
#**************************************************#
def test_constraints_written_flat_are_adapted_as_well():
    """Some of Osprey's procedures write their constraints flat, not as one row; read as a
    row, each name went apart into letters and every constraint was dropped."""
    from mrsuite.bridges import osprey_glcm

    original = osprey_glcm.procedure("1Step_Spline_invivo_Reg_soft_constraint")
    assert isinstance(original["Steps"][0]["parametrizations"]["metAmpl"]["sc"]["adj"][0], str)

    sc = osprey_glcm.adapted(original, CHALLENGE_NAMES)["Steps"][0]["parametrizations"][
        "metAmpl"]["sc"]

    assert "NAAG" in sc["adj"] and "Lip09" not in sc["adj"], "kept where the basis has them"
    assert sc["fix"][sc["adj"].index("NAAG")] == "NAA"
    assert len({len(sc[key]) for key in ("adj", "fix", "fix_factor", "ex", "sd")}) == 1


#*********************************************#
#   osprey's own mm need the water function    #
#*********************************************#
def test_ospreys_own_macromolecules_need_the_water_function(spectrum):
    from mrsuite.bridges import osprey_glcm

    with pytest.raises(ValueError, match="H2O"):
        osprey_glcm.fit(spectrum, CHALLENGE_BASIS, mm="osprey")
    with pytest.raises(ValueError, match="'basis' or 'osprey'"):
        osprey_glcm.fit(spectrum, CHALLENGE_BASIS, mm="none")


#********************************#
#   a fit is a uniform result     #
#********************************#
# Osprey's one-step regularised procedure: 2 s under Octave on the Mac, where the three-step
# default with its regularisation search takes 14 s (MATLAB: 0.5 s and 4 s)
ONE_STEP = "1Step_Spline_invivo_Reg"


@needs_octave
def test_a_fit_is_a_uniform_result(spectrum):
    """The challenge spectrum with its own basis set, under Octave: amplitudes back in the
    data's units with their CRLBs, NAA among the strongest, and the call in the provenance."""
    from mrsuite.bridges import osprey_glcm

    result = osprey_glcm.fit(spectrum, CHALLENGE_BASIS, model=ONE_STEP)

    assert result.method == "osprey_glcm:Osprey_gLCM" and result.metabolites == CHALLENGE_NAMES
    raw, ratio = result.concentrations["raw"], result.concentrations["internal"]
    assert all(np.isfinite(v) and v >= 0 for v in raw.values())
    ranked = sorted(ratio, key=lambda n: -ratio[n])
    assert "NAA" in ranked[:2], ranked[:4]
    tcr = raw["Cr"] + raw["PCr"]
    assert ratio == pytest.approx({m: v / tcr for m, v in raw.items()}, rel=1e-12)
    assert 0 < result.uncertainties["percentage"]["NAA"] < 10
    assert result.raw["steps"] == 1 and result.raw["scale"] > 0 and result.raw["model"] == ONE_STEP
    assert set(result.qc) == {"aic", "bic", "residual"}
    assert result.provenance[-1]["Program"] == "Osprey gLCM"
    assert result.provenance[-1]["Method"] == "Osprey_gLCM"
    assert '"mm": "basis"' not in result.provenance[-1]["Details"], "the default is not written"
    assert f'"model": "{ONE_STEP}"' in result.provenance[-1]["Details"]


#*********************************#
#   a changed procedure is taken   #
#*********************************#
@needs_octave
def test_a_changed_procedure_is_taken(spectrum):
    """A procedure as a dict, changed, is written out and taken: here with the knot spacing of
    its spline baseline doubled (the unregularised one-step procedure, 1Step_Spline_invivo,
    fails in Osprey itself for want of parametrizations)."""
    from mrsuite.bridges import osprey_glcm

    changed = osprey_glcm.procedure(ONE_STEP)
    changed["Steps"][0]["fit_opts"]["baseline"]["dkntmn"] *= 2
    result = osprey_glcm.fit(spectrum, CHALLENGE_BASIS, model=changed)
    assert result.raw["steps"] == 1, "the procedure as fitted, its file gone with its folder"
    assert result.raw["model"]["Steps"][0]["fit_opts"]["baseline"]["dkntmn"] == \
        pytest.approx(0.1334)


#*****************************************#
#   octave fits as matlab fits, broadly    #
#*****************************************#
@needs_octave
@needs_matlab
def test_octave_fits_as_matlab_does(spectrum, monkeypatch):
    """The same fit on both runtimes: MATLAB's lsqnonlin against MRSuite's Octave stand-in,
    which steps as MATLAB's does on the same analytic Jacobian, so the two end at the same
    minimum (4 Dec, challenge dataset 1: every ratio to tCr the same to five digits)."""
    pytest.importorskip("matlab.engine")
    from mrsuite.bridges import osprey_glcm

    octave = osprey_glcm.fit(spectrum, CHALLENGE_BASIS, model=ONE_STEP)
    monkeypatch.setattr(osprey_glcm, "bridge", osprey_glcm.Osprey3Bridge(runtime="matlab"))
    osprey_glcm._basis.cache_clear()
    matlab = osprey_glcm.fit(spectrum, CHALLENGE_BASIS, model=ONE_STEP)

    for name in ("NAA", "Cr", "PCr", "Glu", "Ins"):
        assert octave.concentrations["internal"][name] == pytest.approx(
            matlab.concentrations["internal"][name], rel=1e-3), name


#************#
#   matlab   #
#************#
# Osprey 3.0's own example job (exampledata/sdat/UnEdited/jobSDAT.m) as it ships, with the
# gLCM and its default model procedures, for its sub-01 alone and with no T1
PRESS = (externals.path("osprey-3") / "exampledata" / "sdat" / "UnEdited" / "sub-01" / "ses-01"
         / "mrs")
JOB = """
seqType = 'unedited'; editTarget = {{'none'}}; dataScenario = 'invivo';
opts.SpecReg = 'RobSpecReg'; opts.SubSpecAlignment.mets = 'L2Norm';
opts.ECC.raw = 1; opts.ECC.mm = 1;
opts.saveLCM = 0; opts.savejMRUI = 0; opts.saveVendor = 0; opts.saveNII = 0; opts.savePDF = 0;
opts.exportParams.flag = 0; opts.exportParams.path = '';
opts.fit.method = 'Osprey_gLCM';
defaults = fullfile('Osprey_gLCM', 'fitClass', 'model-procedures', 'defaults');
opts.fit.ModelProcedure.metab = {{which(fullfile(defaults, ...
    '3Step_Spline_invivo_Reg_Optim_Full_soft_constraint.json'))}};
opts.fit.ModelProcedure.ref = {{which(fullfile(defaults, '1Step_water.json'))}};
opts.img.deface = 1;
files = {{'{act}'}}; files_ref = {{'{ref}'}}; files_w = {{}}; files_mm = {{}}; files_nii = {{}};
file_stat = ''; outputFolder = '{out}';
"""


#*************************************************************#
#   the fit gives what ospreys own pipeline gives in matlab   #
#*************************************************************#
@needs_matlab
@pytest.mark.skipif(not PRESS.is_dir(), reason="osprey-3 not fetched")
def test_the_fit_gives_what_ospreys_own_pipeline_gives_in_matlab(tmp_path, monkeypatch):
    """OspreyJob, OspreyLoad, OspreyProcess and OspreyFit of the 3.0 branch in MATLAB, with
    SPM12 on the path as Osprey's toolbox check asks; then the bridge, on MATLAB too, given
    the spectrum that pipeline fitted, Osprey's ppm at its centre, and the basis set as
    Osprey_gLCM reads it from the file, with Osprey's macromolecules: every amplitude and
    every CRLB the same (25 Dec: to the last digit)."""
    pytest.importorskip("matlab.engine")
    from mrsuite.bridges import osprey_glcm
    from tests.octave.conftest import spm12_for_matlab

    (tmp_path / "jobPRESS.m").write_text(JOB.format(
        act=PRESS / "sub-01_ses-01_press" / "sub-01_PRESS_35_act.sdat",
        ref=PRESS / "sub-01_ses-01_press-ref" / "sub-01_PRESS_35_ref.sdat",
        out=tmp_path / "derivatives"))
    bridge = osprey_glcm.Osprey3Bridge(runtime="matlab")
    monkeypatch.setattr(osprey_glcm, "bridge", bridge)
    session = bridge.octave
    try:
        session.eval(f"addpath('{spm12_for_matlab()}'); cd('{tmp_path}'); "
                     "MRSCont = OspreyFit(OspreyProcess(OspreyLoad(OspreyJob('jobPRESS.m'))));")
        session.eval("m = MRSCont.fit.results.metab{1}; last = m.Model{end}; "
                     "fitted = logical(m.BasisSets.includeInFit(end, :)); "
                     "mrsuite_names = m.BasisSets.names(fitted); "
                     "mrsuite_ampl = last.parsOut.metAmpl; mrsuite_crlb = last.rawCRLB.metAmpl; "
                     "mrsuite_data = MRSCont.processed.metab{1}; "
                     "B = load(MRSCont.fit.basisSet); "
                     "B = fit_sortBasisSet(recalculateBasisSpecs(B.BASIS));")
        names = [str(n) for n in np.ravel(session.pull("mrsuite_names"))]
        ampl, crlb = (np.ravel(session.pull(v)) for v in ("mrsuite_ampl", "mrsuite_crlb"))
        data = session.pull("mrsuite_data")
        bridge.centre_ppm = float(np.ravel(data["centerFreq"])[0])

        ours = osprey_glcm.fit(bridge.codec.fida2nifti(data), session.pull("B"), mm="osprey")
    finally:
        session.exit()

    assert ours.metabolites == names and len(names) == 29
    np.testing.assert_allclose(np.ravel(ours.raw["parsOut"]["metAmpl"]), ampl, rtol=1e-9,
                               atol=1e-12)
    np.testing.assert_allclose(np.ravel(ours.raw["rawCRLB"]["metAmpl"]), crlb, rtol=1e-9,
                               atol=1e-12)

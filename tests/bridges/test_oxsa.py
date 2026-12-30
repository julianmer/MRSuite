####################################################################################################
#                                           test_oxsa.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-11-09                                                                              #
#                                                                                                  #
# Purpose: Fitting with OXSA's AMARES. The result mapping is asserted on what the driver           #
#          returns, the refusals happen before Octave is needed, and synthetic 31P peaks pin the   #
#          orientation and the ppm convention: a shift counted from the carrier, as OXSA counts;   #
#          and the fit against OXSA's own phantom and cardiac CSI examples in MATLAB.              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import numpy as np
import pytest

from nifti_mrs.create_nmrs import gen_nifti_mrs

from mrsuite import externals, io, mrsi
from mrsuite.bridges import oxsa
from mrsuite.core.result import FitResult
from mrsuite.octave.toolbox import Toolbox
from tests.conftest import needs_matlab, needs_octave

# two 31P peaks as OXSA's three tables: PCr at the carrier, the reference, and Pi 4.8 ppm up
TWO_PEAKS = {
    "bounds": [
        {"peakName": "PCr", "chemShift": [-1.0, 1.0], "linewidth": [5.0, 100.0],
         "amplitude": [0.0, np.inf], "phase": [0.0, 360.0], "chemShiftDelta": [],
         "amplitudeRatio": []},
        {"peakName": "Pi", "chemShift": [3.5, 6.0], "linewidth": [5.0, 100.0],
         "amplitude": [0.0, np.inf], "phase": [0.0, 360.0], "chemShiftDelta": [],
         "amplitudeRatio": []}],
    "initialValues": [
        {"peakName": "PCr", "chemShift": 0.0, "linewidth": 20.0, "amplitude": 1.0, "phase": 0.0},
        {"peakName": "Pi", "chemShift": 4.8, "linewidth": 20.0, "amplitude": 1.0, "phase": 0.0}],
    "priorKnowledge": [
        {"peakName": "PCr", "multiplet": [], "chemShiftDelta": [], "amplitudeRatio": [],
         "G_linewidth": [], "G_amplitude": [], "G_phase": 1, "G_chemShiftDelta": [], "refPeak": 1},
        {"peakName": "Pi", "multiplet": [], "chemShiftDelta": [], "amplitudeRatio": [],
         "G_linewidth": [], "G_amplitude": [], "G_phase": 1, "G_chemShiftDelta": [], "refPeak": 0}],
}


# NAA's singlet on 1H data centred at 4.65 ppm: 2.01 ppm is -2.64 ppm from the carrier
NAA_PRIOR = {
    "bounds": [{"peakName": "NAA", "chemShift": [-3.0, -2.3], "linewidth": [2.0, 30.0],
                "amplitude": [0.0, np.inf], "phase": [0.0, 360.0], "chemShiftDelta": [],
                "amplitudeRatio": []}],
    "initialValues": [{"peakName": "NAA", "chemShift": -2.64, "linewidth": 8.0, "amplitude": 1.0,
                       "phase": 0.0}],
    "priorKnowledge": [{"peakName": "NAA", "multiplet": [], "chemShiftDelta": [],
                        "amplitudeRatio": [], "G_linewidth": [], "G_amplitude": [], "G_phase": 1,
                        "G_chemShiftDelta": [], "refPeak": 1}],
}


#***********#
#   peaks   #
#***********#
def _peaks(n, dwell, f0, lines, damping=20.0):
    """Lorentzian peaks at ppm from the carrier, in NIfTI-MRS's orientation, as 31P data."""
    t = np.arange(n) * dwell
    fid = sum(a * np.exp((2j * np.pi * ppm * f0 - np.pi * damping) * t) for ppm, a in lines)
    fid += 1e-3 * np.random.default_rng(0).normal(size=n)
    return gen_nifti_mrs(fid.reshape(1, 1, 1, -1).astype(np.complex64), dwell, f0, nucleus="31P")


#*************#
#   mapping   #
#*************#
def test_result_maps_what_the_driver_returns():
    out = {"names": ["PCr", "Pi"],
           "results": {"amplitude": np.array([2.0, 1.0]), "chemShift": np.array([0.1, 4.9]),
                       "linewidth": np.array([20.0, 25.0]), "phase": np.array([10.0, 10.0])},
           "crb": {"amplitude": np.array([0.02, 0.05]), "chemShift": np.array([0.001, 0.002]),
                   "linewidth": np.array([0.5, 0.8]), "phase": np.array([1.0, 1.0])},
           "offset": 0.3, "reference": np.array([[1.0]]), "exitflag": 1.0, "iterations": 7.0,
           "relative_norm": 0.01, "residual_norm": 3.0}

    result = oxsa._result(out, centre=0.0)

    assert isinstance(result, FitResult) and result.method == "oxsa:AMARES"
    assert result.conc("raw") == {"PCr": 2.0, "Pi": 1.0}
    assert result.conc("internal")["Pi"] == 0.5
    assert result.crlb("raw")["Pi"] == 0.05
    assert result.crlb("percentage")["Pi"] == pytest.approx(5.0)
    assert result.qc == {"relative_norm": 0.01, "iterations": 7.0, "exitflag": 1.0}
    assert result.raw["ppm"]["Pi"] == pytest.approx(4.9) and result.raw["offset"] == 0.3


#*****************************************#
#   one peak and no reference still map   #
#*****************************************#
def test_one_peak_and_no_reference_still_map():
    """A single peak comes back from Octave as scalars and a bare name; no reference peak,
    no internal scaling; a bound OXSA could not compute is no percentage."""
    out = {"names": "Peak1", "results": {"amplitude": 3.0, "chemShift": 0.0, "linewidth": 9.0,
                                         "phase": 0.0},
           "crb": {"amplitude": np.nan, "chemShift": np.nan, "linewidth": np.nan, "phase": np.nan},
           "offset": 0.0, "reference": np.zeros((0, 0)), "exitflag": 1.0, "iterations": 3.0,
           "relative_norm": 0.2, "residual_norm": 1.0}

    result = oxsa._result(out, centre=4.65)

    assert result.metabolites == ["Peak1"] and result.conc("raw") == {"Peak1": 3.0}
    assert "internal" not in result.concentrations and "percentage" not in result.uncertainties
    assert result.raw["ppm"]["Peak1"] == 4.65


#***************************************#
#   non finite amplitudes are refused   #
#***************************************#
def test_non_finite_amplitudes_are_refused():
    out = {"names": ["A"], "results": {"amplitude": np.array([np.nan]), "chemShift": [0.0],
                                       "linewidth": [1.0], "phase": [0.0]},
           "crb": {"amplitude": [0.0]}, "reference": [], "exitflag": 1.0, "iterations": 1.0,
           "relative_norm": 1.0, "residual_norm": 1.0}
    with pytest.raises(ValueError, match="non-finite"):
        oxsa._result(out)


#*************#
#   refused   #
#*************#
def test_what_cannot_be_fitted_is_refused_before_octave_is_needed():
    coils = gen_nifti_mrs(np.ones((1, 1, 1, 64, 2), complex), 1 / 2000, 120.3,
                          dim_tags=["DIM_COIL", None, None])
    with pytest.raises(ValueError, match="single spectra"):
        oxsa.fit(coils, "PK_SinglePeak")


#**********#
#   fits   #
#**********#
@needs_octave
def test_two_peaks_come_back_with_their_amplitudes_and_shifts():
    """PCr at the carrier and Pi 4.8 ppm up, 2:1: the shifts are counted from the carrier
    as OXSA counts them, and the ratio over the reference PCr is a half."""
    n, dwell, f0 = 2048, 1 / 5000.0, 120.3
    data = _peaks(n, dwell, f0, ((0.0, 2.0), (4.8, 1.0)))

    out = oxsa.fit(data, TWO_PEAKS)

    assert out.metabolites == ["PCr", "Pi"]
    assert out.conc("raw")["PCr"] == pytest.approx(2.0, rel=0.02)
    assert out.conc("internal")["Pi"] == pytest.approx(0.5, rel=0.02)
    assert out.raw["parameters"]["chemShift"][1] == pytest.approx(4.8, abs=0.02)
    assert out.raw["parameters"]["linewidth"][0] == pytest.approx(20.0, rel=0.1)
    assert 0.0 < out.crlb("percentage")["Pi"] < 5.0
    assert out.qc["relative_norm"] < 0.01


#*******************************************************************#
#   a shipped prior fits a single peak and the history names oxsa   #
#*******************************************************************#
@needs_octave
def test_a_shipped_prior_fits_a_single_peak_and_the_history_names_oxsa():
    n, dwell, f0 = 1024, 1 / 5000.0, 120.3
    data = _peaks(n, dwell, f0, ((0.3, 1.5),))

    out = oxsa.fit(data, "PK_SinglePeak")

    assert out.metabolites == ["Peak1"]
    assert out.conc("raw")["Peak1"] == pytest.approx(1.5, rel=0.02)
    assert out.raw["parameters"]["chemShift"][0] == pytest.approx(0.3, abs=0.02)
    assert out.provenance[-1]["Program"] == "OXSA"


#********************************************#
#   naa is found where naa is on real data   #
#********************************************#
@needs_octave
def test_naa_is_found_where_naa_is_on_real_data(spectrum):
    """The challenge spectrum as stored, centred at 4.65 ppm: OXSA's shift from the carrier
    puts NAA at 2.01 ppm, which pins the orientation against NIfTI-MRS data, not against
    a signal made with the same formula."""
    out = oxsa.fit(spectrum, NAA_PRIOR)

    assert out.raw["ppm"]["NAA"] == pytest.approx(2.01, abs=0.03)
    assert out.conc("raw")["NAA"] > 0


#***************************************#
#   priors offered stand on their own   #
#***************************************#
@needs_octave
def test_priors_offered_stand_on_their_own():
    offered = oxsa.priors()
    assert {"PK_3T_Cardiac", "PK_7T_Cardiac", "PK_7T_Liver", "PK_SinglePeak"} <= set(offered)
    assert not any(name.endswith("_chooseInit") for name in offered)


#**********************************************#
#   every prior offered is one oxsa can make   #
#**********************************************#
@needs_octave
def test_every_prior_offered_is_one_oxsa_can_make():
    """Each set ``priors`` offers, made by OXSA in the toolbox's session: its multi-peak sets
    call helpers in utils/, beside main/, which OXSA's startup.m puts on the path too."""
    for name in oxsa.priors():
        oxsa.toolbox.octave.eval(f"evalc('AMARES.priorKnowledge.{name}();');")


#*************************************************#
#   a prior oxsa lacks is refused with its list   #
#*************************************************#
@needs_octave
def test_a_prior_oxsa_lacks_is_refused_with_its_list():
    data = _peaks(512, 1 / 5000.0, 120.3, ((0.0, 1.0),))
    with pytest.raises(RuntimeError, match="no prior knowledge 'PK_Brain'.*PK_7T_Cardiac"):
        oxsa.fit(data, "PK_Brain")


#******************************************************************#
#   the fit gives what oxsas own phantom example gives in matlab   #
#******************************************************************#
@needs_matlab
def test_the_fit_gives_what_oxsas_own_phantom_example_gives_in_matlab(monkeypatch):
    """OXSA's examples/example_phantomData.m as it ships, in MATLAB: AMARES.amares on voxel 3
    of its 31P phantom, its single-peak prior, its begin time and expected offset; then the
    bridge, on MATLAB too, given that voxel's FID as AMARES.amares takes it out of the spec:
    every fitted value and bound the same (25 Dec: to the last digit; amaresFit alone, as
    the bridge called it before, ended 7 % lower in a worse minimum)."""
    pytest.importorskip("matlab.engine")
    monkeypatch.setattr(oxsa, "toolbox", Toolbox("oxsa", "OXSA", drivers=("oxsa",),
                                                   runtime="matlab"))
    session = oxsa.toolbox.octave
    try:
        session.eval(f"load('{externals.ensure('oxsa') / 'sample-data' / 'sampleData.mat'}'); "
                     "own = AMARES.amares(spec, 1, 3, 4.7038e-4, 0, "
                     "AMARES.priorKnowledge.PK_SinglePeak, 0, 'quiet', true); "
                     "own = rmfield(own, {'fitStatus', 'resFigureHandle'}); "
                     "fid = specInvFft(double(spec.spectra{1}(:, 3))); "
                     "dwell = spec.dwellTime; f0 = spec.imagingFrequency;")
        own, fid = session.pull("own"), np.ravel(session.pull("fid")).astype(complex)
        data = gen_nifti_mrs(fid.reshape(1, 1, 1, -1), float(session.pull("dwell")),
                             float(session.pull("f0")), nucleus="31P")

        ours = oxsa.fit(data, "PK_SinglePeak", begin_time=4.7038e-4)
    finally:
        session.exit()

    fitted, bounds = ours.raw["parameters"], ours.raw["bounds"]
    for key, name in (("amplitude", "Amplitudes"), ("chemShift", "ChemicalShifts"),
                      ("linewidth", "Linewidths"), ("phase", "Phases")):
        assert fitted[key] == pytest.approx(np.ravel(own[name]), rel=1e-9), key
        assert bounds[key] == pytest.approx(np.ravel(own[f"Standard_deviation_of_{name}"]),
                                            rel=1e-9), key
    assert ours.raw["offset"] == pytest.approx(float(own["offsetPPM"]), rel=1e-12)


# OXSA's 3 T cardiac CSI as it ships (sample-data/csi-3tCardiac): series 22's one DICOM
CSI = sorted((externals.path("oxsa") / "sample-data" / "csi-3tCardiac")
             .glob(".MR..0022.0001.*.IMA"))


#**************************************************************#
#   the fit gives what oxsas own csi example gives in matlab   #
#**************************************************************#
@needs_matlab
@pytest.mark.skipif(not CSI, reason="oxsa not fetched")
def test_the_fit_gives_what_oxsas_own_csi_example_gives_in_matlab(monkeypatch):
    """OXSA's examples/example_loadCsiData.m in MATLAB, as it ships: its startup, its DICOM
    reader, AMARES.amares on voxel 9676 with its 3 T cardiac prior, begin time and expected
    offset; then MRSuite's own way: the DICOM through spec2nii, the voxel out of the grid
    with mrsi.voxels, and the bridge on MATLAB. The same voxel ((11, 14, 9) from 0, as
    OXSA's 9676 counts in MATLAB's order) and the same fit, to the float32 the NIfTI holds
    the data in (25 Dec: amplitudes 3e-8 apart). OXSA's reader asks for the header's
    SoftwareVersion, which MATLAB's dicominfo now names SoftwareVersions: it is copied."""
    pytest.importorskip("matlab.engine")
    pytest.importorskip("spec2nii")
    native = Toolbox("oxsa", "OXSA", runtime="matlab").octave
    try:
        native.eval(f"cd('{externals.path('oxsa')}'); startup; "
                    f"info = SiemensCsaParse('{CSI[0]}'); "
                    "info.SoftwareVersion = info.SoftwareVersions; ss = Spectro.Spec(info); "
                    "own = AMARES.amares(ss, 1, 9676, 4.7e-4, 5, "
                    "AMARES.priorKnowledge.PK_3T_Cardiac, 0, 'quiet', true); "
                    "own = rmfield(own, {'fitStatus', 'resFigureHandle'});")
        own = native.pull("own")
    finally:
        native.exit()
    grid = next(iter(io.load(CSI[0], format="dicom").values()))
    mask = np.zeros(grid.list()[0].shape[:3], bool)
    mask[11, 14, 9] = True
    spectra, _ = mrsi.voxels(grid, mask=mask)
    monkeypatch.setattr(oxsa, "toolbox", Toolbox("oxsa", "OXSA", drivers=("oxsa",),
                                                   runtime="matlab"))
    try:
        ours = oxsa.fit(spectra.list()[0], "PK_3T_Cardiac", begin_time=4.7e-4, exp_offset=5)
    finally:
        oxsa.toolbox.octave.exit()

    amplitudes = np.ravel(own["Amplitudes"])
    assert ours.raw["parameters"]["amplitude"] == pytest.approx(
        amplitudes, abs=1e-6 * amplitudes.max())
    assert ours.raw["parameters"]["chemShift"] == pytest.approx(
        np.ravel(own["ChemicalShifts"]), abs=1e-6)
    assert ours.raw["offset"] == pytest.approx(float(own["offsetPPM"]), abs=1e-9)


#************************************************************#
#   under octave the csi example fits as it fits in matlab   #
#************************************************************#
@needs_octave
@pytest.mark.skipif(not CSI, reason="oxsa not fetched")
def test_under_octave_the_csi_example_fits_as_it_fits_in_matlab():
    """The CSI example above through the bridge under Octave, against the amplitudes MATLAB
    gives (30 Dec). Its last two peaks end on their 20 Hz linewidth bound, and Octave's former
    damped loop left them 7 and 8 % low; MRSuite's trust-region-reflective stand-in, the
    algorithm OXSA's lsqcurvefit runs in MATLAB, brings every amplitude within 0.3 %. What
    remains is MATLAB's own inexact steps: OXSA asks for conjugate gradients with a diagonal
    preconditioner (PrecondBandWidth 0), which MATLAB does not document further."""
    pytest.importorskip("spec2nii")
    grid = next(iter(io.load(CSI[0], format="dicom").values()))
    mask = np.zeros(grid.list()[0].shape[:3], bool)
    mask[11, 14, 9] = True
    spectra, _ = mrsi.voxels(grid, mask=mask)

    ours = oxsa.fit(spectra.list()[0], "PK_3T_Cardiac", begin_time=4.7e-4, exp_offset=5)

    matlab = [0.116115, 0.232229, 0.116115, 0.390637, 0.390637, 0.270263, 0.270263, 0.653004,
              0.225380, 0.267598, 0.208381]
    assert ours.raw["parameters"]["linewidth"][-2:] == pytest.approx([20.0, 20.0])
    assert ours.raw["parameters"]["amplitude"] == pytest.approx(matlab, rel=3e-3)

####################################################################################################
#                                        test_lcmodel.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-08                                                                              #
#                                                                                                  #
# Purpose: Fitting with LCModel through PyLCModel. LCModel is an external binary, so these         #
#          skip when it is not resolvable rather than failing, and the fit is asserted on          #
#          what a spectrum must physically look like rather than on stored numbers.                #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import numpy as np
import pytest

from nifti_mrs_plus import NIfTI_MRS_Plus
from mrsuite.bridges import lcmodel
from mrsuite.core.result import FitResult

from tests.conftest import CHALLENGE, CHALLENGE_BASIS


#***********#
#   ready   #
#***********#
def _available():
    """Whether an LCModel binary can be resolved without downloading or building."""
    try:
        from lcmodel_wrapper import binaries
        binaries.resolve_executable(allow_download=False, allow_build=False)
        return True
    except Exception:                          # noqa: BLE001 - any failure means absent
        return False


needs_lcmodel = pytest.mark.skipif(not _available(), reason="no cached LCModel binary")
pytestmark = needs_lcmodel


#***********#
#   parse   #
#***********#
def test_to_result_maps_a_parsed_coord():
    """The .coord carries both scalings and LCModel's own QC, so all of it should land."""
    parsed = (["NAA", "Cr+PCr"], [8.33, 5.96], [3.0, 2.0], [1.397, 1.0],
              0.032, 35.0, -0.002, 12.0)

    out = lcmodel.to_result(parsed)

    assert isinstance(out, FitResult) and out.method == "lcmodel:LCModel"
    assert out.conc("raw")["NAA"] == 8.33
    assert out.conc("internal")["NAA"] == 1.397     # /Cr+PCr, as LCModel reports it
    assert out.crlb("percentage")["NAA"] == 3.0
    assert out.qc == {"fwhm_ppm": 0.032, "snr": 35.0}
    assert out.raw["phase"] == 12.0


#****************#
#   missing qc   #
#****************#
def test_absent_qc_is_omitted_rather_than_faked():
    parsed = (["NAA"], [8.33], [3.0], [1.4], None, None, None, None)

    assert lcmodel.to_result(parsed).qc == {}


#*********#
#   fit   #
#*********#
def test_a_basis_lcmodel_cannot_read_is_an_error_not_an_empty_fit(spectrum, tmp_path):
    """LCModel reads the basis in Fortran's fixed columns; blanks between the values shift
    them, and LCModel says so in the .coord rather than failing."""
    text = open(CHALLENGE_BASIS).read()
    spaced = "\n".join(" ".join(line[i:i + 13] for i in range(0, len(line), 13))
                       if line[:1] == " " and "E" in line and "=" not in line and "$" not in line
                       else line for line in text.splitlines())
    broken = tmp_path / "spaced.BASIS"
    broken.write_text(spaced + "\n")

    with pytest.raises(RuntimeError, match=r"LCModel fitted nothing: .*FATAL"):
        lcmodel.fit(spectrum, str(broken))


#***************************#
#   a fit runs end to end   #
#***************************#
def test_a_fit_runs_end_to_end(spectrum):
    """Asserted on physiology, not on stored numbers: a mis-scaled or mirrored spectrum
    still fits and still returns finite values, but not with these ratios."""
    out = lcmodel.fit(spectrum, CHALLENGE_BASIS)

    assert out.method == "lcmodel:LCModel"
    tcr = out.conc("internal")
    assert 1.0 < tcr["NAA"] < 2.0, f"NAA/tCr = {tcr['NAA']}, physiologically ~1.5"
    assert tcr["Cr+PCr"] == pytest.approx(1.0), "the reference is itself by definition"
    assert 0 < out.crlb("percentage")["NAA"] < 20


#***********#
#   batch   #
#***********#
def test_a_batch_gives_one_result_per_spectrum(spectra):
    out = lcmodel.fit(spectra, CHALLENGE_BASIS)

    assert isinstance(out, list) and len(out) == len(spectra)
    # the same spectrum twice, so the fits must agree
    assert out[0].conc("raw")["NAA"] == pytest.approx(out[1].conc("raw")["NAA"])


#*************#
#   control   #
#*************#
def test_a_control_file_given_is_the_one_fitted_with(spectrum, tmp_path):
    """PyLCModel's own control as a file fits as no file does; the same with a stiffer
    baseline (DKNTMN, LCModel's knot spacing) fits otherwise."""
    from lcmodel_wrapper import control

    own = control.build_control(str(CHALLENGE_BASIS), spectrum.shape[3],
                                1 / spectrum.dwelltime, spectrum.spectrometer_frequency[0])
    (tmp_path / "own.control").write_text("\n".join(own) + "\n")
    (tmp_path / "stiff.control").write_text("\n".join([*own[:-1], "dkntmn=0.6", "$END"]))

    plain = lcmodel.fit(spectrum, CHALLENGE_BASIS).conc("raw")
    assert lcmodel.fit(spectrum, CHALLENGE_BASIS, control=tmp_path / "own.control") \
        .conc("raw") == pytest.approx(plain)
    assert lcmodel.fit(spectrum, CHALLENGE_BASIS, control=tmp_path / "stiff.control") \
        .conc("raw") != pytest.approx(plain)


#********************#
#   a study's file   #
#********************#
def test_a_study_control_file_runs_as_written_and_is_refused_for_other_data(spectrum, tmp_path):
    """Its own basis and fit range stand unless given; made for other data, it is an error,
    not a fit read with the wrong points and dwell time."""
    from lcmodel_wrapper import control

    own = control.build_control(str(CHALLENGE_BASIS), spectrum.shape[3],
                                1 / spectrum.dwelltime, spectrum.spectrometer_frequency[0],
                                ppmlim=(1.8, 4.0))
    (tmp_path / "narrow.control").write_text("\n".join(own) + "\n")

    narrow = lcmodel.fit(spectrum, control=tmp_path / "narrow.control").conc("raw")
    assert narrow == pytest.approx(lcmodel.fit(spectrum, CHALLENGE_BASIS, ppmlim=(1.8, 4.0))
                                   .conc("raw")), "the file's basis and range, as written"
    assert narrow != pytest.approx(lcmodel.fit(spectrum, control=tmp_path / "narrow.control",
                                               ppmlim=(0.5, 4.2)).conc("raw")), "unless given"

    other = [f"nunfil={2 * spectrum.shape[3]}" if line.startswith("nunfil=") else line
             for line in own]
    (tmp_path / "other.control").write_text("\n".join(other) + "\n")
    with pytest.raises(ValueError, match="the control file is for other data: nunfil="):
        lcmodel.fit(spectrum, control=tmp_path / "other.control")


#*******************#
#   water scaling   #
#*******************#
def test_water_scaled_concentrations_are_filed_as_molarity(spectrum):
    """With a reference LCModel's column is mM, so it must land where FSL-MRS files
    water-scaled values: comparing conc('raw') across the two would compare different
    physical quantities."""
    out = lcmodel.fit(spectrum, CHALLENGE_BASIS, water=spectrum)

    assert "molarity" in out.concentrations and "raw" not in out.concentrations
    assert out.conc("molarity")["NAA"] > 0


#***********#
#   water   #
#***********#
def test_a_mismatched_number_of_references_is_rejected(spectra, spectrum):
    three = NIfTI_MRS_Plus([spectrum.copy() for _ in range(3)])

    with pytest.raises(ValueError, match="water gives 3 for 2 spectra"):
        lcmodel.fit(spectra, CHALLENGE_BASIS, water=three)


#***************#
#   save path   #
#***************#
def test_save_path_leaves_the_lcmodel_files_behind(spectrum, tmp_path):
    """The .coord and .ps are what you inspect when a fit looks wrong: kept in save_path,
    in the call's own folder."""
    lcmodel.fit(spectrum, CHALLENGE_BASIS, save_path=str(tmp_path))

    [folder] = tmp_path.glob("lcmodel_*")
    assert (folder / "temp0.coord").exists()
    assert (folder / "temp0.raw").exists()


#*****************************************#
#   save path with workers side by side   #
#*****************************************#
def test_a_save_path_shared_by_workers_keeps_each_spectrum_its_own_fit(spectrum, tmp_path):
    """Spread over processes, each part of the batch numbers its files from temp0: in one
    folder they would read each other's. Each spectrum keeps its own files and its own fit,
    the one it gets fitted alone."""
    from fsl_mrs.utils import mrs_io

    items = [mrs_io.read_FID(CHALLENGE) for _ in range(4)]
    for item in items[1::2]:                                       # four spectra, two alike
        item[:] = item[:] * 2
    batch = NIfTI_MRS_Plus(items)

    out = lcmodel.fit(batch, CHALLENGE_BASIS, save_path=str(tmp_path), workers=2)

    assert len(list(tmp_path.rglob("temp*.coord"))) == 4           # one each, none overwritten
    alone = [lcmodel.fit(item, CHALLENGE_BASIS) for item in batch.list()]
    for ours, own in zip(out, alone):
        assert ours.conc("raw")["NAA"] == pytest.approx(own.conc("raw")["NAA"], rel=1e-6)


#************#
#   curves   #
#************#
def test_a_fit_keeps_the_curves_lcmodel_drew(spectrum):
    """The .coord's phased data, complete fit and background, read before the working
    folder goes: over LCModel's fit range, and the fit lies on the data."""
    out = lcmodel.fit(spectrum, CHALLENGE_BASIS, ppmlim=(0.5, 4.2))

    curves = out.curves()
    ppm, data, fit, baseline = (curves[k] for k in ("ppm", "data", "fit", "baseline"))
    assert len(ppm) == len(data) == len(fit) == len(baseline) > 100
    assert 0.45 < ppm[0] < 0.55 and 4.15 < ppm[-1] < 4.25
    assert np.linalg.norm(data - fit) < 0.2 * np.linalg.norm(data)
    assert np.abs(baseline).max() < 0.2 * np.abs(data).max()

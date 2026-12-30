####################################################################################################
#                                         test_big_gaba.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: Big GABA as the Q-MRS repository holds it: each scan the FID of the spectra stored,     #
#          the right way round, on the grid stored with them.                                      #
#                                                                                                  #
####################################################################################################
import h5py
import numpy as np
import pytest

from mrsuite import externals
from mrsuite.datasets import big_gaba


#************#
#   stored   #
#************#
@pytest.fixture(scope="module")
def stored():
    """The repository's zero-filled GE spectra, as they are stored."""
    path = externals.ensure(big_gaba.EXTERNAL) / "datasets" / "invivo"
    with h5py.File(path / "specs_ge_megapress_gaba_te68.h5", "r") as fh:
        return {key: fh[key][()] for key in ("specs_zf_OFF", "specs_zf_DIFF", "ppm_array")}


#*********************************************#
#   a scan is the fid of the spectra stored   #
#*********************************************#
def test_a_scan_is_the_fid_of_the_spectra_stored(stored):
    data = big_gaba.load("GE", n=3)

    assert len(data.list()) == 3
    for k, item in enumerate(data.list()):
        assert item.shape == (1, 1, 1, 2048, 2) and list(item.dim_tags) == ["DIM_EDIT", None, None]
        fid = np.asarray(item[:]).reshape(2048, 2)
        # NIfTI-MRS' spectrum, zero-filled twice, is the conjugate of the one stored
        off, on = np.fft.fftshift(np.fft.fft(fid, n=4096, axis=0), axes=0).T
        scale = float(np.abs(stored["specs_zf_OFF"][k]).max())
        assert np.conj(off) == pytest.approx(stored["specs_zf_OFF"][k], abs=1e-5 * scale)
        assert np.conj(on - off) == pytest.approx(stored["specs_zf_DIFF"][k], abs=1e-5 * scale)


#*********************************************************#
#   a scan comes the right way round on the grid stored   #
#*********************************************************#
def test_a_scan_comes_the_right_way_round_on_the_grid_stored(stored):
    item, = big_gaba.load("GE", n=1).list()

    assert item.dwelltime == pytest.approx(5e-4) and item.nucleus == ["1H"]
    assert item.spectrometer_frequency[0] == pytest.approx(127.731)
    assert item.hdr_ext["EchoTime"] == pytest.approx(0.068)
    assert item.hdr_ext["RepetitionTime"] == pytest.approx(2.0)
    centre = item.hdr_ext["SpecFreqChemShift"]
    ppm = centre + np.fft.fftshift(np.fft.fftfreq(2048, item.dwelltime)) / 127.731
    assert ppm == pytest.approx(stored["ppm_array"], abs=1e-5)
    off = np.abs(np.fft.fftshift(np.fft.fft(np.asarray(item[:]).reshape(2048, 2)[:, 0])))
    band = lambda at: off[np.abs(ppm - at) < 0.1].max()
    assert band(2.01) > 2 * band(2 * centre - 2.01), "NAA, not its mirror"
    entry = item.hdr_ext["ProcessingApplied"][-1]
    assert entry["Method"] == "mrsuite.datasets.big_gaba.load"
    assert "specs_ge_megapress_gaba_te68.h5" in entry["Details"]


#********************************************#
#   every subject of a vendor or a refusal   #
#********************************************#
def test_every_subject_of_a_vendor_or_a_refusal():
    assert [len(big_gaba.load(v).list()) for v in big_gaba.VENDORS] == [67, 101, 60]
    with pytest.raises(ValueError, match="not 'Bruker'"):
        big_gaba.load("Bruker")

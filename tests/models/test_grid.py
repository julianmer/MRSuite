####################################################################################################
#                                           test_grid.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: resample against what is known: a grid that only cuts or fills gives the samples back,  #
#          a halved bandwidth gives FSL-MRS's Fourier resampling, and peaks of a known signal      #
#          land where they are on a grid with other points, bandwidth and centre.                  #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import numpy as np
import pytest
from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs_plus import NIfTI_MRS_Plus

from mrsuite.core import provenance
from mrsuite.models import resample

FREQUENCY = 127.731                          # MHz
PEAKS = {2.01: 3.0, 3.03: 3.0, 3.2: 1.0, 0.9: 2.0}        # ppm -> amplitude


#************#
#   signal   #
#************#
def signal(points: int, bandwidth: float, centre: float = 4.7, noise: float = 0.0) -> np.ndarray:
    """Four decaying peaks at their ppm, as sampled on a grid."""
    t = np.arange(points) / bandwidth
    fid = sum(a * np.exp(2j * np.pi * (ppm - centre) * FREQUENCY * t - t / 0.08)
              for ppm, a in PEAKS.items())
    rng = np.random.default_rng(0)
    return fid + noise * (rng.standard_normal(points) + 1j * rng.standard_normal(points))


#**********#
#   scan   #
#**********#
def scan(fid: np.ndarray, bandwidth: float, centre: float = 4.7):
    """An FID as a NIfTI-MRS with its ppm reference and an echo time."""
    out = gen_nifti_mrs(fid.reshape(1, 1, 1, *fid.shape), 1 / bandwidth, FREQUENCY,
                        dim_tags=["DIM_EDIT" if fid.ndim > 1 else None, None, None])
    out.add_hdr_field("SpecFreqChemShift", centre)
    out.add_hdr_field("EchoTime", 0.068)
    return out


#***********************************************************#
#   a grid that only cuts or fills gives the samples back   #
#***********************************************************#
def test_a_grid_that_only_cuts_or_fills_gives_the_samples_back():
    """The same grid, fewer points and more points leave every sample as it is; the header
    is kept, the call recorded, and a batch goes through as one scan does."""
    fid = signal(4096, 4000.0, noise=0.1)
    one = scan(fid, 4000.0)

    same, cut, filled = resample(one), resample(one, points=2048), resample(one, points=8192)

    assert np.allclose(same[:].ravel(), fid, atol=1e-10)
    assert np.allclose(cut[:].ravel(), fid[:2048], atol=1e-10)
    assert np.allclose(filled[:].ravel()[:4096], fid, atol=1e-10)
    assert np.allclose(filled[:].ravel()[4096:], 0, atol=1e-10)
    assert cut.dwelltime == one.dwelltime and cut.SpecFreqChemShift == 4.7
    assert cut.hdr_ext["EchoTime"] == 0.068
    entry = provenance.history(cut)[-1]
    assert entry["Program"] == "MRSuite" and entry["Method"] == "mrsuite.models.resample"
    assert '"points": 2048' in entry["Details"]
    batch = resample(NIfTI_MRS_Plus([one, one]), points=2048)
    assert len(batch.list()) == 2 and batch.list()[1].shape[3] == 2048


#********************************************************#
#   a halved bandwidth is fsl mrs's fourier resampling   #
#********************************************************#
def test_a_halved_bandwidth_is_fsl_mrss_fourier_resampling():
    """Where the scan's bandwidth is a whole multiple of the new one, FSL-MRS's ts_to_ts_ft
    (LCModel's method) is exact, and resample gives the same samples."""
    misc = pytest.importorskip("fsl_mrs.utils.misc")
    for points, bandwidth in ((4096, 4000.0), (6000, 3000.0)):
        fid = signal(points, bandwidth, noise=0.1)
        theirs = misc.ts_to_ts_ft(fid[:, None], 1 / bandwidth, 1 / 2000.0, 2048)[:, 0]

        ours = resample(scan(fid, bandwidth), points=2048, bandwidth=2000.0)

        assert ours.dwelltime == pytest.approx(1 / 2000.0)
        assert np.allclose(ours[:].ravel(), theirs, atol=1e-10)


#*********************************************************************#
#   peaks land where they are on other points, bandwidth and centre   #
#*********************************************************************#
def test_peaks_land_where_they_are_on_other_points_bandwidth_and_centre():
    """A scan at 5000 Hz, 4096 points and 4.7 ppm put on Q-MRS's grid has, from 0.5 to 4
    ppm, the spectrum the same signal has sampled on that grid, in both edit conditions;
    the output states its centre, and its amplitude is the scan's."""
    grid = {"points": 2048, "bandwidth": 2000.0, "centre": 3.003823}
    fid = np.stack([signal(4096, 5000.0), 2 * signal(4096, 5000.0)], axis=-1)

    out = resample(scan(fid, 5000.0), **grid)

    assert out.shape == (1, 1, 1, 2048, 2) and list(out.dim_tags)[0] == "DIM_EDIT"
    assert out.dwelltime == pytest.approx(1 / 2000.0) and out.SpecFreqChemShift == 3.003823
    assert out.spectrometer_frequency[0] == FREQUENCY
    expected = np.fft.fftshift(np.fft.fft(signal(2048, 2000.0, centre=3.003823)))
    ppm = np.fft.fftshift(np.fft.fftfreq(2048, 1 / 2000.0)) / FREQUENCY + 3.003823
    window = (ppm > 0.5) & (ppm < 4.0)
    for k, gain in enumerate((1, 2)):
        found = np.fft.fftshift(np.fft.fft(out[:][0, 0, 0, :, k]))
        # what is left differs in the tails that fold in from beyond each bandwidth
        assert np.abs(found - gain * expected)[window].max() < 0.01 * gain * np.abs(expected).max()
        assert ppm[np.argmax(np.abs(found))] == pytest.approx(2.01, abs=0.01)


#******************************************************#
#   beyond the scan's bandwidth the spectrum is zero   #
#******************************************************#
def test_beyond_the_scans_bandwidth_the_spectrum_is_zero():
    """A new centre moves the window off the scan's: what was measured stays where it is,
    to the sample, and the part of the new window nothing was measured in is zero, not
    what lies at the scan's other end."""
    fid = signal(2048, 2000.0, noise=0.1)
    was = np.fft.fftshift(np.fft.fft(fid))
    bins = 256                                                 # the centre moved by whole bins
    centre = 4.7 - bins * 2000.0 / 2048 / FREQUENCY

    out = resample(scan(fid, 2000.0), centre=centre)

    found = np.fft.fftshift(np.fft.fft(out[:].ravel()))
    assert np.allclose(found[bins:], was[:-bins], atol=1e-8)
    assert np.allclose(found[:bins], 0, atol=1e-8)

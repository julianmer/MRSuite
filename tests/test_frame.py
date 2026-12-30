####################################################################################################
#                                           test_frame.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: MRSuite's own code sees FIDs as indexing a NIfTI-MRS object gives them, whichever       #
#          way they come: a NIfTI-MRS+ holds its one array in the standard's frame, the            #
#          conjugate, and each place that takes the array out or puts one in converts, once.       #
#                                                                                                  #
####################################################################################################
import nibabel as nib
import numpy as np
from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs_plus import NIfTI_MRS_Plus

from mrsuite.datasets import challenge2016
from mrsuite.models import WAND
from mrsuite.models.base import spectra
from mrsuite.training import Source, Truth

ACQUISITION = {"points": 256, "bandwidth": 4000.0, "frequency": 123.2, "centre": 4.65}


#***********#
#   lines   #
#***********#
def _lines(ppm):
    """A line at each of ``ppm`` as indexing a NIfTI-MRS object gives it, (n, points), where
    a higher chemical shift is a higher frequency."""
    t = np.arange(ACQUISITION["points"]) / ACQUISITION["bandwidth"]
    hz = (np.asarray(ppm)[:, None] - ACQUISITION["centre"]) * ACQUISITION["frequency"]
    return np.exp(2j * np.pi * hz * t - t / 0.05)


#***********#
#   items   #
#***********#
def _items(fids):
    """Each FID as a NIfTI-MRS object that indexes it back."""
    return [gen_nifti_mrs(fid.reshape(1, 1, 1, -1), 1 / ACQUISITION["bandwidth"],
                          ACQUISITION["frequency"]) for fid in fids]


#**************************************************************************************************#
#                                         Class LineSource                                         #
#**************************************************************************************************#
#                                                                                                  #
# Two lines, each all of its spectrum's 'NAA'.                                                     #
#                                                                                                  #
#**************************************************************************************************#
class LineSource(Source):
    """Two lines, each all of its spectrum's 'NAA'."""

    acquisition = ACQUISITION

    #**********#
    #   draw   #
    #**********#
    def draw(self, n):
        fids = _lines([2.0, 3.0][:n])
        return fids, Truth(components={"NAA": fids})


#**********#
#   read   #
#**********#
def test_a_model_reads_a_batch_as_it_reads_its_objects():
    """What the published models were trained on: the plain FFT of each FID as its object
    indexes it, from the batch's one array as from the objects."""
    fids = _lines([2.0, 3.0, 7.3])
    expected = np.fft.fft(fids, axis=-1)
    expected = np.stack([expected.real, expected.imag], axis=1)

    assert np.array_equal(spectra(_items(fids)), expected)
    assert np.array_equal(spectra(NIfTI_MRS_Plus(_items(fids))), expected)


#***********#
#   write   #
#***********#
def test_a_sources_batch_holds_the_spectra_as_drawn(tmp_path):
    """The array a source's batch is given reaches a model, the objects and the files as
    the FIDs drawn: an object indexes them back, and its file stores their conjugate."""
    data, truth = LineSource().batch(2)
    fids = truth.components["NAA"]

    read = spectra(data)
    assert np.array_equal(read[:, 0] + 1j * read[:, 1], np.fft.fft(fids, axis=-1))
    for item, path, fid in zip(data.list(), data.save_nifti(str(tmp_path)), fids):
        assert np.array_equal(np.asarray(item[:]).ravel(), fid)
        assert np.array_equal(np.asanyarray(nib.load(path).dataobj).ravel(), np.conj(fid))


#************#
#   target   #
#************#
def test_wands_artifacts_are_the_data_less_its_components():
    """Where the truth's components are all of the data, nothing is left for the artifacts."""
    fids = _lines([2.0, 3.0])
    wand = WAND(["NAA"], 192, 256, ACQUISITION, baseline=False)      # the lines' window

    target = wand.target(Truth(components={"NAA": fids}), NIfTI_MRS_Plus(_items(fids)),
                         "components")
    assert np.abs(target[..., 1]).max() < 1e-6 * np.abs(target[..., 0]).max()


#*********#
#   snr   #
#*********#
def test_the_challenges_snr_finds_a_line_where_it_lies():
    """A line at 2 ppm lies in the 0 to 4 ppm the SNR takes its peak from; its mirror image
    about the centre, at 7.3 ppm, does not."""
    inside, mirrored = challenge2016.snr(NIfTI_MRS_Plus(_items(_lines([2.0, 7.3]))))
    assert inside > 10 * mirrored

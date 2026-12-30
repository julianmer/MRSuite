####################################################################################################
#                                              grid.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: Puts a scan on another sampling grid - other points, bandwidth or centre - so a model   #
#          trained on one grid takes data acquired on another.                                     #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from typing import Optional

import numpy as np
from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs.nifti_mrs import NIFTI_MRS
from scipy.signal import zoom_fft

from mrsuite.core import provenance
from mrsuite.core.method import method


#**************#
#   resample   #
#**************#
@method("MRSuite", version=provenance.mrsuite_version, name="mrsuite.models.resample")
def resample(spectrum: NIFTI_MRS, points: Optional[int] = None,
             bandwidth: Optional[float] = None, centre: Optional[float] = None) -> NIFTI_MRS:
    """
    A scan on another sampling grid, e.g. a model's (``**model.grid``): its spectrum read
    at the new grid's frequencies, and taken back to an FID.

    The spectrum is the scan's own between its samples too (its discrete-time Fourier
    transform, as endless zero filling gives it), so nothing is interpolated: a grid that
    only cuts or zero-fills the FID gives its samples back, and a bandwidth the scan's is
    a whole multiple of gives what FSL-MRS's ts_to_ts_ft, LCModel's method, gives. A
    narrower bandwidth leaves out what lies beyond it, noise included, and where the new
    grid reaches beyond the scan's bandwidth the spectrum is zero, as nothing was measured
    there. The FID keeps its amplitude. The field strength stays the scan's: no resampling
    changes it.

    Args:
        spectrum (NIFTI_MRS): The scan; each FID along its higher dimensions is resampled.
        points (Optional[int]): The new number of points; the scan's by default.
        bandwidth (Optional[float]): The new spectral width in Hz; the scan's by default.
        centre (Optional[float]): The ppm at the centre of the new spectrum, which the
            output states as its SpecFreqChemShift; the scan's by default.

    Returns:
        NIFTI_MRS: The scan on the new grid, its header kept.
    """
    data, old = np.asarray(spectrum[:]), 1 / spectrum.dwelltime
    frequency, was = spectrum.spectrometer_frequency[0], spectrum.SpecFreqChemShift
    points, bandwidth = int(points or data.shape[3]), float(bandwidth or old)
    shift = 0.0 if centre is None else (centre - was) * frequency
    # the whole FID at the new dwell time, cut afterwards: cut first, its end would ring
    whole = max(points, int(np.ceil(data.shape[3] * bandwidth / old - 1e-9)))
    hz = np.fft.fftshift(np.fft.fftfreq(whole, 1 / bandwidth)) + shift
    spec = zoom_fft(data, [hz[0], hz[0] + bandwidth], m=whole, fs=old, endpoint=False, axis=3)
    spec[:, :, :, (hz < -old / 2) | (hz >= old / 2)] = 0
    # a spectrum's values grow with its bandwidth, so they are scaled to keep the FID's
    fid = np.fft.ifft(np.fft.ifftshift(spec * bandwidth / old, axes=3), axis=3)[:, :, :, :points]
    out = gen_nifti_mrs(fid.astype(data.dtype), 1 / bandwidth, frequency,
                        nucleus=spectrum.nucleus[0], affine=np.asarray(spectrum.voxToWorldMat),
                        dim_tags=list(spectrum.dim_tags))
    if centre is not None:
        out.add_hdr_field("SpecFreqChemShift", float(centre))
    return out

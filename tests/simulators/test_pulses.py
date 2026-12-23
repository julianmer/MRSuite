####################################################################################################
#                                          test_pulses.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. M.                                                                                   #
#                                                                                                  #
# Created: 23/12/26                                                                                #
#                                                                                                  #
# Purpose: FID-A's RF pulses, the questions its pulse makers ask answered by the arguments given.  #
#                                                                                                  #
####################################################################################################
import numpy as np
import pytest

from mrsuite.simulators import pulses
from tests.conftest import needs_octave

pytestmark = needs_octave


#***************#
#   amplitude   #
#***************#
def _amplitude(pulse):
    return np.asarray(pulse["waveform"], dtype=float)[:, 1]


#*******************************************#
#   the filter leaves the edges asked for   #
#*******************************************#
def test_the_filter_leaves_the_edges_asked_for():
    """No filter by default; one that leaves all of the edges changes nothing, one that
    leaves half halves the last point against the peak."""
    plain, kept, halved = (pulses.sinc(attenuation=a) for a in (None, 1.0, 0.5))

    assert np.allclose(_amplitude(kept), _amplitude(plain))
    peak = np.argmax(_amplitude(plain))
    ratio = _amplitude(halved) / _amplitude(plain)
    assert ratio[-1] / ratio[peak] == pytest.approx(0.5, rel=1e-3)
    with pytest.raises(ValueError, match="0 to 1"):
        pulses.sinc(attenuation=2.0)


#*********************************************#
#   an asymmetric gaussian peaks off centre   #
#*********************************************#
def test_an_asymmetric_gaussian_peaks_off_centre():
    """FID-A moves the peak by the asymmetry factor times the duration."""
    symmetric = _amplitude(pulses.gauss(points=256))
    skewed = _amplitude(pulses.gauss(points=256, asymmetry=0.2))

    assert abs(np.argmax(symmetric) - 127.5) <= 1
    assert abs(abs(np.argmax(skewed) - np.argmax(symmetric)) - 0.2 * 256) <= 2

####################################################################################################
#                                            pulses.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. M.                                                                                   #
#                                                                                                  #
# Created: 26/10/26                                                                                #
#                                                                                                  #
# Purpose: RF pulses by FID-A's rfPulseTools, with defaults: a sinc and a Gaussian, as FID-A's     #
#          pulse structs (waveform of phase, amplitude and time per point; type; bandwidth),       #
#          and a pulse's frequency profile by FID-A's Bloch simulation.                            #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from typing import Any, Dict, List, Optional

import numpy as np


#**********#
#   sinc   #
#**********#
def sinc(lobes: int = 4, points: int = 256, kind: str = "exc",
         attenuation: Optional[float] = None) -> Any:
    """
    A sinc RF pulse by FID-A (``rf_sinc``).

    Args:
        lobes (int): Lobes of the sinc.
        points (int): Points of the waveform.
        kind (str): 'exc', 'ref' or 'inv': excitation, refocusing or inversion.
        attenuation (Optional[float]): What FID-A's cosine filter against ringing leaves of
            the pulse's edges, 0 to 1; None, no filter. FID-A asks both at the prompt.

    Returns:
        FID-A's pulse struct: waveform (phase, amplitude, time per point), type, tw1 (time
        times bandwidth at half height), tbw and f0.
    """
    from mrsuite.bridges.fid_a import bridge
    return bridge.octave.feval("mrsuite_answering", _filter(attenuation), "rf_sinc",
                               int(lobes), int(points), kind, nout=1)


#***********#
#   gauss   #
#***********#
def gauss(duration: float = 2.0, bandwidth: float = 2000.0, points: int = 256, kind: str = "exc",
          offset: float = 0.0, asymmetry: float = 0.0,
          attenuation: Optional[float] = None) -> Any:
    """
    A Gaussian RF pulse by FID-A (``rf_gauss``).

    Args:
        duration (float): Pulse duration in ms.
        bandwidth (float): Bandwidth in Hz.
        points (int): Points of the waveform.
        kind (str): 'exc', 'ref' or 'inv'.
        offset (float): Frequency offset in Hz.
        asymmetry (float): How far the peak sits off the centre, as a fraction of the
            duration, FID-A's asymmetry factor; 0, symmetric.
        attenuation (Optional[float]): As ``sinc`` takes it. FID-A asks for both at the
            prompt.

    Returns:
        FID-A's pulse struct, as ``sinc`` gives it.
    """
    from mrsuite.bridges.fid_a import bridge
    skew = ["y", float(asymmetry)] if asymmetry else ["n"]
    return bridge.octave.feval("mrsuite_answering", skew + _filter(attenuation), "rf_gauss",
                               float(duration), float(bandwidth), int(points), kind,
                               float(offset), nout=1)


#************#
#   filter   #
#************#
def _filter(attenuation: Optional[float]) -> List[Any]:
    """FID-A's answers to its prompts for the cosine filter: whether, and the edges' share."""
    if attenuation is None:
        return ["n"]
    if not 0 <= attenuation <= 1:
        raise ValueError(f"attenuation is what the filter leaves of the edges, 0 to 1, "
                         f"not {attenuation}")
    return ["y", float(attenuation)]


#*************#
#   profile   #
#*************#
def profile(pulse: Any, duration: float = 5.0, span: float = 10.0,
            centre: float = 0.0) -> Dict[str, np.ndarray]:
    """
    A pulse's frequency profile by FID-A's Bloch simulation (``rf_blochSim``, on Martyn
    Klassen's simulator), from M0 along z, at the pulse's nominal peak B1 (tw1 / duration).

    Args:
        pulse: FID-A's pulse struct, as ``sinc`` or ``gauss`` gives it.
        duration (float): Pulse duration in ms (FID-A has no default).
        span (float): Frequency span in kHz.
        centre (float): Centre of the span in kHz.

    Returns:
        dict: ``frequency`` in Hz, and ``magnetization``, Mx, My and Mz per frequency (N, 3).
    """
    from mrsuite.bridges.fid_a import bridge
    mv, sc = bridge.rf_blochSim(pulse, float(duration), float(span), float(centre), nout=2)
    return {"frequency": np.ravel(sc) * 1e3, "magnetization": np.asarray(mv, dtype=float).T}

####################################################################################################
#                                            big_gaba.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: Big GABA (Mikkelsen et al.), GABA-edited MEGA-PRESS at 3 T and TE 68 ms from GE,        #
#          Philips and Siemens scanners, as the Q-MRS repository holds it: processed in Osprey,    #
#          one averaged scan per subject, as NIfTI-MRS with OFF and ON along DIM_EDIT.             #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from typing import Optional

import numpy as np
from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs_plus import NIfTI_MRS_Plus

from mrsuite import externals
from mrsuite.core import provenance

SOURCE = "https://www.nitrc.org/projects/biggaba"
EXTERNAL = "q-mrs"
LICENCE = "MIT (github.com/Chris-j-wu/Q-MRS, which holds the processed spectra)"
VENDORS = ("GE", "Philips", "Siemens")
GAMMA = 42.577             # 1H, MHz/T, as the stored ppm axes are built with (FID-A's)


#**********#
#   load   #
#**********#
def load(vendor: str = "GE", n: Optional[int] = None) -> NIfTI_MRS_Plus:
    """
    The subjects of one vendor (67 GE, 101 Philips, 60 Siemens), each one scan with the two
    edit conditions along DIM_EDIT, OFF then ON, averaged, aligned and phased by Osprey, on
    the grid Q-MRS works on: 2048 points at 2000 Hz and 127.731 MHz, with 3.0038 ppm at the
    centre.

    The repository stores spectra, the edit-OFF and the difference, as MATLAB's ifft gives
    them. A scan here is the FID of its zero-filled spectra, which hold exactly 2048 points
    of signal, and its ON is the OFF plus the difference. The repository's spectra without
    zero-filling are not used: for about half of the subjects they lie half a point off
    the zero-filled ones.

    Args:
        vendor (str): 'GE', 'Philips' or 'Siemens'.
        n (Optional[int]): The first ``n`` subjects; all of the vendor's when None.

    Returns:
        NIfTI_MRS_Plus: The scans, their source in each one's history.

    Raises:
        ValueError: If the vendor is not one of the three.
    """
    import h5py

    if vendor not in VENDORS:
        raise ValueError(f"Big GABA is held for {VENDORS}, not {vendor!r}")
    name = f"specs_{vendor.lower()}_megapress_gaba_te68.h5"
    with h5py.File(externals.ensure(EXTERNAL) / "datasets" / "invivo" / name, "r") as fh:
        points, dwell = int(fh["n"][()]), float(fh["dwell_time"][()])
        frequency, centre = round(GAMMA * float(fh["Bo"][()]), 3), fh["ppm_array"][points // 2]
        te, tr = float(fh["te"][()]), float(fh["tr"][()])
        off, diff = (np.fft.ifft(np.fft.ifftshift(np.conj(fh[key][:n]), axes=1), axis=1)
                     for key in ("specs_zf_OFF", "specs_zf_DIFF"))
    items = []
    for k in range(len(off)):
        fid = np.stack([off[k], off[k] + diff[k]], axis=-1)[:points]
        item = gen_nifti_mrs(fid[None, None, None], dwell, frequency, nucleus="1H",
                             dim_tags=["DIM_EDIT", None, None])
        item.add_hdr_field("SpecFreqChemShift", round(float(centre), 6))
        item.add_hdr_field("EchoTime", te / 1e3)
        item.add_hdr_field("RepetitionTime", tr / 1e3)
        provenance.append(item, provenance.entry(
            "MRSuite", provenance.mrsuite_version(), "mrsuite.datasets.big_gaba.load",
            {"dataset": SOURCE, "file": f"{EXTERNAL}@{externals.version(EXTERNAL)}:"
                                        f"datasets/invivo/{name}",
             "index": k, "licence": LICENCE}))
        items.append(item)
    return NIfTI_MRS_Plus(items)

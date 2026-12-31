####################################################################################################
#                                         mrsnet_driver.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-31                                                                              #
#                                                                                                  #
# Purpose: Runs MRSNet for MRSuite. Not imported by MRSuite: it runs in a process of its own,      #
#          with the MRSNet checkout as its working directory, and is driven by                     #
#          mrsuite.models.mrsnet. MRSNet's networks are Keras 3 models on TensorFlow, and a        #
#          process holds one Keras: this one's is theirs. Every step from the samples to the       #
#          concentrations is MRSNet's own, as its quantify command takes a scanner's files.        #
#                                                                                                  #
#          Run as python mrsnet_driver.py job.json                                                 #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import importlib
import json
import os
import sys

sys.dont_write_bytecode = True           # the checkout stays as it was fetched
sys.path.insert(0, os.getcwd())          # the checkout, where the mrsnet package lies

import keras
import numpy as np
import tensorflow as tf

from mrsnet.cfg import Cfg
from mrsnet.dataset import Dataset
from mrsnet.spectrum import Spectrum

# the class that loads a network, by how its architecture's name starts: the cases of
# MRSNet's own quantify command, in its order
LOADERS = (("cnn_", "mrsnet.cnn", "CNN"),
           ("caeq", "mrsnet.ae_quantifier", "AutoencoderQuantifier"),
           ("qnet_basis_", "mrsnet.qnet", "QNetBasis"),
           ("qnet", "mrsnet.qnet", "QNet"),
           ("fcnn", "mrsnet.fcnn", "FoundationalCNN"),
           ("qmrs", "mrsnet.qmrs", "QMRS"),
           ("encdec", "mrsnet.encdec", "EncDec"))


#**********#
#   main   #
#**********#
def main(job):
    """The scans of a job through one network, as MRSNet's quantify command takes DICOM files.

    Each sub-spectrum is read as MRSNet's load_dicom reads a scanner's file: its water peak
    clamped to the median, its ppm axis from the centre the job states (MRSNet's reader
    assumes 4.7 for every file). The difference is ON minus OFF, which is what the scanner
    writes as its difference file. Each scan's B0 shift is then found on its OFF spectrum
    and applied to all three, and MRSNet's export resamples them onto the network's ppm
    window and scales them by the largest OFF magnitude.

    QNet-basis solves against the basis set it was trained with. Where MRSNet does not find
    it, it would take random numbers for one and go on, so that is forbidden here.
    """
    Cfg.val["basis_lls_require_real"] = True
    Cfg.val["path_basis"], Cfg.val["search_basis"] = job["basis"], []

    with open(os.path.join(job["model"], "mrsnet.json")) as fh:
        architecture = json.load(fh)["model"]
    module, name = next((module, name) for start, module, name in LOADERS
                        if architecture.startswith(start))
    quantifier = getattr(importlib.import_module(module), name).load(job["model"])

    with np.load(job["scans"]) as held:
        scans = {key: held[key] for key in held.files}
    dataset = Dataset("mrsuite")
    for k, (off, on) in enumerate(scans["samples"]):
        spectra = {}
        for acquisition, adc in (("edit_off", off), ("edit_on", on), ("difference", on - off)):
            spectra[acquisition] = Spectrum(
                id=str(k), pulse_sequence="megapress", acquisition=acquisition,
                omega=float(scans["frequency"][k]), source="nifti-mrs",
                metabolites=list(quantifier.metabolites))
            spectra[acquisition].set_t(adc, float(scans["bandwidth"][k]),
                                       center_ppm=-float(scans["centre"][k]),
                                       remove_water_peak=True, phase_correct=True)
        Spectrum.correct_b0_multi(spectra)
        dataset.spectra.append(spectra)

    inputs, _ = dataset.export(
        metabolites=quantifier.metabolites, norm=quantifier.norm,
        acquisitions=quantifier.acquisitions, datatype=quantifier.datatype,
        low_ppm=quantifier.low_ppm, high_ppm=quantifier.high_ppm,
        n_fft_pts=quantifier.fft_samples)
    np.savez(job["result"], concentrations=np.asarray(quantifier.predict(inputs), dtype=float),
             metabolites=np.array(quantifier.metabolites),
             # MRSNet's axis runs against ppm, so its shift does too
             shift=np.array([-s["edit_off"].b0_shift_ppm for s in dataset.spectra]),
             versions=json.dumps({"tensorflow": tf.__version__, "keras": keras.__version__}))


if __name__ == "__main__":
    with open(sys.argv[1]) as fh:
        main(json.load(fh))

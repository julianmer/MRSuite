####################################################################################################
#                                              oov.py                                              #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: AGNOSTIC's two convolutional networks for out-of-voxel echoes (Gudmundson et al.) as    #
#          a pipeline step: one predicts the echo in a FID, to be subtracted, the other marks      #
#          the points it lies on. The networks are the ones their repository ships, as saved;      #
#          what is here is the way in from NIfTI-MRS and back.                                     #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import functools
import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from nifti_mrs.create_nmrs import gen_nifti_mrs

from mrsuite import externals
from mrsuite.core.provenance import portable_file
from mrsuite.models.base import DOWNLOAD, Model, classpath
from mrsuite.models.keras2 import tensorflow

# the networks the original repository ships, each saved whole at its best validation loss
WEIGHTS = {"prediction": "TF_model_OOV_CNN_Time_Epoch-1588_Loss-0.00186172.hdf5",
           "detection": "TF_model_OOV_mask_CNN_Time_Epoch-1754_Loss-0.09880849.hdf5"}

# what the networks take, as the original's 05_build_oov.py makes it: the first 2048 points
# of a FID; and what the prediction network was trained to give, the echo times ten
# (Single_CNN_TF_OOV.py)
POINTS, GAIN = 2048, 10.0

# what AGNOSTIC spans: 1.4 to 3.1 T at the original's 42.576 MHz/T, spectral widths of 15.66,
# 20.88 and 31.32 ppm, and a ppm axis centred on 4.7 with shifts of up to 0.32 ppm. Fields
# and widths are sampled in steps, so 5 % beyond their ends is let through
GAMMA = 42.576
SPAN = {"field (T)": (1.4, 3.1), "spectral width (ppm)": (15.66, 31.32),
        "centre (ppm)": (4.38, 5.02)}
MARGIN = {"field (T)": 0.05, "spectral width (ppm)": 0.05, "centre (ppm)": 0.0}


#**************************************************************************************************#
#                                            Class OOV                                             #
#**************************************************************************************************#
#                                                                                                  #
# Predicts the out-of-voxel echo in a FID, to subtract it, or marks the points it lies on.         #
#                                                                                                  #
#**************************************************************************************************#
class OOV(Model, paper_url="https://doi.org/10.1162/imag_a_00025"):
    """Predicts the out-of-voxel echo in a FID, to subtract it, or marks the points it lies on.

    The two networks AGNOSTIC was first used to train (Gudmundson et al.;
    github.com/agudmundson/agnostic), each as its repository ships it:

        clean = OOV.published("prediction")(scans)              # each scan without its echo
        echo = OOV.published("prediction")(scans, echo=True)    # the echoes alone
        where = OOV.published("detection")(scans)               # where an echo lies

    Both work on the time domain: the first 2048 points of the FID, real and imaginary part
    apart, scaled to a largest value of one, as the original prepares its training data.
    The prediction network gives the echo, which is subtracted from those points; the
    detection network gives, for each point of the real and of the imaginary part, whether
    an echo lies on it, here as a probability between 0 and 1 in the real and the imaginary
    part of a NIfTI-MRS shaped as the scan. Points after the first 2048 are left as they
    are, and hold no echo and no probability.

    A scan is a single FID, coils and averages combined, of at least 2048 points, within
    what AGNOSTIC spans: 1.4 to 3.1 T, a spectral width of 15.7 to 31.3 ppm (5 % beyond
    either is let through) and 4.38 to 5.02 ppm at the centre.

    Args:
        task (str): 'prediction' or 'detection'.

    Attributes:
        repo (Path): The original repository, which the network is loaded from.
        weights (Path): The saved network.
    """

    external = "agnostic"
    repo = externals.path(external)

    #**********#
    #   init   #
    #**********#
    def __init__(self, task: str) -> None:
        super().__init__()
        if task not in WEIGHTS:
            raise ValueError(f"OOV has no task '{task}'; it has {list(WEIGHTS)}")
        self.task = task
        self.repo = externals.ensure(self.external)
        self.weights = self.repo / WEIGHTS[task]

    #***************#
    #   published   #
    #***************#
    @classmethod
    def published(cls, task: str) -> "OOV":
        """The original's network for a task, with a recipe that says where it came from."""
        model = cls(task=task)
        model.recipe = {"training": {
            "model": classpath(cls), "checkpoint": portable_file(model.weights),
            "converted with": {cls.external: externals.version(cls.external)}}}
        return model

    #*********#
    #   net   #
    #*********#
    @functools.cached_property
    def net(self) -> Any:
        """The network as the original saved it, architecture and weights in one file."""
        return tensorflow().keras.models.load_model(str(self.weights), compile=False)

    #***********#
    #   check   #
    #***********#
    def check(self, item) -> None:
        """Refuse what is not a single FID of enough points, or lies outside what AGNOSTIC
        spans."""
        if np.prod(item.shape) != item.shape[3] or item.shape[3] < POINTS:
            raise ValueError(f"OOV takes single FIDs of at least {POINTS} points, not shape "
                             f"{item.shape}; combine coils and averages first")
        frequency = item.spectrometer_frequency[0]
        found = {"field (T)": frequency / GAMMA,
                 "spectral width (ppm)": 1 / item.dwelltime / frequency,
                 "centre (ppm)": item.SpecFreqChemShift}
        for name, (low, high) in SPAN.items():
            if not low * (1 - MARGIN[name]) <= found[name] <= high * (1 + MARGIN[name]):
                raise ValueError(f"OOV was trained on a {name} of {low} to {high}, the data "
                                 f"has {found[name]:.4g}")

    #*************#
    #   prepare   #
    #*************#
    def prepare(self, items) -> Tuple[np.ndarray, np.ndarray]:
        """The networks' input, (scans, 2048, 2, 1) with the real and the imaginary part
        along the third axis, and the largest value each scan was scaled by."""
        fids = np.stack([np.asarray(item[:]).reshape(-1)[:POINTS] for item in items])
        x = np.stack([fids.real, fids.imag], axis=-1)[..., None]
        scale = np.abs(x).max(axis=(1, 2, 3))
        return x / scale[:, None, None, None], scale

    #*************#
    #   predict   #
    #*************#
    def predict(self, x: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        x, scale = x
        return self.net.predict(x, batch_size=self.batch_size, verbose=0), scale

    #***************#
    #   interpret   #
    #***************#
    def interpret(self, out: Tuple[np.ndarray, np.ndarray], items, echo: bool = False) -> list:
        """
        The prediction network's output as each scan without its echo, or with ``echo``
        the echo alone; the detection network's as the probability that an echo lies on
        each point, which is the sigmoid its loss puts on the output.
        """
        out, scale = out
        out = out[..., 0].astype(float)
        if self.task == "detection":
            out = 1 / (1 + np.exp(-out))
        else:
            out = out / GAIN * scale[:, None, None]
        results = []
        for found, item in zip(out[..., 0] + 1j * out[..., 1], items):
            fid = np.zeros(item.shape[3], complex)
            fid[:POINTS] = found
            if self.task == "prediction" and not echo:
                fid = np.asarray(item[:]).reshape(-1) - fid
            results.append(gen_nifti_mrs(fid.reshape(item.shape), item.dwelltime,
                                         item.spectrometer_frequency[0],
                                         nucleus=item.nucleus[0], dim_tags=item.dim_tags,
                                         affine=np.asarray(item.voxToWorldMat)))
        return results

    #*****************#
    #   fingerprint   #
    #*****************#
    def fingerprint(self) -> str:
        return hashlib.sha256(Path(self.weights).read_bytes()).hexdigest()

    #*************#
    #   runtime   #
    #*************#
    def runtime(self) -> Dict[str, Any]:
        import tf_keras
        return {**super().runtime(), "tensorflow": tensorflow().__version__,
                "tf_keras": tf_keras.__version__,
                self.external: externals.version(self.external)}

    #*********************#
    #   save pretrained   #
    #*********************#
    def _save_pretrained(self, save_directory: Path) -> None:
        shutil.copyfile(self.weights, save_directory / WEIGHTS[self.task])

    #*********************#
    #   from pretrained   #
    #*********************#
    @classmethod
    def _from_pretrained(cls, *, model_id: str, revision, **kwargs) -> "OOV":
        """The model with the network of a folder or a Hub repo."""
        hub = {key: kwargs.pop(key) for key in DOWNLOAD if key in kwargs}
        model = cls(**kwargs)
        if os.path.isdir(model_id):
            model.weights = Path(model_id) / WEIGHTS[model.task]
        else:
            from huggingface_hub import hf_hub_download
            model.weights = Path(hf_hub_download(repo_id=model_id, filename=WEIGHTS[model.task],
                                                 revision=revision, **hub))
        return model

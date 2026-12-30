####################################################################################################
#                                             qmrs.py                                              #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: Q-MRS, the convolutional vision transformer that quantifies GABA-edited MEGA-PRESS      #
#          (Wu, Kegeles and Guo), as a pipeline step. The network, its signal model and its        #
#          per-spectrum adaptation are the original's own, in TensorFlow, loaded from its          #
#          repository; what is here is the way in from NIfTI-MRS and back.                         #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import contextlib
import functools
import hashlib
import importlib
import io
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np

from mrsuite import externals
from mrsuite.core.provenance import portable_file
from mrsuite.core.result import FitResult
from mrsuite.models.base import DOWNLOAD, Model, classpath

# the original's modules, which import one another by these bare names
MODULES = ("utils", "CvT", "basis", "data", "build", "train")

# the fitting range and the adaptation of the original's example notebook
PPMST, PPMEND = 4.0, 0.5
HEADS = {"output_amp", "output_global_param", "output_lbL", "output_fr", "output_bl"}
LEARNING_RATE, EPOCHS = 1e-4, 2500

# what a saved model holds: the network's weights and the ranges its outputs are scaled by
WEIGHTS, LOW, HIGH = "model_weights_CvT.h5", "low_vals.npy", "high_vals.npy"

# the edit conditions along DIM_EDIT, in this order
CONDITIONS = ("OFF", "ON")


#****************#
#   tensorflow   #
#****************#
def _tensorflow() -> Any:
    """TensorFlow with Keras 2 as its ``tf.keras``, which the original is written for: its
    layers are TensorFlow functions on Keras' symbolic tensors, which Keras 3 refuses.
    Keras 2 lives on as tf_keras, and TensorFlow takes it when TF_USE_LEGACY_KERAS says so
    as TensorFlow is first imported."""
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    try:
        import tensorflow as tf
        import tf_keras  # noqa: F401
    except ImportError as err:
        raise ImportError("QMRS runs the original's TensorFlow code: "
                          "pip install tensorflow tf_keras") from err
    if not tf.keras.Model.__module__.startswith("tf_keras."):
        raise RuntimeError("QMRS needs Keras 2 as tf.keras, and this process took Keras 3: "
                           "start it with TF_USE_LEGACY_KERAS=1")
    return tf


#**************#
#   original   #
#**************#
@functools.lru_cache(maxsize=None)
def _original(repo: Path) -> SimpleNamespace:
    """The original's modules, imported from its src folder. They import one another by
    bare names such as ``utils``, so the folder is on the path only while they load, and
    the names go back to whoever held them."""
    _tensorflow()
    held = {name: sys.modules.pop(name) for name in MODULES if name in sys.modules}
    dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True      # keep it clean
    sys.path.insert(0, str(repo / "src"))
    try:
        return SimpleNamespace(**{name: importlib.import_module(name) for name in MODULES})
    finally:
        sys.path.remove(str(repo / "src"))
        sys.dont_write_bytecode = dont_write
        for name in MODULES:
            sys.modules.pop(name, None)
        sys.modules.update(held)


#**************************************************************************************************#
#                                            Class QMRS                                            #
#**************************************************************************************************#
#                                                                                                  #
# Quantifies GABA-edited MEGA-PRESS at 3 T and TE 68 ms from its edit-OFF and difference.          #
#                                                                                                  #
#**************************************************************************************************#
class QMRS(Model, paper_url="https://arxiv.org/abs/2408.15999"):
    """Quantifies GABA-edited MEGA-PRESS at 3 T and TE 68 ms from its edit-OFF and difference.

    Q-MRS (Wu, Kegeles and Guo; github.com/Chris-j-wu/Q-MRS) as its example notebook runs
    it: a convolutional vision transformer, trained on simulated spectra, estimates the
    parameters of a linear-combination model of both spectra; then, for each scan on its
    own, the network's output heads are trained on until the model's spectra match the
    scan's (the original's test-time adaptation, a few seconds a scan), and the parameters
    it ends with are the result:

        qmrs = QMRS.published("Philips")
        results = qmrs(scans)

    A scan is one NIfTI-MRS with the two edit conditions along DIM_EDIT, the first OFF and
    the second ON, averaged, aligned and phased, on the grid of the original's basis sets:
    2048 points at 2000 Hz and 127.731 MHz, with 3.0038 ppm at the centre, the axis its in
    vivo data are on. The difference is ON minus OFF. Both spectra are cut to 0.5 to
    4.0 ppm and scaled to a maximum of one, by the original's own prepare_data; the
    spectra the adaptation fits are those of the FID zero-filled to twice its points.

    Each result holds the amplitudes of the 27 basis functions as the original unscales
    them ('raw') and over total creatine ('internal'), which is how the original reports
    them; in ``qc`` the loss the adaptation reached and its epochs; in ``raw`` all 96
    unscaled outputs in the original's order (27 amplitudes, 2 phases, the Gaussian width,
    27 Lorentzian widths, 27 shifts, 12 baseline coefficients), with the model's spectra,
    the scan's and their ppm axis.

    Args:
        vendor (str): The scanner's vendor, which picks the original's basis set: 'GE',
            'Philips' or 'Siemens'.
        acquisition (Dict[str, float]): What it was trained on; see Model.

    Attributes:
        repo (Path): The original repository, which the network is loaded from.
        weights (Path): The weights every scan's adaptation starts from.
        low (np.ndarray): The lower ends of the ranges the 96 outputs are scaled by.
        high (np.ndarray): Their upper ends.
    """

    external = "q-mrs"
    repo = externals.path(external)

    #**********#
    #   init   #
    #**********#
    def __init__(self, vendor: str, acquisition: Dict[str, float]) -> None:
        super().__init__()
        self.vendor, self.acquisition = vendor, dict(acquisition)
        self.repo = externals.ensure(self.external)
        self._basis_file(self.repo, vendor)
        self.weights = self.repo / "model_weights" / WEIGHTS
        self.low = np.load(self.repo / "datasets" / "simulated" / LOW)
        self.high = np.load(self.repo / "datasets" / "simulated" / HIGH)

    #****************#
    #   basis file   #
    #****************#
    @staticmethod
    def _basis_file(repo: Path, vendor: str) -> Path:
        """The original's basis set for a vendor, refused if it has none."""
        path = repo / "basis_sets" / f"basis_{vendor.lower()}_megapress_gaba_te68.h5"
        if not path.exists():
            raise ValueError(f"QMRS has no basis set for vendor '{vendor}'; it has 'GE', "
                             f"'Philips' and 'Siemens'")
        return path

    #***********#
    #   basis   #
    #***********#
    @functools.cached_property
    def basis(self) -> Any:
        """The vendor's basis set, as the original's BasisSet reads it."""
        return _original(self.repo).basis.BasisSet.load_h5(
            str(self._basis_file(self.repo, self.vendor)))

    #*****************#
    #   metabolites   #
    #*****************#
    @property
    def metabolites(self) -> List[str]:
        """The 27 basis functions, in the order of the network's amplitudes: the
        metabolites, the macromolecules and lipids, and the difference spectrum's
        co-edited macromolecule."""
        basis = self.basis
        return list(basis.metab_names_OFF) + list(basis.MM_names_OFF) + list(basis.MM_names_DIFF)

    #***************#
    #   published   #
    #***************#
    @classmethod
    def published(cls, vendor: str) -> "QMRS":
        """The original's model for a vendor: the weights its repository ships, with the
        grid of that vendor's basis set, and a recipe that says where they came from."""
        import h5py
        repo = externals.ensure(cls.external)
        with h5py.File(cls._basis_file(repo, vendor), "r") as fh:
            points, ppm = int(fh["n"][()]), fh["ppm_array"][()]
            bandwidth, field = float(fh["spectral_width"][()]), float(fh["Bo"][()])
        # the frequency the original's axes are built with: 42.577 MHz/T (FID-A's)
        model = cls(vendor=vendor,
                    acquisition={"points": points, "bandwidth": bandwidth,
                                 "frequency": round(42.577 * field, 3),
                                 "centre": round(float(ppm[points // 2]), 6)})
        model.recipe = {"training": {
            "model": classpath(cls), "checkpoint": portable_file(model.weights),
            "converted with": {cls.external: externals.version(cls.external)}}}
        return model

    #***********#
    #   check   #
    #***********#
    def check(self, item) -> None:
        """Refuse a scan without the two edit conditions alone, or acquired unlike the
        basis set."""
        tags = list(item.dim_tags)
        if "DIM_EDIT" not in tags or item.shape[4 + tags.index("DIM_EDIT")] != len(CONDITIONS) \
                or np.prod(item.shape) != item.shape[3] * len(CONDITIONS):
            raise ValueError(f"QMRS takes one averaged scan with OFF and ON along DIM_EDIT, "
                             f"not shape {item.shape} with {tags}")
        self._compare({"points": item.shape[3], "bandwidth": 1 / item.dwelltime,
                       "frequency": item.spectrometer_frequency[0],
                       "centre": item.SpecFreqChemShift})

    #*************#
    #   prepare   #
    #*************#
    def prepare(self, items) -> Tuple[np.ndarray, np.ndarray]:
        """The network's input and the adaptation's target, (scans, points, 2) each with
        OFF and the difference last, by the original's prepare_data: the spectra of each
        FID as it is and zero-filled twice, on the basis set's two ppm axes."""
        original, basis = _original(self.repo), self.basis
        fids = np.stack([np.asarray(item[:]).reshape(item.shape[3], len(CONDITIONS))
                         for item in items])
        fids = np.stack([fids[..., 0], fids[..., 1] - fids[..., 0]], axis=-1)
        specs = {fill: np.fft.fftshift(np.fft.fft(fids, n=fill * basis.n, axis=1), axes=1)
                 for fill in (1, 2)}
        data = original.data.Data(
            specs_OFF=specs[1][..., 0], specs_DIFF=specs[1][..., 1],
            specs_zf_OFF=specs[2][..., 0], specs_zf_DIFF=specs[2][..., 1],
            ppm_array=basis.ppm_array, ppm_array_zf=basis.ppm_array_zf, n=basis.n,
            spectral_width=basis.spectral_width, Bo=basis.Bo, dwell_time=basis.dwell_time,
            te=basis.te, tr=float("nan"), vendor=basis.vendor)
        return original.utils.prepare_data(data, PPMST, PPMEND)

    #*************#
    #   predict   #
    #*************#
    def predict(self, x: Tuple[np.ndarray, np.ndarray]) -> List[Dict[str, Any]]:
        """Each scan through the original's notebook: the network built with the weights
        given, all but its output heads frozen, and those trained on the scan's own
        spectra until the loss stops falling. The weights given stay as they are: every
        scan starts from them."""
        tf, original = _tensorflow(), _original(self.repo)
        inputs, targets = x
        outs = []
        for k in range(len(inputs)):
            tf.keras.backend.clear_session()
            one = [inputs[k:k + 1], targets[k:k + 1]]
            model = original.build.build_model(
                inputs[0].shape, targets[0].shape, self.basis, PPMST, PPMEND, self.low,
                self.high, str(self.weights))
            original.utils.freeze_layers(model, HEADS)
            original.utils.add_spectral_loss(model)
            original.utils.compile_model(model, lr=LEARNING_RATE)
            with contextlib.redirect_stdout(io.StringIO()):       # Keras prints every epoch
                history = original.train.train_model(
                    model, *one, batch_size=1, epochs=EPOCHS,
                    callbacks=original.train.build_callbacks())
            parameters, fit = model.predict(one, verbose=0)
            loss = history.history["loss"]
            outs.append({"parameters": parameters[0], "fit": fit[0], "data": targets[k],
                         "loss": float(min(loss)), "epochs": len(loss)})
        return outs

    #***************#
    #   interpret   #
    #***************#
    def interpret(self, out: List[Dict[str, Any]], items) -> List[FitResult]:
        names = self.metabolites
        find, ppm = _original(self.repo).utils.find_nearest, self.basis.ppm_array_zf
        ppm = ppm[find(ppm, PPMEND):find(ppm, PPMST)]
        results = []
        for one in out:
            # as the original's plot_spectra unscales its outputs and references them
            unscaled = one["parameters"].astype(float) * (self.high - self.low) + self.low
            raw = dict(zip(names, unscaled[:len(names)].tolist()))
            creatine = raw["Cr"] + raw["PCr"]
            results.append(FitResult(
                method=f"mrsuite:{type(self).__name__}", metabolites=names,
                concentrations={"raw": raw,
                                "internal": {m: v / creatine for m, v in raw.items()}},
                qc={"loss": one["loss"], "epochs": one["epochs"]},
                raw={"parameters": unscaled, "fit": one["fit"], "data": one["data"],
                     "ppm": ppm}))
        return results

    #*****************#
    #   fingerprint   #
    #*****************#
    def fingerprint(self) -> str:
        digest = hashlib.sha256(Path(self.weights).read_bytes())
        digest.update(self.low.tobytes())
        digest.update(self.high.tobytes())
        return digest.hexdigest()

    #*************#
    #   runtime   #
    #*************#
    def runtime(self) -> Dict[str, Any]:
        import tf_keras
        return {**super().runtime(), "tensorflow": _tensorflow().__version__,
                "tf_keras": tf_keras.__version__, "q-mrs": externals.version(self.external)}

    #*********************#
    #   save pretrained   #
    #*********************#
    def _save_pretrained(self, save_directory: Path) -> None:
        shutil.copyfile(self.weights, save_directory / WEIGHTS)
        np.save(save_directory / LOW, self.low)
        np.save(save_directory / HIGH, self.high)

    #*********************#
    #   from pretrained   #
    #*********************#
    @classmethod
    def _from_pretrained(cls, *, model_id: str, revision, **kwargs) -> "QMRS":
        """The model with the weights and ranges of a folder or a Hub repo."""
        hub = {key: kwargs.pop(key) for key in DOWNLOAD if key in kwargs}
        model = cls(**kwargs)
        if os.path.isdir(model_id):
            files = {name: Path(model_id) / name for name in (WEIGHTS, LOW, HIGH)}
        else:
            from huggingface_hub import hf_hub_download
            files = {name: Path(hf_hub_download(repo_id=model_id, filename=name,
                                                revision=revision, **hub))
                     for name in (WEIGHTS, LOW, HIGH)}
        model.weights = files[WEIGHTS]
        model.low, model.high = np.load(files[LOW]), np.load(files[HIGH])
        return model

####################################################################################################
#                                            mrsnet.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-31                                                                              #
#                                                                                                  #
# Purpose: MRSNet's networks for GABA-edited MEGA-PRESS (Chandler, Jenkins, Shermer and            #
#          Langbein) as a pipeline step. The networks, the way a scan becomes their input and      #
#          the prediction are MRSNet's own, run from its repository in a process of its own        #
#          through mrsnet_driver.py; what is here is the way in from NIfTI-MRS and back.           #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from mrsuite import externals
from mrsuite.core.provenance import portable_file
from mrsuite.core.result import FitResult
from mrsuite.models.base import DOWNLOAD, Model, classpath

DRIVER = Path(__file__).with_name("mrsnet_driver.py")

# where the authors keep what their code's release pins beside it: the trained networks with
# their registry, and the basis sets; each at the commit of that pin
HOST = "https://qyber.black/mrs"
NETWORKS = f"{HOST}/results-mrsnet-models/-/raw/75affb7bb321a3e3e77afc9fadd8a867a5b4c4cc"
BASES = f"{HOST}/data-mrsnet-basis/-/raw/77403ace88467bcab9375bf3d6c49f2aebe846b3"
DATA = externals.local("data") / "mrsnet"

WEIGHTS = "model.keras"

# the edit conditions along DIM_EDIT, in this order
CONDITIONS = ("OFF", "ON")


#**************#
#   registry   #
#**************#
@functools.cache
def registry() -> Dict[Tuple[str, str], Dict[str, Any]]:
    """The networks MRSNet distributes, by the name its paper gives each and the regime it
    was trained in: the authors' own registry, fetched the first time."""
    path, = externals.fetched("MRSNet's model registry", DATA,
                              f"{NETWORKS}/paper-model-registry", ["model_registry.json"])
    return {(entry["paper_name"], entry["regime"]): entry
            for entry in json.loads(path.read_text())["instances"]}


#**************************************************************************************************#
#                                           Class MRSNet                                           #
#**************************************************************************************************#
#                                                                                                  #
# Quantifies GABA-edited MEGA-PRESS at 3 T from its edit-OFF and edit-ON spectra.                  #
#                                                                                                  #
#**************************************************************************************************#
class MRSNet(Model, paper_url="https://arxiv.org/abs/1909.03836"):
    """Quantifies GABA-edited MEGA-PRESS at 3 T from its edit-OFF and edit-ON spectra.

    The networks MRSNet distributes (Chandler et al.; github.com/qyber-black/Code-MRSNet),
    each as its authors trained it on simulated Siemens spectra at 123.23 MHz:

        mrsnet = MRSNet.published("QNet")                    # or "CNN", "YAE", "FCNN", ...
        results = mrsnet(scans)

    ``MRSNet.networks()`` lists them: eight architectures, five in two regimes, 'fixed'
    trained on spectra of one linewidth (2 Hz) and 'augmented' on linewidths of 1 to 10 Hz.

    A scan is one NIfTI-MRS with the two edit conditions along DIM_EDIT, the first OFF and
    the second ON, coils and averages combined, at 3 T on a Siemens scanner. Its points
    and bandwidth are free: MRSNet clamps the water peak, finds the scan's frequency shift
    on NAA or creatine, resamples 1.0 to 4.5 ppm onto 2048 points and scales by the
    largest OFF magnitude, as it does with a scanner's DICOM files. All of that, and the
    network, run in MRSNet's own code, in a process of its own for every 256 scans.

    Each result holds Cr, GABA, Gln, Glu and NAA relative to one another, as the network
    gives them ('raw'): it was trained on concentrations that sum to one. They are
    not concentrations in mM, and a value can come out below zero. ``qc`` holds the
    frequency shift MRSNet found, in ppm.

    Args:
        network (str): The network, as MRSNet's paper names it; see ``networks``.
        regime (str): 'fixed' or 'augmented'.

    Attributes:
        repo (Path): The original repository, which the network runs from.
        folder (Path): The saved network.
    """

    external = "mrsnet"
    repo = externals.path(external)
    acquisition = {"frequency": 123.23}
    batch_size = 256            # each batch starts MRSNet, which takes longer than it predicts

    #**********#
    #   init   #
    #**********#
    def __init__(self, network: str = "QNet", regime: str = "fixed") -> None:
        super().__init__()
        if (network, regime) not in registry():
            raise ValueError(f"MRSNet has no network '{network}' trained '{regime}'; it has "
                             f"{self.networks()}")
        self.network, self.regime = network, regime
        self.repo = externals.ensure(self.external)
        entry = registry()[network, regime]
        where = entry["checkpoint_path"].removeprefix("data/model-dist/").rpartition("/")[0]
        # by the registry's id, not its path: that one holds colons, which Windows refuses
        self.folder = externals.fetched(f"MRSNet's {network} ({regime})", DATA / entry["id"],
                                        f"{NETWORKS}/{where}", self._files(network))[0].parent
        self.metabolites = list(entry["metadata"]["metabolites"])

    #***********#
    #   files   #
    #***********#
    @staticmethod
    def _files(network: str) -> List[str]:
        """What a saved network of a kind is: Keras' archive, MRSNet's description of it,
        and for QNet-basis which basis set it solves against."""
        return [WEIGHTS, "mrsnet.json"] + ["basis_config.json"] * (network == "QNet-basis")

    #**************#
    #   networks   #
    #**************#
    @staticmethod
    def networks() -> List[Tuple[str, str]]:
        """The networks there are, each as (network, regime)."""
        return sorted(registry())

    #***************#
    #   published   #
    #***************#
    @classmethod
    def published(cls, network: str = "QNet", regime: str = "fixed") -> "MRSNet":
        """One of the original's networks, with a recipe that says where it came from."""
        model = cls(network=network, regime=regime)
        model.recipe = {"training": {
            "model": classpath(cls), "checkpoint": portable_file(model.folder / WEIGHTS),
            "registry id": registry()[network, regime]["id"],
            "converted with": {cls.external: externals.version(cls.external)}}}
        return model

    #***********#
    #   basis   #
    #***********#
    @functools.cached_property
    def basis(self) -> Path:
        """The folder of the basis sets, with the one QNet-basis solves against fetched: the
        ten FID-A spectra its basis_config.json states, at the 2000 Hz every network was
        trained on."""
        if self.network == "QNet-basis":
            config = json.loads((self.folder / "basis_config.json").read_text())
            names = [f"FIDA2D_{m}_MEGAPRESS_EDIT{c}_{config['linewidth']:.2f}_2000_"
                     f"{config['samples']}_{config['omega']}.mat"
                     for m in self.metabolites for c in CONDITIONS]
            source = f"{config['basis_source']}/basis_files"
            externals.fetched("MRSNet's basis set for QNet-basis", DATA / "basis" / source,
                              f"{BASES}/{source}", names)
        return DATA / "basis"

    #***********#
    #   check   #
    #***********#
    def check(self, item) -> None:
        """Refuse a scan without the two edit conditions alone, or not at the field the
        networks were trained for."""
        tags = list(item.dim_tags)
        if "DIM_EDIT" not in tags or item.shape[4 + tags.index("DIM_EDIT")] != len(CONDITIONS) \
                or np.prod(item.shape) != item.shape[3] * len(CONDITIONS):
            raise ValueError(f"MRSNet takes one averaged scan with OFF and ON along DIM_EDIT, "
                             f"not shape {item.shape} with {tags}")
        self._compare({"frequency": item.spectrometer_frequency[0]})

    #*************#
    #   prepare   #
    #*************#
    def prepare(self, items) -> Dict[str, np.ndarray]:
        """The scans as MRSNet reads a scanner's files: the samples as NIfTI-MRS stores
        them, which is the conjugate of what indexing gives, (scans, 2, points) with OFF
        first, and each scan's bandwidth, frequency and the ppm at its centre."""
        if len({item.shape[3] for item in items}) > 1:
            raise ValueError("MRSNet takes scans of the same number of points in one call")
        samples = [np.conj(np.asarray(item[:])).reshape(item.shape[3], len(CONDITIONS)).T
                   for item in items]
        return {"samples": np.stack(samples),
                "bandwidth": np.array([1 / item.dwelltime for item in items]),
                "frequency": np.array([item.spectrometer_frequency[0] for item in items]),
                "centre": np.array([item.SpecFreqChemShift for item in items])}

    #*************#
    #   predict   #
    #*************#
    def predict(self, x: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """One job of the driver's: MRSNet in its own process, with its checkout as its
        working folder and TensorFlow's own Keras 3, whatever Keras this process took."""
        with tempfile.TemporaryDirectory(prefix="mrsuite_mrsnet_") as folder:
            path = os.path.join(folder, "job.json")
            job = {"model": str(self.folder), "basis": str(self.basis),
                   "scans": os.path.join(folder, "scans.npz"),
                   "result": os.path.join(folder, "result.npz")}
            np.savez(job["scans"], **x)
            with open(path, "w") as fh:
                json.dump(job, fh)
            env = {key: value for key, value in os.environ.items()
                   if key not in ("TF_USE_LEGACY_KERAS", "KERAS_BACKEND")}
            proc = subprocess.run([sys.executable, str(DRIVER), path], cwd=self.repo,
                                  capture_output=True, text=True,
                                  env={**env, "PYTHONDONTWRITEBYTECODE": "1"})
            if proc.returncode != 0 or not os.path.exists(job["result"]):
                raise RuntimeError(f"MRSNet failed:\n{proc.stderr[-3000:]}")
            with np.load(job["result"]) as held:
                out = {key: held[key] for key in held.files}
        self.versions = json.loads(str(out["versions"]))
        return out

    #***************#
    #   interpret   #
    #***************#
    def interpret(self, out: Dict[str, np.ndarray], items) -> List[FitResult]:
        """MRSNet's output as one result per scan: the five metabolites as the network
        gives them, and the frequency shift MRSNet corrected."""
        names = [str(name) for name in out["metabolites"]]
        return [FitResult(method=f"mrsuite:{type(self).__name__}", metabolites=names,
                          concentrations={"raw": dict(zip(names, map(float, values)))},
                          qc={"shift": float(shift)})
                for values, shift in zip(out["concentrations"], out["shift"])]

    #*****************#
    #   fingerprint   #
    #*****************#
    def fingerprint(self) -> str:
        return hashlib.sha256((self.folder / WEIGHTS).read_bytes()).hexdigest()

    #*************#
    #   runtime   #
    #*************#
    def runtime(self) -> Dict[str, Any]:
        return {**super().runtime(), **getattr(self, "versions", {}),
                self.external: externals.version(self.external)}

    #*********************#
    #   save pretrained   #
    #*********************#
    def _save_pretrained(self, save_directory: Path) -> None:
        for name in self._files(self.network):
            shutil.copyfile(self.folder / name, save_directory / name)

    #*********************#
    #   from pretrained   #
    #*********************#
    @classmethod
    def _from_pretrained(cls, *, model_id: str, revision, **kwargs) -> "MRSNet":
        """The model with the network of a folder or a Hub repo."""
        hub = {key: kwargs.pop(key) for key in DOWNLOAD if key in kwargs}
        model = cls(**kwargs)
        if os.path.isdir(model_id):
            model.folder = Path(model_id)
        else:
            from huggingface_hub import hf_hub_download
            model.folder = Path([hf_hub_download(repo_id=model_id, filename=name,
                                                 revision=revision, **hub)
                                 for name in cls._files(model.network)][0]).parent
        return model

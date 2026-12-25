####################################################################################################
#                                          osprey_glcm.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. M.                                                                                   #
#                                                                                                  #
# Created: 26/11/26                                                                                #
#                                                                                                  #
# Purpose: Osprey's generalized linear-combination model (Osprey_gLCM, Zöllner et al. 2024),       #
#          which lives on Osprey's unreleased 3.0 branch: a second Osprey tree in a session of     #
#          its own, driven by a model procedure (one of Osprey's JSON files, or a changed copy),   #
#          its fit as MRSuite's uniform result.                                                    #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import json
import os
import shutil
from functools import lru_cache
from typing import Any, Dict, List, Optional, Union

import numpy as np

from mrsuite.bridges.base import dispatch
from mrsuite.bridges.fid_a import _files
from mrsuite.bridges.osprey import OspreyBridge
from mrsuite.core.basis import as_file
from mrsuite.core.method import method
from mrsuite.core.result import FitResult
from mrsuite.octave import scratch

# Osprey's own default (its job files, opts.fit.ModelProcedure.metab), and where the defaults live
DEFAULT = "3Step_Spline_invivo_Reg_Optim_Full_soft_constraint"
PROCEDURES = os.path.join("libraries", "FID-A", "fitTools", "fitModels", "Osprey_gLCM", "fitClass",
                          "model-procedures", "defaults")
# MRSuite's driver: the fit object is a MATLAB class, which neither runtime hands back to Python
DRIVERS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "octave",
                       "drivers", "osprey_glcm")


#**************************************************************************************************#
#                                       Class Osprey3Bridge                                        #
#**************************************************************************************************#
#                                                                                                  #
# The Osprey bridge on the 3.0 branch's tree, in a session of its own.                             #
#                                                                                                  #
#**************************************************************************************************#
class Osprey3Bridge(OspreyBridge):
    """The Osprey bridge on the 3.0 branch's tree, in a session of its own.

    The same dialect and the same machinery as ``mrsuite.osprey``, against the tree that
    holds Osprey_gLCM; its own session because two Osprey trees on one path would leave two
    versions of every function in scope.
    """

    name = "osprey_glcm"
    program = "Osprey gLCM"
    external = "osprey-3"

    #***************#
    #   available   #
    #***************#
    def available(self) -> List[str]:
        """The gLCM's own functions, Osprey_gLCM and what sits beside it; the rest of the
        tree is ``mrsuite.osprey``'s and stays reachable by name."""
        return sorted(name for name, path in _files(self._root).items()
                      if os.sep + "Osprey_gLCM" + os.sep in path)

    #***********#
    #   steps   #
    #***********#
    def steps(self) -> List[str]:
        """None: the gLCM models spectra, it does not process them."""
        return []

    #************#
    #   octave   #
    #************#
    @property
    def octave(self):
        """The session, with MRSuite's driver for the fit on its path."""
        started = self._octave is None
        octave = OspreyBridge.octave.fget(self)
        if started:
            octave.eval(f"addpath('{DRIVERS}');")
        return octave


bridge = Osprey3Bridge()


#***************#
#   procedure   #
#***************#
def procedure(name: str = DEFAULT) -> Dict[str, Any]:
    """
    One of Osprey's model procedures as a dict, to change and hand to ``fit`` as ``model``.

    Args:
        name (str): A file in Osprey's ``model-procedures/defaults`` folder, with or
            without ``.json``, or a path to any model procedure file.

    Returns:
        Dict[str, Any]: The procedure: its ``basisset`` and its ``Steps``.
    """
    with open(procedures().get(name.removesuffix(".json"), name)) as fh:
        return json.load(fh)


#****************#
#   procedures   #
#****************#
def procedures() -> Dict[str, str]:
    """Osprey's model procedures by name, from its defaults folder."""
    folder = os.path.join(bridge._root, PROCEDURES)
    return {f[:-5]: os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".json")}


#*************#
#   adapted   #
#*************#
def adapted(steps: Dict[str, Any], names: List[str]) -> Dict[str, Any]:
    """
    A model procedure for the basis functions at hand.

    Osprey's procedures are written for its own basis sets: each step lists the basis
    functions it includes by Osprey's names (its default metabolites), and the soft
    constraints tie amplitudes by those names. A basis set that holds every function the
    steps list, as Osprey's own do, is fitted as the procedure is written, so the fit is
    Osprey's own. Another basis set's functions would be left out of the fit without a
    word, and a constraint on a function it lacks would fail. So there each step's list
    becomes the functions the basis set has, as every fitter here fits the basis it is
    given, all but the water function (H2O, which no procedure of Osprey's includes) and,
    where the step's own list leaves out macromolecules and lipids, those (Osprey's rule
    for them: names starting MM or Lip); and a soft constraint stays only when every
    function it names is there.

    Args:
        steps (Dict[str, Any]): A procedure, as ``procedure`` reads it.
        names (List[str]): The basis set's function names.

    Returns:
        Dict[str, Any]: The procedure, adapted; the one given is left as it was.
    """
    steps = json.loads(json.dumps(steps))
    lists = [step.get("basisset", {}).get("include") for step in steps["Steps"]]
    if all(lists) and set().union(*lists) <= set(names):
        return steps
    names = [n for n in names if n != "H2O"]
    for step in steps["Steps"]:
        included = step.get("basisset", {}).get("include")
        with_mm = included is None or any(_mm(n) for n in included)
        step.setdefault("basisset", {})["include"] = [n for n in names if with_mm or not _mm(n)]
        sc = step.get("parametrizations", {}).get("metAmpl", {}).get("sc")
        if not sc:
            continue
        # Osprey writes the constraints as one row ("adj": [[...]]) or flat ("adj": [...])
        flat = isinstance(sc["adj"][0], str)
        rows = {key: sc[key] if flat else sc[key][0]
                for key in ("adj", "fix", "fix_factor", "ex", "sd")}
        keep = [i for i, (adj, fix) in enumerate(zip(rows["adj"], rows["fix"]))
                if set(_flat(adj)) | set(_flat(fix)) <= set(names)]
        if not keep:
            del step["parametrizations"]["metAmpl"]["sc"]
            continue
        for key, row in rows.items():
            kept = [row[i] for i in keep]
            sc[key] = kept if flat else [kept]
    return steps


#********#
#   mm   #
#********#
def _mm(name: str) -> bool:
    """Osprey's rule for a macromolecule or lipid basis function (osp_fitInitialise)."""
    return name.startswith(("MM", "Lip"))


# the macromolecules and lipids Osprey's mmdef simulates (MMLipLCModel.json)
MM_LIP = ["MM09", "MM12", "MM14", "MM17", "MM20", "Lip09", "Lip13a", "Lip13b", "Lip13c", "Lip13d",
          "Lip20"]


#**********#
#   flat   #
#**********#
def _flat(names: Any) -> List[str]:
    """The names in a soft constraint's entry, one or a list of them."""
    return [names] if isinstance(names, str) else [n for group in names for n in _flat(group)]


#***********#
#   basis   #
#***********#
@lru_cache(maxsize=None)
def _basis(path: str, mtime: float) -> Any:
    """A .BASIS file as a basis container, built once per process and version of the file."""
    return bridge.basis_from_lcmodel(path, add_mm=False)


#*********#
#   fit   #
#*********#
@method("Osprey gLCM", version=lambda: bridge.version(), runtime=lambda: bridge.runtime(),
        name="Osprey_gLCM", parallel=True)
def fit(data: Any, basis: Any, model: Union[str, Dict[str, Any]] = DEFAULT, mm: str = "basis",
        timeout: Optional[float] = None) -> Any:
    """
    Fit with Osprey's generalized linear-combination model, as MRSuite's uniform result.

    Osprey_gLCM runs the steps a model procedure lists (Osprey's default: a regularised
    spline baseline optimised in three steps, with soft constraints), scales the data to
    the basis as Osprey does and zero-fills it where a step fits the real part, and
    computes the Cramér-Rao lower bounds of every amplitude; the fit object stays in
    the interpreter (MRSuite's ``mrsuite_glcm.m`` reads its parameters off it).

    Args:
        data: NIfTI-MRS or NIfTI-MRS+. A batch is fitted spectrum by spectrum.
        basis: A Basis (``mrsuite.io.basis``), an LCModel ``.BASIS`` file, as every fitter
            takes, or a basis container from ``bridge.basis`` or ``bridge.basis_from_lcmodel``.
        model (Union[str, Dict[str, Any]]): The model procedure: the name of one of
            Osprey's (``procedures()``), a path to a JSON file, or a dict from
            ``procedure()``, changed. The default's regularisation search costs: on one
            spectrum, in a session already started, it took 4 s in MATLAB and 14 s in
            Octave, the one-step ``1Step_Spline_invivo_Reg`` 0.5 s and 2 s.
        mm (str): Whose macromolecules and lipids: 'basis' takes the basis set's own, as
            every fitter here does, and drops the procedure's ``mmdef``; 'osprey' keeps the
            procedure's, which simulates Osprey's set in place of the basis set's and
            scales it to the water function the basis set then has to hold. Either way the
            procedure is fitted as written where the basis set holds every function it
            lists, and to the basis set's names where not (see ``adapted``).
        timeout (Optional[float]): Seconds the fit may take in the interpreter.
        workers (int): Processes to spread a batch over (see ``mrsuite.core.parallel``).

    Returns:
        A FitResult, or one per spectrum for a batch: raw amplitudes in the data's units,
        creatine-referenced concentrations, the relative CRLBs, the information criteria
        and the mean squared residual as QC, and as raw the final parameters, the raw CRLBs,
        the scale and the model procedure used.
    """
    basis = as_file(basis)
    if isinstance(basis, (str, os.PathLike)):
        basis = _basis(os.path.abspath(basis), os.path.getmtime(basis))
    names = [str(n) for n in np.asarray(basis["name"]).ravel()]
    if mm not in ("basis", "osprey"):
        raise ValueError(f"mm is 'basis' or 'osprey', not '{mm}'")
    if mm == "osprey" and "H2O" not in names:
        raise ValueError("Osprey's simulated macromolecules are scaled to the basis set's water "
                         "function (H2O), which this basis set lacks: mm='basis' fits its own")
    steps = procedure(model) if isinstance(model, str) else dict(model)
    if mm == "basis":
        steps = {**steps, "basisset": {k: v for k, v in steps.get("basisset", {}).items()
                                       if k != "mmdef"}}
    fitted = adapted(steps, names if mm == "basis" else [n for n in names if not _mm(n)] + MM_LIP)
    folder = scratch("mrsuite_glcm_")
    path = os.path.join(folder, "model.json")
    try:
        with open(path, "w") as fh:
            json.dump(fitted, fh, indent=1)
        out = bridge.mrsuite_glcm(bridge.codec.nifti2fida(data), path, basis, timeout=timeout)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return to_result(out, model=fitted if isinstance(model, dict) else model)


#***************#
#   to result   #
#***************#
def to_result(out: dict, model: Union[str, Dict[str, Any]]) -> FitResult:
    """
    Map the parameters of a gLCM fit onto MRSuite's uniform result.

    Args:
        out (dict): The names, the included functions, the final parameters, the raw
            CRLBs, the scale and the criteria, as ``fit`` reads them off the fit object.
        model (Union[str, Dict[str, Any]]): The model procedure, recorded on the result:
            its name, or the procedure itself as it was fitted.

    Returns:
        FitResult: Raw amplitudes multiplied back by the scale, creatine-referenced
        concentrations as Osprey's quantify stage forms them, the relative CRLBs, AIC, BIC
        and the mean squared residual as QC.
    """
    names = [str(n) for n in np.asarray(out["names"]).ravel()]
    included = np.asarray(out["include"]).ravel().astype(bool)
    names = [n for n, keep in zip(names, included) if keep]
    scale = float(np.asarray(out["scale"]).ravel()[0])
    ampl = np.asarray(out["parsOut"]["metAmpl"], dtype=float).ravel() * scale
    crlb = np.asarray(out["rawCRLB"]["metAmpl"], dtype=float).ravel() * scale
    raw = dict(zip(names, (float(a) for a in ampl)))

    concentrations = {"raw": raw}
    tcr = raw.get("Cr", 0.0) + raw.get("PCr", 0.0)
    if tcr:
        concentrations["internal"] = {k: v / tcr for k, v in raw.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        percentage = dict(zip(names, (float(p) for p in 100 * crlb / ampl)))
    qc = {key: float(np.asarray(out[field]).ravel()[0])
          for key, field in (("aic", "AIC"), ("bic", "BIC"), ("residual", "residual"))}
    return FitResult(method="osprey_glcm:Osprey_gLCM", metabolites=names,
                     concentrations=concentrations, uncertainties={"percentage": percentage},
                     qc=qc, raw={"parsOut": out["parsOut"], "rawCRLB": out["rawCRLB"],
                                 "scale": scale, "model": model, "steps": int(np.asarray(
                                     out["steps"]).ravel()[0])})


#*************#
#   getattr   #
#*************#
def __getattr__(name: str) -> Any:
    """Module-level dispatch, so Osprey 3.0's functions are reachable by name."""
    return dispatch(bridge, name)


#*********#
#   dir   #
#*********#
def __dir__() -> List[str]:
    return sorted(set(globals()) | set(bridge.available()))

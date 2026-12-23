####################################################################################################
#                                            lcmodel.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-08                                                                              #
#                                                                                                  #
# Purpose: Fitting with LCModel, through PyLCModel. LCModel is a binary rather than a              #
#          library, so there is no function surface to dispatch onto; PyLCModel takes              #
#          NIfTI-MRS and NIfTI-MRS+ itself, so all that is left here is the mapping onto           #
#          MRSuite's uniform result.                                                               #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from mrsuite.bridges.base import Deferred
from mrsuite.core.basis import as_file
from mrsuite.core.method import method
from mrsuite.core.result import FitResult
from mrsuite.octave import scratch


#*****************#
#   diagnostics   #
#*****************#
def _diagnostics(coord: Path) -> str:
    """LCModel's diagnostic table from a .coord, e.g. 'FATAL MYBASI 31' for a basis it
    cannot read; one line."""
    try:
        lines = coord.read_text(errors="replace").splitlines()
    except OSError:
        return "no .coord written"
    for n, line in enumerate(lines):
        if "lines in following diagnostic table" in line:
            count = int(line.split()[0])
            return "; ".join(" ".join(l.split()) for l in lines[n + 1:n + 1 + count])
    return "no diagnostics in the .coord"


#***************#
#   to result   #
#***************#
def to_result(parsed: tuple, method: str = "lcmodel:LCModel",
              scaling: str = "raw", fit: Optional[Dict[str, Any]] = None) -> FitResult:
    """
    Map one parsed LCModel ``.coord`` onto MRSuite's uniform result.

    Args:
        parsed (tuple): What ``coord.read_coord(path, meta=True)`` returned, i.e.
            (metabolites, concentrations, %SD, /Cr+PCr ratios, FWHM, S/N, shift, phase).
        method (str): Recorded on the result.
        scaling (str): Where the concentration column is filed. LCModel reports one
            column whose meaning depends on the fit: unreferenced numbers ('raw'), or
            mM when a water reference enabled its water scaling ('molarity', matching
            where FSL-MRS files water-scaled values).
        fit (Optional[dict]): The fitted series of the same ``.coord``, as
            ``coord.read_fit`` returns them: ppm, data, completeFit, baseline.

    Returns:
        FitResult: With the reported and creatine-referenced concentrations, %SD as
        the uncertainty, LCModel's own FWHM and S/N as QC, and the series as raw.
    """
    metabs, concs, crlbs, tcr, fwhm, snr, shift, phase = parsed

    out = FitResult(
        method=method,
        metabolites=list(metabs),
        concentrations={scaling: dict(zip(metabs, (float(c) for c in concs))),
                        "internal": dict(zip(metabs, (float(t) for t in tcr)))},
        uncertainties={"percentage": dict(zip(metabs, (float(c) for c in crlbs)))},
        raw={"shift": shift, "phase": phase, "coord": parsed, "fit": fit})

    # LCModel reports these itself, so they are its own numbers rather than ours
    for name, value in (("fwhm_ppm", fwhm), ("snr", snr)):          # its FWHM is in ppm
        if value is not None:
            out.qc[name] = float(value)
    return out


#************#
#   curves   #
#************#
def curves(raw: Dict[str, Any]) -> Dict[str, Any]:
    """The .coord's fitted series by MRSuite's names: LCModel's phased data, its
    complete fit and the background it fitted, over its fit range."""
    fit = raw["fit"]
    return {"ppm": fit["ppm"], "data": fit["data"], "fit": fit["completeFit"],
            "baseline": fit["baseline"]}


#*************#
#   version   #
#*************#
def _version() -> str:
    """PyLCModel's release, which decides how LCModel is driven."""
    from lcmodel_wrapper import __version__
    return f"PyLCModel {__version__}"


#************#
#   binary   #
#************#
def _binary() -> Dict[str, Any]:
    """The LCModel binary, which the provenance records by its bytes: LCModel is what
    fits, not the wrapper. It is the one PyLCModel resolves, which ``LCMODEL_EXEC``
    chooses, so it is the one that ran."""
    from lcmodel_wrapper import binaries
    return {"binary": binaries.resolve_executable()}


#*********#
#   fit   #
#*********#
@method("LCModel", version=_version, runtime=_binary, name="LCModel", batched=True,
        parallel=True)
def fit(data: Any, basis: Any = None, water: Any = None, ppmlim: Optional[tuple] = None,
        control: Optional[str] = None, **kwargs) -> Any:
    """
    Fit with LCModel, as MRSuite's uniform result.

    Args:
        data: NIfTI-MRS or NIfTI-MRS+. A batch is fitted spectrum by spectrum.
        basis: A Basis (``mrsuite.io.basis``), or a path to an LCModel ``.basis`` file.
            Optional with a control file, which then fits with the basis set it names.
        water: Unsuppressed reference, enabling LCModel's water scaling. One per
            spectrum. With it the concentrations are mM and filed under 'molarity';
            without it they are unreferenced and filed under 'raw'.
        ppmlim (tuple): Fit range in ppm: (0.5, 4.2) unless given, or the control's own.
        control (str): An LCModel control file to fit with, as a study keeps one: fitted as
            it is written but for the basis and ppm range given here. Its nunfil, deltat
            and hzpppm must be the data's (PyLCModel says so where not). By default
            PyLCModel writes one of its own.
        **kwargs: Passed to ``PyLCModel``, e.g. ``save_path``, ``conj``. The binary is
            chosen with ``LCMODEL_EXEC``, not ``path2exec``, so the provenance can tell it.
            Each call works in a folder of its own: PyLCModel names its files temp0,
            temp1..., so calls side by side (``workers``) in one folder would read each
            other's. Without a ``save_path`` it is removed afterwards; with one, it is kept
            there, as ``lcmodel_<random>``.
        workers (int): Processes to spread a batch over (see ``mrsuite.core.parallel``).

    Returns:
        A FitResult, or one per spectrum for a batch, each with the data's processing
        history and the fit itself as its provenance.
    """
    from lcmodel_wrapper import PyLCModel, coord

    if "path2exec" in kwargs:
        raise TypeError("choose the LCModel binary with LCMODEL_EXEC instead of path2exec")
    own = "save_path" not in kwargs
    if not own:
        os.makedirs(kwargs["save_path"], exist_ok=True)
    workdir = scratch("lcmodel_") if own else \
        tempfile.mkdtemp(prefix="lcmodel_", dir=kwargs["save_path"])
    try:
        given = {"path2basis": None if basis is None else str(as_file(basis)),
                 "ppmlim": ppmlim, "control": None if control is None else str(control)}
        engine = PyLCModel(**{k: v for k, v in given.items() if v is not None},
                           **{**kwargs, "save_path": workdir})
        scaling = "raw" if water is None else "molarity"
        results = []
        for i, report in enumerate(engine.report(data, water)):
            if not report[0]:                      # no metabolites: LCModel said why
                raise RuntimeError("LCModel fitted nothing: "
                                   + _diagnostics(Path(workdir) / f"temp{i}.coord"))
            results.append(to_result(report, scaling=scaling,
                                     fit=coord.read_fit(Path(workdir) / f"temp{i}.coord")))
        return results
    finally:
        if own:
            shutil.rmtree(workdir, ignore_errors=True)


# ``lcmodel.step.fit(basis)``, as the bridges' fits are steps: LCModel is a binary rather
# than a library, so there is no bridge, but its fit is a pipeline step all the same
step = Deferred(sys.modules[__name__])

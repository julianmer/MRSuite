####################################################################################################
#                                            osprey.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-08                                                                              #
#                                                                                                  #
# Purpose: Bridge onto Osprey's Octave function surface. Osprey bundles its own copy of            #
#          FID-A and has let it drift from upstream, so the machinery is FID-A's but the           #
#          struct is not: the codec here is the delta between the two dialects.                    #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import itertools
import json
import os
import re
import shutil
import warnings
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from mrs_tools.constants import PPM_SHIFT
from nifti_mrs.nifti_mrs import NIFTI_MRS
from nifti_mrs_plus import NIfTI_MRS_Plus

from mrsuite import __version__, externals
from mrsuite.bridges.base import dispatch
from mrsuite.bridges.fid_a import FIDABridge, FIDACodec
from mrsuite.core import provenance
from mrsuite.core.basis import as_file
from mrsuite.core.method import method
from mrsuite.core.result import FitResult
from mrsuite.octave import build_lbfgsb, resolve_runtime, scratch

OSPREY_ROOT = externals.path("osprey")
# MRSuite's stand-in naming the platform as SPM12 knows it, which Osprey's segmentation runs
PLATFORM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "octave",
                        "drivers", "platform")
# MRSuite's stand-in saving the pages of Osprey's PDFs, which MATLAB's saveas refuses
DRIVERS = os.path.join(os.path.dirname(PLATFORM), "osprey")
# Osprey's spectral registrations, which its pipeline starts from op_preref's frequency
PREREFERENCED = {"op_robustSpecReg", "op_probabSpecReg", "op_SpecRegFreqRestrict"}
# the sub-spectra Osprey fits, sub-spectra separately, by sequence (osp_fitUnEdited,
# osp_fitMEGA, osp_fitHERMES with diff3 for a third target, osp_fitHERCULES); unedited and
# MEGA again with measured MM (_Basis_2) and with a mean MM model (_Basis_3)
SUBSPECTRA = {"UnEdited": ("A",), "MEGA": ("A", "diff1"),
              "HERMES": ("sum", "diff1", "diff2", "diff3"), "HERCULES": ("sum", "diff1", "diff2")}


#**************************************************************************************************#
#                                        Class OspreyCodec                                         #
#**************************************************************************************************#
#                                                                                                  #
# The FID-A codec in Osprey's dialect of the same struct.                                          #
#                                                                                                  #
#**************************************************************************************************#
class OspreyCodec(FIDACodec):
    """The FID-A codec in Osprey's dialect of the same struct.

    Osprey's bundled FID-A has diverged from upstream in how it derives a spectrum from
    a FID, and the two are mirror images:

    ==============  ==========================  ==============================
    ..              upstream FID-A              Osprey's copy
    ==============  ==========================  ==============================
    ``fids``        the file's conjugate        the file's conjugate
    ``specs``       ``fftshift(ifft(fids))``    ``fftshift(fft(fids))``
    ``ppm``         ``-f/(Bo*42.577) + 4.65``   ``f/(Bo*42.577) + centerFreq``
    ``te``/``tr``   seconds                     milliseconds
    ==============  ==========================  ==============================

    Each is self-consistent - the same FID with an ifft and a descending axis describes
    the same spectrum as with an fft and an ascending axis - but a
    struct built for one is not valid for the other, and the failure is a mirrored
    spectrum rather than an error. Checked against the data rather than against either
    loader: only this combination puts the largest peak of the challenge spectrum at
    2.04 ppm, where NAA is.

    Both take the conjugate of a file's samples (FID-A's io_loadspec_niimrs: "FID-A needs
    the conjugate"), which is what nifti_mrs hands out, so neither codec conjugates; they
    differ in the transform and the axis.
    """

    #**********#
    #   init   #
    #**********#
    def __init__(self, centre_ppm: Optional[float] = None):
        """
        Args:
            centre_ppm (Optional[float]): ppm at the centre of the spectrum, for every
                conversion this codec makes. None takes each spectrum's own, which is
                what it should almost always be: fit_resampleBasis interpolates the
                basis set's ppm axis onto the data's, and each side states its own
                centre (Osprey's shipped basis sets say 3, an LCModel .BASIS says what
                its PPMSEP says), so the two line up as long as neither is guessed.
        """
        self.centre_ppm = centre_ppm

    #****************#
    #   nifti2fida   #
    #****************#
    def nifti2fida(self, data: NIFTI_MRS, centre_ppm: Optional[float] = None) -> dict:
        """
        Convert NIfTI-MRS into an Osprey-flavoured FID-A struct.

        Args:
            data (NIFTI_MRS): Input MRS data.
            centre_ppm (Optional[float]): Overrides the codec's own centre for this call.

        Returns:
            dict: The struct, in Osprey's dialect.
        """
        out = super().nifti2fida(data, centre_ppm=self.centre_ppm if centre_ppm is None
                                 else centre_ppm)
        if "data" in out:                             # a grid: FID-A's CSI struct, which Osprey has no use for
            raise ValueError("Osprey takes one voxel at a time: take the grid apart with "
                             "mrsuite.mrsi.voxels first")
        centre = out["centerFreq"]                    # resolved, from the data if not given

        fids = np.asarray(out["fids"])
        out["specs"] = np.fft.fftshift(np.fft.fft(fids, axis=0), axes=0)

        # ascending, and rebuilt rather than negated so it matches Osprey's own formula
        sw, n_pts = float(out["spectralwidth"]), fids.shape[0]
        bo = float(np.asarray(out["Bo"]).ravel()[0])
        f = np.linspace(-sw / 2 + sw / (2 * n_pts), sw / 2 - sw / (2 * n_pts), n_pts)
        out["ppm"] = f / (bo * 42.577) + centre

        out["te"] = float(out["te"]) * 1e3
        out["tr"] = float(out["tr"]) * 1e3

        # fit_Osprey copies dataToFit.names onto the resampled basis set. Osprey's own
        # processing stage sets it; a tuple so oct2py sends a cell array, not a matrix.
        out.setdefault("names", ("A",))

        # Osprey's loader records which of its acquisition types this is, and its fit
        # branches on them. Unedited is the only one a plain single-voxel spectrum can be.
        out["flags"].update(isUnEdited=1, isMEGA=0, isHERMES=0, isHERCULES=0,
                            isMRSI=0, isPRIAM=0)

        # Every Osprey processing step records provenance through
        # op_add_analysis_provenance, which reads hdr_ext.ProcessingSoftwareVersion and
        # raises in both its try and its catch when the field is absent. It is a
        # standard NIfTI-MRS field and MRSuite is the software in question, so fill it.
        nii = out["nii_mrs"]
        hdr_ext = dict(nii["hdr_ext"])
        hdr_ext.setdefault("ProcessingSoftwareVersion", f"MRSuite {__version__}")
        # It appends there with ProcessingApplied{end+1,1}, assuming a column, but both
        # runtimes hand a list over as a 1xN row: from two entries on that makes a 2-D cell,
        # which MATLAB cannot return. Osprey starts its own instead, fida2nifti drops it,
        # and the method keeps the input's history and records the step itself.
        hdr_ext.pop("ProcessingApplied", None)
        nii["hdr_ext"] = hdr_ext
        return out

    #****************#
    #   fida2nifti   #
    #****************#
    def fida2nifti(self, fida: dict) -> NIFTI_MRS:
        """
        Convert an Osprey struct back to NIfTI-MRS.

        Args:
            fida (dict): A struct in Osprey's dialect.

        Returns:
            NIFTI_MRS: The spectra.
        """
        fida = dict(fida)
        # Osprey's own record of the step (see nifti2fida), so the input's history carries over
        nii = dict(fida["nii_mrs"])
        nii["hdr_ext"] = {k: v for k, v in dict(nii["hdr_ext"]).items()
                          if k != "ProcessingApplied"}
        fida["nii_mrs"] = nii
        return super().fida2nifti(fida)


#**************************************************************************************************#
#                                        Class OspreyBridge                                        #
#**************************************************************************************************#
#                                                                                                  #
# Dispatches onto Osprey, converting NIfTI-MRS at the boundary.                                    #
#                                                                                                  #
#**************************************************************************************************#
class OspreyBridge(FIDABridge):
    """Dispatch onto Osprey, converting NIfTI-MRS at the boundary.

    Derived from the FID-A bridge because Osprey ships FID-A inside itself and speaks
    its structs: the Octave session, the name resolution and the discovery are the same
    work against a different tree. What differs is the dialect, hence the codec.

    The two bridges keep separate Octave sessions, which matters here: putting both
    trees on one path would leave two versions of every ``op_*`` in scope, and which one
    answered would depend on the order they were added.

    Unlike FSL-MRS, fitting needs no adapter. Osprey takes the basis as an ordinary
    argument - ``fit_runFit(dataToFit, basisSet, fitModel, fitOpts)`` - so the data
    converts through the codec, the basis passes through as a struct, and the whole
    toolbox including the fit is reachable by dispatch.
    """

    name = "osprey"
    program = "Osprey"
    external = "osprey"

    #**********#
    #   init   #
    #**********#
    def __init__(self, osprey_root: Optional[str] = None, verbose: bool = False,
                 runtime: Optional[str] = None, centre_ppm: Optional[float] = None):
        super().__init__(fida_root=osprey_root, verbose=verbose,
                         runtime=runtime)
        self.centre_ppm = centre_ppm

    #************#
    #   octave   #
    #************#
    @property
    def octave(self):
        """Octave session, with Osprey's bundled solver compiled first.

        The core fit reaches lbfgsb_wrapper, and Osprey ships only MATLAB MEX binaries
        of it. Best effort: the build needs mkoctfile, and everything outside the fit
        works without it, so a failure here is reported rather than fatal.

        Under every runtime the platform stand-in goes on: SPM12 refuses MATLAB's MACA64 on
        Apple silicon, and Osprey takes its MACI64 alike, for the same LCModel binary.
        """
        if self._octave is None:
            if resolve_runtime(self._runtime) != "matlab":
                try:
                    build_lbfgsb(self._root, runtime=self._runtime)
                except (FileNotFoundError, RuntimeError) as exc:
                    warnings.warn(f"Osprey's L-BFGS-B-C solver was not built ({exc}); "
                                  f"fit_runFit will fail, other functions are unaffected.",
                                  stacklevel=2)
            FIDABridge.octave.fget(self).eval(f"addpath('{PLATFORM}');")
        return FIDABridge.octave.fget(self)

    #*************#
    #   resolve   #
    #*************#
    def _resolve(self, func: str) -> Callable:
        """A function on Osprey's path; its spectral registrations given, where no start
        frequency is, the one Osprey's own pipeline gives them (OspreyProcess.m, lines 248
        and 258): op_preref's, from creatine and choline. Without one they start each
        transient from one peak of its own: choline, or for op_robustSpecReg residual water,
        which well-suppressed data does not have, so it aligns on noise."""
        target = super()._resolve(func)
        if func not in PREREFERENCED:
            return target

        def registered(data, *given, **options):
            if len(given) < 3:                               # seqType, echo, F0
                seq = given[0] if given else "unedited"
                echo = given[1] if len(given) > 1 else 0
                given = (seq, echo, self.octave.feval("op_preref", data, seq, nout=1))
            return target(data, *given, **options)

        return registered

    #***********#
    #   codec   #
    #***********#
    @property
    def codec(self) -> OspreyCodec:
        """Converter for NIfTI-MRS <-> Osprey's FID-A structs."""
        if self._codec is None:
            self._codec = OspreyCodec(centre_ppm=self.centre_ppm)
        return self._codec

    #*****************#
    #   fit options   #
    #*****************#
    @staticmethod
    def fit_options(**overrides) -> dict:
        """
        Options for ``fit_runFit``, as Osprey's own initialisation would set them.

        ``fit_runFit`` fills in only range, rangeWater and bLineKnotSpace when no options
        are passed. The rest normally arrive from a job file by way of osp_fitInitialise,
        and fit_Osprey reads them without checking, so calling fit_runFit directly fails
        on the first one missing. GAP is the empty default osp_fitUnEdited passes, which
        is ``MRSCont.opts.fit.GAP.A``, not the whole GAP struct.

        Args:
            **overrides: Fields to change, e.g. ``range=[0.5, 4.0]``.

        Returns:
            dict: Options ready to hand to ``fit_runFit``.
        """
        opts = {"range": [0.2, 4.2], "rangeWater": [2.0, 7.4],
                "bLineKnotSpace": 0.4, "GAP": np.array([])}
        opts.update(overrides)
        return opts

    #***********#
    #   basis   #
    #***********#
    def basis(self, path: str, names: Optional[List[str]] = None,
              subspectrum: Optional[int] = None) -> Any:
        """
        Load one of Osprey's basis sets, ready for ``fit_runFit``.

        The shipped ``.mat`` files hold only FIDs; Osprey adds the spectra and the ppm
        axis on load, which ``osp_fitInitialise`` does through this same call. Skipping
        it leaves fit_resampleBasis reading a field that is not there. They also hold
        every metabolite simulated and, for edited sequences, every sub-spectrum, which
        ``osp_fitInitialise`` narrows to what a fit uses before fitting; ``names`` and
        ``subspectrum`` do the same here.

        Args:
            path (str): Path to a basis ``.mat``, absolute or relative to the repo.
            names (Optional[List[str]]): Components to keep, e.g. Osprey's default
                metabolites and its macromolecules; the file's order is kept, which
                puts the metabolites before the MM/Lip as osp_recalculate_basis_specs
                assumes. None keeps all.
            subspectrum (Optional[int]): One sub-spectrum of an edited basis, 0-based
                along its third dimension, e.g. the edit-OFF one for fitting edit-OFF
                spectra. None keeps all.

        Returns:
            The basis set container, as an Octave struct.

        Raises:
            ValueError: Names the basis does not hold.
        """
        select = ""
        if names is not None:
            cell = "{" + ", ".join(f"'{n}'" for n in names) + "}"
            missing = self.octave.eval(f"setdiff({cell}, load('{path}').BASIS.name)", nout=1)
            if np.size(missing):
                raise ValueError(f"{path} holds no {', '.join(map(str, np.ravel(missing)))}")
            select += (f"keep = ismember(mrsuite_B.name, {cell}); "
                       f"mrsuite_B.fids = mrsuite_B.fids(:, keep, :); "
                       f"mrsuite_B.name = mrsuite_B.name(keep); "
                       f"mrsuite_B.nMM = sum(strncmp(mrsuite_B.name, 'MM', 2) | "
                       f"strncmp(mrsuite_B.name, 'Lip', 3)); "
                       f"mrsuite_B.nMets = numel(mrsuite_B.name) - mrsuite_B.nMM; ")
        # osp_fitInitialise scales the data against the basis' maximum over every
        # sub-spectrum of the metabolites it keeps, so that is taken before the cut
        select += ("mrsuite_B.sz = size(mrsuite_B.fids); "
                   "mrsuite_all = osp_recalculate_basis_specs(mrsuite_B); "
                   "mrsuite_max = max(real(mrsuite_all.specs(:))); ")
        if subspectrum is not None:
            select += f"mrsuite_B.fids = mrsuite_B.fids(:, :, {subspectrum + 1}); "
        self.octave.eval(f"mrsuite_b = load('{path}'); mrsuite_B = mrsuite_b.BASIS; {select}"
                         f"mrsuite_B.sz = size(mrsuite_B.fids); "
                         f"mrsuite_basis = osp_recalculate_basis_specs(mrsuite_B); "
                         f"mrsuite_basis.specs_max = mrsuite_max;")
        return self.octave.pull("mrsuite_basis")

    #************************#
    #   basis from lcmodel   #
    #************************#
    def basis_from_lcmodel(self, path: str, add_mm: bool = True,
                           centre_ppm: Optional[float] = None) -> Any:
        """
        Build a basis set from an LCModel ``.BASIS`` file.

        Osprey's own path in two steps, because neither half does the job alone:
        io_readlcmraw_basis returns one FID-A struct per metabolite, and fit_makeBasis
        assembles a container but only from a folder of ``.mat`` files. So the structs
        are written out and handed straight back.

        The file is read from a copy in the scratch folder, which the container sees
        wherever the original lives. io_readlcmraw_basis takes the ppm at the centre from
        PPMSEP in the $NMUSED block MakeBasis writes, and without it fit_makeBasis puts
        the centre at 3 ppm; a file that does not state it (PyLCModel's, for one) gets
        the block in the copy, at ``centre_ppm``. Its flipud(fftshift(conj(.))) also
        lands an even-length spectrum one bin low, which is shifted back. fit_makeBasis
        saves what it builds in Octave's working folder, so it runs in the scratch one.

        Args:
            path (str): An LCModel ``.BASIS`` file.
            add_mm (bool): Add Osprey's macromolecule and lipid basis functions.
            centre_ppm (Optional[float]): ppm at the centre, for a file without PPMSEP.
                Defaults to the codec's, else to what NIfTI-MRS assumes for 1H data
                that does not state it either (4.65).

        Returns:
            The basis set container, ready for ``fit_runFit``.
        """
        folder = scratch("mrsuite_basis_")
        with open(path) as fh:
            text = fh.read()
        if "PPMSEP" not in text:
            centre = next(c for c in (centre_ppm, self.codec.centre_ppm, PPM_SHIFT["1H"])
                          if c is not None)
            text = re.sub(r"^([ \t]*\$BASIS[ \t\r]*)$",
                          f" $NMUSED\n PPMSEP = {centre},\n $END\n\\1", text, flags=re.M)
        source = os.path.join(folder, "source.basis")
        with open(source, "w") as fh:
            fh.write(text)
        try:
            # MATLAB as well as Octave: plain names, as MATLAB's cannot start with an
            # underscore, and try/catch rather than Octave's unwind_protect
            self.octave.eval(f"""
                mrsuite_raw = io_readlcmraw_basis('{source}');
                mrsuite_mets = fieldnames(mrsuite_raw);
                for mrsuite_k = 1:numel(mrsuite_mets)
                    b = mrsuite_raw.(mrsuite_mets{{mrsuite_k}});
                    if mod(numel(b.specs), 2) == 0
                        b.specs = circshift(b.specs, 1);
                        b.fids = ifft(ifftshift(b.specs, 1), [], 1);
                    end
                    save(fullfile('{folder}', [mrsuite_mets{{mrsuite_k}} '.mat']), 'b', '-v7');
                end
                mrsuite_here = pwd;
                cd('{folder}');
                try
                    mrsuite_basis = fit_makeBasis('{folder}', {int(add_mm)}, 'unedited');
                catch mrsuite_error
                    cd(mrsuite_here);
                    rethrow(mrsuite_error);
                end
                cd(mrsuite_here);
            """)
            return self.octave.pull("mrsuite_basis")
        finally:
            shutil.rmtree(folder, ignore_errors=True)      # what it read is in the container


#***************#
#   to result   #
#***************#
def to_result(params: dict, res_basis: dict,
              method: str = "osprey:Osprey", scale: float = 1.0,
              model: Optional[dict] = None) -> FitResult:
    """
    Map an Osprey fit onto MRSuite's uniform result.

    Osprey reports amplitudes on the basis set's own scale and leaves referencing to
    its quantify stage, so the creatine-referenced concentrations are formed here the
    way OspreyQuantify does: divided by Cr + PCr.

    Args:
        params (dict): ``fitParams`` from ``fit_runFit``.
        res_basis (dict): The resampled basis set it returned alongside, which carries
            the metabolite names in fit order.
        method (str): Recorded on the result.
        scale (float): What the data were divided by before the fit; the raw amplitudes
            are multiplied back, so they stay in the units of the data passed in.
        model (Optional[dict]): ``ModelOutput`` from ``fit_OspreyParamsToModel``: the
            data as fitted, the complete fit, baseline, residual and each basis
            function's share over the fit range, at the scale the fit ran at.

    Returns:
        FitResult: Raw and creatine-referenced concentrations, the linewidth and residual
        Osprey reports as QC, and as raw the fit parameters, the resampled basis, the scale
        and the model.
    """
    names = [str(n) for n in np.asarray(res_basis["name"]).ravel()]
    ampl = np.asarray(params["ampl"], dtype=float).ravel() * scale
    raw = dict(zip(names, (float(a) for a in ampl)))

    concentrations = {"raw": raw}
    tcr = raw.get("Cr", 0.0) + raw.get("PCr", 0.0)
    if tcr:
        concentrations["internal"] = {k: v / tcr for k, v in raw.items()}

    qc = {}
    for key, name in (("refFWHM", "fwhm_ppm"), ("Res", "residual")):     # fit_Osprey's, in ppm
        if key in params:
            qc[name] = float(np.asarray(params[key]).ravel()[0])

    return FitResult(method=method, metabolites=names, concentrations=concentrations,
                     qc=qc,
                     raw={"fitParams": params, "resBasisSet": res_basis, "scale": scale,
                          "model": model})


#************#
#   curves   #
#************#
def curves(raw: dict) -> dict:
    """Osprey's model by MRSuite's names, multiplied back to the units of the data
    passed in."""
    model, scale = raw["model"], raw["scale"]
    return {"ppm": model["ppm"],
            **{name: np.asarray(model[key], dtype=float) * scale
               for name, key in (("data", "data"), ("fit", "completeFit"),
                                 ("baseline", "baseline"))}}


bridge = OspreyBridge()


#***********#
#   basis   #
#***********#
@lru_cache(maxsize=None)
def _basis(path: str, mtime: float) -> Any:
    """A .BASIS file as a basis container, built once per process and version of the file:
    a batch is fitted spectrum by spectrum."""
    return bridge.basis_from_lcmodel(path, add_mm=False)


#*********#
#   fit   #
#*********#
@method("Osprey", version=lambda: bridge.version(), runtime=lambda: bridge.runtime(),
        name="fit_runFit", parallel=True)      # per call: a caller may swap in a MATLAB bridge
def fit(data: Any, basis: Any, fit_opts: Optional[dict] = None,
        timeout: Optional[float] = None, priors: Optional[FitResult] = None) -> Any:
    """
    Fit with Osprey, as MRSuite's uniform result.

    Each spectrum is divided by Osprey's own scale first, max(real(data)) over
    max(real(basis)), as osp_fitInitialise sets it for osp_fitUnEdited: the soft priors
    on linewidths and shifts are weighed against the unnormalised residual, so without
    it the fit, not just its amplitudes, depends on the scale of the data.

    A result carries no uncertainties: Osprey's own model reports no CRLBs, its call to
    fit_Osprey_CRLB left commented out (fit_Osprey.m:191, in Osprey 3 too). Osprey 3's
    gLCM gives them (``mrsuite.bridges.osprey_glcm``).

    Args:
        data: NIfTI-MRS or NIfTI-MRS+. A batch is fitted spectrum by spectrum.
        basis: A Basis (``mrsuite.io.basis``), an LCModel ``.BASIS`` file, as every
            fitter takes, or a basis container from ``bridge.basis`` or
            ``bridge.basis_from_lcmodel``. A file is read without
            Osprey's own macromolecules and lipids: a basis handed to all fitters brings
            its own, and adding Osprey's would fit them twice.
        fit_opts (Optional[dict]): Overrides for ``bridge.fit_options()``.
        timeout (Optional[float]): Seconds the fit may take in Octave, for the batch;
            interrupted after that, as an error. None waits for it.
        priors (Optional[FitResult]): An Osprey fit of a neighbouring spectrum, as
            Osprey's own MRSI loop hands each voxel the one before (``fitOpts.MRSIpriors``
            in osp_fitMultiVoxel): fit_Osprey then skips its preliminary step with the
            reduced basis set and starts from that fit's preliminary parameters, with its
            phases and Gaussian linewidth. See ``fit_mrsi``.
        workers (int): Processes to spread a batch over (see ``mrsuite.core.parallel``).

    Returns:
        A FitResult, or one per spectrum for a batch, each with the data's processing
        history and the fit itself as its provenance.
    """
    basis = as_file(basis)
    if isinstance(basis, (str, os.PathLike)):
        basis = _basis(os.path.abspath(basis), os.path.getmtime(basis))
    opts = bridge.fit_options(**(fit_opts or {}))
    if priors is not None:
        opts["MRSIpriors"] = priors.raw["fitParams"]

    struct = bridge.codec.nifti2fida(data)
    reference = basis["specs_max"] if "specs_max" in basis else np.max(np.real(
        np.asarray(basis["specs"])))
    scale = float(np.max(np.real(np.asarray(struct["specs"])))) / float(np.asarray(reference))
    struct["fids"] = np.asarray(struct["fids"]) / scale
    struct["specs"] = np.asarray(struct["specs"]) / scale

    params, res_basis = bridge.fit_runFit(struct, basis, "Osprey", opts, nout=2,
                                          timeout=timeout)
    # the curves, as Osprey draws them from the parameters; the data are at scale already
    model = bridge.fit_OspreyParamsToModel(
        {"dataToFit": struct, "basisSet": res_basis},
        {"fitRangePPM": opts["range"], "minKnotSpacingPPM": opts["bLineKnotSpace"],
         "scale": 1.0, "GAP": opts["GAP"]}, params, timeout=timeout)
    return to_result(params, res_basis, scale=scale, model=model)


#**************#
#   fit mrsi   #
#**************#
def fit_mrsi(data: Any, basis: Any, mask: Any = None, fit_opts: Optional[dict] = None,
             workers: int = 1,
             timeout: Optional[float] = None) -> Tuple[List[FitResult], np.ndarray]:
    """
    Osprey on a spatial NIfTI-MRS, voxel by voxel, the way its own MRSI loop fits: one
    voxel in full, every other one primed with that fit (see ``fit``'s ``priors``), so the
    preliminary step with the reduced basis set runs once rather than per voxel.

    Osprey's osp_fitMultiVoxel starts at the centre voxel of the grid (of the mask), spirals
    outward, hands each voxel the fit before it, with the running medians of the phases and
    the Gaussian linewidth, and drops a voxel whose fit fails. Here the first voxel is the
    strongest, as ``mrsi.voxels`` orders them, the priors are its fit for every other voxel
    (so the voxels are independent of each other, and of their order, and run in parallel),
    and a failing voxel raises.

    Args:
        data: NIfTI-MRS+ holding the slice or volume, or the NIfTI-MRS itself.
        basis: As ``fit`` takes it.
        mask: The voxels to fit, on the grid (a brain mask); every voxel with signal when
            None, as ``mrsi.voxels`` chooses them.
        fit_opts (Optional[dict]): Overrides for ``bridge.fit_options()``.
        workers (int): Processes for the primed voxels.
        timeout (Optional[float]): Seconds a voxel's fit may take in Octave.

    Returns:
        Tuple[List[FitResult], np.ndarray]: The fits, the first voxel's first, and the
        (n, 3) voxel indices on the grid, in the fits' order, for ``mrsi.maps``.
    """
    from mrsuite import mrsi

    spectra, index = mrsi.voxels(data, mask)
    items = spectra.list()
    if not items:
        raise ValueError("no voxel to fit: the mask holds none with signal")
    first = fit(items[0], basis, fit_opts, timeout)
    rest = fit(NIfTI_MRS_Plus(items[1:]), basis, fit_opts, timeout, priors=first,
               workers=workers) if len(items) > 1 else []
    # the history says which voxel's fit primed each, so it can be fitted again from it
    for result in rest:
        entry = dict(result.provenance[-1])
        details = json.loads(entry["Details"])
        details["kwargs"]["priors"] = {"voxel": index[0].tolist()}
        entry["Details"] = json.dumps(details, sort_keys=True)
        result.provenance = [*result.provenance[:-1], entry]
    return [first, *rest], index


#*************#
#   run job   #
#*************#
def run_job(job: str, subspectrum: Optional[str] = None
            ) -> Union[List[Dict[str, FitResult]], List[FitResult]]:
    """
    Run an Osprey job file as Osprey's RunOspreyJob runs it, and read each dataset's fits
    back as MRSuite's uniform results.

    Each module writes what it writes into the job's output folder: the log, the processed
    spectra and the exports the job asks for, the container, the coregistration and
    segmentation a T1 brings, the quantification tables, the overview and an HTML report
    per dataset.

    Edited data are fitted sub-spectrum by sub-spectrum (MEGA: A and diff1; HERMES and
    HERCULES: sum, diff1, diff2...), and their creatine ratios are formed as OspreyQuantify
    forms them: against the creatine of the first. With measured, metabolite-nulled MM
    (``files_mm``), Osprey fits unedited A and MEGA's A and diff1 a second time, with the
    dataset's own MM spectrum in its basis: these come as 'A_Basis_2' and 'diff1_Basis_2',
    as Osprey names their tables; and with ``opts.fit.MeanMM``, a third time, with the
    datasets' mean MM spectrum, or without measured MM with Osprey's own model again:
    'A_Basis_3' and 'diff1_Basis_3'.

    MATLAB only: Osprey's water removal solves ``fid_temp'\\fid`` (FID-A's
    op_removeWater, line 92), and Octave solves complex systems like that one without
    the transpose.

    Args:
        job (str): An Osprey job file of single-voxel data fitted with Osprey's own model,
            sub-spectra separately (``opts.fit.style = 'Separate'``).
        subspectrum (Optional[str]): One sub-spectrum's fits only, e.g. 'diff1' or
            'A_Basis_2'.

    Returns:
        One dict per dataset, in the job's order, of its fits by sub-spectrum, each with the
        curves as Osprey draws them (osp_plotFit) and the job as its provenance; with
        ``subspectrum``, that sub-spectrum's fit of each dataset.

    Raises:
        RuntimeError: Under Octave.
        ValueError: For a job of MRSI or PRIAM data, fitted with LCModel, concatenated, or
            of MEGA data with a mean MM model but no measured MM, for which Osprey loads a
            file from its author's disk (osp_fitMEGA, line 352); for a sub-spectrum Osprey
            does not fit for the job's sequence, before the run, and one it did not fit after
            all (diff3 of HERMES with two targets), after it.
    """
    if resolve_runtime(bridge._runtime) != "matlab":
        raise RuntimeError("Osprey's jobs run in MATLAB only: Octave solves the complex "
                           "fid_temp'\\fid in its water removal without the transpose; "
                           "set MRSUITE_OCTAVE_RUNTIME=matlab")
    session = bridge.octave
    session.eval(f"""
        mrsuite_job = OspreyJob('{os.path.abspath(job)}', 0, '11');
        mrsuite_fit = mrsuite_job.opts.fit;
        mrsuite_flags = [~mrsuite_job.flags.isMRSI, ~mrsuite_job.flags.isPRIAM, ...
                         strcmpi(mrsuite_fit.method, 'Osprey'), ...
                         strcmp(mrsuite_fit.style, 'Separate'), ...
                         ~(mrsuite_job.flags.isMEGA && mrsuite_fit.MeanMM && ...
                           isempty(mrsuite_job.files_mm))];
        mrsuite_sequence = [mrsuite_job.flags.isUnEdited, mrsuite_job.flags.isMEGA, ...
                            mrsuite_job.flags.isHERMES, mrsuite_job.flags.isHERCULES];
        mrsuite_mm = [~isempty(mrsuite_job.files_mm), logical(mrsuite_fit.MeanMM)];
    """)
    if not np.asarray(session.pull("mrsuite_flags")).all():
        raise ValueError(f"{job}: run_job takes single-voxel data fitted with Osprey's own "
                         f"model, sub-spectra separately, and a mean MM model only "
                         f"with measured MM")
    if subspectrum is not None:                # said now, not after the whole run
        sequence = list(SUBSPECTRA)[int(np.argmax(np.ravel(session.pull("mrsuite_sequence"))))]
        measured, mean = np.ravel(session.pull("mrsuite_mm")).astype(bool)
        fitted = list(SUBSPECTRA[sequence])
        if sequence in ("UnEdited", "MEGA"):
            fitted += [f"{n}_Basis_{k}" for k, on in ((2, measured), (3, mean)) if on
                       for n in SUBSPECTRA[sequence]]
        if subspectrum not in fitted:
            raise ValueError(f"{job}: Osprey fits no sub-spectrum {subspectrum!r} of "
                             f"{sequence} data; it fits {', '.join(fitted)}")
    # what Osprey's PDFs ask of MATLAB (opts.savePDF): the GUI Layout Toolbox, as Osprey's
    # installation does, and the saving of their pages
    layout = externals.ensure("gui-layout-toolbox") / "tbx" / "layout"
    session.eval(f"addpath('{layout}'); addpath('{DRIVERS}');")
    # RunOspreyJob's modules. OspreyProcess ends with the exports the job asks for, which loop
    # over 1:MRSCont.nDatasets, a pair since OspreyLoad: MATLAB used its first element until
    # R2025a and refuses it since, so they run after it, as it runs them, on a copy whose
    # nDatasets is that first element; so do OspreyOverview (line 147) and the reports, and
    # the container OspreyOverview saves is saved again with the pair, which Osprey's GUI
    # reads (osp_plotLoad, line 187)
    session.eval("""
        mrsuite_job = OspreyLoad(mrsuite_job);
        mrsuite_exports = {'savejMRUI', @osp_saveJMRUI; 'saveVendor', @osp_saveVendor; ...
                           'saveNII', @osp_saveNII};
        mrsuite_asked = cellfun(@(o) logical(mrsuite_job.opts.(o)), mrsuite_exports(:, 1));
        for mrsuite_e = 1:size(mrsuite_exports, 1)
            mrsuite_job.opts.(mrsuite_exports{mrsuite_e, 1}) = 0;
        end
        mrsuite_job = OspreyProcess(mrsuite_job);
        mrsuite_copy = mrsuite_job;
        mrsuite_copy.nDatasets = mrsuite_job.nDatasets(1);
        for mrsuite_e = find(mrsuite_asked')
            mrsuite_copy = mrsuite_exports{mrsuite_e, 2}(mrsuite_copy);
            mrsuite_job.opts.(mrsuite_exports{mrsuite_e, 1}) = 1;
        end
        mrsuite_job.flags = mrsuite_copy.flags;
        mrsuite_job = OspreyFit(mrsuite_job);
        if ~isempty(mrsuite_job.files_nii)
            mrsuite_job = OspreyCoreg(mrsuite_job);
            mrsuite_seg = mrsuite_job.files_seg;
            if isempty(mrsuite_seg) || ismember(exist(mrsuite_seg{1}{1}, 'file'), [1 2])
                mrsuite_job = OspreySeg(mrsuite_job);
            end
        end
        mrsuite_job = OspreyQuantify(mrsuite_job);
        mrsuite_copy = mrsuite_job;
        mrsuite_copy.nDatasets = mrsuite_job.nDatasets(1);
        mrsuite_copy = OspreyOverview(mrsuite_copy);
        MRSCont = mrsuite_copy;
        MRSCont.nDatasets = mrsuite_job.nDatasets;
        save(fullfile(MRSCont.outputFolder, MRSCont.outputFile), 'MRSCont', '-v7.3');
        for mrsuite_k = 1:mrsuite_copy.nDatasets
            mrsuite_copy = OspreyHTMLReport(mrsuite_copy, mrsuite_k);
        end
        mrsuite_job = MRSCont;
        clear MRSCont
        mrsuite_size = size(mrsuite_job.fit.results.metab.fitParams, [1 2 3]);
        mrsuite_fitted = ~cellfun(@isempty, mrsuite_job.fit.results.metab.fitParams);
        mrsuite_spm = '';
        if ~isempty(mrsuite_job.files_nii)
            [mrsuite_v, mrsuite_r] = spm('Ver');
            mrsuite_spm = [mrsuite_v ' (' mrsuite_r ')'];
        end
    """)
    details = {"job": os.path.abspath(job), "runtime": bridge.runtime()}
    if session.pull("mrsuite_spm"):
        details["spm12"] = session.pull("mrsuite_spm")
    entry = provenance.entry("Osprey", bridge.version(), "RunOspreyJob", details)
    rows, datasets, subspectra = (int(n) for n in np.ravel(session.pull("mrsuite_size")))
    fitted = np.asarray(session.pull("mrsuite_fitted"), dtype=bool).reshape(
        (rows, datasets, subspectra), order="F")
    results = []
    for kk in range(1, datasets + 1):
        fits = {}
        for ss, bf in itertools.product(range(1, subspectra + 1), range(1, rows + 1)):
            if not fitted[bf - 1, kk - 1, ss - 1]:      # a row Osprey left empty, as it skips
                continue
            # as OspreyOverview takes each fit, its basis and its data from the container. Row
            # 1 is Osprey's own model; row 2, with measured MM, holds one basis for all
            # datasets, into which each dataset's MM spline goes as OspreyOverview puts it
            session.eval(f"""
                mrsuite_data = mrsuite_job.processed.metab{{{kk}}};
                mrsuite_input.basisSet = mrsuite_job.fit.resBasisSet.metab.(['np_sw_' ...
                    num2str(round(mrsuite_data.sz(1))) '_' ...
                    num2str(round(mrsuite_data.spectralwidth))]){{{bf}, 1, {ss}}};
                mrsuite_name = mrsuite_input.basisSet.names{{1}};
                if {bf} == 2
                    mrsuite_mm = mrsuite_job.processed.mm{{{kk}}};
                    mrsuite_mm = op_zeropad(op_takesubspec(mrsuite_mm, ...
                        find(strcmp(mrsuite_mm.names, [mrsuite_name '_spline']))), 2);
                    mrsuite_i = find(strcmp(mrsuite_input.basisSet.name, 'MMExp'));
                    mrsuite_factor = max(real(op_freqrange(mrsuite_input.basisSet, 0, ...
                        1.2).specs(:, mrsuite_i))) / ...
                        max(real(op_freqrange(mrsuite_mm, 0.7, 1.1).specs));
                    mrsuite_input.basisSet.fids(:, mrsuite_i) = mrsuite_mm.fids * mrsuite_factor;
                    mrsuite_input.basisSet.specs(:, mrsuite_i) = ...
                        mrsuite_mm.specs * mrsuite_factor;
                end
                mrsuite_input.dataToFit = op_takesubspec(mrsuite_data, ...
                    find(strcmp(mrsuite_data.names, mrsuite_name)));
                mrsuite_settings.scale = mrsuite_job.fit.scale{{{kk}}};
                mrsuite_settings.fitRangePPM = mrsuite_fit.range;
                mrsuite_settings.minKnotSpacingPPM = mrsuite_fit.bLineKnotSpace;
                mrsuite_settings.GAP = mrsuite_fit.GAP.(mrsuite_name);
                mrsuite_params = mrsuite_job.fit.results.metab.fitParams{{{bf}, {kk}, {ss}}};
                mrsuite_model = fit_OspreyParamsToModel(mrsuite_input, mrsuite_settings, ...
                                                        mrsuite_params);
                mrsuite_basis = mrsuite_input.basisSet;
                mrsuite_scale = mrsuite_settings.scale;
            """)
            name = session.pull("mrsuite_name") + ("" if bf == 1 else f"_Basis_{bf}")
            fits[name] = to_result(
                session.pull("mrsuite_params"), session.pull("mrsuite_basis"),
                scale=float(session.pull("mrsuite_scale")), model=session.pull("mrsuite_model"))
        # every sub-spectrum against the first one's creatine, as OspreyQuantify's quantCr
        first = next(iter(fits.values())).concentrations["raw"]
        tcr = first.get("Cr", 0.0) + first.get("PCr", 0.0)
        for result in fits.values():
            result.provenance = [entry]
            result.concentrations.pop("internal", None)
            if tcr:
                result.concentrations["internal"] = {
                    k: v / tcr for k, v in result.concentrations["raw"].items()}
        results.append(fits)
    if subspectrum is None:
        return results
    if subspectrum not in results[0]:
        raise ValueError(f"{job} has no sub-spectrum {subspectrum!r}; it fits "
                         f"{', '.join(results[0])}")
    return [fits[subspectrum] for fits in results]


#*************#
#   getattr   #
#*************#
def __getattr__(name: str) -> Any:
    """Module-level dispatch, so `from mrsuite.bridges.osprey import fit_runFit` works."""
    return dispatch(bridge, name)


#*********#
#   dir   #
#*********#
def __dir__() -> List[str]:
    return sorted(set(globals()) | set(bridge.available()))

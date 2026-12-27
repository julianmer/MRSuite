####################################################################################################
#                                         test_osprey.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-08                                                                              #
#                                                                                                  #
# Purpose: The Osprey bridge, and the dialect its bundled FID-A has drifted into. The              #
#          dialect is pinned against the data rather than against a loader: every one of           #
#          its differences fails silently, as a mirrored or shifted spectrum.                      #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from mrsuite import externals
from mrsuite.bridges.fid_a import FIDACodec
from mrsuite.bridges.osprey import OSPREY_ROOT, OspreyCodec
from mrsuite.core.result import FitResult

from tests.conftest import CHALLENGE_BASIS, needs_octave

BASIS = (OSPREY_ROOT / "fit" / "basissets" / "3T" / "siemens" / "unedited"
         / "press" / "30" / "basis_siemens_press30.mat")


#***********#
#   codec   #
#***********#
@pytest.fixture(scope="module")
def codec():
    """Pure NumPy, so the dialect can be checked without starting Octave."""
    return OspreyCodec()


#*********#
#   naa   #
#*********#
def test_the_dialect_puts_naa_where_naa_is(codec, spectrum):
    """The check that decides the whole dialect.

    Conjugation, transform direction and axis direction are three switches that only
    agree in one combination. Get any of them wrong and the spectrum is mirrored, which
    no type check catches: NAA lands near 7.3 ppm instead of 2.01.
    """
    struct = codec.nifti2fida(spectrum)
    ppm = np.asarray(struct["ppm"]).ravel()
    spec = np.asarray(struct["specs"]).ravel()

    band = (ppm > 0.5) & (ppm < 4.2)
    assert abs(ppm[band][np.argmax(np.abs(spec[band]))] - 2.01) < 0.1


#**********#
#   axis   #
#**********#
def test_the_ppm_axis_ascends_from_centre_freq(codec, spectrum):
    """Osprey's formula, against upstream's descending -f/(Bo*42.577) + 4.65."""
    ppm = np.asarray(codec.nifti2fida(spectrum)["ppm"]).ravel()

    assert ppm[0] < ppm[-1], "Osprey's axis ascends"
    assert abs((ppm[0] + ppm[-1]) / 2 - spectrum.SpecFreqChemShift) < 1e-6


#************#
#   centre   #
#************#
def test_the_centre_is_the_one_the_data_states(codec, spectrum):
    """Taken from SpecFreqChemShift rather than assumed: a guessed centre shifts the data
    against a basis set that states its own, and nothing downstream notices."""
    stated = spectrum.copy()
    stated.add_hdr_field("SpecFreqChemShift", 4.70)

    assert codec.nifti2fida(spectrum)["centerFreq"] == pytest.approx(4.65)   # the default
    assert codec.nifti2fida(stated)["centerFreq"] == pytest.approx(4.70)


#***************#
#   transform   #
#***************#
def test_specs_use_fft_not_ifft(codec, spectrum):
    struct = codec.nifti2fida(spectrum)
    fids = np.asarray(struct["fids"]).ravel()

    assert np.allclose(np.asarray(struct["specs"]).ravel(),
                       np.fft.fftshift(np.fft.fft(fids)))


#***************#
#   conjugate   #
#***************#
def test_the_fids_are_not_conjugated(codec, spectrum):
    """Both dialects hold the file's conjugate, as FID-A's and Osprey's own loaders read
    it and nifti_mrs hands it out; they differ in the transform and the axis only."""
    ours = np.asarray(codec.nifti2fida(spectrum)["fids"]).ravel()
    upstream = np.asarray(FIDACodec().nifti2fida(spectrum)["fids"]).ravel()

    assert np.allclose(ours, upstream)
    assert np.allclose(ours, np.asarray(spectrum[:]).ravel())


#***********#
#   units   #
#***********#
def test_times_are_in_milliseconds(codec, spectrum):
    """Osprey works in ms and the shipped basis sets record te as 30, not 0.03."""
    upstream = FIDACodec().nifti2fida(spectrum)
    ours = codec.nifti2fida(spectrum)

    assert ours["te"] == pytest.approx(float(upstream["te"]) * 1e3)
    assert ours["tr"] == pytest.approx(float(upstream["tr"]) * 1e3)


#****************#
#   round trip   #
#****************#
def test_round_trip_preserves_samples(codec, spectrum):
    back = codec.fida2nifti(codec.nifti2fida(spectrum))

    assert np.allclose(np.asarray(back[:]).squeeze(),
                       np.asarray(spectrum[:]).squeeze(), rtol=1e-10, atol=1e-12)


#****************#
#   provenance   #
#****************#
def test_the_struct_carries_what_osprey_reads_unguarded(codec, spectrum):
    """Every Osprey step records provenance and reads these without checking, so a
    missing one surfaces as an error from deep inside the fit."""
    struct = codec.nifti2fida(spectrum)

    assert "ProcessingSoftwareVersion" in struct["nii_mrs"]["hdr_ext"]
    assert struct["flags"]["isUnEdited"] == 1
    assert struct["names"] == ("A",)


#*****************#
#   fit options   #
#*****************#
def test_fit_options_fill_what_fit_runFit_leaves_out():
    """fit_runFit sets three fields; fit_Osprey reads more, normally from a job file."""
    from mrsuite.bridges.osprey import bridge

    opts = bridge.fit_options()
    assert set(opts) >= {"range", "rangeWater", "bLineKnotSpace", "GAP"}
    assert bridge.fit_options(range=[0.5, 4.0])["range"] == [0.5, 4.0]


#***************************************#
#   a fit hands its timeout to octave   #
#***************************************#
def test_a_fit_hands_its_timeout_to_octave(spectrum, monkeypatch):
    """The seconds a fit may take go with the Octave call, so a crawling fit is interrupted."""
    from types import SimpleNamespace
    from mrsuite.bridges import osprey

    calls = []

    def run_fit(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("stop here")

    real = osprey.bridge
    monkeypatch.setattr(osprey, "bridge", SimpleNamespace(
        codec=real.codec, fit_options=real.fit_options, fit_runFit=run_fit))
    with pytest.raises(RuntimeError, match="stop here"):
        osprey.fit(spectrum, {"specs": np.ones((4, 1)), "specs_max": 1.0}, timeout=7)
    assert calls[0]["timeout"] == 7 and calls[0]["nout"] == 2


#***************#
#   discovery   #
#***************#
@needs_octave
def test_the_whole_toolbox_is_reachable():
    from mrsuite.bridges.osprey import bridge

    names = bridge.available()
    assert len(names) > 400, f"only {len(names)} discovered"
    for expected in ("fit_runFit", "osp_fitInitialise", "op_zeropad",
                     "osp_recalculate_basis_specs"):
        assert expected in names


#***********#
#   basis   #
#***********#
@needs_octave
@pytest.mark.skipif(not BASIS.exists(), reason="osprey not fetched")
def test_loading_a_basis_adds_the_spectra_and_axis():
    """The shipped .mat holds only FIDs; fit_resampleBasis reads a ppm axis that
    osp_recalculate_basis_specs has to add first."""
    from mrsuite.bridges.osprey import bridge

    basis = bridge.basis(str(BASIS))
    assert "ppm" in basis and "specs" in basis
    assert np.asarray(basis["fids"]).shape[1] == int(basis["nMets"]) + int(basis["nMM"])


#********************#
#   basis selected   #
#********************#
MEGA_BASIS = (OSPREY_ROOT / "fit" / "basissets" / "3T" / "ge" / "mega" / "press" / "gaba68"
              / "basis_ge_megapress_gaba68.mat")


#******************************************************************#
#   a basis narrows to the components and sub spectrum asked for   #
#******************************************************************#
@needs_octave
@pytest.mark.skipif(not MEGA_BASIS.exists(), reason="osprey not fetched")
def test_a_basis_narrows_to_the_components_and_sub_spectrum_asked_for():
    """An edited basis holds every sub-spectrum and every simulated metabolite; an
    edit-OFF fit wants one sub-spectrum and Osprey's list, metabolites before MM/Lip."""
    from mrsuite.bridges.osprey import bridge

    names = ["Cr", "NAA", "PCr", "MM09", "Lip13"]
    basis = bridge.basis(str(MEGA_BASIS), names=names, subspectrum=0)

    fids = np.asarray(basis["fids"])
    assert fids.shape[1:] == (len(names),), f"shape {fids.shape}"
    assert [str(n) for n in np.asarray(basis["name"]).ravel()] == names
    assert (int(basis["nMets"]), int(basis["nMM"])) == (3, 2)
    assert "ppm" in basis and np.asarray(basis["specs"]).shape == fids.shape
    # the data are scaled as osp_fitInitialise scales them: against every sub-spectrum
    assert float(basis["specs_max"]) > np.max(np.real(np.asarray(basis["specs"])))

    with pytest.raises(ValueError, match="holds no GABA_typo"):     # was dropped silently
        bridge.basis(str(MEGA_BASIS), names=["NAA", "GABA_typo"])


#*******************#
#   lcmodel basis   #
#*******************#
needs_challenge_basis = pytest.mark.skipif(not os.path.exists(CHALLENGE_BASIS),
                                           reason="challenge submodule not checked out")


#**************#
#   peak ppm   #
#**************#
def peak_ppm(basis, name, lo=1.8, hi=2.2):
    """Where a basis function peaks, on the container's own ppm axis."""
    ppm = np.asarray(basis["ppm"]).ravel()
    names = [str(n) for n in np.asarray(basis["name"]).ravel()]
    spec = np.real(np.asarray(basis["specs"])[:, names.index(name)])
    band = (ppm > lo) & (ppm < hi)
    return ppm[band][np.argmax(spec[band])]


#********************************************************#
#   a basis without ppmsep is read at the given centre   #
#********************************************************#
@needs_octave
@needs_challenge_basis
def test_a_basis_without_ppmsep_is_read_at_the_given_centre(tmp_path):
    """MakeBasis states the centre as PPMSEP in a $NMUSED block, and without one
    fit_makeBasis puts it at 3 ppm, 1.65 ppm away from the data. Written outside the
    repo on purpose: the container sees only the copy that is read."""
    from mrsuite.bridges.osprey import bridge

    text = re.sub(r"^[ \t]*\$NMUSED.*?\$END[ \t]*\n", "", Path(CHALLENGE_BASIS).read_text(),
                  flags=re.S | re.M)
    assert "PPMSEP" not in text
    bare = tmp_path / "no_ppmsep.BASIS"
    bare.write_text(text)

    stated = bridge.basis_from_lcmodel(CHALLENGE_BASIS, add_mm=False)
    missing = bridge.basis_from_lcmodel(str(bare), add_mm=False, centre_ppm=4.65)
    for basis in (stated, missing):
        ppm = np.asarray(basis["ppm"]).ravel()
        assert abs(ppm[len(ppm) // 2] - 4.65) < 0.01
        assert abs(peak_ppm(basis, "NAA") - 2.01) < 0.02


#******************#
#   basis blocks   #
#******************#
def basis_blocks(path):
    """The spectrum every $BASIS block of a .BASIS file holds, by metabolite."""
    blocks = {}
    for m in re.finditer(r"\$BASIS\s(.*?)\$END(.*?)(?=\$|\Z)", Path(path).read_text(), re.S):
        name = re.search(r"METABO\s*=\s*'([^']*)'", m.group(1)).group(1).strip()
        values = np.array(m.group(2).split(), dtype=float)
        blocks[name] = values[0::2] + 1j * values[1::2]
    return blocks


#***********************************************#
#   a basis is read without a frequency shift   #
#***********************************************#
@needs_octave
@needs_challenge_basis
def test_a_basis_is_read_without_a_frequency_shift():
    """A .BASIS block is the FFT of the FID in LCModel's orientation, the conjugate of
    NIfTI-MRS'. io_readlcmraw_basis reorders it with flipud(fftshift(conj(.))), which
    for an even length lands one bin off: every function 0.98 Hz low here, since
    fit_makeBasis' op_dccorr changes only the first point."""
    from mrsuite.bridges.osprey import bridge

    basis = bridge.basis_from_lcmodel(CHALLENGE_BASIS, add_mm=False)
    names = [str(n) for n in np.asarray(basis["name"]).ravel()]
    fids = np.asarray(basis["fids"])
    for name, spec in basis_blocks(CHALLENGE_BASIS).items():
        want = np.conj(np.fft.ifft(spec))[1:]
        got = fids[1:, names.index(name)]
        scale = np.vdot(want, got) / np.vdot(want, want)
        assert np.linalg.norm(got - scale * want) / np.linalg.norm(got) < 1e-6, name


#*******************************************#
#   reading a basis leaves no file behind   #
#*******************************************#
@needs_octave
@needs_challenge_basis
def test_reading_a_basis_leaves_no_file_behind():
    """fit_makeBasis saves the container as BASIS_noMM.mat in Octave's working folder,
    which is wherever the session started: the caller's folder, or the repo in Docker."""
    from mrsuite.bridges.osprey import bridge
    from mrsuite.octave import docker

    places = {Path.cwd(), docker.REPO}
    before = {p for d in places for p in d.glob("BASIS_*.mat")}
    bridge.basis_from_lcmodel(CHALLENGE_BASIS, add_mm=False)
    after = {p for d in places for p in d.glob("BASIS_*.mat")}
    assert after == before, f"left behind: {sorted(after - before)}"


#*********#
#   fit   #
#*********#
@needs_octave
@pytest.mark.skipif(not BASIS.exists(), reason="osprey not fetched")
def test_a_fit_runs_end_to_end(spectrum):
    """Osprey needs no fit adapter: the basis is an ordinary argument, so the whole
    toolbox including fit_runFit is reachable by dispatch.

    Asserted on the ordering rather than on values: a mirrored or misreferenced
    spectrum still fits, and still returns finite numbers, but not with NAA on top.
    """
    from mrsuite.bridges.osprey import bridge

    basis = bridge.basis(str(BASIS))
    params, res_basis = bridge.fit_runFit(spectrum, basis, "Osprey",
                                          bridge.fit_options(), nout=2)

    ampl = np.asarray(params["ampl"]).ravel()
    names = [str(n) for n in np.asarray(res_basis["name"]).ravel()]
    assert len(ampl) == len(names) and np.all(np.isfinite(ampl))

    ranked = [n for n, _ in sorted(zip(names, ampl), key=lambda p: -p[1])]
    # Osprey's fit turns last-digit differences between machines into tens of percent (NAA/tCr
    # 1.55-2.25 on this spectrum from 1-ulp changes), so NAA leads or follows Glu
    assert "NAA" in ranked[:2], f"NAA should be among the strongest, got {ranked[:4]}"
    assert set(ranked[:6]) & {"Cr", "PCr", "Glu", "mI"}, f"unphysiological: {ranked[:6]}"


#***************#
#   to result   #
#***************#
@needs_octave
@pytest.mark.skipif(not BASIS.exists(), reason="osprey not fetched")
def test_a_fit_becomes_a_uniform_result(spectrum):
    """What lets Osprey be compared against FSL-MRS and LCModel at all: without this
    its output is a MATLAB struct that nothing downstream can read."""
    from mrsuite.bridges import osprey

    out = osprey.fit(spectrum, osprey.bridge.basis(str(BASIS)))

    assert isinstance(out, FitResult) and out.method == "osprey:Osprey"
    tcr = out.conc("internal")
    # ~1.5 physiologically; 1.58 on the Mac, 1.65 in MATLAB, 2.25 on Linux MKL, all within the
    # spread 1-ulp changes give Osprey's fit here
    assert 1.0 < tcr["NAA"] < 2.5, f"NAA/tCr = {tcr['NAA']}, physiologically ~1.5"
    assert out.qc["fwhm_ppm"] > 0


#***********#
#   scale   #
#***********#
@needs_octave
@pytest.mark.skipif(not BASIS.exists(), reason="osprey not fetched")
def test_the_fit_does_not_depend_on_the_data_scale(spectrum):
    """osp_fitInitialise divides the data by max(real(data)) / max(real(basis)) before
    fitting, and the soft priors are weighed against the unnormalised residual: without
    that step a spectrum and the same spectrum times 1024 fit differently.

    A power of two, so the scaled data are the same bits: this spectrum sits on a knife
    edge, and a factor of 1000 moves the fit through rounding alone (1e-16 relative).
    """
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    from mrsuite.bridges import osprey

    basis = osprey.bridge.basis(str(BASIS))
    louder = gen_nifti_mrs(np.asarray(spectrum[:]) * 1024.0, spectrum.dwelltime,
                           spectrum.spectrometer_frequency[0], nucleus=spectrum.nucleus[0])
    quiet, loud = osprey.fit(spectrum, basis), osprey.fit(louder, basis)

    for name, value in quiet.conc("internal").items():
        assert loud.conc("internal")[name] == pytest.approx(value, rel=1e-9, abs=1e-12), name
    assert loud.conc("raw")["NAA"] == pytest.approx(1024 * quiet.conc("raw")["NAA"], rel=1e-9)


#*****************#
#   referencing   #
#*****************#
def test_concentrations_are_referenced_to_total_creatine():
    """Osprey leaves referencing to its quantify stage, so the adapter does what
    OspreyQuantify does: divide by Cr + PCr."""
    from mrsuite.bridges.osprey import to_result

    out = to_result({"ampl": [[6.0], [3.0], [1.0]]},
                    {"name": ["NAA", "Cr", "PCr"]})

    assert out.conc("raw")["NAA"] == 6.0
    assert out.conc("internal")["NAA"] == pytest.approx(6.0 / 4.0)


#*****************#
#   no creatine   #
#*****************#
def test_without_creatine_only_raw_is_reported():
    """A fit that collapsed tCr to zero cannot be referenced, and saying so beats
    dividing by it - that is what turned three challenge datasets into 1e15."""
    from mrsuite.bridges.osprey import to_result

    out = to_result({"ampl": [[6.0]]}, {"name": ["NAA"]})

    assert "raw" in out.concentrations
    assert "internal" not in out.concentrations


#***********#
#   chain   #
#***********#
def assert_a_chain_keeps_the_history(runtime, spectrum):
    """Osprey appends its record of a step as a column; a history of several entries
    handed over as a row made that a 2-D cell MATLAB cannot return. A chain keeps the
    input's history and adds one entry per step."""
    import copy

    from mrsuite.bridges.osprey import OspreyBridge
    from mrsuite.core import provenance

    start = copy.deepcopy(spectrum)
    provenance.append(start, provenance.entry("test", "1", "earlier", {}))
    before = provenance.history(start)
    bridge = OspreyBridge(runtime=runtime)
    try:
        out = start
        for _ in range(3):
            out = bridge.op_eccKlose(out, spectrum, nout=2)[0]
    finally:
        bridge.octave.exit()

    history = provenance.history(out)
    assert history[:len(before)] == before
    assert [e["Method"] for e in history[len(before):]] == ["op_eccKlose"] * 3


#************************#
#   osprey steps chain   #
#************************#
@needs_octave
def test_osprey_steps_chain(spectrum):
    assert_a_chain_keeps_the_history("local", spectrum)


#***************************#
#   spectral registration   #
#***************************#
@needs_octave
def test_spectral_registration_starts_from_oprefs_frequency_and_finds_known_shifts(
        spectrum, monkeypatch):
    """Transients shifted and phased by known amounts are aligned back, the registration
    started from op_preref's frequency as Osprey's own pipeline starts it; given a start,
    it takes that one."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    from mrsuite.bridges.osprey import OspreyBridge

    fid = np.asarray(spectrum[:]).ravel()
    t = np.arange(fid.size) * spectrum.dwelltime
    rng = np.random.default_rng(0)
    shifts, phases = rng.uniform(-5, 5, 8), rng.uniform(-30, 30, 8)
    noise = 0.02 * np.abs(fid).max() * (rng.normal(size=(8, fid.size))
                                        + 1j * rng.normal(size=(8, fid.size)))
    transients = np.stack([fid * np.exp(2j * np.pi * f * t + 1j * np.deg2rad(p))
                           for f, p in zip(shifts, phases)]) + noise
    data = gen_nifti_mrs(transients.T.reshape(1, 1, 1, fid.size, 8), spectrum.dwelltime,
                         spectrum.spectrometer_frequency[0], dim_tags=["DIM_DYN", None, None])
    bridge = OspreyBridge()
    asked = []
    feval = bridge.octave.feval
    monkeypatch.setattr(bridge.octave, "feval",
                        lambda func, *a, **k: asked.append(func) or feval(func, *a, **k))
    struct = bridge._to_toolbox(data)

    _, fs, phs, _ = bridge._resolve("op_robustSpecReg")(struct, "unedited", 0, nout=4)

    found = -(np.ravel(fs) - np.ravel(fs)[0])               # corrections undo the shifts
    assert np.allclose(found, shifts - shifts[0], atol=0.5) and "op_preref" in asked
    asked.clear()
    bridge._resolve("op_robustSpecReg")(struct, "unedited", 0, np.zeros(8), nout=4)
    assert "op_preref" not in asked


#**************#
#   grid fit   #
#**************#
@needs_octave
@pytest.mark.skipif(not BASIS.exists(), reason="osprey not fetched")
def test_a_grid_is_fitted_from_the_first_voxels_priors(spectrum, monkeypatch):
    """Osprey's MRSI loop hands each voxel the fit before it as fitOpts.MRSIpriors, and
    fit_Osprey then starts from those preliminary parameters instead of running its
    reduced-basis step. fit_mrsi does that from the strongest voxel: the first fit carries
    no priors, every other one that fit, and a primed fit is the same fit called by hand."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    from mrsuite.bridges import osprey

    one = np.asarray(spectrum[:]).reshape(-1)
    grid = np.stack([one, 2 * one, 0 * one, 3 * one]).reshape(2, 2, 1, -1)
    item = gen_nifti_mrs(grid, spectrum.dwelltime, spectrum.spectrometer_frequency[0])
    for key, value in spectrum.hdr_ext.to_dict().items():
        if not key.startswith("dim_") and key not in item.hdr_ext.to_dict():
            item.add_hdr_field(key, value)
    basis = osprey.bridge.basis(str(BASIS))
    seen = []
    original = osprey.bridge.fit_runFit
    monkeypatch.setattr(osprey.bridge, "fit_runFit",
                        lambda data, b, model, opts, **kw: seen.append("MRSIpriors" in opts)
                        or original(data, b, model, opts, **kw))

    results, index = osprey.fit_mrsi(item, basis, fit_opts={"range": [0.5, 4.0]})

    assert len(results) == 3 and index[0].tolist() == [1, 1, 0], "the strongest first, the empty one left out"
    assert seen == [False, True, True], "no priors for the first voxel, the first's for the rest"
    assert results[1].provenance[-1]["Method"] == "fit_runFit"
    primed = results[1].provenance[-1]["Details"]
    assert '"priors": {"voxel": [1, 1, 0]}' in primed, "the voxel whose fit primed it"
    assert results[1].provenance[-1] is not results[2].provenance[-1]
    assert '"priors"' not in results[0].provenance[-1]["Details"]
    assert np.all(np.isfinite(np.ravel(results[1].raw["fitParams"]["ampl"])))

    again = osprey.fit(item_voxel(item, index[1]), basis, fit_opts={"range": [0.5, 4.0]},
                       priors=results[0])
    np.testing.assert_allclose(np.ravel(again.raw["fitParams"]["ampl"]),
                               np.ravel(results[1].raw["fitParams"]["ampl"]))


#***************#
#   one voxel   #
#***************#
def item_voxel(item, at):
    """The grid's voxel ``at`` as mrsi.voxels hands it out."""
    from mrsuite import mrsi
    spectra, index = mrsi.voxels(item)
    return spectra.list()[index.tolist().index(list(at))]


#************#
#   curves   #
#************#
@needs_octave
@pytest.mark.skipif(not BASIS.exists(), reason="osprey not fetched")
def test_a_fit_keeps_the_curves_osprey_drew(spectrum):
    """Osprey draws a fit from its parameters with fit_OspreyParamsToModel, which the fit
    runs on its way out: over the fit range, multiplied back to the data's units, with the
    fit on the data."""
    from mrsuite.bridges import osprey

    out = osprey.fit(spectrum, osprey.bridge.basis(str(BASIS)))

    curves = out.curves()
    ppm, data, fit = curves["ppm"], curves["data"], curves["fit"]
    assert len(ppm) == len(data) == len(fit) == len(curves["baseline"]) > 100
    assert 0.15 < ppm[0] < 0.25 and 4.15 < ppm[-1] < 4.25
    assert np.linalg.norm(data - fit) < 0.2 * np.linalg.norm(data)
    peak = np.abs(np.fft.fft(np.asarray(spectrum[:]).ravel())).max()   # the data's units
    assert 0.8 * peak < data.max() < 1.25 * peak


#************#
#   matlab   #
#************#
# Osprey's own job pipeline, as its example job runs it, on its Philips PRESS example: a job
# file of its kind for sub-01 alone, and no T1
JOB = """
seqType = 'unedited'; editTarget = {{'none'}}; dataScenario = 'invivo';
opts.SpecReg = 'RobSpecReg'; opts.SubSpecAlignment.mets = 'L2Norm';
opts.ECC.raw = 1; opts.ECC.mm = 1;
opts.saveLCM = 0; opts.savejMRUI = 0; opts.saveVendor = 0; opts.saveNII = 0; opts.savePDF = 0;
opts.exportParams.flag = 0; opts.exportParams.path = '';
opts.fit.includeMetabs = {{'default'}}; opts.fit.method = 'Osprey'; opts.fit.style = 'Separate';
opts.fit.range = [0.5 4]; opts.fit.rangeWater = [2.0 7.4]; opts.fit.bLineKnotSpace = 0.4;
opts.fit.fitMM = 1; opts.img.deface = 1;
files = {{'{act}'}}; files_ref = {{'{ref}'}}; files_w = {{}}; files_mm = {{}}; files_nii = {{}};
file_stat = ''; outputFolder = '{out}';
"""
PRESS = OSPREY_ROOT / "exampledata" / "sdat" / "UnEdited" / "sub-01" / "ses-01" / "mrs"


#*************************************************************#
#   the fit gives what ospreys own pipeline gives in matlab   #
#*************************************************************#
@pytest.mark.skipif(not PRESS.is_dir(), reason="osprey not fetched")
def test_the_fit_gives_what_ospreys_own_pipeline_gives_in_matlab(tmp_path, monkeypatch):
    """OspreyJob, OspreyLoad, OspreyProcess and OspreyFit in MATLAB, with SPM12 on the path
    as Osprey's toolbox check asks; then the bridge, on MATLAB too, given the spectrum and
    the basis set that pipeline fitted, and Osprey's ppm at the centre, which it keeps in
    its struct and not in its NIfTI-MRS header. One interpreter on both sides: Osprey's fit
    moves with the last digit of its input (see the Octave pins)."""
    pytest.importorskip("matlab.engine")
    from mrsuite.bridges import osprey
    from tests.octave.conftest import spm12_for_matlab

    (tmp_path / "jobPRESS.m").write_text(JOB.format(
        act=PRESS / "sub-01_ses-01_press" / "sub-01_PRESS_35_act.sdat",
        ref=PRESS / "sub-01_ses-01_press-ref" / "sub-01_PRESS_35_ref.sdat",
        out=tmp_path / "derivatives"))
    bridge = osprey.OspreyBridge(runtime="matlab")
    monkeypatch.setattr(osprey, "bridge", bridge)
    session = bridge.octave
    session.eval(f"addpath('{spm12_for_matlab()}'); cd('{tmp_path}'); "
                 f"MRSCont = OspreyFit(OspreyProcess(OspreyLoad(OspreyJob('jobPRESS.m'))));")
    session.eval("mrsuite_data = MRSCont.processed.metab{1}; mrsuite_basis = MRSCont.fit.basisSet; "
                 "mrsuite_own = MRSCont.fit.results.metab.fitParams{1}.ampl; "
                 "mrsuite_scale = MRSCont.fit.scale; "
                 "if iscell(mrsuite_scale), mrsuite_scale = mrsuite_scale{1}; end")
    data = session.pull("mrsuite_data")
    bridge.centre_ppm = float(np.ravel(data["centerFreq"])[0])
    own = np.ravel(session.pull("mrsuite_own"))

    ours = osprey.fit(bridge.codec.fida2nifti(data), session.pull("mrsuite_basis"),
                      fit_opts={"range": [0.5, 4.0]})

    assert ours.raw["scale"] == pytest.approx(float(np.ravel(session.pull("mrsuite_scale"))[0]))
    np.testing.assert_allclose(np.ravel(ours.raw["fitParams"]["ampl"]), own, rtol=1e-9,
                               atol=1e-12)


# the same of its kind for ds005371's HERMES PRESS, with the authors' options (their job
# files, code/osprey_jobFiles) but Osprey's own model where they fitted with LCModel
JOB_HERMES = """
seqType = 'HERMES'; editTarget = {{'GABA', 'GSH'}}; dataScenario = 'invivo';
opts.SpecReg = 'RobSpecReg'; opts.SubSpecAlignment.mets = 'L2Norm';
opts.ECC.raw = 1; opts.ECC.mm = 1;
opts.saveLCM = 0; opts.savejMRUI = 0; opts.saveVendor = 0; opts.saveNII = 0; opts.savePDF = 0;
opts.exportParams.flag = 0; opts.exportParams.path = '';
opts.fit.method = 'Osprey'; opts.fit.includeMetabs = {{'default'}}; opts.fit.style = 'Separate';
opts.fit.range = [0.5 4.5]; opts.fit.rangeWater = [2.0 7.4]; opts.fit.bLineKnotSpace = 0.55;
opts.fit.fitMM = 1; opts.fit.coMM3 = '3to2MM'; opts.fit.FWHMcoMM3 = 14; opts.img.deface = 0;
files = {{'{act}'}}; files_ref = {{'{ref}'}}; files_w = {{}}; files_mm = {{}}; files_nii = {{}};
file_stat = ''; outputFolder = '{out}';
"""
HERMES = (externals.CHECKOUT / "data" / "openneuro_ds005371" / "sub-01" / "ses-01" / "mrs"
          / "sub-01_ses-01_acq-hermespress")

# and Osprey's own MEGA-PRESS example job, as it ships, for its sub-01 alone: with the
# short-TE water and the T1, so Osprey coregisters and segments before it quantifies
JOB_MEGA = """
seqType = 'MEGA'; editTarget = {{'GABA'}}; dataScenario = 'invivo';
opts.SpecReg = 'RobSpecReg'; opts.SubSpecAlignment.mets = 'L2Norm'; opts.UnstableWater = 0;
opts.ECC.raw = 1; opts.ECC.mm = 1;
opts.saveLCM = 1; opts.savejMRUI = 1; opts.saveVendor = 0; opts.saveNII = 1; opts.savePDF = 0;
opts.exportParams.flag = 0; opts.exportParams.path = '';
opts.fit.method = 'Osprey'; opts.fit.includeMetabs = {{'default'}}; opts.fit.style = 'Separate';
opts.fit.range = [0.5 4]; opts.fit.rangeWater = [2.0 7.4];
opts.fit.GAP.A = []; opts.fit.GAP.diff1 = []; opts.fit.bLineKnotSpace = 0.55;
opts.fit.fitMM = 1; opts.fit.coMM3 = '3to2MM'; opts.fit.FWHMcoMM3 = 14; opts.img.deface = 0;
files = {{'{act}'}}; files_ref = {{'{ref}'}}; files_w = {{'{w}'}}; files_mm = {{}};
files_nii = {{'{t1}'}}; file_stat = ''; outputFolder = '{out}';
"""
MEGA = OSPREY_ROOT / "exampledata" / "sdat" / "MEGA" / "sub-01" / "ses-01"

# and its example with metabolite-nulled MM, as it ships, for both of its subjects: the
# second fit per dataset, with its own MM spectrum, and the third, with their mean
JOB_MM = """
seqType = 'unedited'; editTarget = {{'none'}}; dataScenario = 'invivo';
opts.SpecReg = 'RobSpecReg'; opts.SubSpecAlignment.mets = 'L2Norm';
opts.ECC.raw = 0; opts.ECC.mm = 0;
opts.saveLCM = 0; opts.savejMRUI = 0; opts.saveVendor = 0; opts.saveNII = 1; opts.savePDF = 0;
opts.exportParams.flag = 0; opts.exportParams.path = '';
opts.fit.includeMetabs = {{'default'}}; opts.fit.method = 'Osprey'; opts.fit.style = 'Separate';
opts.fit.range = [0.5 4]; opts.fit.rangeWater = [2.0 7.4]; opts.fit.bLineKnotSpace = 0.4;
opts.fit.fitMM = 1; opts.fit.GaussLBMM = 0; opts.fit.MeanMM = 1; opts.img.deface = 0;
files = {act}; files_ref = {ref}; files_mm = {mm}; files_mm_ref = {mm_ref}; files_w = {{}};
files_nii = {t1}; file_stat = ''; outputFolder = '{out}';
"""
MM = OSPREY_ROOT / "exampledata" / "sdat" / "UnEdited_with_MM_data"


#********************************************#
#   its session names a platform in matlab   #
#********************************************#
def test_its_session_names_a_platform_spm12_knows_in_matlab():
    """SPM12, which Osprey's segmentation runs, refuses Apple silicon's MACA64 in MATLAB;
    Osprey's session names the platform as SPM12 knows it, and Osprey's own LCModel choice
    is the same for either."""
    pytest.importorskip("matlab.engine")
    from mrsuite.bridges import osprey
    from tests.octave.conftest import spm12_for_matlab

    session = osprey.OspreyBridge(runtime="matlab").octave
    try:
        session.eval(f"addpath('{spm12_for_matlab()}'); "
                     "mrsuite_filesys = spm_platform('filesys'); "
                     "mrsuite_lcmodel = osp_platform('lcmodel'); mrsuite_os = mrsuite_lcmodel.os;")
        filesys, os_name = session.pull("mrsuite_filesys"), session.pull("mrsuite_os")
    finally:
        session.exit()

    assert filesys == ("win" if sys.platform == "win32" else "unx")
    assert os_name == {"darwin": "macos", "win32": "win"}.get(sys.platform, "unix")


#***********************************************#
#   its session tells matlab its own platform   #
#***********************************************#
def test_its_session_tells_matlab_its_own_platform_in_matlab(tmp_path):
    """The stand-in naming the platform as SPM12 knows it told MATLAB's own code so too, and
    on Apple silicon exportapp then looked for an Intel window to draw in, and failed."""
    pytest.importorskip("matlab.engine")
    from mrsuite.bridges import osprey

    session = osprey.OspreyBridge(runtime="matlab").octave
    try:
        session.eval(f"f = figure('Visible', 'off'); axes(uipanel(f)); plot(1:3); "
                     f"exportapp(f, '{tmp_path / 'page.pdf'}'); close(f); "
                     f"mrsuite_arch = computer('arch');")
        arch = session.pull("mrsuite_arch")
    finally:
        session.exit()

    assert (tmp_path / "page.pdf").stat().st_size > 0
    assert arch == {"darwin": "maci64", "win32": "pcwin64"}.get(sys.platform, "glnxa64"), \
        "the toolboxes still told the platform they know"


#***********************#
#   run job in matlab   #
#***********************#
def run_job_in_matlab(job: str, folder: Path, monkeypatch, *args) -> list:
    """run_job on a job file written to ``folder``, in MATLAB, with SPM12 on the path as
    Osprey's toolbox check asks."""
    pytest.importorskip("matlab.engine")
    from mrsuite.bridges import osprey
    from tests.octave.conftest import spm12_for_matlab

    (folder / "job.m").write_text(job)
    bridge = osprey.OspreyBridge(runtime="matlab")
    monkeypatch.setattr(osprey, "bridge", bridge)
    bridge.octave.eval(f"addpath('{spm12_for_matlab()}'); addpath('{folder}');")
    return osprey.run_job(str(folder / "job.m"), *args)


#*****************#
#   ospreys own   #
#*****************#
def assert_ospreys_own(fits: dict, folder: Path, dataset: int = 0) -> None:
    """Each fit against the tables OspreyQuantify wrote for its sub-spectrum and basis, in
    the dataset's row: every basis function in its order, then only the sums Osprey adds;
    the creatine ratios, and the amplitudes, which Osprey keeps at the scale the fit ran
    at; and its curves, over one axis; and the job as its provenance.
    Then the report and the container: the latter saved with both of its dataset counts,
    as Osprey's GUI reads them."""
    import csv

    import h5py

    sums = {"tNAA", "Glx", "tCho", "tCr", "tEA", "GABAplus"}    # what OspreyQuantify appends
    for name, result in fits.items():
        subspectrum, _, basis = name.partition("_Basis_")
        for kind, table, scale in (("internal", "tCr", 1.0),
                                   ("raw", "amplMets", result.raw["scale"])):
            path = (folder / "QuantifyResults"
                    / f"{subspectrum}_{table}_Voxel_1_Basis_{basis or 1}.tsv")
            with open(path) as fh:
                own = list(csv.DictReader(fh, delimiter="\t"))[dataset]
            ours = result.concentrations[kind]
            assert list(own)[:len(ours)] == list(ours), f"{name}: {table}"   # every function
            assert set(list(own)[len(ours):]) <= sums, f"{name}: {table}"
            assert ours == pytest.approx({m: float(own[m]) * scale for m in ours},
                                         rel=1e-9, abs=1e-12), f"{name}: {table}"
        curves = result.curves()
        assert len(curves["ppm"]) == len(curves["data"]) == len(curves["fit"]) > 100, name
        [entry] = result.provenance
        assert (entry["Program"], entry["Method"]) == ("Osprey", "RunOspreyJob")
        assert json.loads(entry["Details"])["runtime"]["runtime"] == "matlab"
    assert (folder / "Reports" / "sub-01-report.html").is_file()
    with h5py.File(folder / "job.mat") as mat:                       # -v7.3 is HDF5
        assert "overview" in mat["MRSCont"]
        assert np.asarray(mat["MRSCont"]["nDatasets"]).size == 2


#******************************************************#
#   a job gives ospreys own quantification in matlab   #
#******************************************************#
@pytest.mark.skipif(not PRESS.is_dir(), reason="osprey not fetched")
def test_a_job_gives_ospreys_own_quantification_in_matlab(tmp_path, monkeypatch):
    """run_job on the PRESS job: one fit, of sub-spectrum A, as Osprey's own tables hold it."""
    [fits] = run_job_in_matlab(JOB.format(
        act=PRESS / "sub-01_ses-01_press" / "sub-01_PRESS_35_act.sdat",
        ref=PRESS / "sub-01_ses-01_press-ref" / "sub-01_PRESS_35_ref.sdat",
        out=tmp_path / "derivatives"), tmp_path, monkeypatch)

    assert list(fits) == ["A"]
    assert_ospreys_own(fits, tmp_path / "derivatives")
    curves = fits["A"].curves()
    assert np.linalg.norm(curves["data"] - curves["fit"]) < 0.2 * np.linalg.norm(curves["data"])


#****************************************#
#   a job saves ospreys pdfs in matlab   #
#****************************************#
@pytest.mark.skipif(not PRESS.is_dir(), reason="osprey not fetched")
def test_a_job_saves_ospreys_pdfs_in_matlab(tmp_path, monkeypatch):
    """With opts.savePDF, Osprey lays out each page in the GUI Layout Toolbox, which MRSuite
    did not fetch, and saves it with saveas, which MATLAB refuses for such a page since
    R2025a: the job failed after OspreyLoad."""
    [fits] = run_job_in_matlab(JOB.format(
        act=PRESS / "sub-01_ses-01_press" / "sub-01_PRESS_35_act.sdat",
        ref=PRESS / "sub-01_ses-01_press-ref" / "sub-01_PRESS_35_ref.sdat",
        out=tmp_path / "derivatives").replace("opts.savePDF = 0", "opts.savePDF = 1"),
        tmp_path, monkeypatch)

    assert list(fits) == ["A"]
    figures = tmp_path / "derivatives" / "Figures"
    for module in ("OspreyLoad", "OspreyProcess", "OspreyFit", "OspreyOverview"):
        assert any((figures / module).rglob("*.pdf")), f"{module}'s pages"


#**************************************************************#
#   an edited job gives ospreys own quantification in matlab   #
#**************************************************************#
@pytest.mark.skipif(not HERMES.with_name(HERMES.name + "_svs.nii.gz").exists(),
                    reason="ds005371 sub-01 not fetched from the annex")
def test_an_edited_job_gives_ospreys_own_quantification_in_matlab(tmp_path, monkeypatch):
    """run_job on the HERMES job: a fit per sub-spectrum Osprey fits, each as its tables hold
    it, the difference spectra's creatine ratios against the sum's creatine."""
    [fits] = run_job_in_matlab(JOB_HERMES.format(
        act=HERMES.with_name(HERMES.name + "_svs.nii.gz"),
        ref=HERMES.with_name(HERMES.name + "_mrsref.nii.gz"),
        out=tmp_path / "derivatives"), tmp_path, monkeypatch)

    assert list(fits) == ["sum", "diff1", "diff2"]
    assert_ospreys_own(fits, tmp_path / "derivatives")


#*********************************************************************#
#   a mega job with a t1 gives ospreys own quantification in matlab   #
#*********************************************************************#
@pytest.mark.skipif(not MEGA.is_dir(), reason="osprey not fetched")
def test_a_mega_job_with_a_t1_gives_ospreys_own_quantification_in_matlab(tmp_path, monkeypatch):
    """run_job on Osprey's MEGA-PRESS example: the edit-OFF and difference fits as its
    tables hold them, after the coregistration and segmentation its T1 brings, and the
    exports the job asks for, the jMRUI and NIfTI-MRS ones run past MATLAB R2025a."""
    mrs = MEGA / "mrs"
    [fits] = run_job_in_matlab(JOB_MEGA.format(
        act=mrs / "sub-01_ses-01_megapress" / "sub-01_megapress_act.sdat",
        ref=mrs / "sub-01_ses-01_megapress-ref" / "sub-01_megapress_ref.sdat",
        w=mrs / "sub-01_ses-01_press-ref" / "sub-01_PRESS_35_ref.sdat",
        t1=MEGA / "anat" / "sub-01" / "sub-01_ses-01_T1w.nii.gz",
        out=tmp_path / "derivatives"), tmp_path, monkeypatch)

    assert list(fits) == ["A", "diff1"]
    assert_ospreys_own(fits, tmp_path / "derivatives")
    assert "spm12" in json.loads(fits["A"].provenance[0]["Details"]), "the SPM12 segmenting"
    for folder in ("SegMaps", "LCModelFiles", "jMRUIFiles", "NIfTIMRS"):
        assert any((tmp_path / "derivatives" / folder).iterdir()), folder


#***********************************************************************#
#   a job with measured mm gives ospreys further fits of each dataset   #
#***********************************************************************#
@pytest.mark.skipif(not MM.is_dir(), reason="osprey not fetched")
def test_a_job_with_measured_mm_gives_ospreys_further_fits_of_each_dataset(tmp_path,
                                                                            monkeypatch):
    """run_job on Osprey's example with metabolite-nulled MM: each dataset's fits with
    Osprey's own MM model, with its own measured MM spectrum and with the datasets' mean,
    as the tables of each basis hold them; and the curves as Osprey's overview draws them,
    the second's with each dataset's spectrum in the basis Osprey keeps for all."""
    from mrsuite.bridges import osprey

    subjects = ("sub-01", "sub-02")
    def cell(paths):
        return "{" + ", ".join(f"'{p}'" for p in paths) + "}"
    def scans(scan, kind):
        return cell(MM / s / "ses-01" / "mrs" / f"{s}_ses-01_{scan}"
                    / f"{s}_ses-01_{kind}_noID.SDAT" for s in subjects)
    results = run_job_in_matlab(JOB_MM.format(
        act=scans("press", "PRESS_raw-act"), ref=scans("press_ref", "PRESS_raw-ref"),
        mm=scans("press-inverted", "PRESS-Inverted_TI-600_raw-act"),
        mm_ref=scans("press-inverted_ref", "PRESS-Inverted_TI-600_raw-ref"),
        t1=cell(MM / s / "ses-01" / "anat"
                / f"{s}_ses-01_T1w_scanner-space_FSL-skull-stripped.nii.gz" for s in subjects),
        out=tmp_path / "derivatives"), tmp_path, monkeypatch)

    assert [list(fits) for fits in results] == [["A", "A_Basis_2", "A_Basis_3"]] * 2
    for kk, fits in enumerate(results):
        assert_ospreys_own(fits, tmp_path / "derivatives", kk)
        assert "MMExp" in fits["A_Basis_2"].metabolites
        assert "MMExp" in fits["A_Basis_3"].metabolites
        for bf, name in enumerate(fits, start=1):
            own = osprey.bridge.octave.eval(f"mrsuite_job.overview.Osprey.all_models_voxel_1"
                                            f".metab{{{bf}, {kk + 1}, 1}}.fit", 1)
            np.testing.assert_allclose(fits[name].raw["model"]["completeFit"], own,
                                       rtol=1e-12, err_msg=f"{kk}: {name}")


#***********************************************************************#
#   a job with a mean mm model but no measured mm skips the empty row   #
#***********************************************************************#
@pytest.mark.skipif(not PRESS.is_dir(), reason="osprey not fetched")
def test_a_job_with_a_mean_mm_model_but_no_measured_mm_skips_the_empty_row(tmp_path,
                                                                            monkeypatch):
    """Unedited, Osprey fits a third time with its own model and leaves the second row, the
    one with measured MM, empty: the fits Osprey made, as its tables hold them."""
    [fits] = run_job_in_matlab(JOB.format(
        act=PRESS / "sub-01_ses-01_press" / "sub-01_PRESS_35_act.sdat",
        ref=PRESS / "sub-01_ses-01_press-ref" / "sub-01_PRESS_35_ref.sdat",
        out=tmp_path / "derivatives") + "opts.fit.MeanMM = 1;\n", tmp_path, monkeypatch)

    assert list(fits) == ["A", "A_Basis_3"]
    assert_ospreys_own(fits, tmp_path / "derivatives")


#*******************************************************************#
#   a mega job with a mean mm model but no measured mm is refused   #
#*******************************************************************#
@pytest.mark.skipif(not MEGA.is_dir(), reason="osprey not fetched")
def test_a_mega_job_with_a_mean_mm_model_but_no_measured_mm_is_refused(tmp_path, monkeypatch):
    """Osprey would load the mean MM spectrum from its author's disk; refused as the job
    is read, before it is loaded."""
    from mrsuite.bridges import osprey

    mrs = MEGA / "mrs"
    job = JOB_MEGA.format(
        act=mrs / "sub-01_ses-01_megapress" / "sub-01_megapress_act.sdat",
        ref=mrs / "sub-01_ses-01_megapress-ref" / "sub-01_megapress_ref.sdat",
        w=mrs / "sub-01_ses-01_press-ref" / "sub-01_PRESS_35_ref.sdat",
        t1=MEGA / "anat" / "sub-01" / "sub-01_ses-01_T1w.nii.gz",
        out=tmp_path / "derivatives") + "opts.fit.MeanMM = 1;\n"

    with pytest.raises(ValueError, match="a mean MM model only with measured MM"):
        run_job_in_matlab(job, tmp_path, monkeypatch)
    assert not osprey.bridge.octave.eval("mrsuite_job.flags.didLoad", 1)


#*************************************************************#
#   a job gives one sub spectrums fits, or names the others   #
#*************************************************************#
@pytest.mark.skipif(not PRESS.is_dir(), reason="osprey not fetched")
def test_a_job_gives_one_sub_spectrums_fits_or_names_the_others(tmp_path, monkeypatch):
    """With a sub-spectrum, one fit per dataset, as the GUI's block wires them on; one the
    job does not fit is named with those it does."""
    from mrsuite.bridges import osprey

    fits = run_job_in_matlab(JOB.format(
        act=PRESS / "sub-01_ses-01_press" / "sub-01_PRESS_35_act.sdat",
        ref=PRESS / "sub-01_ses-01_press-ref" / "sub-01_PRESS_35_ref.sdat",
        out=tmp_path / "derivatives"), tmp_path, monkeypatch, "A")

    assert len(fits) == 1 and isinstance(fits[0], FitResult)
    with pytest.raises(ValueError, match="no sub-spectrum 'diff1' of UnEdited data; it fits A$"):
        osprey.run_job(str(tmp_path / "job.m"), "diff1")


#*******************************************************************#
#   a sub spectrum the sequence has not is refused before the run   #
#*******************************************************************#
@pytest.mark.parametrize("flags, mm, asked, fits", [
    ([0, 0, 1, 0], [0, 0], "A", "sum, diff1, diff2, diff3"),
    ([0, 1, 0, 0], [0, 0], "A_Basis_2", "A, diff1"),
    ([1, 0, 0, 0], [1, 1], "diff1", "A, A_Basis_2, A_Basis_3")])
def test_a_sub_spectrum_the_sequence_has_not_is_refused_before_the_run(monkeypatch, flags,
                                                                       mm, asked, fits):
    """The GUI's block starts at 'A', which HERMES does not fit: it was said only after
    loading, processing, fitting, segmenting, quantifying and the reports."""
    from mrsuite.bridges import osprey

    class Session:
        evals = 0

        def eval(self, code):
            Session.evals += 1

        def pull(self, name):
            return {"mrsuite_flags": [1] * 5, "mrsuite_sequence": flags,
                    "mrsuite_mm": mm}[name]

    monkeypatch.setattr(osprey, "resolve_runtime", lambda runtime: "matlab")
    monkeypatch.setattr(osprey, "bridge", type("Bridge", (), {"_runtime": "matlab",
                                                              "octave": Session()})())
    with pytest.raises(ValueError, match=f"no sub-spectrum {asked!r} .*; it fits {fits}$"):
        osprey.run_job("job.m", asked)
    assert Session.evals == 1, "OspreyJob only"


#**********************************************#
#   a job is refused under octave, unstarted   #
#**********************************************#
def test_a_job_is_refused_under_octave_unstarted(monkeypatch):
    """Octave solves the complex system in Osprey's water removal without its transpose, so
    a job is turned away before a session starts."""
    from mrsuite.bridges import osprey

    bridge = osprey.OspreyBridge(runtime="local")
    monkeypatch.setattr(osprey, "bridge", bridge)
    monkeypatch.setattr(osprey, "resolve_runtime", lambda runtime: "local")

    with pytest.raises(RuntimeError, match="MATLAB only"):
        osprey.run_job("jobPRESS.m")
    assert bridge._octave is None

####################################################################################################
#                                        test_mrspeclab.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-10-02                                                                              #
#                                                                                                  #
# Purpose: The MRSpecLAB bridge: the conversion to MRSpecLAB's transients and back, its nodes      #
#          on challenge spectra and on synthetic multi-coil, multi-transient acquisitions, the     #
#          warnings for what the pinned MRSpecLAB gets wrong, the method contract, and every       #
#          node against MRSpecLAB run on its own on Osprey's example. Each call starts             #
#          MRSpecLAB's environment, a few seconds.                                                 #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import json
import os
import shutil
import subprocess
import warnings

import numpy as np
import pytest

from nifti_mrs import tools
from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs.nifti_mrs import NIFTI_MRS

from nifti_mrs_plus import NIfTI_MRS_Plus
from mrsuite import externals, io
from mrsuite.bridges import mrspeclab
from mrsuite.datasets import challenge2016
from mrsuite.testing import check

needs_mrspeclab = pytest.mark.skipif(
    not (mrspeclab.ROOT / "processing").exists()
    or not (mrspeclab.PYTHON or shutil.which("uv")),
    reason="MRSpecLAB not fetched, or no uv to build its environment")
pytestmark = needs_mrspeclab

POINTS, DWELL, FREQUENCY, CENTRE = 2048, 2.5e-4, 123.2, 4.65
METABOLITES = [(1.0, 2.01), (0.8, 3.03), (0.7, 3.2)]          # NAA, Cr, Cho: (amplitude, ppm)
PLACED = np.array([[20.0, 0, 0, 5], [0, 20, 0, -30], [0, 0, 20, 12], [0, 0, 0, 1]])  # a voxel


#*****************#
#   acquisition   #
#*****************#
def _acquisition(coils=4, transients=16, seed=0, lines=METABOLITES, drift=3.0, noise=0.02,
                 tags=("DIM_COIL", "DIM_DYN")):
    """A synthetic acquisition: every coil sees the same lines at its own gain and phase,
    the same coils in every acquisition, and each transient is shifted by its own few Hz,
    as drift shifts it."""
    coil = np.random.default_rng(42)
    gains = coil.uniform(0.5, 1.5, coils) * np.exp(1j * coil.uniform(-np.pi, np.pi, coils))
    rng = np.random.default_rng(seed)
    shifts = rng.normal(0, drift, transients)
    t = np.arange(POINTS) * DWELL
    fids = np.empty((POINTS, coils, transients), complex)
    for k, shift in enumerate(shifts):
        fid = sum(a * np.exp(2j * np.pi * ((ppm - CENTRE) * FREQUENCY + shift) * t - t / 0.08)
                  for a, ppm in lines)
        fids[:, :, k] = gains * fid[:, None] + noise * (
            rng.normal(size=(POINTS, coils)) + 1j * rng.normal(size=(POINTS, coils)))
    if tags == ("DIM_DYN", "DIM_COIL"):
        fids = fids.transpose(0, 2, 1)
    out = gen_nifti_mrs(fids.reshape((1, 1, 1) + fids.shape), DWELL, FREQUENCY,
                        dim_tags=list(tags) + [None], affine=PLACED, no_conj=False)
    out.add_hdr_field("EchoTime", 0.03)
    return out


#***********#
#   water   #
#***********#
def _water(seed=1, transients=2):
    """An unsuppressed water reference from the same coils."""
    return _acquisition(transients=transients, seed=seed, lines=[(10.0, CENTRE)], drift=0.0)


#***********#
#   peaks   #
#***********#
def _peaks(spectra):
    """Each transient's NAA frequency in Hz, from its spectrum zero-filled 16-fold."""
    fids = spectra[:].reshape(spectra.shape)[0, 0, 0].reshape(spectra.shape[3], -1)
    hz = np.fft.fftshift(np.fft.fftfreq(16 * POINTS, DWELL))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(fids, 16 * POINTS, axis=0), axes=0))
    naa = (2.01 - CENTRE) * FREQUENCY
    window = np.abs(hz - naa) < 30
    return hz[window][np.argmax(spectrum[window], axis=0)]


#***************#
#   challenge   #
#***************#
@pytest.fixture(scope="module")
def challenge():
    """Two challenge spectra and their water references: single, combined spectra."""
    if not challenge2016.BASIS.exists():
        pytest.skip("challenge submodule not checked out")
    data, water, _ = challenge2016.load(2)
    return data, water


#**************#
#   combined   #
#**************#
@pytest.fixture(scope="module")
def combined():
    """A synthetic acquisition and its water, coil-combined by SVD."""
    return mrspeclab.CoilCombinationSVD(_acquisition(), wref=_water())


#****************#
#   round trip   #
#****************#
@pytest.mark.parametrize("tags", [("DIM_COIL", "DIM_DYN"), ("DIM_DYN", "DIM_COIL")])
def test_the_conversion_gives_back_what_went_in(challenge, tags):
    """There and back without a node: the samples, dimensions and header as they were,
    a single coil's DIM_COIL and a dimension's own info and header included."""
    data, water = challenge
    acquisition = _acquisition(coils=3, transients=5, tags=tags)
    acquisition.set_dim_tag(4 + tags.index("DIM_DYN"), "DIM_DYN", info="five transients",
                            header={"RepetitionTime": [2.0, 2.1, 2.2, 2.3, 2.4]})
    for spectra, references in ((data, water), (NIfTI_MRS_Plus([acquisition]), None)):
        outs = mrspeclab._process(None, spectra, references, {})
        for i, out in enumerate(outs):
            pairs = ([(out, spectra[i])] if references is None
                     else zip(out, (spectra[i], references[i])))
            for back, source in pairs:
                assert back.shape == source.shape and back.dim_tags == source.dim_tags
                assert np.array_equal(back[:], source[:])
                assert back.hdr_ext.to_dict() == source.hdr_ext.to_dict()


#***************#
#   averaging   #
#***************#
def test_averaging_takes_the_mean_over_the_transients(combined):
    """Average collapses DIM_DYN, which the conversion squeezes away."""
    spectra, _ = combined
    out = mrspeclab.Average(spectra)

    assert out.shape == spectra.shape[:4] and out.dim_tags == [None, None, None]
    assert np.allclose(out[:], spectra[:].mean(axis=-1))
    assert np.allclose(out.voxToWorldMat, PLACED), "the voxel where it was"


#**********************#
#   coil combination   #
#**********************#
@pytest.mark.parametrize("node", ["CoilCombinationSVD", "CoilCombinationAdaptive"])
def test_coil_combination_recovers_the_signal(node):
    """Each transient's coils combine into the one signal they share; the water too."""
    clean = _acquisition(coils=1, noise=0.0)[:].reshape(POINTS, -1)
    spectra, water = getattr(mrspeclab, node)(_acquisition(), wref=_water())

    assert spectra.dim_tags == ["DIM_DYN", None, None] and spectra.shape[-1] == 16
    assert water.dim_tags == ["DIM_DYN", None, None] and water.shape[-1] == 2
    fids = spectra[:].reshape(POINTS, -1)
    for k in range(16):
        r = np.abs(np.vdot(fids[:, k], clean[:, k])) / (np.linalg.norm(fids[:, k])
                                                         * np.linalg.norm(clean[:, k]))
        assert r > 0.99


#***************#
#   alignment   #
#***************#
def test_alignment_reduces_the_frequency_spread(combined):
    """FreqPhaseAlignment aligns on NAA at 1.8-2.2 ppm, which it finds only if the
    conversion hands suspect the spectrum the right way round."""
    spectra, _ = combined
    out = mrspeclab.FreqPhaseAlignment(spectra)

    before, after = np.std(_peaks(spectra)), np.std(_peaks(out))
    assert before > 2.0 and after < 0.2 * before


#******************#
#   bad averages   #
#******************#
def test_a_removed_transient_leaves_the_dynamic_dimension(combined):
    """RemoveBadAverages marks a removed transient None, which leaves DIM_DYN shorter."""
    spectra, _ = combined
    fids = spectra[:].copy()
    fids[..., 5] *= 20                                       # one transient far off the rest
    corrupted = gen_nifti_mrs(fids, DWELL, FREQUENCY, dim_tags=["DIM_DYN", None, None],
                              no_conj=False)
    out = mrspeclab.RemoveBadAverages(corrupted)

    assert out.shape[-1] == 15
    assert np.array_equal(out[:], np.delete(fids, 5, axis=-1))


#********************#
#   single spectra   #
#********************#
def test_nodes_on_single_spectra(challenge):
    """LineBroadening broadens by the factor given, not its default of 5, ZeroPadding pads
    by its own, and each records itself."""
    data, _ = challenge
    broadened = mrspeclab.LineBroadening(data, factor=10)
    padded = mrspeclab.ZeroPadding(data, factor=1)

    for out, source in zip(broadened.list(), data.list()):
        t = np.arange(source.shape[3]) * source.dwelltime
        assert out.shape == source.shape
        assert np.allclose(out[:], source[:] * np.exp(-np.pi * 10 * t), rtol=1e-12, atol=0)
        entry = out.hdr_ext["ProcessingApplied"][-1]
        details = json.loads(entry["Details"])
        assert entry["Program"] == "MRSpecLAB" and entry["Method"] == "LineBroadening"
        assert "6e71664" in entry["Version"]
        assert details["kwargs"] == {"factor": 10}
        assert details["packages"]["suspect"] == "0.6.2"
    n = data[0].shape[3]
    assert np.array_equal(padded[0][:][..., :n], data[0][:]) and not padded[0][:][..., n:].any()
    assert padded[0].shape[3] == 2 * n


#***************#
#   reference   #
#***************#
def test_eddy_current_correction_returns_its_reference(challenge):
    """A node given a water reference hands it back as it left it, beside the spectra."""
    data, water = challenge
    spectra, references = mrspeclab.EddyCurrentCorrection(data, wref=water)

    assert len(spectra) == len(references) == len(data)
    assert not np.allclose(references[0][:], water[0][:])
    assert references[0].hdr_ext["ProcessingApplied"][-1]["Program"] == "MRSpecLAB"


#**************#
#   warnings   #
#**************#
def test_gaussian_line_broadening_warns_and_fails(challenge):
    with pytest.warns(UserWarning, match="'factor'"):
        with pytest.raises(RuntimeError, match="KeyError: 'factor'"):
            mrspeclab.LineBroadening_Gaussian(challenge[0])


#***************************#
#   choice flags warnings   #
#***************************#
def test_the_string_false_is_ignored_and_warned(combined):
    """'False' aligns all the same, and is warned about; the bool False is honoured."""
    spectra, _ = combined
    with pytest.warns(UserWarning, match="'False' is true"):
        ignored = mrspeclab.FreqPhaseAlignment(spectra, alignFreq="False", alignPhase="False")
    honoured = mrspeclab.FreqPhaseAlignment(spectra, alignFreq=False, alignPhase=False)

    assert not np.allclose(ignored[:], spectra[:])
    assert np.array_equal(honoured[:], spectra[:])


#******************#
#   sn2 warnings   #
#******************#
def test_sn2_coil_combination_warns():
    with pytest.warns(UserWarning, match="number of coils"):
        mrspeclab.CoilCombinationSN2(_acquisition(transients=2), wref=_water())


#*************#
#   unknown   #
#*************#
def test_unknown_nodes_and_parameters_are_refused(challenge):
    with pytest.raises(AttributeError, match="no node"):
        mrspeclab.NotANode
    with pytest.raises(TypeError, match="no parameter"):
        mrspeclab.LineBroadening(challenge[0], width=3)


#**************#
#   pristine   #
#**************#
def test_the_checkout_is_left_as_it_was(challenge):
    """Running nodes writes nothing into MRSpecLAB's folder, not even bytecode."""
    before = sorted(mrspeclab.ROOT.rglob("*"))
    mrspeclab.LineBroadening(challenge[0])
    assert sorted(mrspeclab.ROOT.rglob("*")) == before


#*****************#
#   conformance   #
#*****************#
def test_conformance(challenge):
    data, water = challenge
    check(mrspeclab.EddyCurrentCorrection, data, wref=water)
    check(mrspeclab.CoilCombinationSVD, NIfTI_MRS_Plus([_acquisition(), _acquisition(seed=2)]))


#******************#
#   water header   #
#******************#
def test_the_water_reference_keeps_its_own_header_and_history():
    """Not the spectrum's: the reference came of another input."""
    from mrsuite.core import provenance

    data, water = _acquisition(), _water()
    provenance.append(data, provenance.entry("test", "1", "earlier", {}))
    data.add_hdr_field("InversionTime", 0.5)

    out, reference = mrspeclab.CoilCombinationSVD(data, wref=water)

    assert [e["Method"] for e in provenance.history(out)][0] == "earlier"
    assert "InversionTime" not in reference.hdr_ext
    assert [e["Method"] for e in provenance.history(reference)] == ["CoilCombinationSVD"]


#******************#
#   pass-through   #
#******************#
def test_what_a_node_leaves_untouched_is_handed_back_unrecorded(challenge):
    """Eddy-current correction without a reference skips; line broadening never touches
    the reference. Each says so, and records no step on what it did not do."""
    from mrsuite.core import provenance

    data, water = challenge
    with pytest.warns(UserWarning, match="left the spectrum as it was"):
        out = mrspeclab.EddyCurrentCorrection(data[0])
    assert provenance.history(out) == provenance.history(data[0])

    with pytest.warns(UserWarning, match="left the water reference as it was"):
        out, reference = mrspeclab.LineBroadening(data[0], wref=water[0], factor=5)
    assert provenance.history(reference) == provenance.history(water[0])
    assert len(provenance.history(out)) == len(provenance.history(data[0])) + 1


#*****************#
#   driver meta   #
#*****************#
def test_the_driver_states_the_acquisition_as_suspect_reads_it():
    """Times in ms, the ppm reference, frequency and dwell; a time not stated is NaN, not
    suspect's 30 ms."""
    fids, meta = mrspeclab._transients(_acquisition(coils=2, transients=1))
    meta["tr"] = None
    code = ("import importlib.util, json, sys; import numpy as np; "      # the driver by its file:
            "spec = importlib.util.spec_from_file_location('mrspeclab_driver', sys.argv[1]); "
            "driver = importlib.util.module_from_spec(spec); spec.loader.exec_module(driver); "
            "m = driver.transients(np.zeros((1, 2, 8), complex), json.loads(sys.argv[2]))[0]; "
            "print(json.dumps([m.te, m.tr, m.ppm0, m.f0, m.dt]))")   # its folder off the path
    out = subprocess.run([mrspeclab.python(), "-P", "-c", code, str(mrspeclab.DRIVER),
                          json.dumps(meta)], capture_output=True, text=True, check=True)
    te, tr, ppm0, f0, dt = json.loads(out.stdout.replace("NaN", "null"))
    assert (te, tr, ppm0, f0, dt) == (30.0, None, CENTRE, FREQUENCY, DWELL)


#***************#
#   none left   #
#***************#
def test_removing_every_transient_is_refused_plainly(combined):
    with pytest.raises(RuntimeError, match="left no transient"):
        mrspeclab.RemoveBadAverages(combined[0], stdDevThreshold=0.001)


#***********#
#   about   #
#***********#
def test_a_node_states_its_parameters_as_its_gui_does():
    from typing import Literal

    signature, help_ = mrspeclab.bridge.about("LineBroadening")
    factor, kind = signature.parameters["factor"], signature.parameters["apod_type"]

    assert factor.default == 5 and factor.annotation is int
    assert kind.annotation == Literal["exponential", "gaussian"]
    assert "from 1 to 50" in help_


#********************************************************#
#   a parameter python cannot spell still goes by name   #
#********************************************************#
def test_a_parameter_python_cannot_spell_still_goes_by_name():
    signature, help_ = mrspeclab.bridge.about("AverageBlock")

    assert "params" in signature.parameters and "Block length" in help_


#****************#
#   uncombined   #
#****************#
def test_a_node_but_a_coil_combination_refuses_uncombined_coils(combined):
    """MRSpecLAB's pipeline combines the coils before any other node; so does the caller."""
    spectra, _ = combined
    with pytest.raises(ValueError, match="CoilCombinationSVD"):
        mrspeclab.ZeroPadding(_acquisition())
    with pytest.raises(ValueError, match="coil-combined"):
        mrspeclab.EddyCurrentCorrection(spectra, wref=_water())


#************#
#   native   #
#************#
# MRSpecLAB run its own way: its loader reads the file, and each node gets the dataDict its
# processStep builds, built as the driver builds it, the one way without wx
NATIVE = """
import importlib, json, os, sys
import numpy as np
root, folder, nodes = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path.insert(0, root)
import interface.utils as utils
from inout.read_mrs import load_file
from processing.api.registry import NODE_REGISTRY
utils.set_debug(False)                                  # as its main frame does on start
for name in sorted(os.listdir(os.path.join(root, "nodes"))):
    if name.endswith(".py") and not name.startswith("_"):
        importlib.import_module("nodes." + name[:-3])
own, errors = {}, {}
for node, (spectra, water) in nodes.items():
    data, header, _, _ = load_file(os.path.join(folder, spectra + ".nii.gz"))
    wref = load_file(os.path.join(folder, water + ".nii.gz"))[0]
    step = NODE_REGISTRY[node](None, 0)
    step.properties = {p.idname: p for p in step.parameters}
    d = {"input": data, "wref": wref, "output": [], "wref_output": [], "header": header}
    try:
        step.process(d)
    except Exception as e:
        errors[node] = f"{type(e).__name__}: {e}"
        continue
    own[node] = np.asarray([s for s in d["output"] if s is not None])
    own[node + " wref"] = np.asarray(d["wref_output"] if len(d["wref_output"]) else d["wref"])
np.savez(os.path.join(folder, "own.npz"), **own)
json.dump(errors, open(os.path.join(folder, "errors.json"), "w"))
"""
TWIX = externals.path("osprey") / "exampledata" / "twix" / "UnEdited" / "sub-01" / "ses-01" / "mrs"
SLOW = ("PhaseAlignment31P", "TEBasedPhaseCorrecton31P")  # a phase grid of ~10 min, each side


#************#
#   osprey   #
#************#
@pytest.fixture(scope="module")
def osprey(tmp_path_factory):
    """Osprey's PRESS example and its water as spec2nii reads them, as files: the averages,
    cut to 8 coils and 16 transients, and coil-combined by SVD. 8, as CoilCombinationSN2
    takes the noise on the last quarter-of-the-coils points, one for 4 coils, which gives
    NaN. Centred on 4.7 ppm, where MRSpecLAB's loaders put every 1H spectrum; the bridge
    takes the file's own centre."""
    externals.ensure("osprey")
    folder = tmp_path_factory.mktemp("mrspeclab")

    def cut(path):
        item = next(iter(io.load(path, format="twix", evalinfo="image").values())).list()[0]
        _, item = tools.split(item, "DIM_USER_0", 0)         # entry 1 holds the averages
        for dim, last in (("DIM_COIL", 7), ("DIM_DYN", 15)):
            if item.shape[item.dim_position(dim)] > last + 1:
                item, _ = tools.split(item, dim, last)
        item = item.copy(remove_dim="DIM_USER_0")
        item.add_hdr_field("SpecFreqChemShift", 4.7)
        return NIfTI_MRS_Plus([item])
    data = cut(TWIX / "sub-01_ses-01_press" / "sub-01_PRESS30.dat")
    water = cut(TWIX / "sub-01_ses-01_press-ref" / "sub-01_PRESS30_w.dat")
    spectra, references = mrspeclab.CoilCombinationSVD(data, wref=water)
    for name, item in (("metab", data[0]), ("water", water[0]),
                       ("metab_comb", spectra[0]), ("water_comb", references[0])):
        item.save(folder / f"{name}.nii.gz")
    return folder


#************#
#   stored   #
#************#
def _stored(spectrum):
    """The samples as the file stores them, as (transients, coils, points) without unit axes."""
    fids = np.conj(spectrum[:]).reshape(spectrum.shape)[0, 0, 0]
    tags = [t for t in spectrum.dim_tags if t]
    order = [1 + tags.index(t) for t in ("DIM_DYN", "DIM_COIL") if t in tags] + [0]
    return np.squeeze(np.transpose(fids, order))


#*********************#
#   against its own   #
#*********************#
def test_every_node_gives_what_mrspeclab_itself_gives(osprey):
    """Each node at its defaults, the coil combinations on the coils and the rest on the
    combined transients, gives exactly what it gives run by MRSpecLAB itself on the same
    files, spectra and water reference, or fails as it fails there."""
    nodes = {n: ("metab", "water") if v["category"] == mrspeclab.COMBINES
             else ("metab_comb", "water_comb")
             for n, v in mrspeclab.info()["nodes"].items() if n not in SLOW}
    subprocess.run([mrspeclab.python(), "-P", "-c", NATIVE, str(externals.ensure("mrspeclab")),
                    str(osprey), json.dumps(nodes)], cwd=osprey, check=True,
                   capture_output=True, env={**os.environ, "MPLBACKEND": "Agg"})
    own, errors = np.load(osprey / "own.npz"), json.loads((osprey / "errors.json").read_text())

    assert len(errors) < len(nodes) / 2, errors
    for node, files in nodes.items():
        data, wref = (NIfTI_MRS_Plus([NIFTI_MRS(str(osprey / f"{f}.nii.gz"))]) for f in files)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # what the bridge says of the node
            try:
                spectra, references = getattr(mrspeclab, node)(data, wref=wref)
            except RuntimeError as e:
                assert str(e).strip().splitlines()[-1] == errors.get(node), node
                continue
        assert node not in errors, node
        assert np.array_equal(_stored(spectra[0]), np.squeeze(own[node])), node
        assert np.array_equal(_stored(references[0]), np.squeeze(own[f"{node} wref"])), node

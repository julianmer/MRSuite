####################################################################################################
#                                       test_augmentrum.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-10-26                                                                              #
#                                                                                                  #
# Purpose: Augmentrum's modules run as steps on a batch, record themselves, and are listed and     #
#          described from its own registry; each gives what Augmentrum itself gives.               #
#                                                                                                  #
####################################################################################################
import numpy as np
import pytest
from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs_plus import NIfTI_MRS_Plus

pytest.importorskip("augmentrum")
from augmentrum.core.augmentrum import Augmentrum                        # noqa: E402
from nifti_mrs import tools                                              # noqa: E402

from mrsuite import externals, io                                        # noqa: E402
from mrsuite.bridges import augmentrum                                   # noqa: E402
from tests.conftest import needs_fsl_mrs                                 # noqa: E402


#*************#
#   spectra   #
#*************#
def _spectra(n: int = 2) -> NIfTI_MRS_Plus:
    t = np.arange(512) * 2.5e-4
    fid = np.exp(2j * np.pi * (2.0 - 4.65) * 123.2 * t - t / 0.05)
    spectra = [gen_nifti_mrs((k + 1) * fid.reshape(1, 1, 1, -1), 2.5e-4, 123.2) for k in range(n)]
    for s in spectra:
        s.add_hdr_field("EchoTime", 0.03)
    return NIfTI_MRS_Plus(spectra)


#***************************************************#
#   a module runs on the batch and records itself   #
#***************************************************#
@needs_fsl_mrs                          # Augmentrum's pipeline imports FSL-MRS
def test_a_module_runs_on_the_batch_and_records_itself():
    clean = _spectra()
    noisy = augmentrum.bridge.noise(clean, sigma_frac=0.05, seed=0)
    before, after = np.asarray(clean.list()[0][:]), np.asarray(noisy.list()[0][:])
    assert len(noisy) == 2 and after.shape == before.shape and not np.allclose(after, before)
    assert np.allclose(np.asarray(clean.list()[0][:]), before), "the input is left alone"
    step = noisy.list()[0].hdr_ext["ProcessingApplied"][-1]
    assert step["Program"] == "Augmentrum" and step["Method"] == "Noise"
    assert "sigma_frac" in step["Details"]
    assert noisy.list()[0].hdr_ext["EchoTime"] == clean.list()[0].hdr_ext["EchoTime"]

    broad = augmentrum.bridge.step.line_broadening(lb_hz=5.0)(clean)      # as a pipeline step
    assert len(broad) == 2 and broad.list()[1].hdr_ext["ProcessingApplied"][-1]["Method"] == \
        "LineBroadening"
    many = augmentrum.bridge.transient_synthesis(clean, n_transients=4, seed=0)   # no NIfTI backend
    assert many.list()[0].shape[-1] == 4 and "DIM_DYN" in many.list()[0].dim_tags


#**********************************************#
#   the water reference comes back as varied   #
#**********************************************#
@needs_fsl_mrs                          # Augmentrum splits the coils with FSL-MRS's split
def test_the_water_reference_comes_back_as_varied():
    """A water reference is varied with the spectra (the coils kept are kept on both) and
    handed back beside them; it was varied and dropped, the caller's left as it was."""
    t = np.arange(512) * 2.5e-4
    gains = np.array([1.0, 0.8, 0.6, 0.4])

    def coils(ppm, amplitude):
        fid = amplitude * np.exp(2j * np.pi * (ppm - 4.65) * 123.2 * t - t / 0.05)
        return NIfTI_MRS_Plus([gen_nifti_mrs((fid[:, None] * gains).reshape(1, 1, 1, 512, 4),
                                             2.5e-4, 123.2, dim_tags=["DIM_COIL", None, None])])
    data, water = coils(2.0, 1.0), coils(4.65, 10.0)

    augmented, varied = augmentrum.bridge.coil_sampling(data, mode="random", n_coils=2, seed=0,
                                                        water=water)

    assert augmented.list()[0].shape[-1] == varied.list()[0].shape[-1] == 2
    assert water.list()[0].shape[-1] == 4, "the caller's water is left alone"
    assert augmentrum.bridge.coil_sampling(data, mode="random", n_coils=2, seed=0) \
        .list()[0].shape[-1] == 2, "without water, the spectra alone"


#***********************************#
#   the registry is the catalogue   #
#***********************************#
def test_the_registry_is_the_catalogue():
    names = augmentrum.bridge.available()
    assert "noise" in names and "baseline_bspline" in names, "modules and their fixed forms"
    assert "broadening" not in names and "water" not in names, "plain aliases folded"
    assert augmentrum.bridge.steps() == names
    signature, help_ = augmentrum.bridge.about("line_broadening")
    assert list(signature.parameters) == ["data", "lb_hz", "gb_hz", "mode", "narrow_cap_s", "kernel",
                                          "kernel_components", "kernel_spread_hz",
                                          "kernel_width_hz", "kernel_step_hz", "seed", "water"]
    assert "mode" not in augmentrum.bridge.about("baseline_bspline")[0].parameters, "fixed"
    assert "broadening" in help_.lower()
    with pytest.raises(AttributeError, match="no module"):
        augmentrum.bridge.nonsense


# Osprey's Siemens PRESS example, raw: coils, transients and a water reference
TWIX = externals.path("osprey") / "exampledata" / "twix" / "UnEdited" / "sub-01" / "ses-01" / "mrs"
# what a module needs that its defaults do not give
NEEDS = {"noise": {"sigma_frac": 0.05}, "apodization": {"lb_hz": 3.0},
         "zero_filling": {"target_pts": 4096}}


#**********#
#   twix   #
#**********#
@pytest.fixture(scope="module")
def twix():
    """The example's spectra and water reference as spec2nii reads them, cut to 4 coils, 8
    transients and the second of the two DIM_USER_0 entries, the one that holds the averages
    (the first holds a single transient), which then goes: whole, some modules take tens of
    GB, and FSL-MRS's processing takes one dynamic dimension."""
    externals.ensure("osprey")

    def cut(path):
        item = next(iter(io.load(path, format="twix", evalinfo="image").values())).list()[0]
        _, item = tools.split(item, "DIM_USER_0", 0)
        for dim, last in (("DIM_COIL", 3), ("DIM_DYN", 7)):
            if item.shape[item.dim_position(dim)] > last + 1:
                item, _ = tools.split(item, dim, last)
        return NIfTI_MRS_Plus([item.copy(remove_dim="DIM_USER_0")])
    return (cut(TWIX / "sub-01_ses-01_press" / "sub-01_PRESS30.dat"),
            cut(TWIX / "sub-01_ses-01_press-ref" / "sub-01_PRESS30_w.dat"))


#************#
#   arrays   #
#************#
def _arrays(batch):
    """Each spectrum's values and dimension tags."""
    items = batch.list() if hasattr(batch, "list") else list(batch)
    return [(np.asarray(item[:]), list(item.dim_tags)) for item in items]


#*********#
#   own   #
#*********#
def _own(name, data, water, **arguments):
    """Augmentrum's own run of one module on FSL-MRS's objects, as its users load them: its
    'fixed' mode over the spectra in order, one batch, seed 7."""
    from fsl_mrs.core.nifti_mrs import NIFTI_MRS

    def fsl(batch):
        return NIfTI_MRS_Plus([NIFTI_MRS(n.copy()) for n in batch.list()]) if batch else None
    run = Augmentrum(data=fsl(data), water=fsl(water), pipeline=[(name, arguments)],
                     mode="fixed", seed=7, batch_size=len(data), backend="nifti_list")
    return next(iter(run.dataloader(shuffle=False)))


#**********#
#   same   #
#**********#
def _same(ours, own):
    """The bridge's (spectra, water) as Augmentrum's own: values and dimension tags alike."""
    for mine, theirs in zip(ours, own):
        if theirs is None:
            continue
        for (a, tags), (b, their_tags) in zip(_arrays(mine), _arrays(theirs), strict=True):
            assert tags == their_tags and a.shape == b.shape
            np.testing.assert_array_equal(a, b)


#*****************************************************#
#   every module gives what augmentrum itself gives   #
#*****************************************************#
@needs_fsl_mrs
@pytest.mark.parametrize("name", augmentrum.bridge.available())
def test_every_module_gives_what_augmentrum_itself_gives(name, twix):
    """Each module of the registry through the bridge, and in a run of Augmentrum's own on
    FSL-MRS's objects, with the same seed: the same spectra and water. On raw twix, an
    MRSI grid for the spatial modules, single spectra where transients are made. 26 Dec:
    processing failed through MRSuite (FSL-MRS's align calls mrs(), which plain NIfTI-MRS
    has not), and spatial and undersampling could not be seeded."""
    cls, _ = Augmentrum.resolve_module(name)
    data, water = twix
    if cls.__name__ in ("SpatialAugmentations", "KspaceUndersampling"):
        t = np.arange(512) * 2.5e-4
        fid = np.exp(2j * np.pi * (2.0 - 4.65) * 123.2 * t - t / 0.05)
        gains = np.random.default_rng(0).uniform(0.5, 1.5, (8, 8, 1, 1))
        data, water = NIfTI_MRS_Plus([gen_nifti_mrs(gains * fid, 2.5e-4, 123.2)]), None
    elif name == "transient_synthesis":
        data, water = _spectra(), None
    arguments = NEEDS.get(name, {})
    own = _own(name, data, water, **arguments)

    ours = getattr(augmentrum.bridge, name)(data, seed=7, water=water, **arguments)

    _same(ours if water is not None else (ours, None), own)


#*********************************************#
#   a range is drawn as augmentrum draws it   #
#*********************************************#
@needs_fsl_mrs
def test_a_range_is_drawn_as_augmentrum_draws_it():
    """A pair of numbers is a range to Augmentrum, drawn once for the run; handed to the
    module as it was (26 Dec), the module read it as one value per spectrum."""
    data = _spectra()

    ours = augmentrum.bridge.noise(data, sigma_frac=(0.01, 0.05), seed=7)

    _same((ours, None), _own("noise", data, None, sigma_frac=(0.01, 0.05)))
    per_spectrum = augmentrum.bridge.noise(data, sigma_frac=[0.01, 0.05], seed=7)
    assert not np.allclose(_arrays(ours)[1][0], _arrays(per_spectrum)[1][0])

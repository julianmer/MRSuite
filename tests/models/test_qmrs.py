####################################################################################################
#                                           test_qmrs.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: QMRS against the original Q-MRS: its example notebook's own output on its own arrays,   #
#          and the way in from NIfTI-MRS on its in vivo data.                                      #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import importlib.util

import numpy as np
import pytest
from nifti_mrs.create_nmrs import gen_nifti_mrs

from mrsuite.datasets import big_gaba
from mrsuite.models import QMRS, load, resample
from mrsuite.models.keras2 import tensorflow
from mrsuite.models.qmrs import PPMEND, PPMST, _original

# not imported here: TensorFlow takes its Keras as it is first imported, and QMRS says which
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("tensorflow") is None or importlib.util.find_spec("tf_keras") is None,
    reason="TensorFlow and tf_keras not installed")

# the example notebook's subject (its sub-06, GE): where its saved output says the adaptation
# stopped and at what loss, and GABA over total creatine as its plot_spectra gives it there
NOTEBOOK = {"subject": 5, "epochs": 265, "loss": 1.1697e-4, "GABA": 0.2468}

# a subject whose two stored spectra are of one FID, and its GABA over total creatine from
# the notebook's cells run as they are, in TensorFlow 2.15 (30 Dec)
CONSISTENT = {"subject": 0, "GABA": 0.27663}

# both were measured on the CPU, and hold there as given. On a GPU the adaptation takes the same
# steps with other rounding and is as repeatable, but ends elsewhere: for the two subjects, 3 and
# 11 epochs away and GABA 0.001 away (altivolus, TensorFlow 2.22 with its own CUDA, 30 Dec)
GPU = {"epochs": 20, "loss": 0.1, "GABA": 5e-3}


#***********#
#   model   #
#***********#
@pytest.fixture(scope="module")
def qmrs():
    return QMRS.published("GE")


#*********#
#   gpu   #
#*********#
@pytest.fixture(scope="module")
def gpu():
    """Whether TensorFlow computes on a GPU here, where the pins hold to GPU's tolerances."""
    return bool(tensorflow().config.get_visible_devices("GPU"))


#**********#
#   data   #
#**********#
@pytest.fixture(scope="module")
def data(qmrs):
    """The original's GE in vivo data, as its own Data reads them."""
    return _original(qmrs.repo).data.Data.load_h5(
        str(qmrs.repo / "datasets" / "invivo" / "specs_ge_megapress_gaba_te68.h5"))


#***************#
#   published   #
#***************#
def test_published_reads_its_grid_off_the_basis_set(qmrs):
    assert qmrs.acquisition == {"points": 2048, "bandwidth": 2000.0, "frequency": 127.731,
                                "centre": 3.003823}
    assert len(qmrs.metabolites) == 27 and qmrs.metabolites[:3] == ["Cr", "PCr", "GABA"]
    assert qmrs.metabolites[-1] == "MM3co"
    assert qmrs.recipe["training"]["checkpoint"]["path"].endswith("model_weights_CvT.h5")


#**************#
#   notebook   #
#**************#
def test_the_notebooks_example_ends_where_the_notebook_does(qmrs, data, gpu):
    """The notebook's subject, given as the notebook gives it - the original's two stored
    arrays through its own prepare_data - stops at the epoch and the loss its saved output
    shows, with the GABA its plot reports."""
    k = NOTEBOOK["subject"]
    inputs, targets = _original(qmrs.repo).utils.prepare_data(data, PPMST, PPMEND)

    result, = qmrs.interpret(qmrs.predict((inputs[k:k + 1], targets[k:k + 1])), [None])

    assert result.qc["epochs"] == pytest.approx(NOTEBOOK["epochs"], abs=GPU["epochs"] * gpu)
    assert result.qc["loss"] == pytest.approx(NOTEBOOK["loss"], rel=GPU["loss"] if gpu else 1e-4)
    assert result.conc("internal")["GABA"] == pytest.approx(NOTEBOOK["GABA"],
                                                            abs=GPU["GABA"] if gpu else 5e-4)
    assert result.raw["fit"].shape == result.raw["data"].shape == (len(result.raw["ppm"]), 2)


#***************#
#   nifti-mrs   #
#***************#
def test_a_scan_as_nifti_mrs_gives_what_the_original_gives(qmrs, data, gpu):
    """A subject through the whole step: from NIfTI-MRS the two arrays come out as the
    original stores them, and the result is the original's."""
    k = CONSISTENT["subject"]
    scan = big_gaba.load("GE", n=k + 1).list()[k]
    theirs = _original(qmrs.repo).utils.prepare_data(data, PPMST, PPMEND)

    ours = qmrs.prepare([scan])
    result = qmrs(scan)

    assert ours[0][0] == pytest.approx(theirs[0][k], abs=1e-5)
    assert ours[1][0] == pytest.approx(theirs[1][k], abs=1e-5)
    assert result.method == "mrsuite:QMRS"
    assert result.conc("internal")["GABA"] == pytest.approx(CONSISTENT["GABA"],
                                                            abs=GPU["GABA"] if gpu else 5e-4)
    assert result.conc("internal")["Cr"] + result.conc("internal")["PCr"] == pytest.approx(1)
    entry = result.provenance[-1]
    assert entry["Program"] == "MRSuite" and '"q-mrs"' in entry["Details"]


#*************#
#   refused   #
#*************#
def test_a_scan_off_the_grid_or_without_its_conditions_is_refused(qmrs):
    scan, = big_gaba.load("GE", n=1).list()
    scan.add_hdr_field("SpecFreqChemShift", 4.65)
    with pytest.raises(ValueError, match="expects centre 3.003823"):
        qmrs(scan)
    single = gen_nifti_mrs(np.ones((1, 1, 1, 2048), complex), 5e-4, 127.731, nucleus="1H")
    with pytest.raises(ValueError, match="OFF and ON along DIM_EDIT"):
        qmrs(single)
    with pytest.raises(ValueError, match="no basis set for vendor 'Bruker'"):
        QMRS.published("Bruker")


#***************#
#   resampled   #
#***************#
def test_a_scan_on_another_grid_is_taken_once_resampled_onto_the_models(qmrs):
    """A scan put on a scanner's grid (4096 points, 4000 Hz, centred on 4.7 ppm) is refused;
    put on the model's grid again by resample, it gives the GABA the scan itself gives, to
    the 0.4 % the two resamplings leave (30 Dec)."""
    scan, = big_gaba.load("GE", n=1).list()
    direct = qmrs(scan).conc("internal")["GABA"]
    away = resample(scan, points=4096, bandwidth=4000.0, centre=4.7)
    with pytest.raises(ValueError, match="expects points 2048"):
        qmrs(away)

    result = qmrs(resample(away, **qmrs.grid))

    assert qmrs.grid == {"points": 2048, "bandwidth": 2000.0, "centre": 3.003823}
    assert result.conc("internal")["GABA"] == pytest.approx(direct, rel=0.01)
    assert [entry["Method"] for entry in result.provenance[-3:-1]] == \
        ["mrsuite.models.resample"] * 2


#***********#
#   saved   #
#***********#
def test_saved_it_loads_as_the_same_model(qmrs, tmp_path):
    qmrs.save_pretrained(tmp_path, model_card_kwargs={"license": "mit"})

    again = load(str(tmp_path))

    assert type(again) is QMRS and again.vendor == "GE"
    assert again.acquisition == qmrs.acquisition and again.fingerprint() == qmrs.fingerprint()
    assert again.weights.parent == tmp_path and again.recipe == qmrs.recipe
    card = (tmp_path / "README.md").read_text()
    assert "license: mit" in card and "mrsuite.models.qmrs.QMRS" in card

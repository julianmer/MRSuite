####################################################################################################
#                                           test_oov.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: OOV against the original's own validation: on the shard its networks were validated     #
#          on, with echoes of the kind it trains on, each network gives through NIfTI-MRS the      #
#          loss its training log ends at.                                                          #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import importlib.util
import tarfile

import numpy as np
import pytest
from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs_plus import NIfTI_MRS_Plus

from mrsuite.datasets import agnostic
from mrsuite.models import OOV, load
from mrsuite.models.oov import GAIN, GAMMA, POINTS

# not imported here: TensorFlow takes its Keras as it is first imported, and the model says which
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("tensorflow") is None or importlib.util.find_spec("tf_keras") is None,
    reason="TensorFlow and tf_keras not installed")

# the shard of AGNOSTIC the original validates on: its files 2100 to 2159
SHARD = agnostic.DATA / "data21.tar"
needs_shard = pytest.mark.skipif(not SHARD.is_file(), reason="AGNOSTIC's data21 is not downloaded")

# the validation losses the original's training logs end at, in the names of its saved networks,
# over 1800 examples of the shard's first 15 files, 85 % of them with an echo. Through OOV, with
# an echo in every one, those files give 0.00222 and 0.0974 (30 Dec); the losses are means over
# few large values, so the first file alone, which the tests take, gives what is pinned below
LOGGED = {"prediction": 0.00186172, "detection": 0.09880849}


#***********#
#   scans   #
#***********#
@pytest.fixture(scope="module")
def scans():
    """One file of the validation shard as the original's 05_build_oov.py makes its training
    data: the components at the scales the dataset states, with its phase and frequency
    shifts, and in each an echo of the kind its add_OOV draws. The scans, and the echoes."""
    rng = np.random.default_rng(0)
    with tarfile.open(SHARD) as archive:
        member = min((m for m in archive if m.name.endswith(".npz")), key=lambda m: m.name)
        with np.load(archive.extractfile(member)) as part:
            fids = (part["Metab"] + part["MM"] + part["noise"]) / part["m_mult"][:, 1, None] \
                + part["water"] / part["w_mult"][:, 1, None]
            time, larmor = part["time"], part["Field_Str"] / 10 * GAMMA
            turn = np.exp(-1j * part["phase0"][:, None]) \
                * np.exp(2j * np.pi * part["freq_shift"][:, None] * time)
    n = len(fids)
    centre, width = rng.uniform(0.010, 0.400, (n, 1)), rng.integers(500, 8000, (n, 1))
    ppm, amplitude = rng.uniform(1, 4, (n, 1)), rng.uniform(0.05, 0.15, (n, 1))
    echo = amplitude * np.sqrt(width / 8000) * np.exp(-width * (time - centre) ** 2) \
        * np.exp(-2j * np.pi * time * larmor[:, None] * (4.7 - ppm))
    items = []
    for k in range(n):
        item = gen_nifti_mrs(((fids[k] + echo[k]) * turn[k])[None, None, None],
                             float(time[k, 1] - time[k, 0]), float(larmor[k]))
        item.add_hdr_field("SpecFreqChemShift", 4.7)
        items.append(item)
    return NIfTI_MRS_Plus(items), echo * turn


#***********#
#   parts   #
#***********#
def _parts(fids):
    """The first 2048 points as the networks see them: (scans, points, 2), real then imaginary."""
    fids = np.asarray(fids)[:, :POINTS]
    return np.stack([fids.real, fids.imag], axis=-1)


#**********#
#   fids   #
#**********#
def _fids(batch):
    return np.stack([np.asarray(item[:]).reshape(-1) for item in batch.list()])


#**********#
#   mask   #
#**********#
def _mask(echo):
    """Where an echo lies, as the original's build_mask marks it: in each part, from the
    first to the last point above a twentieth of its largest, and one more."""
    mask = np.zeros(echo.shape)
    for k, j in np.ndindex(echo.shape[0], echo.shape[2]):
        above = np.flatnonzero(np.abs(echo[k, :, j]) > 0.05 * np.abs(echo[k, :, j]).max())
        mask[k, above[0]:above[-1] + 2, j] = 1
    return mask


#****************#
#   prediction   #
#****************#
@needs_shard
def test_the_prediction_network_gives_the_loss_of_its_validation(scans):
    data, echo = scans
    model = OOV.published("prediction")

    found, clean = _fids(model(data, echo=True)), _fids(model(data))

    # the original's loss: the echo times ten in the scaled FID, ten times heavier on the echo
    scale = np.abs(_parts(_fids(data))).max(axis=(1, 2))[:, None, None]
    truth = _parts(echo) / scale
    loss = np.mean((GAIN * (truth - _parts(found) / scale)) ** 2 * (10 * _mask(truth) + 1))
    assert loss == pytest.approx(0.00351, rel=0.05) and loss < 2 * LOGGED["prediction"]
    left = np.sum(np.abs(echo[:, :POINTS] - found[:, :POINTS]) ** 2, axis=1) \
        / np.sum(np.abs(echo[:, :POINTS]) ** 2, axis=1)
    assert np.median(left) < 0.05, "most of each echo's energy is found"
    # the network's two runs: the same on a CPU, 2e-5 of a value apart on a GPU
    assert clean == pytest.approx(_fids(data) - found, rel=1e-4, abs=1e-6)
    assert np.all(found[:, POINTS:] == 0) and np.all(clean[:, POINTS:] == _fids(data)[:, POINTS:])
    entry = model(data).list()[0].hdr_ext["ProcessingApplied"][-1]
    assert entry["Program"] == "MRSuite" and '"agnostic"' in entry["Details"]


#***************#
#   detection   #
#***************#
@needs_shard
def test_the_detection_network_gives_the_loss_of_its_validation(scans):
    data, echo = scans

    found = _fids(OOV.published("detection")(data))

    # the original's loss, one minus the Dice coefficient of its mask and the probabilities
    scale = np.abs(_parts(_fids(data))).max(axis=(1, 2))[:, None, None]
    mask, found = _mask(_parts(echo) / scale), _parts(found)
    dice = 1 - (2 * np.sum(mask * found) + 1) / (np.sum(mask + found) + 1)
    assert dice == pytest.approx(0.0999, rel=0.05) and dice < 1.1 * LOGGED["detection"]
    assert found.min() >= 0 and found.max() <= 1


#*************#
#   refused   #
#*************#
def test_what_agnostic_does_not_span_is_refused():
    model = OOV.published("prediction")
    fid = np.ones((1, 1, 1, 4096), complex)
    for dwell, frequency, centre, message in (
            (2.5e-4, 297.2, 4.7, "field .* of 1.4 to 3.1, the data has 6.98"),
            (1e-3, 127.7, 4.7, "spectral width .* of 15.66 to 31.32, the data has 7.83"),
            (2.5e-4, 127.7, 3.0, "centre .* of 4.38 to 5.02, the data has 3")):
        scan = gen_nifti_mrs(fid, dwell, frequency)
        scan.add_hdr_field("SpecFreqChemShift", centre)
        with pytest.raises(ValueError, match=message):
            model(scan)
    with pytest.raises(ValueError, match="at least 2048 points"):
        model(gen_nifti_mrs(fid[..., :1024], 2.5e-4, 127.7))
    with pytest.raises(ValueError, match="no task 'removal'"):
        OOV.published("removal")


#***********#
#   saved   #
#***********#
def test_saved_it_loads_as_the_same_model(tmp_path):
    model = OOV.published("detection")
    model.save_pretrained(tmp_path, model_card_kwargs={"license": "mit"})

    again = load(str(tmp_path))

    assert type(again) is OOV and again.task == "detection"
    assert again.fingerprint() == model.fingerprint() and again.recipe == model.recipe
    assert again.weights.parent == tmp_path
    card = (tmp_path / "README.md").read_text()
    assert "license: mit" in card and "mrsuite.models.oov.OOV" in card

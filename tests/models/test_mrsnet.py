####################################################################################################
#                                          test_mrsnet.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-31                                                                              #
#                                                                                                  #
# Purpose: MRSNet against the original: scans of its benchmark, read from the scanner's files      #
#          into NIfTI-MRS, give through the step what the authors recorded for them.               #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import importlib.util

import numpy as np
import pydicom
import pytest
from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs_plus import NIfTI_MRS_Plus

import mrsuite.io
from mrsuite import externals
from mrsuite.models import MRSNet, load
from mrsuite.models.mrsnet import CONDITIONS, DATA, NETWORKS, WEIGHTS, registry

# not imported here: MRSNet runs in a process of its own, with the Keras of TensorFlow's
pytestmark = pytest.mark.skipif(importlib.util.find_spec("tensorflow") is None,
                                reason="TensorFlow not installed")

# three scans of the phantom benchmark MRSNet's code release pins (its data/benchmark), of
# three of its experiments: 2048 points each, the first at 1250 Hz, the others at 2000 Hz
BENCHMARK = ("https://qyber.black/mrs/data-megapress-spectra/-/raw/"
             "5970a04bc892db295b698ccee9e02727e17c370b")
SCANS = ("E1/MEGA_RAW_Combi_WS_ON/GABA01_NAA_15mM_Cr_8mM", "E7/MEGA_Combi_WS_ON/GABA_13ML",
         "E9a/MEGA_Combi_WS_ON/GEL07")

# every network with predictions on the benchmark in the authors' repository, which is all
# but QNet-basis trained augmented. The tests fetch the two of 1 and 2 MB; the others, 43 MB
# to 1.4 GB each from the authors' own server, run where they have been downloaded
RECORDED = [("CNN", "augmented"), ("CNN", "fixed"), ("CNN-param", "fixed"), ("EncDec", "fixed"),
            ("FCNN", "augmented"), ("FCNN", "fixed"), ("QMRS", "fixed"), ("QNet", "augmented"),
            ("QNet", "fixed"), ("QNet-basis", "fixed"), ("YAE", "augmented"), ("YAE", "fixed")]
SMALL = ("EncDec", "QMRS")


#***********#
#   scans   #
#***********#
@pytest.fixture(scope="module")
def scans(tmp_path_factory):
    """The three scans as NIfTI-MRS, OFF then ON along DIM_EDIT, each sub-spectrum read from
    the scanner's DICOM file by spec2nii. The files are anonymised, and spec2nii stops at two
    fields this left empty, so a copy without the one and with the other filled is read. The
    centre is the 4.7 ppm MRSNet's own reader takes for every file."""
    items = []
    for scan in SCANS:
        files = externals.fetched("three scans of MRSNet's benchmark", DATA / "benchmark" / scan,
                                  f"{BENCHMARK}/{scan}", [f"MP_EDIT_{c}.IMA" for c in CONDITIONS])
        pair = []
        for file in files:
            dicom = pydicom.dcmread(file)
            del dicom.PatientWeight
            dicom.SeriesInstanceUID = pydicom.uid.generate_uid()
            copy = tmp_path_factory.mktemp("dicom") / file.name
            dicom.save_as(copy)
            (_, batch), = mrsuite.io.load(copy, format="dicom").items()
            pair.append(batch.list()[0])
        fid = np.stack([np.asarray(item[:]).reshape(-1) for item in pair], axis=-1)
        item = gen_nifti_mrs(fid[None, None, None], pair[0].dwelltime,
                             pair[0].spectrometer_frequency[0], dim_tags=["DIM_EDIT", None, None])
        item.add_hdr_field("SpecFreqChemShift", 4.7)
        items.append(item)
    return NIfTI_MRS_Plus(items)


#**************#
#   recorded   #
#**************#
def _recorded(network, regime):
    """What the authors recorded a network to give for the three scans, from the evaluation
    their repository keeps beside it."""
    entry = registry()[network, regime]
    where = entry["checkpoint_path"].removeprefix("data/model-dist/").rpartition("/")[0]
    name, key = ("predictions.npz", "canonical") if "phantom/predictions.npz" \
        in entry["result_sha256"] else ("raw_predictions.npz", "prediction_raw")
    path, = externals.fetched(f"MRSNet's recorded predictions of {network} ({regime})",
                              DATA / "recorded" / entry["id"],
                              f"{NETWORKS}/{where}/evaluation/phantom", [name])
    with np.load(path, allow_pickle=True) as held:
        ids = [str(i) for i in held["id"]]
        return held[key][[ids.index(scan + "/") for scan in SCANS]]


#***********#
#   found   #
#***********#
def _found(results):
    return np.array([list(result.conc("raw").values()) for result in results])


#**************************#
#   recorded predictions   #
#**************************#
@pytest.mark.parametrize("network, regime", RECORDED)
def test_a_network_gives_what_its_authors_recorded_for_their_scans(scans, network, regime):
    entry = registry()[network, regime]
    if network not in SMALL and not (DATA / entry["id"] / WEIGHTS).is_file():
        pytest.skip(f"MRSNet's {network} ({regime}) is not downloaded")
    model = MRSNet.published(network, regime)

    results = model(scans)

    # the networks compute in half precision: 4.9e-4 is one step of it near one
    assert _found(results) == pytest.approx(_recorded(network, regime), abs=2e-3)
    assert all(result.method == "mrsuite:MRSNet" for result in results)
    assert results[0].metabolites == ["Cr", "GABA", "Gln", "Glu", "NAA"]
    details = results[0].provenance[-1]["Details"]
    assert all(said in details for said in ('"mrsnet"', '"tensorflow"', '"keras"',
                                            entry["checkpoint_sha256"]))
    assert model.recipe["training"]["registry id"] == entry["id"]


#************#
#   centre   #
#************#
def test_the_centre_a_file_states_moves_the_shift_mrsnet_finds_not_the_result(scans):
    """MRSNet finds each scan's frequency shift on its NAA or creatine peak, from the ppm axis
    it is told: with another centre in the header the shift it finds differs by as much, and
    the spectra it hands the network are the same."""
    model, moved = MRSNet.published("EncDec"), []
    for item in scans.list():
        item = item.copy()
        item.add_hdr_field("SpecFreqChemShift", 4.65)
        moved.append(item)

    at_47, at_465 = model(scans), model(NIfTI_MRS_Plus(moved))

    assert _found(at_465) == pytest.approx(_found(at_47), abs=1e-6)
    for one, other in zip(at_47, at_465):
        assert other.qc["shift"] - one.qc["shift"] == pytest.approx(0.05, abs=1e-9)


#***************#
#   own keras   #
#***************#
def test_the_keras_this_process_took_does_not_reach_mrsnet(scans, monkeypatch):
    """Q-MRS and the out-of-voxel networks make TensorFlow take Keras 2 in this process, and
    learning sets Keras' backend, both through the environment; MRSNet's process takes
    neither."""
    model = MRSNet.published("EncDec")
    alone = _found(model(scans))
    monkeypatch.setenv("TF_USE_LEGACY_KERAS", "1")
    monkeypatch.setenv("KERAS_BACKEND", "torch")

    assert _found(model(scans)) == pytest.approx(alone, abs=1e-6)


#*************#
#   refused   #
#*************#
def test_what_is_not_an_edited_scan_at_the_networks_field_is_refused(scans):
    model, scan = MRSNet.published("EncDec"), scans.list()[0]
    fid = np.asarray(scan[:])

    with pytest.raises(ValueError, match="OFF and ON along DIM_EDIT, not shape"):
        model(gen_nifti_mrs(fid[..., :1], scan.dwelltime, 123.23))
    with pytest.raises(ValueError, match="expects frequency 123.23, the data has 127.7"):
        model(gen_nifti_mrs(fid, scan.dwelltime, 127.7, dim_tags=["DIM_EDIT", None, None]))
    with pytest.raises(ValueError, match="no network 'EncDec' trained 'augmented'; it has"):
        MRSNet.published("EncDec", "augmented")
    assert len(MRSNet.networks()) == 13


#***********#
#   saved   #
#***********#
def test_saved_it_loads_as_the_same_model(tmp_path):
    model = MRSNet.published("EncDec")
    model.save_pretrained(tmp_path, model_card_kwargs={"license": "agpl-3.0"})

    again = load(str(tmp_path))

    assert type(again) is MRSNet and (again.network, again.regime) == ("EncDec", "fixed")
    assert again.fingerprint() == model.fingerprint() and again.recipe == model.recipe
    assert again.folder == tmp_path
    card = (tmp_path / "README.md").read_text()
    assert "license: agpl-3.0" in card and "mrsuite.models.mrsnet.MRSNet" in card

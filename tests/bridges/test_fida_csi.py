####################################################################################################
#                                         test_fida_csi.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. M.                                                                                   #
#                                                                                                  #
# Created: 26/11/26                                                                                #
#                                                                                                  #
# Purpose: FID-A's MRSI tools on a grid of spectra: the CSI struct the codec builds follows        #
#          io_CSIload_twix's and comes back as the NIfTI-MRS it was, and the op_CSI functions      #
#          run on NIfTI-MRS through the bridge under Octave, combining coils, taking a voxel out    #
#          and drawing a map.                                                                      #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import numpy as np
import pytest
from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs_plus import NIfTI_MRS_Plus

from mrsuite import fid_a
from mrsuite.bridges.fid_a import FIDACodec
from tests.conftest import needs_octave

AFFINE = np.diag([10.0, 10.0, 15.0, 1.0])
AFFINE[:3, 3] = [-15.0, -10.0, 35.0]


#**********#
#   grid   #
#**********#
def _grid(coils: int = 2, ny: int = 3):
    """A 4 x ``ny`` slice of one Lorentzian at 2 ppm, each voxel scaled by its place
    (1 + x + 4 y), with ``coils`` phase-shifted copies on DIM_COIL."""
    rng = np.random.default_rng(0)
    t = np.arange(128) * 5e-4
    fid = np.exp(2j * np.pi * (2.0 - 4.65) * 123.2 * t - t / 0.05)
    data = np.zeros((4, ny, 1, 128, coils), complex)
    for x in range(4):
        for y in range(ny):
            for c in range(coils):
                data[x, y, 0, :, c] = (1 + x + 4 * y) * fid * np.exp(0.3j * c) \
                    + 0.01 * rng.standard_normal(128)
    item = gen_nifti_mrs(data, 5e-4, 123.2, affine=AFFINE, dim_tags=["DIM_COIL", None, None])
    item.add_hdr_field("EchoTime", 0.03)
    return item


#***********#
#   codec   #
#***********#
@pytest.fixture(scope="module")
def codec():
    return FIDACodec()


#******************************************#
#   the struct follows fid-a's own loader   #
#******************************************#
def test_the_struct_follows_fid_as_own_loader(codec):
    struct = codec.nifti2fida(_grid())
    assert struct["data"].shape == (128, 2, 4, 3), "time, coils, x, y: FID-A's order, no z for a slice"
    assert {k: v for k, v in struct["dims"].items() if v} == {"t": 1, "coils": 2, "x": 3, "y": 4}
    assert struct["flags"]["spatialFT"] == 1 and struct["flags"]["spectralFT"] == 0
    assert struct["flags"]["addedrcvrs"] == 0 and struct["flags"]["isCartesian"] == 1
    assert struct["fov"] == {"x": 40.0, "y": 30.0, "z": 15.0}
    assert struct["voxelSize"] == {"x": 10.0, "y": 10.0, "z": 15.0}
    assert struct["coordinates"]["x"] == [-15.0, -5.0, 5.0, 15.0]          # centred, as createCoordinates
    np.testing.assert_allclose(struct["imageOrigin"], [0.0, 0.0, 35.0])    # the grid's centre
    np.testing.assert_allclose(struct["affineMatrix"], AFFINE)
    assert struct["spectralWidth"] == pytest.approx(2000.0) and struct["te"] == 0.03
    assert np.mean(struct["ppm"]) == pytest.approx(4.65), "the axis op_CSItoMRS hands on"
    assert struct["averages"] == 1 and struct["subspecs"] == 1


#********************************************#
#   a grid comes back as the nifti it was    #
#********************************************#
def test_a_grid_comes_back_as_the_nifti_it_was(codec):
    item = _grid()
    back = codec.fida2nifti(codec.nifti2fida(item))
    assert back.shape == item.shape and list(back.dim_tags) == list(item.dim_tags)
    np.testing.assert_allclose(np.asarray(back[:]), np.asarray(item[:]), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(back.voxToWorldMat, AFFINE)
    assert back.dwelltime == item.dwelltime          # the header fields are the method's to keep


#*********************************************#
#   combined coils come back without a dim    #
#*********************************************#
def test_a_single_coil_is_a_singleton_to_fid_a_and_comes_back(codec):
    item = _grid(coils=1)
    struct = codec.nifti2fida(item)
    assert struct["dims"]["coils"] == 0 and struct["data"].shape == (128, 4, 3)
    back = codec.fida2nifti(struct)
    assert back.shape == item.shape and list(back.dim_tags) == list(item.dim_tags)


#*******************************************#
#   combining coils drops the coil axis      #
#*******************************************#
@needs_octave
def test_fid_a_combines_the_coils_of_a_grid():
    item = _grid()
    out = fid_a.op_CSICombineCoils(NIfTI_MRS_Plus([item]))
    combined = out.list()[0]
    # the consumed coil axis comes back as a singleton, as it does for a voxel (see the codec)
    assert combined.shape[:4] == (4, 3, 1, 128) and np.prod(combined.shape[4:]) == 1
    one = np.asarray(item[:])[..., 0]                      # one coil, same magnitude per voxel
    both = np.asarray(combined[:]).reshape(4, 3, 1, 128)
    # FID-A weights each coil by S / sqrt(sum S^2): two equal coils, phased, give sqrt(2) of one
    np.testing.assert_allclose(np.abs(both[..., :5]), np.abs(one[..., :5]) * np.sqrt(2), rtol=0.05)
    np.testing.assert_allclose(combined.voxToWorldMat, AFFINE)
    assert combined.hdr_ext["ProcessingApplied"][-1]["Method"] == "op_CSICombineCoils"


#*****************************************#
#   a voxel comes out as its own spectrum  #
#*****************************************#
@needs_octave
def test_a_voxel_comes_out_as_a_single_voxel_nifti():
    item = _grid(coils=1)
    voxel = fid_a.op_CSItoMRS(NIfTI_MRS_Plus([item]), 3, 2).list()[0]      # MATLAB's 1-based x, y
    assert voxel.shape[:4] == (1, 1, 1, 128) and np.prod(voxel.shape[4:]) == 1
    np.testing.assert_allclose(np.asarray(voxel[:]).ravel(),
                               np.asarray(item[:]).reshape(4, 3, 1, 128)[2, 1, 0], rtol=1e-10)
    assert voxel.spectrometer_frequency[0] == pytest.approx(123.2)
    assert voxel.dwelltime == pytest.approx(5e-4)


#***************************************************#
#   spectra are read on the data's own ppm centre   #
#***************************************************#
@needs_octave
def test_spectra_are_read_on_the_datas_own_ppm_centre():
    """FID-A's transform rebuilds the ppm axis about 4.65 whatever the data says, so a window
    in ppm missed the peak of data centred elsewhere; the single-voxel path keeps the data's."""
    item, moved = _grid(coils=1, ny=4), _grid(coils=1, ny=4)
    moved.add_hdr_field("SpecFreqChemShift", 4.0)            # the 2 ppm peak now at 1.35

    expected = np.asarray(fid_a.op_CSIintegrate(NIfTI_MRS_Plus([item]), 1.8, 2.2)[0])
    shifted = np.asarray(fid_a.op_CSIintegrate(NIfTI_MRS_Plus([moved]), 1.15, 1.55)[0])

    np.testing.assert_allclose(shifted, expected, rtol=0.02)


#***************************#
#   a map is a plain array  #
#***************************#
@needs_octave
def test_an_integral_over_the_grid_is_a_map():
    """op_CSIintegrate wants spectra, and NIfTI-MRS brings FIDs: the bridge runs FID-A's own
    transform first (on a grid in image space, the spectral one alone), and the integral
    comes back as a plain array. A grid someone transforms by hand comes back as the
    time-domain NIfTI-MRS it was."""
    item = _grid(coils=1, ny=4)                       # square: op_CSIintegrate's loop assumes it
    maps = fid_a.op_CSIintegrate(NIfTI_MRS_Plus([item]), 1.8, 2.2)      # one map per grid
    area = np.asarray(maps[0])
    assert len(maps) == 1 and area.shape == (4, 4)
    scale = np.array([[1 + x + 4 * y for x in range(4)] for y in range(4)])   # FID-A's map is (y, x)
    np.testing.assert_allclose(area / area[0, 0], scale, rtol=0.02)
    back = fid_a.op_CSIFourierTransform(NIfTI_MRS_Plus([item])).list()[0]
    assert back.shape[:4] == item.shape[:4]
    np.testing.assert_allclose(np.asarray(back[:]).reshape(4, 4, 1, 128),
                               np.asarray(item[:]).reshape(4, 4, 1, 128), rtol=1e-9, atol=1e-12)


#***********************************#
#   apodising keeps the grid        #
#***********************************#
@needs_octave
def test_apodising_a_grid_keeps_its_shape_and_placement():
    item = _grid(coils=1)
    out = fid_a.op_CSIApodize(NIfTI_MRS_Plus([item]), "functionType", "hamming").list()[0]
    assert out.shape == item.shape
    np.testing.assert_allclose(out.voxToWorldMat, AFFINE)
    assert not np.allclose(np.asarray(out[:]), np.asarray(item[:]))

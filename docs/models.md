# Models and training

A trained model is a method like any other: it runs on NIfTI-MRS, batches, records its
provenance and goes into a pipeline as a step. MRSuite carries six kinds, all wrapped from
their authors' code, not ported: WAND (`mrsuite.models.WAND`), a processing step that gives
spectra, the MLPs (`mrsuite.models.MLP`), which fit, VAE-MRS (`mrsuite.models.VAEMRS`),
which synthesises MEGA-PRESS transients from the measured ones of a scan, Q-MRS
(`mrsuite.models.QMRS`) and MRSNet (`mrsuite.models.MRSNet`), which quantify GABA-edited
MEGA-PRESS, and AGNOSTIC's out-of-voxel networks (`mrsuite.models.OOV`), which find and
remove echoes in a FID.

## The zoo

The trained models live on the Hugging Face Hub, in the
[MRSuite organisation](https://huggingface.co/MRSuite).

```python
import mrsuite.models

mrsuite.models.zoo()                                    # repo id -> the class it loads as
model = mrsuite.models.load("MRSuite/wand-ismrm2016")   # any Hub repo or local folder
```

`load` picks the class from the repo's config. A model whose `acquisition` is set refuses
spectra acquired unlike its training data; `resample` puts them on its grid:

```python
scan = mrsuite.models.resample(scan, **model.grid)      # its points, bandwidth and centre
```

The scan's spectrum is read at the grid's frequencies, with zero where the scan measured
nothing. The field strength stays the scan's, so a model for another one still refuses it.

VAE-MRS comes with the checkpoint of its paper, from its own repository:

```python
vae = mrsuite.models.VAEMRS.published()
more = vae(scan, method="random_sampling", samples=9)
```

A scan is one NIfTI-MRS with its transients along `DIM_DYN` and OFF then ON along `DIM_EDIT`,
preprocessed as the model's class says.

Q-MRS runs in TensorFlow, as its authors wrote it, with the weights and the basis sets of
its own repository, one basis set per vendor:

```python
from mrsuite.datasets import big_gaba

scans = big_gaba.load("Philips", n=5)       # Big GABA, as Q-MRS's repository holds it
qmrs = mrsuite.models.QMRS.published("Philips")
results = qmrs(scans)                       # GABA and 26 more, raw and over total creatine
```

It fits each scan on its own, by training its output heads on that scan's spectra for a few
seconds, as its example notebook does. A scan is one averaged NIfTI-MRS with OFF then ON along
`DIM_EDIT`, on the grid of its basis sets (2048 points at 2000 Hz, 3 T, TE 68 ms), as Big GABA
comes from `mrsuite.datasets.big_gaba`.

MRSNet's networks quantify the same kind of scan, each as its authors trained and distribute
it:

```python
mrsuite.models.MRSNet.networks()            # ('CNN', 'augmented'), ('CNN', 'fixed'), ...
mrsnet = mrsuite.models.MRSNet.published("QNet", "augmented")
results = mrsnet(scans)                     # Cr, GABA, Gln, Glu and NAA, relative to one another
```

There are eight architectures, trained on simulated Siemens spectra at 123.23 MHz with one
linewidth ('fixed') or with linewidths of 1 to 10 Hz ('augmented'); a network is downloaded
from the authors' repository when it is first used, between 1 MB and 1.4 GB. A scan is one
averaged NIfTI-MRS with OFF then ON along `DIM_EDIT`, from a Siemens scanner at 3 T, of any
points and bandwidth: MRSNet clamps the water peak, corrects the frequency on NAA or creatine,
resamples and scales the scan itself, as it does with DICOM files. Its networks are Keras 3
models and Q-MRS's are Keras 2, so MRSNet runs in a process of its own, in the same
environment. The networks were trained on concentrations that sum to one, so the five values
are relative to one another, not concentrations in mM.

AGNOSTIC's two networks for out-of-voxel echoes run in TensorFlow too, each as its repository
ships it:

```python
clean = mrsuite.models.OOV.published("prediction")(scans)     # each scan without its echo
where = mrsuite.models.OOV.published("detection")(scans)      # where an echo lies, 0 to 1
```

They work on the first 2048 points of a single FID, at 1.4 to 3.1 T and spectral widths of
15.7 to 31.3 ppm, which is what AGNOSTIC spans; `echo=True` gives the predicted echo alone.

TensorFlow computes on a GPU where it has a GPU install of its own
(`pip install "tensorflow[and-cuda]"`), and on the CPU otherwise: PyTorch's CUDA alone gives
it no compiler for the GPU. On a GPU Q-MRS is as repeatable as on the CPU, and its ratios
lie within 1 % of the CPU's.

## Training

```python
model.learn(source, steps=100_000)          # or load(...) first, to fine-tune
```

`learn` runs one Keras 3 loop whatever the model's framework, on the CPU, CUDA or Apple's MPS
(`KERAS_TORCH_DEVICE`). A source is a `mrsuite.training.Source`: a simulator, a benchmark's
training split or your own data. With `to=`, it saves a checkpoint every `every` steps, each
loadable with `load`, with its recipe and the optimiser's state; `resume=` goes on from one.

## Recipes and sharing

A trained model carries the recipe it was trained with (`recipe.json`): how its training
spectra were made, reported as the MRSsynMRS minimum standard for synthetic data
(`mrsuite.training.recipe`). Pushing a model writes its config, weights, recipe and a model
card generated from them:

```python
model.push_to_hub("your-name/my-model")     # after `hf auth login`
```

How to add a model of your own, and its licence on the Hub, is under
[Contributing](contributing.md). See [Models](reference/models.md) and
[Training](reference/training.md).

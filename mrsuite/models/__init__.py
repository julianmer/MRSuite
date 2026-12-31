####################################################################################################
#                                           __init__.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-09-27                                                                              #
#                                                                                                  #
# Purpose: Trained models as pipeline steps. Model is the interface, in any framework;             #
#          TorchModel adapts it to PyTorch; MLP, WAND, VAEMRS, QMRS, OOV and MRSNet wrap the       #
#          published networks; load brings any of them back from the Hub or a folder by name       #
#          alone, and resample puts a scan on the grid a model takes.                              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import importlib
import json
import os
from typing import Any, Dict, Optional

from mrsuite.models.base import DOWNLOAD, Model
from mrsuite.models.grid import resample
from mrsuite.models.mlp import MLP
from mrsuite.models.mrsnet import MRSNet
from mrsuite.models.oov import OOV
from mrsuite.models.pytorch import TorchModel
from mrsuite.models.qmrs import QMRS
from mrsuite.models.vae_mrs import VAEMRS
from mrsuite.models.wand import WAND

__all__ = ["Model", "TorchModel", "MLP", "WAND", "VAEMRS", "QMRS", "OOV", "MRSNet", "load",
           "resample", "zoo"]


#**********#
#   load   #
#**********#
def load(name: Any, revision: Optional[str] = None, **kwargs) -> Model:
    """
    A model from the Hub or a folder, its class picked from its config.

    Every checkpoint a Model saves records its class ('model' in config.json), so a repo
    like 'MRSuite/wand-ismrm2016' or a checkpoint folder loads by name alone; the model's
    own acquisition check then refuses data it was not trained for.

    Args:
        name: A Hub repo id or a local folder, as from_pretrained takes it.
        revision (Optional[str]): The Hub revision to pin.
        **kwargs: Passed to the class' from_pretrained.

    Returns:
        Model: The checkpoint, loaded by its own class.

    Raises:
        ValueError: If the config names no MRSuite model class.
    """
    if os.path.isdir(name):
        path = os.path.join(name, "config.json")
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=str(name), filename="config.json", revision=revision,
                               **{k: kwargs[k] for k in DOWNLOAD if k in kwargs})
    with open(path) as fh:
        spec = json.load(fh).get("model", "")
    module, _, classname = str(spec).rpartition(".")
    if not module.startswith("mrsuite."):
        raise ValueError(f"{name} does not name an MRSuite model in its config "
                         f"(found {spec!r}); load it with its own class' from_pretrained")
    cls = getattr(importlib.import_module(module), classname)
    if not (isinstance(cls, type) and issubclass(cls, Model)):
        raise ValueError(f"{spec} is not an mrsuite Model")
    return cls.from_pretrained(name, revision=revision, **kwargs)


#*********#
#   zoo   #
#*********#
def zoo(org: str = "MRSuite", **kwargs) -> Dict[str, str]:
    """
    The models an organisation keeps on the Hub, with the MRSuite class each one loads as.

    Args:
        org (str): The organisation (or user) on the Hub.
        **kwargs: ``token`` and the other download options of ``load``.

    Returns:
        Dict[str, str]: By repo id, the class its config names, e.g. 'mrsuite.models.wand.WAND';
            a repo whose config names none is left out.
    """
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import RemoteEntryNotFoundError

    found = {}
    for repo in HfApi(token=kwargs.get("token")).list_models(author=org):
        try:
            path = hf_hub_download(repo_id=repo.id, filename="config.json",
                                   **{k: kwargs[k] for k in DOWNLOAD if k in kwargs})
        except RemoteEntryNotFoundError:          # a repo without a config names no class
            continue
        with open(path) as fh:
            spec = str(json.load(fh).get("model", ""))
        if spec.startswith("mrsuite."):
            found[repo.id] = spec
    return dict(sorted(found.items()))

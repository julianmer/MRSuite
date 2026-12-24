####################################################################################################
#                                            pytorch.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-09-27                                                                              #
#                                                                                                  #
# Purpose: The Model interface for PyTorch: a torch module whose forward is the network, saved     #
#          to and loaded from the Hub as safetensors.                                              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import hashlib
from typing import Any, Dict

import torch

from huggingface_hub import PyTorchModelHubMixin

from mrsuite.models.base import HUB, Model


#**************************************************************************************************#
#                                         Class TorchModel                                         #
#**************************************************************************************************#
#                                                                                                  #
# A Model in PyTorch: implement prepare, forward and interpret, as for any torch module.           #
#                                                                                                  #
#**************************************************************************************************#
class TorchModel(Model, torch.nn.Module, PyTorchModelHubMixin, **HUB):
    """A Model in PyTorch: implement prepare, forward and interpret, as for any torch module.

    Prediction runs ``forward`` in eval mode without gradients, on the model's device: in
    float32 on Apple's GPU, which holds no float64, where learning on a Mac leaves it.
    Calling the model on a tensor is plain PyTorch, so training code is unchanged, and
    ``learn`` trains the module itself through Keras' TorchModuleWrapper.
    """

    keras_backend = "torch"

    #*************#
    #   predict   #
    #*************#
    def predict(self, x: Any) -> Any:
        device = next(self.parameters(), torch.empty(0)).device
        mode = self.training
        self.eval()
        try:
            x = torch.as_tensor(x)
            if device.type == "mps" and x.dtype == torch.float64:   # Apple's GPU has none
                x = x.float()
            with torch.no_grad():
                return self(x.to(device))
        finally:
            self.train(mode)

    #**************#
    #   as keras   #
    #**************#
    def as_keras(self, keras: Any) -> Any:
        """This module inside a Keras model, whose training updates the module in place."""
        module = self

        class Wrapped(keras.Model):
            def __init__(self):
                super().__init__()
                self.module = keras.layers.TorchModuleWrapper(module)

            def call(self, x):
                return self.module(x)

        return Wrapped()

    #*****************#
    #   fingerprint   #
    #*****************#
    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for name, tensor in self.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    #*********************#
    #   from pretrained   #
    #*********************#
    @classmethod
    def from_pretrained(cls, name: str, *args, strict: bool = True, **kwargs) -> "TorchModel":
        """As ``Model.from_pretrained``, the weights loaded strictly unless told otherwise:
        the Hub's own default leaves what a checkpoint lacks as the network began."""
        return super().from_pretrained(name, *args, strict=strict, **kwargs)

    #*************#
    #   runtime   #
    #*************#
    def runtime(self) -> Dict[str, Any]:
        return {**super().runtime(), "torch": torch.__version__}

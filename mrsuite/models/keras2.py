####################################################################################################
#                                             keras2.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: TensorFlow with Keras 2 as its tf.keras, for the published networks that are written    #
#          in it or saved by it (Q-MRS, AGNOSTIC's out-of-voxel networks).                         #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import os
from typing import Any


#****************#
#   tensorflow   #
#****************#
def tensorflow() -> Any:
    """TensorFlow with Keras 2 as its ``tf.keras``. Networks written for Keras 2 apply
    TensorFlow functions to Keras' symbolic tensors, which Keras 3 refuses, in their code
    and in the models they saved. Keras 2 lives on as tf_keras, and TensorFlow takes it
    when TF_USE_LEGACY_KERAS says so as TensorFlow is first imported."""
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    try:
        import tensorflow as tf
        import tf_keras  # noqa: F401
    except ImportError as err:
        raise ImportError("this model runs in TensorFlow with Keras 2: "
                          "pip install tensorflow tf_keras") from err
    if not tf.keras.Model.__module__.startswith("tf_keras."):
        raise RuntimeError("this model needs Keras 2 as tf.keras, and this process took "
                           "Keras 3: start it with TF_USE_LEGACY_KERAS=1")
    return tf

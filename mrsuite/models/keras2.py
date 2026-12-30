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
import functools
import os
import subprocess
import sys
from typing import Any

# whether TensorFlow finds a GPU in a process of its own, as the process' exit code
ALONE = "import tensorflow as tf; raise SystemExit(not tf.config.list_physical_devices('GPU'))"


#****************#
#   tensorflow   #
#****************#
@functools.cache
def tensorflow() -> Any:
    """TensorFlow with Keras 2 as its ``tf.keras``, on the devices it has on its own.

    Networks written for Keras 2 apply TensorFlow functions to Keras' symbolic tensors,
    which Keras 3 refuses, in their code and in the models they saved. Keras 2 lives on
    as tf_keras, and TensorFlow takes it when TF_USE_LEGACY_KERAS says so as TensorFlow
    is first imported.

    Beside PyTorch with CUDA, TensorFlow finds PyTorch's CUDA libraries in the process
    and takes the GPU with them; without CUDA's compiler, which only its own GPU install
    brings, Keras then fails to train on it. So a GPU that TensorFlow does not find in a
    process of its own is hidden from it, and it runs on the CPU as it would there. A GPU
    it does find there it takes memory of as it needs it, not all of it at once: the
    models of other frameworks share the process."""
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
    try:
        if tf.config.list_physical_devices("GPU") \
                and subprocess.run([sys.executable, "-c", ALONE], capture_output=True).returncode:
            tf.config.set_visible_devices([], "GPU")
        for gpu in tf.config.get_visible_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:           # TensorFlow has run in this process: its devices are settled
        pass
    return tf

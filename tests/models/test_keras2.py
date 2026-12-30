####################################################################################################
#                                          test_keras2.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: TensorFlow as MRSuite's models get it: Keras 2 as its tf.keras, and the GPUs it has     #
#          on its own, so a Keras model trains beside PyTorch wherever TensorFlow alone would.     #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import importlib.util
import subprocess
import sys

import numpy as np
import pytest

from mrsuite.models.keras2 import tensorflow

# not imported here: TensorFlow takes its Keras as it is first imported, and the function says which
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("tensorflow") is None or importlib.util.find_spec("tf_keras") is None,
    reason="TensorFlow and tf_keras not installed")


#*************#
#   devices   #
#*************#
def test_tensorflow_has_the_gpus_it_has_on_its_own_and_trains_on_what_it_has():
    """In this process PyTorch is imported first, as in any that uses MRSuite's models;
    TensorFlow then sees as many GPUs as in a process of its own, and a Keras 2 model with
    Keras' defaults (Adam, whose step Keras compiles for the device) trains a step."""
    import torch  # noqa: F401 - what MRSuite's models bring into the process

    tf = tensorflow()

    alone = subprocess.run(
        [sys.executable, "-c",
         "import tensorflow as tf; print(len(tf.config.list_physical_devices('GPU')))"],
        capture_output=True, text=True)
    assert len(tf.config.get_visible_devices("GPU")) == int(alone.stdout.split()[-1])
    assert tf.keras.Model.__module__.startswith("tf_keras.")
    model = tf.keras.Sequential([tf.keras.layers.Dense(2, activation="gelu", input_shape=(3,))])
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(np.ones((4, 3)), np.ones((4, 2)), verbose=0)
    assert np.isfinite(history.history["loss"][0])

Troubleshooting
===============

Python cannot import Axonella
-----------------------------

Check that pip and your program use the same interpreter.

.. code-block:: console

   $ python -m pip show axonella
   $ python -c "import sys; print(sys.executable)"

From the repository root, run ``python -m pip install -e .``. For a
Jupyter kernel use ``%pip install -e .`` in a cell from the repository
root, then restart the kernel. Avoid naming a local script ``axonella.py``.

Download or checksum errors
---------------------------

Use ``PairScaleNetSmall.weight_info()["url"]`` or the Large equivalent to
identify the requested file. Check that the URL returns the intended
checkpoint and that the machine can reach GitHub. If a cached file fails
verification, inspect the exact path in the error, remove only that damaged
copy and request it again. Keep verification enabled.

To work offline, transfer a verified local file and its settings. The
:doc:`weights` page shows the matching filenames and examples.

Classifier shape mismatch
-------------------------

A Small checkpoint uses 512 input features at the head and Large uses 768.
Check the selected variant first. Axonella loads the original state
dictionary strictly, then replaces the head if a different output width is
requested. For a local model, ``settings.json`` must describe the saved
model before the replacement.

Missing labels or unexpected predictions
----------------------------------------

If ``model.classes`` is ``None``, the classifier may have been replaced,
randomly initialised or loaded without settings. Use the original index
mapping for that classifier. Verify image scaling, colour order and
normalisation, then call ``model.eval()`` before prediction.

A single tensor with shape ``[3, 224, 224]`` needs a batch dimension.
Use ``image.unsqueeze(0)`` and put the batch and the model on the same device.

GPU memory limits
-----------------

Reduce the batch size, use inference mode for prediction or select Small.
If you freeze the backbone, create an optimiser over the trainable parameters
only. Rebuild the optimiser after unfreezing.

Reporting an issue
------------------

Include your Python, Axonella and PyTorch versions, device, model variant,
input shape, error message and a minimal example using a synthetic tensor.
Keep credentials and identifiable medical images out of
`public reports <https://github.com/CrispenGari/axonella/issues>`_.

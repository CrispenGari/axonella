API reference
=============

.. py:module:: axonella.vision

The public vision namespace exports three classes. Importing them does not
download checkpoints. The ``axonella.nlp`` namespace is reserved for future
models.

.. code-block:: python

   from axonella.vision import PairScaleBlock, PairScaleNetLarge, PairScaleNetSmall

Classifiers
-----------

.. py:class:: PairScaleNetSmall(num_classes=None, *, weight=None, weights=None, dropout=None, freeze_backbone=False, cache_dir=None, progress=True, settings=None, output_dim=None)

   Eight PairScaleBlocks, 512 pooled features and dropout of 0.20 by default.

.. py:class:: PairScaleNetLarge(num_classes=None, *, weight=None, weights=None, dropout=None, freeze_backbone=False, cache_dir=None, progress=True, settings=None, output_dim=None)

   Eleven PairScaleBlocks, 768 pooled features and dropout of 0.30 by default.

Both are PyTorch modules. The input tensor has shape ``[B, 3, 224, 224]``.
Calling ``model(x)`` returns logits of shape ``[B, num_classes]``.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Argument
     - Meaning
   * - ``num_classes``
     - Positive integer. With no override, infer the width from the checkpoint or settings, otherwise use 233.
   * - ``weight``
     - ``None``, ``"default"``, ``"atlas_broad_v1"`` or a local state dictionary path.
   * - ``weights``
     - Alias for ``weight``. Specify only one of the two.
   * - ``output_dim``
     - Alias for ``num_classes``. Specify only one of the two.
   * - ``dropout``
     - Override the variant's dropout probability.
   * - ``freeze_backbone``
     - Freeze feature parameters and BatchNorm running statistics.
   * - ``cache_dir``
     - Override the Torch Hub cache folder for named downloads.
   * - ``progress``
     - Show download progress when true.
   * - ``settings``
     - JSON metadata for a local model. Named weights already supply their metadata.

Shared methods
--------------

The signatures below apply to both variants.

.. py:classmethod:: PairScaleNetSmall.available_weights()

   Return a tuple of registered checkpoint names. In version 0.1.0 it contains
   ``"atlas_broad_v1"``.

.. py:classmethod:: PairScaleNetSmall.weight_info(weight="default")

   Return the registered metadata, labels, download URL and SHA-256 digest
   as a fresh dictionary. This does not load a state dictionary.

.. py:method:: PairScaleNetSmall.preprocess(image)

   Convert a Pillow image or file path to a float CPU tensor of shape
   ``[3, 224, 224]``. See :doc:`usage` for the two preprocessing modes.

.. py:method:: PairScaleNetSmall.forward_features(x)

   Return a pooled tensor of shape ``[B, 512]`` for Small or ``[B, 768]``
   for Large. The classifier and dropout are skipped.

.. py:method:: PairScaleNetSmall.reset_classifier(num_classes)

   Replace the linear layer, preserve its device and dtype, clear the class
   labels and return the model. This also works when the new width equals
   the current width.

.. py:method:: PairScaleNetSmall.freeze_backbone()

   Disable gradients for the feature extractor and keep it in evaluation
   mode even after ``model.train()``. Return the model.

.. py:method:: PairScaleNetSmall.unfreeze_backbone()

   Re-enable feature gradients and synchronise the backbone with the parent
   module's mode. Return the model.

Model attributes
----------------

- ``model.classes`` contains a tuple in output order when class metadata is
  present. It becomes ``None`` after the head is reset.
- ``model.num_classes`` and ``model.feature_dim`` give the output and embedding widths.
- ``model.mean``, ``model.std``, ``model.input_size`` and ``model.resize`` describe preprocessing.
- ``model.weight_name`` is the resolved registry name, local path or ``None``.
- ``model.backbone_frozen`` reports whether the feature extractor is frozen.

PairScaleBlock
--------------

.. py:class:: PairScaleBlock(channels)

   A residual block with a channel gate over two depthwise responses.
   Input and output have identical shape ``[B, channels, H, W]``.

.. code-block:: python

   import torch
   from axonella.vision import PairScaleBlock

   block = PairScaleBlock(32).eval()
   x = torch.rand(2, 32, 28, 28)
   with torch.inference_mode():
       assert block(x).shape == x.shape

See :doc:`architecture` for the gate and fusion equations.

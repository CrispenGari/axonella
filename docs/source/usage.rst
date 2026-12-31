Inference and features
======================

Predict the top five labels
---------------------------

Supply an ordinary display-ready image such as a PNG or JPEG. The first
named request downloads the selected checkpoint. Later requests reuse its
verified cache.

.. code-block:: python

   import torch
   from axonella.vision import PairScaleNetSmall

   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   model = PairScaleNetSmall(weight="default").to(device).eval()
   batch = model.preprocess("image.png").unsqueeze(0).to(device)

   with torch.inference_mode():
       logits = model(batch)
       scores, indices = logits.softmax(dim=1)[0].topk(5)

   for index, score in zip(indices.tolist(), scores.tolist()):
       print(f"{model.classes[index]:45s} {score:.2%}")

The output is a tensor of raw logits with shape ``[1, 233]``.
``model.classes`` stores the checkpoint's label order. A score indicates the
relative preference of this classifier among its labels. A clinical probability
would require a separate calibration and validation study.

Prepare inputs
--------------

``preprocess`` accepts an image path or a Pillow image and returns a CPU
tensor of shape ``[3, 224, 224]``. Named medical weights use EXIF orientation,
RGB conversion, Lanczos resizing with aspect ratio preserved, black padding,
scaling to 0–1 and :doc:`Atlas channel normalisation <training>`.

A random model or a local checkpoint without settings uses bilinear resizing
and 0–1 scaling. When comparing initialisations, use one consistent transform
for both runs. Do not normalise the output of ``preprocess`` a second time.

.. note::

   Convert DICOM files and volumetric data to display-ready images with a
   suitable modality-specific pipeline. Axonella's image helper reads Pillow
   images and does not select slices or perform CT windowing.

Extract image features
----------------------

The embedding comes from global average pooling before dropout. It contains
512 features for Small and 768 for Large.

.. code-block:: python

   import torch
   from axonella.vision import PairScaleNetLarge

   model = PairScaleNetLarge(weight="default").eval()
   images = ["a.png", "b.png"]
   batch = torch.stack([model.preprocess(image) for image in images])

   with torch.inference_mode():
       features = model.forward_features(batch)
   print(features.shape)  # torch.Size([2, 768])

For a large dataset, preprocess images in a loader and save the embeddings
one batch at a time. Keep the model version, checkpoint name and image
identifiers alongside the feature matrix.

Use a new output size
---------------------

.. code-block:: python

   from axonella.vision import PairScaleNetLarge, PairScaleNetSmall

   scratch = PairScaleNetSmall(weight=None, num_classes=3)
   transfer = PairScaleNetLarge(weight="default", num_classes=3)

The new head is randomly initialised. Its labels must come from the target
dataset. See :doc:`transfer` for a controlled comparison and the training loop.

Axonella
========

.. rst-class:: metadata

   Version |release|  ·  Python 3.10+  ·  PyTorch 2.6+  ·  MIT

.. rst-class:: intro

   Axonella brings PairScaleNet to PyTorch. Classify medical images across
   233 labels, extract image features or fine-tune a Small or Large model
   on your own classes.

.. container:: quicklinks

   :doc:`Install Axonella <installation>`
   Set up Python and run a first test.

   :doc:`Classify an image <usage>`
   Load weights and read the top predictions.

   :doc:`Fine-tune a model <transfer>`
   Replace the head and save a new classifier.

Your first forward pass
-----------------------

Start with a randomly initialised Small model. This example runs on the CPU
without a checkpoint or an image file.

.. code-block:: python

   import torch
   from axonella.vision import PairScaleNetSmall

   model = PairScaleNetSmall(weight=None, num_classes=11).eval()
   with torch.inference_mode():
       logits = model(torch.zeros(1, 3, 224, 224))
   print(logits.shape)  # torch.Size([1, 11])

Use ``weight="default"`` to start from the Medical Atlas weights. Omit
``num_classes`` to retain the original 233-class classifier.

Choose a model
--------------

.. list-table::
   :header-rows: 1
   :widths: 24 24 26 26

   * - Variant
     - Parameters
     - Features
     - Checkpoint
   * - **Small**
     - 546,809
     - 512
     - 2.21 MiB
   * - **Large**
     - 1,975,761
     - 768
     - 7.73 MiB

Small has the lower memory footprint. Large produces a wider feature vector.
Compare the :doc:`architectures <architecture>` and :doc:`training results <training>`
before choosing a starting point.

Research and source
-------------------

The medical weights were trained on the `PairScaleNet Medical Atlas
<https://www.kaggle.com/datasets/crispen5gar/pairscalenet-medical-atlas/data>`_.
Use them for research and validate them on independent data for your task.
The class scores are not clinical diagnoses.

`Source code <https://github.com/CrispenGari/axonella>`_ ·
`Research repository <https://github.com/CrispenGari/PairScaleNet>`_ ·
:doc:`API reference <api>` · :doc:`Attribution <github/license>`

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Getting started

   installation
   usage
   weights

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: PairScaleNet

   architecture
   training
   transfer

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Reference

   api
   troubleshooting

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Project

   github/contribution
   github/license

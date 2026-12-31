Training and results
====================

Both variants trained from scratch on the **v1 broad** split of the
`PairScaleNet Medical Atlas
<https://www.kaggle.com/datasets/crispen5gar/pairscalenet-medical-atlas/data>`_.
The 233 labels span anatomical views, tissue types and findings. The split
contains 90,433 training, 45,189 validation and 27,131 test images.

This page reports the `saved training run
<https://github.com/CrispenGari/axonella/tree/main/weights/PairScaleNet_medical_results/v1_broad_seed42>`_.
Use the `pretraining notebook
<https://github.com/CrispenGari/axonella/blob/main/weights/PairScaleNet.ipynb>`_
to inspect the implementation.

Protocol
--------

We trained each model for 30 epochs with seed 42, batches of 32, CUDA
mixed precision and PyTorch's default AdamW settings. We saved the state
dictionary whenever validation loss fell below the previous minimum.

For each class :math:`i`, the training counts :math:`n_i` determine the
cross-entropy weight. Here :math:`N` is the training set size and
:math:`K=233`.

.. math::

   w_i = \left(\frac{N}{K\,n_i}\right)^{0.5}

The square root moderates the contribution of classes with few images.
Class counts vary from one to 1,000 in the training set. The reported accuracy
therefore gives more influence to common labels.

RGB preparation
---------------

Each channel was scaled to the interval from 0 to 1 before normalisation.
The training transform used small affine changes and brightness and
contrast jitter. Validation and test images used fixed preprocessing.

.. list-table::
   :header-rows: 1

   * - Channel
     - Mean
     - Standard deviation
   * - Red
     - 0.475377
     - 0.334134
   * - Green
     - 0.401577
     - 0.303497
   * - Blue
     - 0.455680
     - 0.317542

Use ``PairScaleNetSmall.weight_info()`` for the full-precision values.
Both variants share the same image statistics and output order.

Selected checkpoints
--------------------

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Metric
     - Small
     - Large
   * - Best epoch
     - 17
     - 11
   * - Validation loss
     - 1.1591
     - 1.1645
   * - Training accuracy
     - 70.77%
     - 70.14%
   * - Validation accuracy
     - 68.73%
     - 68.50%
   * - Test accuracy
     - **69.22%**
     - **68.77%**

Small classified 18,781 test images correctly and Large classified 18,658.
This difference of 123 images is from one seed. Repeated runs would help
measure how much the ordering varies.

.. figure:: images/learning_curves.png
   :alt: Training and validation loss and accuracy across 30 epochs for the Small and Large models.
   :width: 100%

   The selected checkpoint for each model minimises validation loss.

Compute and memory
------------------

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Metric
     - Small
     - Large
   * - MMACs
     - 56.78
     - 205.28
   * - GFLOPs
     - 0.114
     - 0.411
   * - File size
     - 2.21 MiB
     - 7.73 MiB
   * - Peak GPU memory
     - 295.1 MiB
     - 558.1 MiB
   * - Latency
     - 19.63 ms
     - 8.23 ms

Each multiply–accumulate counts as two floating-point operations. Latency
is the median of 50 single-image, on-device passes after 10 warm-ups on an
NVIDIA RTX 3000 Ada Generation Laptop GPU. Small required fewer operations,
while Large had lower measured latency on this machine. Measure again on the
hardware you intend to use.

Separate chest X-ray evaluation
-------------------------------

The notebook also grouped five output logits into normal and pneumonia
scores with ``logsumexp`` and evaluated 7,927 images from
`External II <https://www.kaggle.com/datasets/maestroalert/pneumonia>`_.
Small recorded 96.37% and Large 95.91%. This two-label evaluation excludes
the other 228 logits and cannot be compared directly with the 233-class test.

Research limits
---------------

Use the supplied training settings and label order when reproducing results.
The preparation manifest and run records agree on per-class counts, but the
training identifier differs from the available manifest checksum. File
identity across copies of the dataset remains unconfirmed. Evaluate transfer
on sufficiently independent data and document the provenance of each split.

See :doc:`github/license` for data credit and source terms.

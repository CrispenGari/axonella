Model architecture
==================

PairScaleNet starts with an RGB image of size 224 × 224. A stride-two stem
reduces the spatial dimensions to 112 × 112. Each stage then downsamples
with a depthwise convolution, changes channel width with a pointwise
convolution and applies one or more PairScaleBlocks.

.. list-table::
   :header-rows: 1
   :widths: 23 23 27 27

   * - Layer
     - Resolution
     - Small
     - Large
   * - Stem
     - 112 × 112
     - 16 channels
     - 24 channels
   * - Stage 1
     - 56 × 56
     - 16 channels, 1 block
     - 32 channels, 1 block
   * - Stage 2
     - 28 × 28
     - 32 channels, 2 blocks
     - 56 channels, 2 blocks
   * - Stage 3
     - 14 × 14
     - 64 channels, 3 blocks
     - 112 channels, 5 blocks
   * - Stage 4
     - 7 × 7
     - 128 channels, 2 blocks
     - 224 channels, 3 blocks
   * - Projection
     - 7 × 7
     - 512 channels
     - 768 channels

PairScaleNet-Small
------------------

Eight blocks feed a 512-dimensional pooled representation. The medical
classifier applies dropout at 0.20 and maps 512 inputs to 233 logits. Each
additional class requires 513 parameters, including its bias.

.. figure:: images/PairScaleNet-Small-233.png
   :alt: PairScaleNet-Small from the 16-channel stem through eight blocks to the 233-class head.
   :width: 100%

   Small uses 546,809 parameters with its original medical classifier.

PairScaleNet-Large
------------------

Large adds three blocks across the last two stages. Global average pooling
returns 768 features. Dropout at 0.30 precedes the classifier. Each
additional class requires 769 parameters.

.. figure:: images/PairScaleNet-Large-233.png
   :alt: PairScaleNet-Large from the 24-channel stem through eleven blocks to the 233-class head.
   :width: 100%

   Large uses 1,975,761 parameters with its original medical classifier.

PairScaleBlock
--------------

The block applies two successive depthwise 3 × 3 convolutions with batch
normalisation and SiLU. The first produces local features :math:`L` and the
second produces context features :math:`C` with a 5 × 5 effective receptive
field inside the block.

.. math::

   g = \sigma\left(\mathrm{Conv}_{1 \times 1}
      \left(\mathrm{GAP}(|C - L|)\right)\right)

The gate supplies one scalar for each channel, shared across spatial
locations. Fusion retains the sign of the difference.

.. math::

   F = L + g \odot (C - L)

A gate close to zero favours the local response. A gate close to one favours
the context response. The mixer expands the channel count threefold and
projects back to the input width. The original input is added unchanged.

.. math::

   Y = X + \mathrm{Mix}(F)

.. figure:: images/PairScaleBlock.png
   :alt: A channel gate controls fusion of local and context responses, followed by channel mixing and a residual sum.
   :width: 100%

   The diagram calls the fused tensor Z. It corresponds to F in the equations.

The `vector figures <https://github.com/CrispenGari/axonella/tree/main/weights/architecture>`_
are available for print. See :doc:`api` for an example of using this block
on its own.

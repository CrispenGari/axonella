Licence and credit
==================

Software
--------

Axonella is developed by **Tinashe Crispen Garidzira**. The Python code is
distributed under the `MIT licence
<https://github.com/CrispenGari/axonella/blob/main/LICENSE>`_. Retain the
copyright and permission notice when distributing copies or substantial
portions of the software.

Medical images and weights
--------------------------

When publishing work that uses the medical weights, identify the software
version, model variant, checkpoint name and data sources. Check each source's
attribution and reuse conditions before redistributing data or models.

- `Axonella package and example code <https://github.com/CrispenGari/axonella>`_
- `PairScaleNet research repository <https://github.com/CrispenGari/PairScaleNet>`_
- `PairScaleNet Medical Atlas on Kaggle <https://www.kaggle.com/datasets/crispen5gar/pairscalenet-medical-atlas/data>`_
- `Dataset preparation notebook <https://github.com/CrispenGari/PairScaleNet/blob/main/datasets/PairScaleNet_Medical_Atlas.ipynb>`_
- `Original dataset authors and credits <https://github.com/CrispenGari/PairScaleNet/blob/main/datasets/MedicalAtlas/datasets/v1/ACKNOWLEDGEMENTS.md>`_
- `Collection-specific terms <https://github.com/CrispenGari/PairScaleNet/blob/main/datasets/MedicalAtlas/datasets/v1/sources.csv>`_

For the transfer example, also cite `MedMNIST v2
<https://doi.org/10.1038/s41597-022-01721-8>`_, the `MedMNIST+ release
<https://doi.org/10.5281/zenodo.10519652>`_, `LiTS
<https://doi.org/10.1016/j.media.2022.102680>`_ and the `organ annotations
<https://doi.org/10.1109/TMI.2019.2894854>`_. The OrganSMNIST images
are licensed under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_.

Example methods statement
-------------------------

For a study that used these settings, the methods section could read as follows.

   We initialised PairScaleNet-Small with the Atlas v1 broad checkpoint
   trained using seed 42 and loaded it through Axonella 0.1.0. We replaced
   its 233-class output layer with an 11-class classifier and fine-tuned
   all layers.

Adapt the statement to the experiment you actually ran. Include the target
split protocol and all downstream seeds. These checkpoints support research
and require independent validation for any clinical application.

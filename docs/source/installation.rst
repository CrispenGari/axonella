Installation
============

Use Python 3.10 or later. The package has two runtime dependencies,
**PyTorch 2.6+** and **Pillow 10+**. The code below uses Python 3.12.
For GPU training, select a build for your hardware using the
`PyTorch installer <https://pytorch.org/get-started/locally/>`_ first.

Create a virtual environment
----------------------------

On Windows, use PowerShell.

.. code-block:: powershell

   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1

On Linux or macOS, use a terminal.

.. code-block:: bash

   python3.12 -m venv .venv
   source .venv/bin/activate

Install the package
-------------------

For a published release, install from PyPI.

.. code-block:: console

   $ python -m pip install axonella

To use the source tree before the first release, or to modify the package,
install from the GitHub checkout.

.. code-block:: console

   $ git clone https://github.com/CrispenGari/axonella.git
   $ cd axonella
   $ python -m pip install -e .

Use ``python -m pip install -e ".[examples]"`` from the checkout for JupyterLab
and plotting tools. For a published distribution, the equivalent is
``python -m pip install "axonella[examples]"``. The separate development
extra is described in :doc:`github/contribution`.

Verify your environment
-----------------------

.. code-block:: python

   import axonella
   import torch
   from axonella.vision import PairScaleNetLarge, PairScaleNetSmall

   print(axonella.__version__, torch.__version__)
   print("CUDA available", torch.cuda.is_available())
   for cls in (PairScaleNetSmall, PairScaleNetLarge):
       print(cls.__name__, cls.available_weights())

Expect both classes to list ``atlas_broad_v1``. This metadata check works
offline. A CPU-only environment can run both variants.

Which requirements file?
------------------------

- ``requirements.txt`` installs the two runtime libraries. To install Axonella
  itself from a checkout, use ``python -m pip install .``.
- ``docs/requirements.txt`` installs Sphinx and the Read the Docs theme. The
  documentation build does not need PyTorch or access to a GPU.

Continue to :doc:`usage` to use a pretrained classifier.

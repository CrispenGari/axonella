Medical weights
===============

Each variant has a single named checkpoint, ``atlas_broad_v1``. It comes
from the 233-class Medical Atlas run with seed 42. In Axonella 0.1.0,
``"default"`` resolves to that name. Use the explicit name and record the
digest when you need to reproduce an experiment.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Argument
     - Initialisation
   * - ``weight=None``
     - Random model. No network access.
   * - ``weight="default"``
     - The default verified checkpoint for the selected variant.
   * - ``weight="atlas_broad_v1"``
     - The v1 broad medical checkpoint.
   * - ``weight=path``
     - A local state dictionary. Pass ``settings=...`` for its label order and transforms.

The binary pneumonia study used separate models. Its weights are outside the
download registry.

Check metadata before downloading
---------------------------------

.. code-block:: python

   from axonella.vision import PairScaleNetSmall

   info = PairScaleNetSmall.weight_info("atlas_broad_v1")
   print(info["url"])
   print(info["sha256"])
   print(info["output_dim"], info["seed"])  # 233 42
   print(info["classes"][:3])

The wheel stores the `weight registry
<https://github.com/CrispenGari/axonella/blob/main/axonella/static/weights.json>`_.
Each entry identifies a file under the
`PairScaleNet research repository
<https://github.com/CrispenGari/PairScaleNet/tree/main/weights/PairScaleNet_medical_results/v1_broad_seed42>`_.
Only the selected model downloads when requested.

Choose a cache location
-----------------------

.. code-block:: python

   from pathlib import Path
   import torch
   from axonella.vision import PairScaleNetLarge

   print(Path(torch.hub.get_dir()) / "checkpoints" / "axonella")
   model = PairScaleNetLarge(
       weight="atlas_broad_v1", cache_dir="./checkpoints", progress=False
   )

Cached files use the full SHA-256 digest as the filename followed by ``.pt``.
Named loads check that digest before reading the checkpoint. A later session
can reuse the same verified file offline by specifying the same cache folder.

Load your own copy
------------------

After cloning Axonella, run this example from the repository root. When
copying files to another machine, transfer the matching settings file too.

.. code-block:: python

   from pathlib import Path
   from axonella.vision import PairScaleNetSmall

   run = Path("weights/PairScaleNet_medical_results/v1_broad_seed42")
   model = PairScaleNetSmall(
       weight=run / "pairscalenet_small_seed42.pt",
       settings=run / "settings.json",
   ).eval()
   print(len(model.classes))  # 233

Use ``PairScaleNetLarge`` with ``pairscalenet_large_seed42.pt`` for Large.
Axonella loads state dictionaries on the CPU with ``weights_only=True``.
Choose trusted local files. For manual downloads, verify the exact file
digest against the model registry.

.. code-block:: python

   import hashlib
   from pathlib import Path
   from axonella.vision import PairScaleNetSmall

   path = Path("weights/PairScaleNet_medical_results/v1_broad_seed42")
   file = path / "pairscalenet_small_seed42.pt"
   actual = hashlib.sha256(file.read_bytes()).hexdigest()
   if actual != PairScaleNetSmall.weight_info()["sha256"]:
       raise ValueError("This file differs from the registered checkpoint.")

See :doc:`troubleshooting` for download errors and :doc:`transfer` to save
weights with a different label map.

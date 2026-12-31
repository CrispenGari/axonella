Transfer learning
=================

Start from a verified Atlas checkpoint and replace its classifier. For a
controlled comparison, run the same pipeline again with random features.
The `OrganSMNIST notebook
<https://github.com/CrispenGari/axonella/blob/main/examples/PairScaleNet_Transfer_Learning.ipynb>`_
compares both initialisations for Small and Large on 11 CT organ labels.

Choose what to train
--------------------

.. code-block:: python

   from axonella.vision import PairScaleNetSmall

   # Fine-tune every layer.
   model = PairScaleNetSmall(weight="default", num_classes=11)

   # Alternatively, train only the new classifier.
   probe = PairScaleNetSmall(
       weight="default", num_classes=11, freeze_backbone=True
   )

Changing the output width creates a new trainable classifier. If the new
dataset also has 233 classes with different label meanings, explicitly call
``model.reset_classifier(233)``. Create the optimiser after replacing the
classifier.

Train one epoch
---------------

The following example builds on ``model`` above. Each loader batch should
contain normalised float images of shape ``[B, 3, 224, 224]`` and integer
class indices of shape ``[B]``. Use the same label order for every split.

.. code-block:: python

   import torch

   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   model = model.to(device)
   criterion = torch.nn.CrossEntropyLoss()
   optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

   def train_epoch(loader):
       model.train()
       total, count = 0.0, 0
       for images, labels in loader:
           images = images.to(device)
           labels = labels.to(device, dtype=torch.long)
           optimizer.zero_grad(set_to_none=True)
           loss = criterion(model(images), labels)
           loss.backward()
           optimizer.step()
           total += loss.detach().item() * len(labels)
           count += len(labels)
       return total / count

Feed the raw logits to cross-entropy. For a single-output binary model,
use ``num_classes=1`` with ``BCEWithLogitsLoss`` and floating targets shaped
``[B, 1]``. Apply sigmoid only when interpreting the output.

To move from a frozen feature extractor to full fine-tuning, unfreeze and
rebuild the optimiser so it includes the newly trainable parameters.

.. code-block:: python

   probe.unfreeze_backbone()
   optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-5)

Save and reload the target model
--------------------------------

The original label names are cleared when the head changes. Save the target
labels in output-index order beside the weights. This example assumes the
target loader used the medical model's padding and normalisation. Replace the
sample class names with the names from your training dataset.

.. code-block:: python

   import json
   from pathlib import Path
   import torch
   from axonella.vision import PairScaleNetSmall

   classes = [f"organ_{i}" for i in range(11)]
   settings = {
       "classes": classes,
       "output_dim": model.num_classes,
       "input_size": model.input_size,
       "mean": list(model.mean),
       "std": list(model.std),
       "resize": model.resize,
   }
   torch.save(model.state_dict(), "organs.pt")
   Path("organs.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

   restored = PairScaleNetSmall(
       weight="organs.pt", settings="organs.json"
   ).eval()
   assert restored.classes == tuple(classes)

When the dataset is an ImageFolder, use ``train_dataset.classes`` for the
actual labels. For a one-logit binary classifier store both names in negative,
positive order. To resume optimisation, keep the optimiser and scheduler
states separately.

Compare starting weights fairly
-------------------------------

Set the random seed immediately before replacing the head in both conditions.
The example below keeps the architecture and head initialisation constant.

.. code-block:: python

   import torch
   from axonella.vision import PairScaleNetSmall

   def make_model(weight, seed=42):
       torch.manual_seed(seed)
       network = PairScaleNetSmall(weight=weight)
       torch.manual_seed(seed)
       return network.reset_classifier(11)

   medical = make_model("default")
   scratch = make_model(None)
   torch.testing.assert_close(
       medical.classifier[1].weight, scratch.classifier[1].weight
   )

Use the same preprocessing for the two data loaders. The models' built-in
preprocessing defaults differ. Match the batch order, optimiser, training
budget and checkpoint rule. Choose checkpoints using validation data before
evaluating the test split. Report the paired accuracy difference per
architecture. Keep all images from a patient in the same split when patient
identifiers are available.

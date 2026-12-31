# Axonella

[![Version](https://img.shields.io/badge/version-0.1.0-146350)](https://github.com/CrispenGari/axonella/blob/main/CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.10%2B-245887)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-146350)](https://github.com/CrispenGari/axonella/blob/main/LICENSE)

Axonella provides PyTorch models for image classification, feature extraction and transfer learning. Version 0.1.0 includes **PairScaleNet-Small** and **PairScaleNet-Large** with optional pretrained weights for 233 medical image classes.

[Documentation](https://axonella.readthedocs.io/en/latest/) · [GitHub](https://github.com/CrispenGari/axonella) · [Weight training and evaluation](https://github.com/CrispenGari/PairScaleNet/tree/main/weights) · [Transfer-learning notebook](https://github.com/CrispenGari/axonella/blob/main/examples/PairScaleNet_Transfer_Learning.ipynb) · [Issues](https://github.com/CrispenGari/axonella/issues)

## Install

Use Python 3.10 or newer. For GPU support, install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) first. Axonella requires PyTorch 2.6 or newer and Pillow 10 or newer.

```bash
python -m pip install axonella
```

For the notebook tools, use `python -m pip install "axonella[examples]"`. To work from a checkout, run `python -m pip install -e ".[examples]"` in the Axonella repository root.

## Choose your starting point

```python
from axonella.vision import PairScaleNetLarge, PairScaleNetSmall

# Load the original 233-class medical classifier.
small = PairScaleNetSmall(weight="default")

# Keep the medical features and initialise a new 11-class head.
large = PairScaleNetLarge(weight="default", num_classes=11)

# Train an 11-class model from scratch, entirely offline.
baseline = PairScaleNetLarge(weight=None, num_classes=11)
```

`weight=None` is the default. Importing Axonella and creating random models require no network access. Both classes accept `weight="default"` or the explicit name `weight="atlas_broad_v1"`. Only the two **v1 broad, seed-42** medical checkpoints are registered. The research repository’s binary classifiers are separate.

| Model | Pooled features | Parameters with 233 outputs | MMACs | Weight file | Atlas test accuracy |
|---|---:|---:|---:|---:|---:|
| PairScaleNetSmall | 512 | 546,809 | 56.78 | 2.21 MiB | 69.22% |
| PairScaleNetLarge | 768 | 1,975,761 | 205.28 | 7.73 MiB | 68.77% |

The [training notebook](https://github.com/CrispenGari/PairScaleNet/blob/main/weights/PairScaleNet.ipynb) used 90,433 training images, 45,189 validation images and 27,131 test images from the [PairScaleNet Medical Atlas](https://www.kaggle.com/datasets/crispen5gar/pairscalenet-medical-atlas/data). Each variant trained for 30 epochs using AdamW and class-weighted cross-entropy. The lowest validation loss selected epochs 17 and 11 for Small and Large respectively. These are single-seed top-1 results on the Atlas task.

## Classify one image

Use a local image path or a Pillow image. The model returns raw logits. Use `model.classes` to translate indices into the exact labels used during pretraining.

```python
import torch
from axonella.vision import PairScaleNetSmall

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PairScaleNetSmall(weight="default").to(device).eval()
batch = model.preprocess("image.png").unsqueeze(0).to(device)

with torch.inference_mode():
    logits = model(batch)                        # [1, 233]
    scores, indices = logits.softmax(dim=1)[0].topk(5)

for index, score in zip(indices.tolist(), scores.tolist()):
    print(f"{model.classes[index]:45s} {score:.2%}")
```

The scores express relative model preference within the Atlas label set. They are not calibrated disease probabilities. Atlas classes include anatomy, imaging views, tissue types and findings.

### Input contract

- `forward` expects a floating-point tensor with shape `[batch, 3, 224, 224]`. It returns `[batch, num_classes]`.
- With named weights, `preprocess` applies EXIF orientation, RGB conversion, Lanczos resizing with black padding, scaling to [0, 1] and the stored channel normalisation. It returns a CPU tensor with shape `[3, 224, 224]`.
- For a random model without settings, `preprocess` uses a direct bilinear resize and scales RGB values to [0, 1]. Choose a consistent transform for both arms of a controlled comparison. The [example notebook](https://github.com/CrispenGari/axonella/blob/main/examples/PairScaleNet_Transfer_Learning.ipynb) uses the same Atlas statistics for both.
- Supply display-ready images. Convert DICOM or volumetric data using an appropriate modality-specific pipeline first.

## Extract features

```python
import torch
from axonella.vision import PairScaleNetLarge

model = PairScaleNetLarge(weight="default").eval()
batch = torch.stack([model.preprocess(path) for path in ("a.png", "b.png")])

with torch.inference_mode():
    features = model.forward_features(batch)     # [2, 768]
```

The features come from global average pooling, before dropout and the classifier. Small returns 512 features per image.

## Fine-tune on a different label set

The constructor loads the complete pretrained state dictionary with strict shape checks before replacing the final layer. When the target has the same number of classes but different meanings, call `model.reset_classifier(233)` explicitly. Always set the final head before creating the optimiser.

```python
import torch
from axonella.vision import PairScaleNetSmall

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PairScaleNetSmall(weight="default", num_classes=11).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion = torch.nn.CrossEntropyLoss()

def train_epoch(loader):
    model.train()
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
```

Pass a loader of normalised RGB batches and integer targets from 0 to 10. The new classifier has no inherited label names. Save your own label order and normalisation alongside the weights. For binary classification, use one output with `BCEWithLogitsLoss` and floating targets of matching shape, or use two outputs with `CrossEntropyLoss`.

### Train only the classifier

```python
import torch
from axonella.vision import PairScaleNetLarge

model = PairScaleNetLarge(weight="default", num_classes=3, freeze_backbone=True)
optimizer = torch.optim.AdamW(model.classifier.parameters())

# After training the head, optionally fine-tune the entire network.
model.unfreeze_backbone()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
```

`freeze_backbone()` keeps the feature extractor and its BatchNorm running statistics fixed, including after `model.train()`. Rebuild the optimiser after unfreezing if it originally included only the classifier.

## Inspect, cache and verify weights

```python
from axonella.vision import PairScaleNetSmall

print(PairScaleNetSmall.available_weights())       # ('atlas_broad_v1',)
info = PairScaleNetSmall.weight_info()             # Metadata only, no download
print(info["url"], info["sha256"])
print(info["mean"], info["std"], info["classes"][:3])

model = PairScaleNetSmall(weight="default", cache_dir="./checkpoints", progress=False)
```

The wheel includes the [weight registry](https://github.com/CrispenGari/axonella/blob/main/axonella/static/weights.json). It stores the class order, model-specific URLs and SHA-256 digests. The first named request retrieves the selected file from [GitHub](https://github.com/CrispenGari/PairScaleNet/tree/main/weights/PairScaleNet_medical_results/v1_broad_seed42). Later requests verify and reuse the cached file. The default directory is `<torch.hub.get_dir()>/checkpoints/axonella/`. Each cached file is named by its SHA-256 digest.

If verification fails, inspect the reported cache file and remove only the damaged copy before retrying. Local paths load files you supply directly. Use trusted files and verify their [published digests](https://github.com/CrispenGari/axonella/tree/main/weights#verify-the-files) yourself.

### Use repository weights offline

```python
from pathlib import Path
from axonella.vision import PairScaleNetLarge

run = Path("weights/PairScaleNet_medical_results/v1_broad_seed42")
model = PairScaleNetLarge(
    weight=run / "pairscalenet_large_seed42.pt",
    settings=run / "settings.json",
)
```

`settings` supplies preprocessing and labels for local files. Named weights already include this information. For a custom model, save `torch.save(model.state_dict(), "custom.pt")` and reload it with the same variant and `weight="custom.pt"`. Keep the local task’s transforms, label order and dropout configuration with the checkpoint. A state dictionary alone does not encode them.

## Constructor reference

| Argument | Default | Behaviour |
|---|---|---|
| `weight` | `None` | Random initialisation, `"default"`, `"atlas_broad_v1"` or a local `.pt` / `.pth` path |
| `num_classes` | `None` | Infer from checkpoint or settings, otherwise use 233. A different width creates a fresh output layer. |
| `dropout` | `None` | Use 0.20 for Small or 0.30 for Large |
| `freeze_backbone` | `False` | Set to `True` for classifier-only training |
| `cache_dir` | `None` | Override where named checkpoints are cached |
| `progress` | `True` | Display download progress |
| `settings` | `None` | Local training metadata file for a compatible state dictionary |

`weights` is an alias for `weight`. `output_dim` is an alias for `num_classes`. Use one spelling per argument. An unchanged loaded classifier starts in evaluation mode. Call `model.train()` for optimisation and `model.eval()` for prediction.

## Scope and credit

Axonella currently ships `axonella.vision`. The `axonella.nlp` namespace is reserved for future language models. See the [architecture diagrams](https://github.com/CrispenGari/axonella/tree/main/weights/architecture) and [research repository](https://github.com/CrispenGari/PairScaleNet) for implementation details.

Developed by **Tinashe Crispen Garidzira**. The package code uses the [MIT licence](https://github.com/CrispenGari/axonella/blob/main/LICENSE). Cite PairScaleNet, the [Medical Atlas](https://www.kaggle.com/datasets/crispen5gar/pairscalenet-medical-atlas/data) and the [original dataset authors](https://github.com/CrispenGari/PairScaleNet/blob/main/datasets/MedicalAtlas/datasets/v1/ACKNOWLEDGEMENTS.md) as applicable. Review source-specific terms before reuse or redistribution. These models are for research and have not been clinically validated.

# Training the PairScaleNet medical weights

[Training notebook](PairScaleNet.ipynb) · [Medical Atlas on Kaggle](https://www.kaggle.com/datasets/crispen5gar/pairscalenet-medical-atlas/data) · [Run files](PairScaleNet_medical_results/v1_broad_seed42/) · [Axonella](../PYPI.md)

This directory contains the **two 233-class checkpoints** used by Axonella. Both variants start from random parameters and learn from the `broad` view of PairScaleNet Medical Atlas v1. Each uses seed **42**. The pneumonia benchmark has a different classifier and training protocol.

## Choose a checkpoint

| Variant | Best epoch | Validation loss | Train accuracy | Validation accuracy | Test correct | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| [PairScaleNet-Small](PairScaleNet_medical_results/v1_broad_seed42/pairscalenet_small_seed42.pt) | 17 | 1.1591 | 70.77% | 68.73% | 18,781 / 27,131 | **69.22%** |
| [PairScaleNet-Large](PairScaleNet_medical_results/v1_broad_seed42/pairscalenet_large_seed42.pt) | 11 | 1.1645 | 70.14% | 68.50% | 18,658 / 27,131 | **68.77%** |

The training value comes from the optimisation pass with augmentation. Validation and test accuracy use evaluation mode. Both selected epochs minimise validation loss over 30 epochs. Small’s advantage was **0.45 percentage points** in this run. Separate seeds and downstream evaluations are needed to assess how stable this difference is.

### Use the original classifier offline

Run this example from `weights/` after installing [Axonella](../PYPI.md). Keep `settings.json` beside the state dictionaries to preserve the label order and RGB statistics.

```python
from pathlib import Path

import torch
from axonella.vision import PairScaleNetSmall

run = Path("PairScaleNet_medical_results/v1_broad_seed42")
model = PairScaleNetSmall(
    weight=run / "pairscalenet_small_seed42.pt",
    settings=run / "settings.json",
).eval()

image = model.preprocess("image.png")
with torch.inference_mode():
    logits = model(image.unsqueeze(0))
    top = logits[0].topk(3).indices.tolist()

print([model.classes[i] for i in top])
```

For Large, use `PairScaleNetLarge` with `pairscalenet_large_seed42.pt`. Once the files are hosted on GitHub, `weight="default"` retrieves the matching model and the package supplies its metadata. For a different label set call `model.reset_classifier(num_classes=11)` before creating the optimiser. This discards the original classifier and class names while retaining the backbone.

## Training data

The [dataset creation notebook](../datasets/PairScaleNet_Medical_Atlas.ipynb) describes the original image collections and how the splits were prepared. The [class distribution](PairScaleNet_medical_results/v1_broad_seed42/class_distribution.csv) includes every label.

| Split | Images | Classes | Minimum per class | Maximum per class |
|---|---:|---:|---:|---:|
| Training | 90,433 | 233 | 1 | 1,000 |
| Validation | 45,189 | 233 | 1 | 500 |
| Test | 27,131 | 233 | 1 | 300 |
| **Total** | **162,753** | **233** | | |

The labels mix anatomical structures, views, findings and tissue or cell types. The broad and balanced views overlap. This run uses the broad view alone. With some classes represented by only one image per split, overall accuracy can hide poor class-specific performance.

### Input preparation

The notebook reads prepared 224 × 224 RGB images. For raw images, `model.preprocess` applies EXIF orientation, converts to RGB, preserves aspect ratio with Lanczos resizing and black padding, scales to [0, 1] and normalises each channel. Use the full precision values from [settings.json](PairScaleNet_medical_results/v1_broad_seed42/settings.json) in code.

| Channel | Training mean | Training standard deviation |
|---|---:|---:|
| Red | 0.475377 | 0.334134 |
| Green | 0.401577 | 0.303497 |
| Blue | 0.455680 | 0.317542 |

The training transform uses random affine changes of up to 5 degrees, 2% translation and a scale between 0.95 and 1.05. Brightness and contrast jitter are applied with probability 0.5. Validation and testing use only tensor conversion and normalisation on the prepared images.

### Loss and optimisation

Let $N$ be the number of training images, $K$ the number of classes and $n_i$ the training count of class $i$. The notebook calculates one class weight from training counts alone.

```math
w_i = \left(\frac{N}{K \times n_i}\right)^{\alpha}, \qquad \alpha=0.5
```

`nn.CrossEntropyLoss(weight=class_weights)` applies the weights to the raw logits. The square root moderates the effect of very small classes. Training uses `torch.optim.AdamW(model.parameters())` with its defaults, batch size 32, 30 epochs, seed 42 and CUDA mixed precision. The notebook saves a new state dictionary only when validation loss decreases.

![Training and validation loss and accuracy for both variants over 30 epochs](PairScaleNet_medical_results/v1_broad_seed42/learning_curves.png)

[Epoch history](PairScaleNet_medical_results/v1_broad_seed42/epoch_history.csv) · [Accuracy](PairScaleNet_medical_results/v1_broad_seed42/accuracy.csv) · [Small run log](PairScaleNet_medical_results/v1_broad_seed42/pairscalenet_small_seed42.json) · [Large run log](PairScaleNet_medical_results/v1_broad_seed42/pairscalenet_large_seed42.json)

## Computational requirements

The [efficiency table](PairScaleNet_medical_results/v1_broad_seed42/model_efficiency.csv) records the original run on an NVIDIA RTX 3000 Ada Generation Laptop GPU with PyTorch 2.9.0+cu126, two data workers and mixed-precision training.

| Variant | Parameters | MMACs | GFLOPs | File size | Peak GPU allocation | Training time | Median ms/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 546,809 | 56.78 | 0.114 | 2.21 MiB | 295.1 MiB | 5 h 15 min 36 s | 19.630 |
| Large | 1,975,761 | 205.28 | 0.411 | 7.73 MiB | 558.1 MiB | 5 h 13 min 25 s | 8.232 |

The notebook uses `ptflops` on one 3 × 224 × 224 input and estimates two floating-point operations per multiply–accumulate. Peak memory is the maximum tensor allocation reported by PyTorch. Checkpoint size is the size of the saved state dictionary in MiB.

The latency measurement times one on-device image after 10 warm-up passes and takes the median of 50 synchronised passes. It excludes disk access and preprocessing. The larger network measured faster on this machine despite using more operations. Repeat the timing on the target hardware before choosing a model for deployment.

## Architectures for 233 classes

For figures that stay sharp in print, use the vector PDFs for [Small](architecture/PairScaleNet-Small-233.pdf), [Large](architecture/PairScaleNet-Large-233.pdf) or the [PairScaleBlock](architecture/PairScaleBlock.pdf).

### PairScaleNet-Small

The 16-channel stem leads to stages with 1, 2, 3 and 2 blocks. A final projection and global average pooling give 512 features. Dropout at 0.20 precedes the 512-to-233 linear layer.

![PairScaleNet-Small with eight blocks and a 233-class output](architecture/PairScaleNet-Small-233.png)

### PairScaleNet-Large

The stem has 24 channels. Four stages contain 1, 2, 5 and 3 blocks. Global pooling returns 768 features. Dropout at 0.30 precedes the 768-to-233 linear layer.

![PairScaleNet-Large with eleven blocks and a 233-class output](architecture/PairScaleNet-Large-233.png)

### PairScaleBlock

Each block uses two successive depthwise convolutions. A channel gate controls how much of the signed difference between the two responses enters the fused feature map. Pointwise convolutions mix channels and an identity connection adds the input.

![PairScaleBlock with two spatial scales, adaptive gating, fusion and the residual path](architecture/PairScaleBlock.png)

## Separate two-label chest X-ray evaluation

The notebook also scored the selected checkpoints on 7,927 images from [External II](https://www.kaggle.com/datasets/maestroalert/pneumonia). It groups five Atlas logits into two scores by applying `logsumexp` within each group, then chooses the higher score. The other 228 logits do not enter this decision. No extra training was used.

| Group | Atlas labels |
|---|---|
| Normal | `pediatric_chest_xray_normal`, `chest_xray_no_finding` |
| Pneumonia | `pediatric_chest_xray_pneumonia_bacterial`, `pediatric_chest_xray_pneumonia_viral`, `chest_xray_pneumonia` |

| Variant | Correct | Two-label accuracy |
|---|---:|---:|
| Small | 7,639 / 7,927 | 96.37% |
| Large | 7,603 / 7,927 | 95.91% |

The notebook retained 3,270 normal and 4,657 pneumonia images after exact-pixel screening. Different encodings or shared patients can escape that screen. These [two-label scores](PairScaleNet_medical_results/v1_broad_seed42/external_2_accuracy.csv) answer a different question from the 233-class test and the [fine-tuning experiment](../examples/PairScaleNet_Transfer_Learning.ipynb).

## Reproduce the run

1. Install a compatible [PyTorch and torchvision pair](https://pytorch.org/get-started/locally/). From the repository root, run `python -m pip install -e ".[examples]" torchvision ptflops pigmenta kaggle`.
2. Download the [Medical Atlas](https://www.kaggle.com/datasets/crispen5gar/pairscalenet-medical-atlas/data) or run the [preprocessing notebook](../datasets/PairScaleNet_Medical_Atlas.ipynb). From `weights/` the notebook looks under `../datasets/MedicalAtlas/datasets/v1/broad/` and then `MedicalAtlas/datasets/v1/broad/`. Each view needs `train/`, `val/` and `test/` folders with the same class names. Keep the manifest and `broad_class_to_idx.json` beside `broad/`.
3. Open [PairScaleNet.ipynb](PairScaleNet.ipynb) with `weights/` as the working directory. Confirm the class map, counts and training statistics. The packaged notebook writes new results under `runs/PairScaleNet_medical_results/v1_broad_seed42/` to preserve the original files. For a completely new run, choose an unused results directory so cached checkpoints are not reused.
4. For the optional external evaluation, configure the Kaggle CLI or supply `External2/` locally. Do not commit credentials or medical images.

**Provenance note.** The supplied preparation manifest and training records agree on every per-class split count and the 233-label map. The saved dataset identifier begins with `3ffe84b8`. The supplied preparation manifest’s SHA-256 begins with `325d650b`. The training notebook can also derive its identifier from local paths and file metadata when a manifest is absent. The available records cannot confirm that the training files and the published collection are byte-identical. Keep the exact training manifest with future runs.

## Verify the files

| State dictionary | SHA-256 |
|---|---|
| `pairscalenet_small_seed42.pt` | `0d2231d82367a11a7e731cbe1f1fe228f497bcd64604c011838dcd87db030f82` |
| `pairscalenet_large_seed42.pt` | `c07aa5819c62ef7ac70ca0fb2ee8a903a05e76f4289b70282e9a47449aa0b24f` |

The [Axonella registry](../axonella/static/weights.json) stores these digests, the original class order, RGB statistics and GitHub URLs. Please credit the [dataset creators](../datasets/MedicalAtlas/datasets/v1/ACKNOWLEDGEMENTS.md) and review the [source terms](../datasets/MedicalAtlas/datasets/v1/sources.csv) for your use. The checkpoints support research and require independent validation before any clinical application.

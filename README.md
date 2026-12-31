## Axonella

[![Version](https://img.shields.io/badge/version-0.1.0-146350)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.10%2B-245887)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-146350)](LICENSE)

> **Context**: PairScaleNet is a lightweight PyTorch classifier for **224 × 224 RGB images**. Each block learns how much local detail and wider context to use in each feature channel. [Axonella](PYPI.md) provides the Small and Large variants, their medical checkpoints and a way to replace the classifier for a new task.

[Medical Atlas on Kaggle](https://www.kaggle.com/datasets/crispen5gar/pairscalenet-medical-atlas/data) · [Medical weights](weights/README.md) · [Transfer learning](examples/PairScaleNet_Transfer_Learning.ipynb) · [Package guide](PYPI.md)

## Start with a checkpoint

From the repository root, install the local package.

```bash
python -m pip install -e ".[examples]"
```

The following example reads the 233-class checkpoint directly from this checkout.

```python
from pathlib import Path

import torch
from axonella.vision import PairScaleNetSmall

run = Path("weights/PairScaleNet_medical_results/v1_broad_seed42")
model = PairScaleNetSmall(
    weight=run / "pairscalenet_small_seed42.pt",
    settings=run / "settings.json",
).eval()

x = model.preprocess("image.png").unsqueeze(0)
with torch.inference_mode():
    logits = model(x)
print(model.classes[logits.argmax(dim=1).item()])
```

Once the checkpoints are on GitHub, `PairScaleNetSmall(weight="default")` fetches and verifies the same weights. Use `PairScaleNetLarge` for the larger variant. For a new 11-class task, use `weight="default", num_classes=11` to fine-tune or `weight=None, num_classes=11` to train from scratch. See the [PyPI guide](PYPI.md) for preprocessing, caching, feature extraction and fine-tuning.

## Research notebooks

| Notebook                                                                 | Research question                                                                                                            |
| ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| [Pneumonia benchmark](comparison/PairScaleNet.ipynb)                     | How do the two variants compare with four established architectures when all six train from scratch?                         |
| [Medical Atlas creation](datasets/PairScaleNet_Medical_Atlas.ipynb)      | How were the public medical collections organised into shared class folders and splits?                                      |
| [Medical pretraining](weights/PairScaleNet.ipynb)                        | What do Small and Large learn from 233 medical image classes, and how much computation do they require?                      |
| [Transfer to OrganSMNIST](examples/PairScaleNet_Transfer_Learning.ipynb) | With the same classifier initialisation and training budget, how does medical pretraining change organ recognition accuracy? |

## Medical pretraining on 233 classes

Both variants trained from scratch on the **v1 broad** view of the [PairScaleNet Medical Atlas](https://www.kaggle.com/datasets/crispen5gar/pairscalenet-medical-atlas/data). It contains **162,753 images** across 233 classes. The splits contain 90,433 training images, 45,189 validation images and 27,131 test images.

Each run used **seed 42**, 30 epochs, batches of 32, AdamW defaults and class-weighted cross-entropy. The checkpoint with the lowest validation loss supplied the test predictions.

| Variant                                                                                    | Best epoch | Train accuracy | Validation accuracy | Test accuracy | Parameters |  MMACs | Checkpoint |
| ------------------------------------------------------------------------------------------ | ---------: | -------------: | ------------------: | ------------: | ---------: | -----: | ---------: |
| [Small](weights/PairScaleNet_medical_results/v1_broad_seed42/pairscalenet_small_seed42.pt) |         17 |         70.77% |              68.73% |    **69.22%** |    546,809 |  56.78 |   2.21 MiB |
| [Large](weights/PairScaleNet_medical_results/v1_broad_seed42/pairscalenet_large_seed42.pt) |         11 |         70.14% |              68.50% |    **68.77%** |  1,975,761 | 205.28 |   7.73 MiB |

Small classified 123 more test images correctly and used about 28% of Large’s multiply–accumulate operations. This is a single-seed comparison. The [weights guide](weights/README.md) gives the loss curves, preprocessing, timing protocol, checkpoint hashes and the separate two-label chest X-ray evaluation.

## Architecture

A stride-two stem reduces the resolution to 112 × 112. Four stages then produce 56 × 56, 28 × 28, 14 × 14 and 7 × 7 feature maps. A pointwise projection, global average pooling, dropout and a linear layer produce one logit per class.

| Variant | Stage channels   | Blocks per stage | Pooled features | Dropout | Binary parameters | Medical parameters |
| ------- | ---------------- | ---------------- | --------------: | ------: | ----------------: | -----------------: |
| Small   | 16, 32, 64, 128  | 1, 2, 3, 2       |             512 |    0.20 |           427,793 |            546,809 |
| Large   | 32, 56, 112, 224 | 1, 2, 5, 3       |             768 |    0.30 |         1,797,353 |          1,975,761 |

### PairScaleNet-Small

Eight PairScaleBlocks produce a 512-feature embedding. The medical classifier maps it to 233 logits.

![Small model with a 16-channel stem, eight PairScaleBlocks and a 512-to-233 classifier](weights/architecture/PairScaleNet-Small-233.png)

### PairScaleNet-Large

Eleven PairScaleBlocks expand the final stage to 224 channels. The classifier receives 768 pooled features.

![Large model with a 24-channel stem, eleven PairScaleBlocks and a 768-to-233 classifier](weights/architecture/PairScaleNet-Large-233.png)

### PairScaleBlock

Two successive 3 × 3 depthwise convolutions produce local features $L$ and wider-context features $C$. The second response covers an effective 5 × 5 receptive field. A channel gate uses the size of their difference.

```math
g = \sigma\left(\mathrm{Conv}_{1 \times 1}\left(\mathrm{GAP}(|C - L|)\right)\right)
```

A gate near zero favours local detail. A gate near one favours wider context. Fusion uses the signed difference.

```math
F = L + g \odot (C - L)
```

Pointwise convolutions mix the fused channels before the identity shortcut adds the original input $X$. The diagram labels the fused tensor $Z$, equivalent to $F$ above.

```math
Y = X + \mathrm{Mix}(F)
```

![PairScaleBlock showing both depthwise convolutions, the adaptive gate, feature fusion and residual connection](weights/architecture/PairScaleBlock.png)

## Binary pneumonia benchmark

The [comparison notebook](comparison/PairScaleNet.ipynb) ran **six architectures across seeds 7, 23 and 42**, giving 18 runs. The four baselines use architectures associated with ImageNet. All six started from random weights. The executed configuration used six epochs, a batch size of 128, AdamW, binary cross-entropy with logits and checkpoint selection by validation loss.

> **Data overlap matters.** The notebook’s exact-file audit found 10 shared images between training and validation, one training match in the 30-image primary test set, and 6,779 training matches in External I. External I also shares all 1,700 validation images and all 30 primary test images. These scores are descriptive. External II had no exact file matches with the other splits. This check cannot establish patient independence.

Mean accuracy and sample standard deviation across three runs are shown below. The two MobileNetV3 variants recorded 50% mean accuracy on the balanced primary test set. Investigate their convergence and repeat the benchmark with disjoint splits before drawing conclusions about the architectures.

| Model              |  Primary test | External I, overlapping |    External II |  MMACs |
| ------------------ | ------------: | ----------------------: | -------------: | -----: |
| PairScaleNet-Small | 94.44 ± 5.09% |           96.74 ± 0.61% |  96.00 ± 0.41% |  56.67 |
| PairScaleNet-Large | 95.56 ± 3.85% |           96.69 ± 0.17% |  95.76 ± 0.03% | 205.10 |
| MobileNetV2        | 95.56 ± 3.85% |           95.63 ± 0.30% |  94.90 ± 0.36% | 319.02 |
| MobileNetV3-Small  | 50.00 ± 0.00% |           50.00 ± 0.00% |  58.75 ± 0.00% |  59.89 |
| MobileNetV3-Large  | 50.00 ± 0.00% |           50.00 ± 0.00% | 52.92 ± 10.10% | 230.04 |
| EfficientNet-B0    | 95.56 ± 1.92% |           94.87 ± 0.55% |  94.05 ± 0.50% | 408.92 |

The [primary collection](https://www.kaggle.com/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset), [External I](https://www.kaggle.com/datasets/yusufmurtaza01/pediatric-chest-xray-pneumonia-balanced-dataset) and [External II](https://www.kaggle.com/datasets/maestroalert/pneumonia) are on Kaggle. See the [comparison summary](comparison/PairScaleNet_results/comparison_summary.csv), [per-run Wilson intervals](comparison/PairScaleNet_results/accuracy_wilson_95.csv) and [efficiency measurements](comparison/PairScaleNet_results/model_efficiency.csv). The [results folder](comparison/PairScaleNet_results/) includes training histories and Grad-CAM images for PairScaleNet.

<details>
<summary>Original single-output architectures for the binary task</summary>

![Binary PairScaleNet-Small](architecture/PairScaleNet-Small_page-0001.jpg)

![Binary PairScaleNet-Large](architecture/PairScaleNet%20-%20Large_page-0001.jpg)

![Original PairScaleBlock](architecture/PairScale%20Block_page-0001.jpg)

</details>

## Transfer learning on a new task

The [OrganSMNIST notebook](examples/PairScaleNet_Transfer_Learning.ipynb) compares a random backbone with a medically pretrained backbone for each size. Both start with the same newly initialised 11-class head, see the same data order and update all layers. Run the notebook to obtain test accuracy, descriptive Wilson intervals, paired differences and per-image predictions. No transfer advantage is assumed.

## Research use and attribution

The [MIT licence](LICENSE) covers the repository code. Check the [original dataset credits and terms](datasets/MedicalAtlas/datasets/v1/ACKNOWLEDGEMENTS.md) before using or redistributing data or checkpoints. Credit PairScaleNet, the Medical Atlas and the original collections you use. These models are research tools. The recorded results do not establish clinical safety or performance in a new population.

For package maintenance, see the [release guide](docs/publishing.md) and [changelog](CHANGELOG.md).

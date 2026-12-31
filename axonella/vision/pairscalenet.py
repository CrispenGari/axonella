"""PairScaleNet for image classification. The layer names match the training notebooks."""

import torch.nn as nn

from axonella._weights import available_weights, load_weight, weight_info
from axonella.vision._images import preprocess_image, read_settings


class ConvBlock(nn.Sequential):
    """Convolution, batch normalization and SiLU."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding=kernel_size // 2,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class PairScaleBlock(nn.Module):
    """Blend two spatial scales, mix channels and add the original features."""

    def __init__(self, channels):
        super().__init__()
        self.local = ConvBlock(channels, channels, 3, groups=channels)
        self.context = ConvBlock(channels, channels, 3, groups=channels)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            ConvBlock(channels, 3 * channels, 1),
            nn.Conv2d(3 * channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        local = self.local(x)
        context = self.context(local)
        difference = context - local
        weight = self.gate(difference.abs())
        fused = local + weight * difference
        return x + self.mix(fused)


def make_stage(in_channels, out_channels, repeats):
    """Halve the spatial dimensions, then refine at the new resolution."""
    return nn.Sequential(
        ConvBlock(in_channels, in_channels, 3, stride=2, groups=in_channels),
        ConvBlock(in_channels, out_channels, 1),
        *[PairScaleBlock(out_channels) for _ in range(repeats)],
    )


def _check_outputs(n):
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("num_classes must be a positive integer.")


class PairScaleNet(nn.Module):
    """Shared classifier for the Small and Large configurations.

    weight=None creates a random model. 'default' and named weights are cached
    after the first download. A .pt or .pth file loads directly from disk.
    Set num_classes to replace the pretrained classifier when the output size
    changes. Pass settings=... for local normalization statistics and labels.
    """

    def __init__(
        self,
        num_classes=None,
        *,
        weight=None,
        weights=None,
        dropout=None,
        freeze_backbone=False,
        cache_dir=None,
        progress=True,
        settings=None,
        output_dim=None,
    ):
        super().__init__()
        if weight is not None and weights is not None:
            raise ValueError("Pass either weight or weights.")
        if num_classes is not None and output_dim is not None:
            raise ValueError("Pass either num_classes or output_dim.")
        weight = weights if weights is not None else weight
        num_classes = output_dim if output_dim is not None else num_classes
        if num_classes is not None:
            _check_outputs(num_classes)

        state, metadata, self.weight_name = load_weight(self.name, weight, cache_dir, progress)
        if settings is not None:
            if metadata:
                raise ValueError("Named weights already include their training settings.")
            metadata = read_settings(settings)

        if state is None:
            outputs = num_classes if num_classes is not None else metadata.get("output_dim", 233)
        else:
            if "classifier.1.weight" not in state or state["classifier.1.weight"].ndim != 2:
                raise ValueError("Expected a PairScaleNet checkpoint with classifier.1.weight.")
            outputs, width = state["classifier.1.weight"].shape
            if width != self.feature_dim:
                raise ValueError(f"This checkpoint does not match {self.name}. Check the variant.")
        if metadata and metadata["output_dim"] != outputs:
            raise ValueError("The model's output size and training settings disagree.")

        self.classes = tuple(metadata["classes"]) if metadata else None
        self.mean = tuple(metadata.get("mean", (0.0, 0.0, 0.0)))
        self.std = tuple(metadata.get("std", (1.0, 1.0, 1.0)))
        self.input_size = metadata.get("input_size", 224)
        self.resize = metadata.get("resize", "bilinear")
        self.num_classes = outputs
        self.backbone_frozen = False

        stem, c1, c2, c3, c4 = self.widths
        self.features = nn.Sequential(
            ConvBlock(3, stem, 3, stride=2),
            make_stage(stem, c1, self.depths[0]),
            make_stage(c1, c2, self.depths[1]),
            make_stage(c2, c3, self.depths[2]),
            make_stage(c3, c4, self.depths[3]),
            ConvBlock(c4, self.feature_dim, 1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(self.default_dropout if dropout is None else dropout),
            nn.Linear(self.feature_dim, outputs),
        )

        if state is not None:
            # Strictly validate the original head and every backbone layer before transfer.
            self.load_state_dict(state, strict=True)
            if num_classes is not None and num_classes != outputs:
                self.reset_classifier(num_classes)
            else:
                self.eval()
        if freeze_backbone:
            self.freeze_backbone()

    @classmethod
    def available_weights(cls):
        """Return the exact names of downloadable checkpoints."""
        return available_weights(cls.name)

    @classmethod
    def weight_info(cls, weight="default"):
        """Inspect the labels, input statistics, URL and digest without downloading."""
        return weight_info(cls.name, weight)

    def preprocess(self, image):
        """Return a normalized CHW tensor for a PIL image or path."""
        return preprocess_image(image, self.input_size, self.resize, self.mean, self.std)

    def reset_classifier(self, num_classes):
        """Create a new trainable output layer, even if the output size is unchanged."""
        _check_outputs(num_classes)
        old = self.classifier[1]
        self.classifier[1] = nn.Linear(
            self.feature_dim, num_classes, device=old.weight.device, dtype=old.weight.dtype
        ).train(self.training)
        self.num_classes = num_classes
        self.classes = None
        return self

    def freeze_backbone(self):
        """Freeze feature parameters and BatchNorm running statistics."""
        self.backbone_frozen = True
        self.features.requires_grad_(False).eval()
        return self

    def unfreeze_backbone(self):
        """Make the backbone trainable again. Rebuild any filtered optimizer."""
        self.backbone_frozen = False
        self.features.requires_grad_(True).train(self.training)
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.features.eval()
        return self

    def forward_features(self, x):
        """Return one pooled embedding per image, before dropout."""
        return self.features(x).flatten(1)

    def forward(self, x):
        """Return raw logits of shape [batch_size, num_classes]."""
        return self.classifier(self.forward_features(x))


class PairScaleNetSmall(PairScaleNet):
    """Eight PairScaleBlocks and a 512-dimensional image embedding."""

    name = "pairscalenet_small"
    widths = (16, 16, 32, 64, 128)
    depths = (1, 2, 3, 2)
    feature_dim = 512
    default_dropout = 0.20


class PairScaleNetLarge(PairScaleNet):
    """Eleven PairScaleBlocks and a 768-dimensional image embedding."""

    name = "pairscalenet_large"
    widths = (24, 32, 56, 112, 224)
    depths = (1, 2, 5, 3)
    feature_dim = 768
    default_dropout = 0.30

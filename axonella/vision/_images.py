"""Image preprocessing for pretrained and locally trained classifiers."""

import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageOps


def read_settings(path):
    """Read a PairScaleNet training notebook's settings.json in output-index order."""
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    if "class_to_idx" in settings:
        mapping = settings["class_to_idx"]
        if sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError("class_to_idx must have consecutive indices starting at zero.")
        labels = sorted(mapping, key=mapping.get)
    else:
        labels = settings["classes"]
    outputs = settings["output_dim"]
    if outputs < 1 or len(labels) != (2 if outputs == 1 else outputs):
        raise ValueError("The labels in settings.json do not match output_dim.")
    if settings["input_size"] != 224:
        raise ValueError("Expected input_size=224 for these PairScaleNet weights.")
    mean, std = settings["mean"], settings["std"]
    if len(mean) != 3 or len(std) != 3 or not all(map(math.isfinite, mean + std)) or min(std) <= 0:
        raise ValueError("Expected three finite RGB means and three positive standard deviations.")
    resize = settings.get("resize", "pad" if "view" in settings else "bilinear")
    if resize not in ("pad", "bilinear"):
        raise ValueError("resize must be 'pad' or 'bilinear'.")
    return dict(
        input_size=224, output_dim=outputs, classes=labels, mean=mean, std=std, resize=resize
    )


def preprocess_image(image, size, mode, mean, std):
    """Apply the evaluation transform to a single PIL image or image path."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            return preprocess_image(opened, size, mode, mean, std)
    if mode == "pad":
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        rgb = ImageOps.pad(rgb, (size, size), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
    else:
        rgb = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
    x = pixels.view(size, size, 3).permute(2, 0, 1).contiguous().float().div_(255)
    return x.sub_(x.new_tensor(mean)[:, None, None]).div_(x.new_tensor(std)[:, None, None])

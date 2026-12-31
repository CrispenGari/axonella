import json

import pytest
import torch
from PIL import Image
from torch import nn

from axonella.vision import PairScaleBlock, PairScaleNetLarge, PairScaleNetSmall


@pytest.mark.parametrize(
    "cls,dim,total",
    [
        (PairScaleNetSmall, 512, 546809),
        (PairScaleNetLarge, 768, 1975761),
    ],
)
def test_random_model_is_offline(monkeypatch, cls, dim, total):
    def no_download(*args, **kwargs):
        pytest.fail("Unexpected download")

    monkeypatch.setattr(torch.hub, "download_url_to_file", no_download)
    model = cls(weight=None).eval()
    assert model.weight_name is None and model.classes is None
    assert sum(p.numel() for p in model.parameters()) == total
    images = torch.rand(2, 3, 224, 224)
    with torch.inference_mode():
        assert model.forward_features(images).shape == (2, dim)
        assert model(images).shape == (2, 233)
        assert model.features[:-1](images).shape == (2, dim, 7, 7)


def test_pairscale_block():
    x = torch.randn(2, 16, 28, 28)
    assert PairScaleBlock(16)(x).shape == x.shape


@pytest.mark.parametrize("cls", [PairScaleNetSmall, PairScaleNetLarge])
def test_notebook_checkpoint(results, cls):
    model = cls(weight=results / f"{cls.name}_seed42.pt", settings=results / "settings.json")
    assert model.classes == ("c", "a", "b")
    assert not model.training
    image = Image.new("L", (24, 12), 255)
    image.save(results / "image.png")
    x = model.preprocess(results / "image.png")
    assert x.shape == (3, 224, 224)
    torch.testing.assert_close(x[:, 0, 0], torch.tensor([-2.0, -1.5, -4 / 3]))
    torch.testing.assert_close(x[:, 112, 112], torch.tensor([8.0, 3.5, 2.0]))
    with torch.no_grad():
        assert model(x[None]).shape == (1, 3)


def test_linear_probe_and_full_finetuning(results):
    path = results / "pairscalenet_small_seed42.pt"
    original = PairScaleNetSmall(weight=path)
    model = PairScaleNetSmall(
        weights=path, settings=results / "settings.json", num_classes=5, freeze_backbone=True
    )
    assert model.classes is None and model.num_classes == 5
    assert model.mean == (0.2, 0.3, 0.4)
    model.train()
    assert model.classifier.training and not model.features.training
    assert all(not p.requires_grad for p in model.features.parameters())
    optimizer = torch.optim.AdamW(model.classifier.parameters())
    x, y = torch.rand(2, 3, 64, 64), torch.tensor([1, 3])
    before = model.classifier[1].weight.detach().clone()
    nn.CrossEntropyLoss()(model(x), y).backward()
    optimizer.step()
    assert not torch.equal(before, model.classifier[1].weight)
    for name, tensor in model.features.state_dict().items():
        assert torch.equal(tensor, original.features.state_dict()[name])
    model.unfreeze_backbone().train()
    assert model.features.training and all(p.requires_grad for p in model.parameters())
    nn.CrossEntropyLoss()(model(x), y).backward()
    assert model.features[0][0].weight.grad is not None


def test_same_size_reset(results):
    model = PairScaleNetSmall(
        weight=results / "pairscalenet_small_seed42.pt", settings=results / "settings.json"
    ).double()
    old = model.classifier[1]
    model.reset_classifier(3)
    assert model.classes is None and old is not model.classifier[1]
    assert model.classifier[1].weight.dtype == torch.float64
    assert not model.classifier[1].training


def test_bad_inputs(results):
    with pytest.raises(ValueError, match="Unknown weight"):
        PairScaleNetSmall(weight="missing_version")
    with pytest.raises(ValueError, match="variant"):
        PairScaleNetSmall(weight=results / "pairscalenet_large_seed42.pt")
    with pytest.raises(ValueError, match="positive integer"):
        PairScaleNetSmall(num_classes=0)
    with pytest.raises(ValueError, match="either"):
        PairScaleNetSmall(weight="default", weights="default")
    with pytest.raises(FileNotFoundError):
        PairScaleNetSmall(weight=results / "missing.pt")
    path = results / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings["class_to_idx"]["a"] = 0
    path.write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="class_to_idx"):
        PairScaleNetSmall(weight=results / "pairscalenet_small_seed42.pt", settings=path)


def test_partial_checkpoints_rejected_even_for_transfer(tmp_path):
    state = PairScaleNetSmall(output_dim=2).state_dict()
    state.pop("features.0.0.weight")
    path = tmp_path / "missing_key.pth"
    torch.save({"model_state_dict": state}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        PairScaleNetSmall(weight=path, num_classes=6)

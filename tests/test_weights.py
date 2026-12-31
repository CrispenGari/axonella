import json
import os
import shutil
from pathlib import Path

import pytest
import torch

from axonella._weights import sha256
from axonella.vision import PairScaleNetLarge, PairScaleNetSmall

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("weights/PairScaleNet_medical_results/v1_broad_seed42")
BASE = f"https://raw.githubusercontent.com/CrispenGari/PairScaleNet/main/{RUN.as_posix()}"
VARIANTS = [PairScaleNetSmall, PairScaleNetLarge]


@pytest.mark.parametrize("cls", VARIANTS)
def test_released_weights(cls, tmp_path, monkeypatch):
    settings = json.loads((ROOT / RUN / "settings.json").read_text(encoding="utf-8"))
    filename = f"{cls.name}_seed42.pt"
    checkpoint = ROOT / RUN / filename
    info = cls.weight_info()
    assert cls.available_weights() == ("atlas_broad_v1",)
    assert info["url"] == f"{BASE}/{filename}"
    assert info["sha256"] == sha256(checkpoint)
    assert info["seed"] == settings["seed"] == 42
    assert info["view"] == settings["view"] == "broad"
    assert info["output_dim"] == len(info["classes"]) == 233
    assert {name: i for i, name in enumerate(info["classes"])} == settings["class_to_idx"]
    for field in ("mean", "std", "input_size", "dataset_id"):
        assert info[field] == settings[field]
    calls = []

    def fetch(url, path, hash_prefix, progress):
        calls.append(url)
        assert hash_prefix == info["sha256"]
        shutil.copyfile(checkpoint, path)

    monkeypatch.setattr(torch.hub, "download_url_to_file", fetch)
    model = cls(weight="default", cache_dir=tmp_path)
    local = cls(weight=checkpoint, settings=ROOT / RUN / "settings.json")
    assert not model.training
    assert model.classes == local.classes == tuple(info["classes"])
    with torch.inference_mode():
        x = torch.rand(2, 3, 224, 224)
        logits = model(x)
        assert logits.shape == (2, 233) and torch.isfinite(logits).all()
        torch.testing.assert_close(logits, local(x), atol=0, rtol=0)
    transfer = cls(weight="atlas_broad_v1", num_classes=11, cache_dir=tmp_path)
    assert calls == [info["url"]]
    assert transfer.classes is None and transfer.classifier[1].out_features == 11
    assert transfer.mean == model.mean
    torch.testing.assert_close(transfer.features.state_dict(), model.features.state_dict())
    (tmp_path / (info["sha256"] + ".pt")).write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        cls(weight="default", cache_dir=tmp_path)


@pytest.mark.online
@pytest.mark.skipif(os.getenv("AXONELLA_ONLINE") != "1", reason="Opt in to public GitHub downloads")
@pytest.mark.parametrize("cls", VARIANTS)
def test_github_download(cls, tmp_path):
    model = cls(weight="default", cache_dir=tmp_path, progress=False)
    assert model.num_classes == len(model.classes) == 233
    with torch.inference_mode():
        logits = model(torch.zeros(1, 3, 224, 224))
        assert logits.shape == (1, 233)
        assert torch.isfinite(logits).all()

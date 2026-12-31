import json

import pytest
import torch

from axonella.vision import PairScaleNetLarge, PairScaleNetSmall


@pytest.fixture(autouse=True, scope="session")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def results(tmp_path):
    """A tiny, synthetic notebook run for testing. It is never published."""
    settings = {
        "seed": 42,
        "view": "broad",
        "input_size": 224,
        "output_dim": 3,
        "class_to_idx": {"b": 2, "c": 0, "a": 1},
        "mean": [0.2, 0.3, 0.4],
        "std": [0.1, 0.2, 0.3],
    }
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    for cls in (PairScaleNetSmall, PairScaleNetLarge):
        model = cls(num_classes=3)
        torch.save(model.state_dict(), tmp_path / f"{cls.name}_seed42.pt")
    return tmp_path

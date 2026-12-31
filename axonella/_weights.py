"""Shared checkpoint registry and cache. Importing this module performs no downloads."""

import hashlib
import json
import os
from pathlib import Path
from urllib.error import URLError

import torch

REGISTRY = Path(__file__).parent / "static" / "weights.json"


def _registry():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def available_weights(model_name):
    """List the named checkpoints supported by this model."""
    return tuple(
        name for name, entry in _registry()["weights"].items() if model_name in entry["models"]
    )


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as reader:
        for chunk in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(entry, cache_dir, progress):
    directory = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else Path(torch.hub.get_dir()) / "checkpoints" / "axonella"
    )
    directory.mkdir(parents=True, exist_ok=True)
    digest = entry["sha256"]
    path = directory / f"{digest}.pt"
    if not path.is_file():
        try:
            # PyTorch checks the digest before moving the temporary file into place.
            torch.hub.download_url_to_file(
                entry["url"], str(path), hash_prefix=digest, progress=progress
            )
        except (URLError, TimeoutError) as error:
            raise RuntimeError(
                f"Could not download {entry['url']}. Check your connection or pass a local "
                "checkpoint path to weight=."
            ) from error
    if sha256(path) != digest:
        raise RuntimeError(f"SHA-256 mismatch for {path}. Remove this cache file and retry.")
    return path


def _read_state_dict(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in state:
                state = state[key]
                break
    if (
        not isinstance(state, dict)
        or not state
        or not all(isinstance(value, torch.Tensor) for value in state.values())
    ):
        raise ValueError(f"Expected a PyTorch state_dict in {path}.")
    return state


def load_weight(model_name, weight, cache_dir=None, progress=True):
    """Return the state dict, preprocessing metadata and resolved checkpoint name."""
    if weight is None:
        return None, {}, None
    if isinstance(weight, os.PathLike) or (
        isinstance(weight, str) and weight.lower().endswith((".pt", ".pth"))
    ):
        path = Path(weight).expanduser()
        return _read_state_dict(path), {}, str(path)
    if not isinstance(weight, str):
        raise TypeError("weight must be None, a checkpoint name, or a local path.")
    info = weight_info(model_name, weight)
    path = _download(info, cache_dir, progress)
    return _read_state_dict(path), info, info["name"]


def weight_info(model_name, weight="default"):
    """Return a fresh metadata dictionary without network access."""
    if not isinstance(weight, str):
        raise TypeError("Specify a named weight.")
    registry = _registry()
    name = weight.lower()
    if name == "default":
        name = registry["defaults"][model_name]
    choice = registry["weights"].get(name)
    if choice is None or model_name not in choice["models"]:
        names = ", ".join(available_weights(model_name))
        raise ValueError(
            f"Unknown weight {weight!r} for {model_name}. Choose 'default' or {names}."
        )
    return {
        "name": name,
        **registry["metadata"][choice["metadata"]],
        **choice["models"][model_name],
    }

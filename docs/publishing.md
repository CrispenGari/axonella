# Publishing Axonella from PairScaleNet

The distribution name and Python import are both `axonella`. Keep the package at the top level of [CrispenGari/PairScaleNet](https://github.com/CrispenGari/PairScaleNet). The repository landing page is [README.md](../README.md). The [package configuration](../pyproject.toml) uses [PYPI.md](../PYPI.md) as the public package description.

## 1. Prepare the repository

Merge the contents of the supplied `PairScaleNet/` directory into the existing repository root, including the hidden `.github/` folder. Review changes on a branch. Preserve the existing `datasets/`, `architecture/` and `comparison/` directories. In particular, do not create `PairScaleNet/PairScaleNet/`.

The two model files must be ordinary public GitHub files. Use the paths in the [registry](../axonella/static/weights.json). A Git LFS pointer, a renamed folder or a different state dictionary will fail the digest check. Keep released files immutable. For a later training run, add a separate directory and a new named registry entry.

Before publication, confirm the rights and attributions for the checkpoints and original datasets. The MIT badge describes the code. Keep local images, Kaggle credentials, virtual environments, build caches and new experiment outputs out of Git.

## 2. Build and test locally

Use a fresh checkout or a clean build directory. From the repository root with Python 3.10 or newer, run the following commands.

```bash
python -m pip install -e ".[dev,examples]"
python -m ruff check axonella tests
python -m pytest -m "not online"
python -m build
python -m twine check --strict dist/*
```

The [tests](../tests/) verify the actual checkpoint hashes, class map, preprocessing statistics, head replacement, strict loading, offline operation and cache behaviour. The wheel and source distribution should contain no medical images or `.pt` files. Review the package description before uploading.

## 3. Confirm public downloads

After the files are visible on `main`, run the **Axonella tests** workflow with **Run workflow**. Its manual run checks both public URLs with new caches. You can also run the same online tests from a local checkout.

```bash
python -c "import os,pytest; os.environ['AXONELLA_ONLINE']='1'; raise SystemExit(pytest.main(['-m','online']))"
```

For a 404 response, confirm the branch, capitalisation and exact file paths. For a hash mismatch, compare the bytes to the [training record](../weights/README.md#verify-the-files). Do not disable hash verification.

## 4. Configure the first PyPI release

The [release workflow](../.github/workflows/publish.yml) uses [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/). Create a GitHub Actions environment named `pypi` and apply your preferred release review settings. On [PyPI’s publishing page](https://pypi.org/manage/account/publishing/), add a pending GitHub publisher for a new project.

| Field | Value |
|---|---|
| PyPI project | `axonella` |
| Owner | `CrispenGari` |
| Repository | `PairScaleNet` |
| Workflow | `publish.yml` |
| Environment | `pypi` |

A pending publisher does not reserve the name. If the project already exists under your account, configure the publisher in its project settings instead. No long-lived PyPI token belongs in the repository.

## 5. Release and verify

Review the version in [axonella/__init__.py](../axonella/__init__.py), the [changelog](../CHANGELOG.md) and the badges. When ready, publish a stable GitHub release tagged `v0.1.0` at the reviewed commit. A published stable release triggers the workflow. It checks the version, runs the offline and public download tests, builds both distributions and submits them to PyPI using the `pypi` environment. Normal commits and prereleases do not trigger publication.

After publication, verify from a fresh environment outside the checkout.

```bash
python -m pip install "axonella==0.1.0"
```

```python
import torch
from axonella.vision import PairScaleNetSmall, PairScaleNetLarge

for cls in (PairScaleNetSmall, PairScaleNetLarge):
    model = cls(weight="default").eval()
    assert len(model.classes) == 233
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 233)
    print(cls.__name__, model.weight_name)
```

## Adding models later

Place future image models in `axonella/vision/` and future language models in `axonella/nlp/`. Export public classes through the matching `__init__.py`. Keep task-specific preprocessing with its model. Register downloadable checkpoints with their own input metadata, source URL and checksum. Extend the offline and online tests, update the public examples and increment the package version before the next release.

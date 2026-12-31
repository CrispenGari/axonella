# Publish Axonella and its documentation

The Python package and documentation live in [CrispenGari/axonella](https://github.com/CrispenGari/axonella). The [PairScaleNet](https://github.com/CrispenGari/PairScaleNet) research repository serves the two registered medical checkpoints. Keep their URLs and bytes stable.

## What runs automatically

| GitHub event | GitHub Actions | Read the Docs |
|---|---|---|
| Pull request | Check the package on Python 3.10–3.12 and build the documentation with warnings treated as errors | Optional preview if enabled |
| Push to `main` | Run the same checks | Update `latest` through the GitHub integration |
| Manual run of **Axonella tests** | Also fetch and verify both public checkpoints on Python 3.12 | No change |
| Stable release tagged `v0.1.0` | Check the tag, docs, models, public downloads and distributions, then submit the wheel and source archive to PyPI | The Git tag supplies the version for `stable` |

These are separate services. Creating the tag can update Read the Docs even if the PyPI job fails. Check both dashboards. Creating a tag alone does not start the PyPI release workflow.

## 1. Prepare the checkout

Merge the documentation bundle at the top level of the Axonella checkout, alongside `axonella/`, `tests/` and `weights/`. Review the configuration changes before committing. The root `requirements.txt` mirrors runtime dependencies in `pyproject.toml`. Sphinx uses `docs/requirements.txt` so the documentation build does not install PyTorch.

Run these commands from the repository root in a Python 3.12 environment.

```bash
python -m pip install -e ".[dev]"
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs/source docs/build/html
python -m ruff check axonella tests
python -m pytest -m "not online"
python -m build
python -m twine check --strict dist/*
```

Preview `docs/build/html/index.html`. The docs build is also available as `make html` or `make.bat html` from `docs/`. The package description for PyPI comes from [PYPI.md](../PYPI.md). The [project metadata](../pyproject.toml) points to the expected documentation address. Change that address in both files if the assigned Read the Docs slug is different.

## 2. Configure GitHub

Enable [GitHub Actions](https://github.com/CrispenGari/axonella/settings/actions) and allow the official GitHub actions and `pypa/gh-action-pypi-publish` used by the included workflows. The workflows pin action revisions. Keep the default repository permissions read-only. The publishing job alone requests an identity token.

Create an [environment](https://github.com/CrispenGari/axonella/settings/environments) named `pypi`. If you use deployment rules, allow release **tags** matching `v*`. Required reviewers are optional. Configure a reviewer who can approve your deployments if you enable that rule.

Push both workflows and the Read the Docs configuration to `main`. Confirm that **Axonella tests** passes. Run it manually from [Actions](https://github.com/CrispenGari/axonella/actions/workflows/ci.yml) to check both remote weight files before creating the release.

## 3. Connect Read the Docs

Sign in to [Read the Docs](https://app.readthedocs.org/dashboard/) with GitHub and grant its GitHub app access to `CrispenGari/axonella`. Choose **Add project**, select that repository and use the repository configuration file. Set the project slug to `axonella` if available, the default branch to `main` and the language to English. Confirm that `.readthedocs.yaml` already exists at the repository root.

The file selects Ubuntu 24.04, Python 3.12 and `docs/source/conf.py`. The native integration builds and hosts the site. No Read the Docs token is needed in GitHub Actions. Check the first build under **Builds** and verify the GitHub integration if a later push fails to trigger a build.

- Latest branch build — [expected latest URL](https://axonella.readthedocs.io/en/latest/)
- Most recent stable release — [expected stable URL](https://axonella.readthedocs.io/en/stable/)

The version labelled `stable` follows the highest eligible stable semantic tag. Enable an individual tag under **Versions** if you also want a separate permanent version URL.

## 4. Connect PyPI

Sign in to [PyPI](https://pypi.org/), verify your email and enable two-factor authentication. For a first release, add a pending GitHub publisher under [Publishing](https://pypi.org/manage/account/publishing/). For an existing project you own, use its own Publishing settings.

| Field | Exact value |
|---|---|
| PyPI project | `axonella` |
| GitHub owner | `CrispenGari` |
| Repository | `axonella` |
| Workflow filename | `publish.yml` |
| Environment | `pypi` |

Do not enter the entire workflow path. Trusted Publishing uses the identity of the approved GitHub job. No `PYPI_API_TOKEN` or password secret is needed. A pending publisher does not reserve a name.

## 5. Release

1. Confirm `__version__ = "0.1.0"` in `axonella/__init__.py`. Keep the changelog and displayed versions current.
2. Open [New release](https://github.com/CrispenGari/axonella/releases/new). Create the tag `v0.1.0` on the tested `main` commit and enter release notes.
3. Leave **Set as a pre-release** unchecked. Choose **Publish release**. A draft does not publish the package.
4. Monitor [Publish Axonella to PyPI](https://github.com/CrispenGari/axonella/actions/workflows/publish.yml). Approve the environment deployment if you enabled reviewers.
5. Check the package on PyPI and the stable build in Read the Docs. In a clean environment outside the repository, run the following verification.

```bash
python -m pip install "axonella==0.1.0"
python -c "import axonella; print(axonella.__version__)"
python -c "from axonella.vision import PairScaleNetSmall; print(len(PairScaleNetSmall(weight='default').classes))"
```

Expect `0.1.0` and `233`. For a later code release, increase the version in `axonella/__init__.py`, update the changelog, merge your changes and publish a matching tag. Documentation-only changes can go directly through the normal review and merge process.

## Troubleshooting

- **Invalid publisher** — Compare the owner, repository, environment and workflow filename exactly with PyPI. The workflow file must be `publish.yml`.
- **No docs build** — Confirm the Read the Docs GitHub integration and access to the correct repository. Trigger a manual build if required.
- **Documentation build fails** — Reproduce it locally with the Sphinx command above and correct the first warning.
- **Checkpoint verification fails** — Compare both GitHub files with the digests in `axonella/static/weights.json`. Keep the integrity checks enabled.
- **The release is skipped** — Confirm it was published as a stable release, the tag starts with `v` and the tag names the package version.
- **A file already exists on PyPI** — Inspect what has already been uploaded. For a corrected distribution, increment the version and publish a new matching release.

[PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) · [Read the Docs import](https://docs.readthedocs.com/platform/stable/intro/add-project.html) · [Documentation versions](https://docs.readthedocs.com/platform/stable/versions.html) · [GitHub environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments)

# Releasing to the Comfy Registry

This package contains the files required by `comfy node publish`. The following
external steps require a GitHub repository and a Comfy Registry account.

## Prerequisites

1. Create the GitHub repository configured in `pyproject.toml`.
2. Create a publisher at <https://registry.comfy.org>.
3. Make the registry publisher ID match `[tool.comfy].PublisherId`.
4. Create a Registry publishing API key.
5. Add the key to GitHub as a repository secret named
   `REGISTRY_ACCESS_TOKEN`.

## Pre-Release Checks

From the package root:

```bash
comfy node validate
python -m py_compile __init__.py nodes.py
python -m unittest discover -s tests -v
bash -n download_model.sh
python -m json.tool \
  example_workflows/Kandinsky_ImageSR_2_MPS.json > /dev/null
```

Run a ComfyUI smoke test with the package enabled, then verify that the example
workflow loads and completes at least one `x1` MPS inference.

## Versioning

The package uses semantic versioning:

- Patch: documentation, bug fixes, no workflow changes.
- Minor: new optional parameters or nodes.
- Major: breaking node IDs, socket types, or removed parameters.

Update the version in both places before publishing:

- `pyproject.toml`
- `__init__.py`

Add a matching entry to `CHANGELOG.md`.

## Publish

Manual publish:

```bash
comfy node publish
```

GitHub Actions publish:

1. Push the package as the repository root.
2. Ensure the default branch is named `main`.
3. Push a change to `pyproject.toml`.
4. The workflow in `.github/workflows/publish_action.yml` publishes the
   package using `REGISTRY_ACCESS_TOKEN`.

Published versions are immutable. Do not reuse a version after a failed or
successful registry release.

# Working on uncalled-for

`uncalled-for` adds async dependency injection to Python functions without
runtime dependencies. It supports Python 3.11 and later. `README.md` documents
the public API, and `src/uncalled_for/__init__.py` exports it.

From the repository root, run `uv sync`, then `uv run pytest` and
`uv run prek run --all-files`. Pytest measures branch coverage. The local
coverage threshold is 100%, and CI sets its thresholds in
`.github/workflows/ci.yml`. Run the `type` alias tests on Python 3.12 or later.
`tests/test_readme.py` runs the README's first Python example and checks that
the connection closes.

Keep dependency lifetimes explicit. `Depends` caches factory results within
one resolution scope, with bindings included in the cache key. `Shared`
reuses factory results until its `SharedContext` exits. Test changes to either
by calling a function with `without_dependencies` and checking when its
resources open, get reused, and close.

When changing signature handling, check defaults, `Annotated` metadata, and
wrapped or bound callables. A `Provider` supplies a parameter value from
`Annotated` metadata. Other dependencies in metadata wrap the call and
receive the parameter's value.

## Writing about dependencies

Show the function the developer writes and how to call it. A default
like `Depends(get_db)` can look as though calling the function directly
will open a connection. Include the call through `without_dependencies`
when the example needs injection. Explain when a resource is created,
who can reuse it, and what causes it to close.

## Checking the Conda release

Before tagging, confirm that `tests/test_package.py` passed on the target
commit. It checks the installed package for runtime dependencies. The
[conda-forge recipe](https://github.com/conda-forge/uncalled-for-feedstock/blob/main/recipe/meta.yaml)
requires only Python. If that changes, prepare the recipe update before
releasing. Compare `requires-python` in `pyproject.toml` with `python_min`
in the [rendered build](https://github.com/conda-forge/uncalled-for-feedstock/blob/main/.ci_support/linux_64_.yaml).

Once the source archive appears on PyPI, conda-forge opens a version PR
and merges it when CI passes. Check the PR and the published build with
the release version in place of `X.Y.Z`.

```bash
gh pr list -R conda-forge/uncalled-for-feedstock
curl -fsS https://api.anaconda.org/release/conda-forge/uncalled-for/X.Y.Z | jq -r '.distributions[].basename'
```

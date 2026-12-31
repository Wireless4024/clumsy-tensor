# Clumsy's Tensor documentation

**[Read the documentation online](https://wireless4024.github.io/clumsy-tensor/)** for the published release.

For this checkout, read the [guide](src/index.md) or browse the
[table of contents](src/SUMMARY.md).

Start with [serving a model](src/inference/serving.md),
[paged attention](src/tensors/paged-attention.md),
[TurboQuant/KV formats](src/tensors/turboquant.md), or the
[environment-variable reference](src/getting-started/environment.md).
[Current inference limitations](src/inference/limitations.md) collects support
boundaries and integrations deferred for later.

From the repository root:

```sh
cargo install mdbook --locked
mdbook build docs
mdbook serve docs
```

The HTML book is generated in `target/book/`. Chapters are under `docs/src/`.
Use `cargo xtask book --websandbox` for the separate interactive build.
See [editing the guide](src/development/documentation.md) for prerequisites,
local preview and contributor checks.

## Publish a release to GitHub Pages

Set **Settings → Pages → Source** to **GitHub Actions** and allow `main` and
release tags (`v*`) to deploy to the `github-pages` environment.
The [Pages workflow](../.github/workflows/pages.yml) builds and checks the book
when a stable `vMAJOR.MINOR.PATCH` tag is created. Branch pushes and prerelease
tags do not publish it.

To publish an existing release, run the workflow from `main` with the desired
tag. The tag supplies the book, not the workflow, so older releases work too:

```sh
gh workflow run pages.yml --ref main -f tag=v0.1.0
```

Each deployment replaces the current site. To switch back, run the same command
with the newer tag.

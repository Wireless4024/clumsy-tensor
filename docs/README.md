# Clumsy's Tensor documentation

**[Read the interactive book](https://clumsy-tensor.pages.dev/)**.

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

## Publish to Cloudflare Pages

The [Pages workflow](../.github/workflows/pages.yml) builds one interactive
book. Creation of a stable `vX.Y.Z` tag publishes that commit to production.
Branch pushes, prereleases and tag updates do not publish. Manual runs use
the workflow on `main` and default to a **preview**, not the public site.

### Maintainer setup

1. Create a [Direct Upload project](https://developers.cloudflare.com/pages/get-started/direct-upload/)
   named `clumsy-tensor`, with **`main` as its production branch**. Do not
   connect a second Git build. Wrangler passes `main` even for releases and
   `preview` for previews. Confirm the assigned `pages.dev` hostname.
2. In GitHub, restrict the `cloudflare-pages` environment to branch `main`
   and tags `v*.*.*`. Protect those refs so only trusted maintainers can
   publish. Set environment variable `CLOUDFLARE_PAGES_PROJECT` to the project
   name. Set environment secrets `CLOUDFLARE_ACCOUNT_ID` and
   `CLOUDFLARE_API_TOKEN` (Cloudflare Pages: Edit for that account only).
   The build has no Cloudflare credentials. The deploy job receives only
   the checked `target/book-websandbox/`, never the host toolchain.

### Deploy and verify

From **Actions → Publish documentation → Run workflow**, choose `main` and
leave both inputs at their defaults. Or use the GitHub CLI:

```sh
gh workflow run pages.yml --ref main -f production=false
```

Open the deployment URL in the run summary. With [Playwright and Chromium](src/development/documentation.md#interactive-book),
check the preview over HTTPS:

```sh
node docs/websandbox/check.cjs 'https://<deployment>.clumsy-tensor.pages.dev/'
```

The check expects COOP `same-origin`, COEP `require-corp`, `crossOriginIsolated`,
working compiler and snippet workers, payload downloads, correct results after
editing the examples, and accessible notices. Review **Third-party licenses**
on the snippets when the kit or dependencies change. Keep the browser licenses
and source attachments together with the baked crate notices; missing-license
checks cannot assess new attribution or source obligations.

After approval, confirm the source ref still points to the previewed commit.
To publish from `main`, run:

```sh
gh workflow run pages.yml --ref main -f production=true
```

For a specific release, add `-f tag=vX.Y.Z` to either command, substituting an
existing stable tag that supports the interactive build and publication checks.
The tag selects the source, not the deployment target. Check the recorded source
commit and repeat the browser check at <https://clumsy-tensor.pages.dev/> after
publication. Record the run links, commit and URLs. Only after verifying the
replacement, ask the maintainer to update the repository homepage and retire
the old GitHub Pages site.

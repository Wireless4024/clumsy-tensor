# Building and editing the guide

The mdBook root is `docs/`. Chapters live under `docs/src/`; `SUMMARY.md` controls
the navigation. Filenames describe topics and use lowercase hyphenated names.

```sh
cargo install mdbook --locked
mdbook build docs
mdbook serve docs
```

`book.toml` writes generated HTML into the ignored `target/book/` directory.
The book uses mdBook's built-in renderer, navigation, and search without required
third-party preprocessors. `create-missing=false` makes missing chapters a build
error instead of creating empty files.

## Interactive book

For [editable CPU examples](../getting-started/first-tensor.md#try-it-in-your-browser),
use Linux x86-64 with the workspace nightly, mdBook 0.5.4, Python 3.12+, Node.js
22, `curl`, GNU tar, `zstd`, `cc`, glibc and zlib. From the workspace root:

```sh
cargo xtask book --websandbox
cargo xtask book --websandbox --serve
```

The first command writes `target/book-websandbox/`. The second builds and
serves it at `http://127.0.0.1:8000/` with the isolation headers needed by
the compiler. Plain `mdbook serve docs` is still a static preview. Serve only
the generated book, never the host tools under `target/websandbox/`.

The build verifies the [WebSandbox release](https://github.com/Wireless4024/clumsy-websandbox/releases/tag/v0.1.0)
and uses its toolchain to compile the locked Compute, Tensor and NN libraries
for `wasm32-unknown-unknown`. It does not rebuild Rust. Editing a chapter
reuses the baked libraries. Changing the preset, kit, lockfile, local sources
or effective Cargo configuration (including inherited release profiles)
invalidates them. The book uses Clumsy's source defaults. It ignores
`CLUMSY_CONFIG`, `CLUMSY_CONFIG_SET` and
`CLUMSY_CONFIG_GENERATE` in the shell. If Cargo sets any of them through
`[env]` in this checkout or a parent directory, the build stops before
using the cache. Remove those entries or use shell variables instead.

Use a `rust,runnable` fence with a complete `fn main()` for each editable
example. Ordinary `rust` fences stay static. The browser loads the compiler
only after permission. Without cross-origin isolation the examples remain
readable, with no run controls. These snippets do not use a GPU or a Rayon
worker pool.

Check cache invalidation and the locked package selection with
`python3 -B docs/websandbox/test_build.py`. After building the interactive
book, run the publication checks without starting a separate preview:

```sh
python3 docs/check_links.py --book target/book-websandbox
python3 docs/websandbox/check_pages.py
```

The browser check requires Playwright with Chromium. Set `CLUMSY_PLAYWRIGHT`
to the Playwright package directory if Node cannot resolve `playwright`.
`check_pages.py` serves the built files on loopback with their generated
`_headers` for the duration of the test. The browser checks isolation, download
consent, workers, printed and edited examples, and the distributed notices.
To check an already running preview or a hosted book, use
`node docs/websandbox/check.cjs URL` with a book root URL ending in `/`.
See [publishing the book](https://github.com/Wireless4024/clumsy-tensor/blob/main/docs/README.md#publish-to-cloudflare-pages)
for the deployment procedure.

## Keep guidance actionable

Start with the reader's task: what to run or select, what happens next, and how to
tell it worked. Keep the first useful path short. Put optional settings and
operational reference after that path, with links for readers who need them.
State limits and ownership requirements where they affect a user's decision.
Use current source and runnable examples as the reference for API signatures.

Do not write a parallel book explanation for an internal detail that is clear
from one well-organized source file. Keep its invariants, rationale and safety
comments beside the implementation; link to that owner when necessary. An
internal-only refactor does not automatically need a README or book change.

A central document is appropriate when configuration knobs, defaults, precedence
or a workflow span multiple files. Bring those choices and their interactions
together so the reader can use them without reconstructing the application.
Link the code owners rather than narrating each helper or copying their logic.
Keep one canonical user guide and point other entry pages to it.

Keep the procedure, not the run log. A reproducible check needs its inputs,
command, acceptance criteria and known limits, including unresolved failures.
Keep intermediate experiments, machine-specific paths, plans, review receipts
and handovers in local notes, not in user chapters.

## Blog episodes

Episodes are the narrative side of the book and the one place for implementation
chronology: how a part of the project came to be, in the author's voice. They live
in `docs/src/blog/` as `epNN-slug.md`, numbered in publication order across
releases, and are listed under **Blog** in `SUMMARY.md`. An episode keeps its
claims checkable against the repository and links like any other chapter.

## Check changes

Run `mdbook build docs` and the local link checker:

```sh
python3 docs/check_links.py
```

The checker verifies generated page links and fragments without contacting external
sites. It rejects a relative link that leaves the book, so link other chapters
relatively and repository files by their GitHub URL. Compile and run affected Rust examples with their documented Cargo features.
A successful HTML build alone does not establish executable Rust examples or GPU
support. Keep runnable examples in the owning crate rather than inventing APIs in
prose; small self-contained snippets can also be checked with rustdoc.

References: [mdBook configuration](https://rust-lang.github.io/mdBook/format/configuration/general.html)
and [including source examples](https://rust-lang.github.io/mdBook/format/mdbook.html).

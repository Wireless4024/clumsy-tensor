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

# Hugging Face Hub attribution and licensing

This directory contains a modified copy of **hf-hub 1.0.0**, the Rust Hub client
from [huggingface/hf-hub](https://github.com/huggingface/hf-hub). Its source retains
the upstream **Apache-2.0** license; the complete text is supplied as
[LICENSE](LICENSE). This package is not relicensed under Clumsy's license choice.

## Imported release

The package files were imported from Cargo's registry source for the
[published hf-hub 1.0.0 archive](https://static.crates.io/crates/hf-hub/hf-hub-1.0.0.crate).
The retained `UPSTREAM-Cargo.toml` records the published manifest, and the retained
`UPSTREAM-VCS.json` identifies upstream revision
[`dcf865adacf7cbb750038d6521deb16c670ffd42`](https://github.com/huggingface/hf-hub/tree/dcf865adacf7cbb750038d6521deb16c670ffd42/hf-hub),
with package path `hf-hub`. These two registry metadata files are renamed from
`Cargo.toml.orig` and `.cargo_vcs_info.json` so Cargo can generate its own reserved
packaging files while retaining the original release provenance.

The registry archive does not contain a standalone license file. The supplied
`LICENSE` comes from the
[root of that exact upstream revision](https://github.com/huggingface/hf-hub/blob/dcf865adacf7cbb750038d6521deb16c670ffd42/LICENSE).
The inspected upstream tree has no `NOTICE` or additional nested license file.
No unverified copyright holder or year has been added. Registry bookkeeping
`.cargo-ok` is not part of this source copy.

## Local modifications

`src/xet.rs` adapts the progress-task ownership fix from
[upstream pull request #205](https://github.com/huggingface/hf-hub/pull/205),
contributed by GitHub user `assafvayner`, at revision
[`2b55e860a331a547600e75259165a8837bf6fb42`](https://github.com/huggingface/hf-hub/blob/2b55e860a331a547600e75259165a8837bf6fb42/hf-hub/src/xet.rs).
That revision carries the same Apache-2.0 license. The backport wraps progress
task handles in an abort-on-drop guard for four download paths and the upload
path. Explicit completion still aborts the guard. The local tests additionally
wait for the guarded task to start before checking that cancellation releases
its owned sender, and cover explicit abort and the absent-task case.

Only this progress-task fix is backported. The pull request's unrelated
`repository/diff.rs` cleanup is omitted. Aborting a progress
poller does not promise to stop every underlying Xet transfer task.

`src/repository/download.rs` includes an independent Clumsy change: on a non-Xet
cache miss the body GET uses the commit resolved by HEAD, not a movable branch
or tag. HTTP errors from that GET are not installed as blobs. Native streamed
downloads also compare received bytes with trustworthy HEAD size metadata before
completion; short bodies remain incomplete and can be retried. Missing sizes,
redirect-body lengths and encoded-body lengths are not treated as file sizes.
These size checks are independent Clumsy changes, not an upstream backport.
The Hub's direct dependency requirements and features are unchanged.

`Cargo.toml` disables publication while retaining version `1.0.0` for Clumsy's
workspace-root development patch. An empty `[workspace]` table keeps standalone
tests independent of containing application workspaces. Both roots select the
same local `dirs-sys` and terminal-color implementations. Cargo patches do not
propagate to downstream workspaces: a downstream root must select the patched
Hub and these two local sources if it needs the same dependency set.

Retain this attribution, modification notices and the complete Apache-2.0 license
with redistributions of the modified package.

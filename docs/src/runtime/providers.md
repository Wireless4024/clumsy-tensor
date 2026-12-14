# File I/O policy

Archive loaders use portable positional reads and staging through `clumsy-runtime`.
They do not select the runtime's [Linux DMA-BUF reads](file-io.md#linux-dma-buf-reads).
`IoOptions` records what the caller selected and `IoReport` records what
each read requested and completed, so loaders and placement statistics describe
their I/O without guessing.

`SourceArchive::with_io_options` selects runtime-only policy. `prepare_io()`
checks source generations and route settings without reading payloads or
allocating a Tensor. Select policy before preparing sources or reading data.
A neighboring profile and checkpoint annotations never select the policy.

| Selection | Behavior |
| --- | --- |
| `Auto` / `Portable` | Portable baseline; `Portable` records an explicit choice. |
| `Staged` policy | The same route, stated explicitly. |
| `DirectRequired` policy | Rejected before submission: no direct route has been qualified, and staging is never substituted silently. |

## Errors and reports

Reports distinguish the requested policy, route, submitted/completed bytes and
directness: `Some(false)` for every portable read, `None` before submission.
Partial reads are not published as ready values, and a failed source is not
retried into a partially completed request. The application must keep the
source generation immutable; a changed length or modification time fails later
reads.

Consumer: [file_provider.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/file_provider.rs).

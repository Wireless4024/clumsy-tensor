# Running one program as several processes

`clumsy-gang` starts one program several times on one host, as the members of
a *gang*: processes that start together, meet once and end together. The
program computes a region over a [mesh](../tensors/mesh.md), and each member
runs one coordinate of it. Started on its own, the same program runs every
coordinate in one process and prints the same numbers.

```console
$ cargo build --locked -p clumsy-runtime --bin clumsy-gang
$ cargo build --locked -p clumsy-tensor --no-default-features --example mesh_mlp
$ CLUMSY_DEVICE=cpu target/debug/clumsy-gang --slots 2 -- target/debug/examples/mesh_mlp
the block exchanges 1 value forward and 1 backward
the block exchanges 1 value forward and 1 backward
slice 0 holds an output that sums to 5.279976
slice 1 holds an output that sums to 5.279976
slice 1 gets cotangents of the shapes [[2, 8], [2, 8], [2, 8], [8, 2]]
slice 0 gets cotangents of the shapes [[2, 8], [4, 8], [4, 8], [8, 4]]
...
```

Each member writes its own lines, so their order changes from run to run. The
program is the [example of the mesh guide](../tensors/mesh.md#split-a-feed-forward-block-over-two-slices).

## Write a program for a gang

A program enters a `clumsy_tensor::mesh::World` and never asks which kind it
is in:

1. **`World::enter(mesh)`** joins the gang when a launcher started the
   process, and is a World of this process alone otherwise.
2. **Dry-run the regions and `agree` on each row.** Every member derives its
   rows itself. `agree` compares a row's digest with every other member, and
   every member calls it for the same rows in the same order.
3. **`start`** returns once every member is ready. Load and prepare before it:
   the passes follow it.
4. **Follow the rows at `coords()`** over `exchange()`. Alone that is every
   coordinate, as tasks of one thread. A member has one, that of its slot:
   slot *k* runs the *k*-th coordinate of `MeshShape::coords`.
5. **`finish`** parts from the other members.
6. **Leave through `mesh::leave`**, which turns a refusal into exit status 78.

A gang carries [one run at a time](../tensors/mesh.md#limits).

`World::setting(name)` reads what the launcher told this member: a
`--member SLOT:NAME=VALUE` of its own, or else a `--setting NAME=VALUE` of the
whole job. A process on its own was told nothing. The members of one program
differ only by these settings and by their slots.

A `World` opens no device: the program chooses one. The example reads the
setting `device` for it, so each member can run on a device of its own. In a
build with both backends, CUDA runs one slice and HIP the other:

```console
$ cargo build --locked -p clumsy-tensor --features cuda,hip --example mesh_mlp
$ target/debug/clumsy-gang --slots 2 --member 0:device=cuda --member 1:device=hip \
    -- target/debug/examples/mesh_mlp
the block exchanges 1 value forward and 1 backward
the block exchanges 1 value forward and 1 backward
slice 1 holds an output that sums to 5.2799754
slice 0 holds an output that sums to 5.2799754
...
```

What a member sends is read back from its device into host memory, and lands on
the device of the member that receives it. The sum differs from the CPU's in
its last digits: each backend rounds in its own order, and
[normal draws](../tensors/mesh.md#random-values) agree across backends only within
rounding.

## What ends a gang

A gang ends as a whole. `clumsy-gang` leaves with one of three statuses:

| Status | The gang | What the launcher does about it |
| --- | --- | --- |
| 0 | started, and every member left well | nothing |
| 78 | had a member that was refused: another mesh, another build, another row, a setting that differs. Another attempt would be refused the same | ends the others and names the lowest refused slot |
| 1 | did not start within the rendezvous deadline, or a member left badly or before the gang started | ends the others and names every member that left badly on its own |

A member that fails closes its sessions, so its peers end at once instead of
waiting for it, and each writes its cause to standard error as a line that
starts with `clumsy gang:`. Once one member has failed the launcher gives the
others up to two seconds to end on their own, because the member that knows
the reason is not always the first to exit. It kills what is left and waits
until every member is gone. A member that is still there five seconds after
it was killed is the launcher's own failure, with status 1.

A member that is refused before it joins has no sessions to close and writes
no such line. Its cause is what its program writes when it leaves.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--slots N` | required | The number of members |
| `--job NAME` | `gang` | The name the members know the job by |
| `--setting NAME=VALUE` | none | A setting every member is handed alike. Repeatable |
| `--member SLOT:NAME=VALUE` | none | A setting of one member, published to the others. Repeatable |
| `--rendezvous-deadline-ms MS` | 60000 | How long the members have to meet, prepare and start |
| `--pass-deadline-ms MS` | 60000 | How long a member waits on a peer inside a pass |
| `-h`, `--help` | | Print the usage and start nothing |

A name holds no `=` or comma and a value no comma. A `World` publishes
settings of its own under the names `mesh` and `build`, so a job gives neither
with `--setting`. Everything after `--` is
the program and its arguments, the same for every member. The members inherit
the launcher's environment, standard output and standard error, and read
nothing from standard input.

The launcher is also a function, `clumsy_runtime::gang::launch`, for a
program that starts its own members. The
[`gang` module](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/gang.rs)
holds the rest: the bootstrap variables a member reads, the meeting point,
and the sessions and routes between members.

## Limits

- **One host.** The meeting point listens on the loopback address, and the
  members are processes of the host the launcher runs on.
- **One attempt.** A gang that failed is not started again.
- **A member that hangs is not seen.** The launcher watches for members that
  leave, not for ones that stop making progress. A member stuck outside a
  hand-off keeps its gang alive until a peer's wait on it reaches the pass
  deadline.
- **A killed launcher leaves its members running.** They finish or end at
  their own deadlines.
- **Every member uses every core.** The launcher gives the members no CPU
  sets of their own.
- **Host bytes over framed TCP.** A payload is read back from the sender's
  device and crosses the loopback interface, also between two cards: no
  memory is registered with a device or shared between the members.
- **One gang is tested on cards.** The feed-forward block in F32, with CUDA at
  slot 0 and HIP at slot 1, agrees with the CPU within the
  [F32 reference bound](../development/testing.md#non-text-bf16-and-f32-references).
  No other element type and no other seating of cards is tested.
- **A member opens its device before the gang starts**, inside the rendezvous
  deadline. Under the development
  [device lock](../getting-started/environment.md#queue-gpu-jobs-across-checkouts),
  which admits one process per card, two members cannot share a card.

Restarts, a watch on members that hang, and requests are
[still to come](https://github.com/Wireless4024/clumsy-tensor/issues/52).
Members on other hosts are
[separate work](https://github.com/Wireless4024/clumsy-tensor/issues/80).

# Running one program as several processes

`clumsy-gang` runs one program as the members of a *gang*: processes that
start together, meet once and end together, on one host or on several. The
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

1. **`World::enter(mesh, &device)`** joins the gang when a launcher
   [invited](#start-the-members-anywhere) the process, and is a World of this
   process alone otherwise. The program names the device it runs on.
2. **Dry-run the regions and `agree` on each row.** Every member derives its
   rows itself. `agree` compares a row's digest with every other member, and
   every member calls it for the same rows in the same order.
3. **`start`** returns once every member is ready. Load and prepare before it:
   the passes follow it.
4. **Follow the rows at `coords()`** over `exchange()`. Alone that is every
   coordinate, as tasks of one thread. A member has one, that of its slot:
   slot *k* runs the *k*-th coordinate of `MeshShape::coords`, or the *k*-th
   of its gang's replica in a
   [job of several gangs](#run-several-gangs-as-one-job).
5. **`finish`** parts from the other members.
6. **Leave through `mesh::leave`**, which tells the launcher why a member
   leaves badly and turns a refusal into exit status 78. A program that exits
   another way calls `mesh::leaving` first.

A gang carries [one run at a time](../tensors/mesh.md#limits).

`World::setting(name)` reads what the launcher told this member: a
`--member SLOT:NAME=VALUE` of its own, or else a `--setting NAME=VALUE` of the
whole job. A process on its own was told nothing. The members of one program
differ only by these settings and by their slots.

A `World` opens no device: the program chooses one and names it as it enters.
`World::told(name)` reads a setting before that, and the example asks it for
`device`, so each member can run on a device of its own. In a build with both
backends, CUDA runs one slice and HIP the other:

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

Between these two cards, what a member sends is read back from its device into
host memory and lands on the device of the member that receives it: a CUDA and
a HIP card [lend each other no memory](#how-a-payload-crosses). The sum differs from the CPU's in
its last digits: each backend rounds in its own order, and
[normal draws](../tensors/mesh.md#random-values) agree across backends only within
rounding.

## Serve requests

A gang that serves is idle between its requests, for as long as that takes:
only a pass has a deadline. One member accepts the requests, and the program
says which, by a setting of that member for one.

- **`World::idle(wait)`** waits for something that may take as long as it
  likes: a client to come, to ask, or to take what it is sent, or work of the
  member's own that no pass bounds. The member is idle for as long as that
  wait takes, and the launcher expects no hand-off from it meanwhile, so it
  does not end a member that stalls there. When the wait ends the member runs
  again. A gang that ends meanwhile ends the wait with its cause.
- **`World::begin(pass, note)`** announces a pass to the other members. The
  member that accepted a request calls it for each pass the request takes, and
  every member then follows its row under that pass. The note is up to 4096
  bytes of the program's own: what the others must know of the request to run
  their part.
- **`World::announced()`** is where the other members wait, idle. It gives the
  next pass with its note, or nothing once a member has parted with `finish`:
  then this member finishes too.

```rust,ignore
if let Some(address) = world.setting("listen") {
    let listener = TcpListener::bind(address).await?;
    world.start().await?;
    let mut pass = 0;
    while let Some(request) = world.idle(asked(&listener)).await? {
        for step in 0..request.steps {
            pass += 1;
            world.begin(pass, &request.note(step)).await?;
            let frame = run(pass, &request.note(step)).await?;
            // A client that has left ends its request and nothing else.
            if world.idle(request.client.write_all(frame)).await?.0.is_err() {
                break;
            }
        }
    }
} else {
    world.start().await?;
    while let Some(announced) = world.announced().await? {
        run(announced.pass, &announced.note).await?;
    }
}
world.finish().await?;
```

A response sent pass by pass is a stream. A member that dies in the middle of
one ends its gang [as any failure does](#what-ends-a-gang): the member that
accepted goes with it, and the client sees its stream close before the
response has ended. Nothing of the request is kept. With `--restarts` the gang
starts again and listens at the same address, and the client asks again. That
is a new request to a new incarnation, whose passes count from the start.

The library holds no server: the listener, what a client and the gang say to
each other, and the client that asks again are the program's. The
[block's test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/mesh_mlp.rs)
serves the block of the mesh guide this way, two passes and two frames for
each request. It kills a member once that member has begun the second pass,
the member that accepted in one incarnation and the other member in another,
and the incarnation after them answers the same request whole.

## Run several gangs as one job

With `--gangs N` the launcher starts *N* gangs as one job, each with the same
slots and the same program. Each is a gang of its own: it meets, agrees,
starts and fails as one. Gang 0 is the *hub*. The launcher starts it first,
and the other gangs once every member of the hub has said where it listens
for them.

The gangs of a job join into a *cohort*, slot by slot. Each member of another
gang, a *spoke*, holds a control session with the hub's member in its own slot.
The hub's member in slot 0 is the *publisher*:
it alone opens the rounds of the cohort and decides what each comes to. Every
other member of the hub is a *relay*, with one session to the publisher.
One gang uses the same protocol without spokes. A
program that joins its gang through `clumsy_runtime::gang::join` takes its
end of the cohort after `start`:

| Member | Its end | What it does |
| --- | --- | --- |
| Slot 0 of gang 0 | `Publisher::gather(&attempt)` | takes one session from every relay and from the member in slot 0 of every other gang, opens and decides |
| Another slot of gang 0 | `Relay::gather(&attempt)` | calls the publisher, takes one session from the member in its slot of every other gang, and passes on what the publisher says |
| A member of another gang | `Spoke::call(&attempt)` | calls the hub's member in its slot, at the address the launcher handed it |

Each has the rendezvous deadline, counted from the call, of the
[time it runs](#what-ends-a-gang). The publisher then
opens numbered *windows*, one round of the cohort each. Members in corresponding
slots reduce shares together or broadcast bytes from the hub. For a broadcast
the publisher or relay passes `broadcast(&window, entry, &bytes)` and each
sealed spoke in that slot calls `broadcast(&window, entry, bytes.len())`. Every spoke
reports what it found, every relay reports on its slot, and the publisher
decides once for all of them. Each member says a short note with what it
found, and before anyone hears the decision the publisher's program is handed
the verdict and every note.

```rust,ignore
let attempt = join(&bootstrap, &entries, None).await?;
attempt.start().await?;
if attempt.gang().gang != 0 {
    let spoke = Spoke::call(&attempt).await?;
    while let Some(window) = spoke.opened().await? {
        let sum = spoke.reduce(&window, 0, share.clone(), add).await?;
        spoke.report(&window, state, Finding::Holds, &note).await?;
        let outcome = spoke.outcome(&window).await?;
        state = apply(state, &sum, outcome.verdict);
    }
    spoke.finish().await?;
} else if attempt.slot() == 0 {
    let hub = Publisher::gather(&attempt).await?;
    for _ in 0..rounds {
        let window = hub.open(state, b"").await?;
        let sum = hub.reduce(&window, 0, share.clone(), add).await?;
        let record = async |reports: &Reports<'_>| write_down(&window, reports).await;
        let outcome = hub.decide(&window, Finding::Holds, &note, record).await?;
        state = apply(state, &sum, outcome.verdict);
    }
    hub.finish().await?;
} else {
    let relay = Relay::gather(&attempt).await?;
    while let Some(window) = relay.opened().await? {
        let sum = relay.reduce(&window, 0, share.clone(), add).await?;
        relay.report(&window, state, Finding::Holds, &note).await?;
        let outcome = relay.outcome(&window).await?;
        state = apply(state, &sum, outcome.verdict);
    }
    relay.finish().await?;
}
attempt.finish().await?;
```

A share is bytes of the program's own, and so is a short note on a window, a
report or an outcome: the cohort carries no tensor. `add` is the program's
too. Every member supplies a `Vec<u8>` and the same fold for an entry. One
member in the slot runs `add` on **all** shares, including its own, in gang
order as `Vec<(u32, Vec<u8>)>`. The result must be as long as a share.

With two gangs the only edge is already open. With three or more sealed
gangs, the reducer rotates by slot and window. For a spoke reducer the hub
checks readiness for each entry and introduces the peers. Other spokes send
their shares directly to the reducer and take the result on the same route.
Those routes last for the window, not across a change of membership. They
require the peers to reach each other on the job's network. Only the hub
collects reports and decides membership.

Either end of a control session can also check that the other holds the same bytes under
a name with `agree`, as the members of one gang do with a plan: a spoke that
holds other bytes than its hub is refused, also when its attempt has ended
for another cause by the time it finds out, unless the build
[says otherwise](../kernels/build-configuration.md#what-a-late-refusal-answers).

A note is said in one word of at most 4096 bytes together with the cohort's
own fields, so each kind has its bound: `window_note_max(gangs)` bytes for a
window, which names its gangs in the same word, and `OUTCOME_NOTE_MAX` for an
outcome. A relay says the notes of every gang in its slot in one word, so a
report's note is shorter: `report_note_max(gangs)` bytes, 1339 in a job of
three gangs. A note that is longer ends the attempt of the member that says
it, as any failure of that member does: its gang's with it, and for a member
of the hub the job's epoch. The note is checked where it is said, so no
member hears it.

`write_down` is the program's record of the decision. It is called once, when
the verdict stands and before any member hears it, with the verdict and the
note of every member of a sealed gang that stands, by gang and then by slot.
What it returns is the note on the outcome. A record that fails ends the publisher's attempt
with nothing said, so no member applies a window whose record was not made.
The publisher runs meanwhile, unless its record has it wait idle, and a
launcher ends a running member that has moved nothing for longer than a pass
may take. A window ends in one of three
ways, the same for every member of every gang it was opened with:

| Verdict | When | What a member does |
| --- | --- | --- |
| `Commit` | every member reported that the window holds, computed from the state it was opened on | applies the results |
| `Skip` | a member vetoed the window, or computed it from another state | applies nothing |
| `Void` | a gang the window was opened with was lost, in any slot | applies nothing |

The hub times a spoke: each of its waits on one has the pass deadline. Once
the cohort has gathered, a spoke that is late or gone is lost to the cohort,
and the hub's attempt goes on. Direct transfers also have the pass deadline.
An incomplete transfer between spokes is reported to the hub. If no control
session in that slot was lost, the hub drops the unreachable reducer. Survivors
finish the row, but results may be partial and the window is void in every slot.
A gang that is lost in one slot is out in all:
before the publisher opens a window, every member of the hub closes its
session with each gang the publisher knows to be lost, and the window is
opened without them. A relay tells the publisher which gangs it holds
whenever that changes, so a loss a relay finds after it reported on a window
has that gang out before the next one. Only when the relay's word is still on
its way as that window opens is it opened with the gang, and void as well. A
spoke waits for its hub as long as the hub lives, idle to the launcher as a
member [between requests](#serve-requests) is, and ends its own attempt when
the hub is gone. The publisher and a relay wait for each other the same way,
at the end of the job too.

A gang that was lost and [started again](#what-ends-a-gang) calls
the hub as the first incarnation did, and every member of the hub that still
stands answers the member in its slot. The hub's session with the earlier
incarnation ends there. A member of the hub that still gathers seats the
caller where the earlier incarnation sat, or would have, and one that has
gathered holds the caller to what the cohort agreed before. The members of
the hub gather each on their own, and what becomes of the gang is the
publisher's to say, since the publisher seals the windows. A gang the
publisher seats while it still gathers is one of the cohort, and the first
window is sealed with it: the publisher's gather lasts until every relay that
has gathered holds that gang as well. A gang the publisher holds after it
gathered *asks* once every relay has told the publisher that it holds the
gang too, however far apart the gang's processes call. It is part of no
window, and waits as a spoke waits for its hub, also in a slot whose member
still gathered and seated it. Taking it back is the publisher's program's
call:

```rust,ignore
for member in hub.asking() {
    // Bring the gang to the state the next window opens on, then:
    hub.admit(member);
}
let window = hub.open(state, note).await?;
```

`Publisher::asking` names the gangs that ask, in the order of their numbers,
and `Publisher::admit` has the next window sealed with one of them. Each
member of the hub then makes the caller it holds a session of that window,
and waits for none. A gang that was lost in a slot since the member there
said that it holds it is not there: the window is void, and the gang is out
again before the next one. The cohort checks nothing of what the gang
holds, so a program takes a gang back only into a window whose state the gang
can come by, and says how in the note of that window. A program that never
calls `admit` leaves the gang waiting: the job goes on without it, and when
the hub finishes the gang's sessions are closed and the job ends with status
1 and the gang's name.

A mesh program takes its end of the cohort through its `World`. With several
gangs each runs one replica of the mesh, and members in corresponding slots
exchange named weights and sum input cotangents. `Publisher::shards`,
`Relay::shards` and `Spoke::shards` send unequal parts on the slot's hub
links. In `Gather`, each source supplies its shard once; in `Scatter`, it
sends each peer the term for that peer's shard. The owners add the terms.
These exchanges require the full seal. Before the verdict a loss voids
the window; results are not safe to apply on their own. A `Gather` of
committed ranges (`committed: true`) uses the same seal after the verdict.
It fails on a missing transfer rather than filling in zeros.
The `World` hands `asking` and `admit` on to the program, and the driver of a
mesh program that trains takes a gang back
[on a checkpoint](../training/mesh-training.md#take-a-lost-gang-back). The
mesh guide shows [replicas in gangs](../tensors/mesh.md#replicas-in-gangs).

## What ends a gang

A gang ends as a whole. `clumsy-gang` leaves with one of four statuses:

| Status | The gang | What the launcher does about it |
| --- | --- | --- |
| 0 | started, and every member left well | nothing |
| 78 | had a member that was refused: another mesh, another build, another row, a setting that differs, a [window handled wrongly](../tensors/mesh.md#replicas-in-gangs), a mark in an epoch its [lineage](#keep-a-lineage) has gone on from. Another attempt would be refused the same. A member that finds it out after its attempt has ended leaves with what [the build says](../kernels/build-configuration.md#what-a-late-refusal-answers) | ends the others and names the lowest refused slot, with its gang in a job of several |
| 78 | was to resume from a window, named with `--base`, that its [lineage](#keep-a-lineage) holds no mark of | starts no member and says which window |
| 1 | did not start within the rendezvous deadline, or a member left badly or before the gang started | ends the others and names every member that left badly on its own |
| 1 | had a member that had not finished and sent no sign of life for two seconds, or that ran and neither began nor ended a wait on a peer for the pass deadline and two seconds more | ends them all and names the member |
| 1 | had a run of its program end before the gang started, or a program arrive that could not be seated: one more than the gang has slots, or a second claim to a slot | ends them all and says which |
| 75 | ended, and a member was *not seen gone*: the launcher hung up on it and its lifeline did not close in the five seconds after | names the member by slot, process, host and address, and starts nothing again |

How a member left is what it told its launcher, not the status of its
process: a launcher sees the status of its own runs of the program and of
nothing they started on another host. A member that leaves badly says why
before it goes, which is what `mesh::leave` does. A member that goes before
it has finished without a word is taken to have left badly, and when its
process is a run of the launcher's own, the cause names that status too.

With `--restarts N` a gang that ended with status 1 is started again, up to
*N* times, and the last attempt gives the status. Each restart is one line on
standard error that says why the attempt failed. A gang that was started
again and fails before it has started ends with both causes, its own and,
after `the gang had been started again after:`, that of the last attempt
that had started, or of the first when none had: a host that is gone is named
by the attempt that lost it, and can be what keeps the next from starting. In
a job of several gangs that cause begins with the gang it is of: the hub's,
`gang 0:`, for a gang that has not started since the hub's failure started
every gang again. A restarted gang is a new
*incarnation*: the program is run again and every member is a new process.
The launcher has hung up on every member of the old one and seen each of them
gone first, and a process of the old incarnation that is somehow still there
can neither arrive at the new one, join it nor open a session with a member
of it. A refused gang is not started again, and neither is anything once a
member was not seen gone.

A job of several gangs has one count of restarts for all of them. It ends as
soon as one of its gangs is refused, or fails with no restart left: every
other gang is ended with it, and the status and the cause are that gang's,
unless a member of a gang that is ended so had told the launcher that it was
refused. Then the job ends with status 78: that member would be refused in
every attempt. A
gang other than the hub starts again alone, two seconds after its members are
gone, and the other gangs go on. It calls the hub that stands. A publisher
that still gathers seats it with the others, and one that has gathered has
it wait until the hub's program
[takes it back](#run-several-gangs-as-one-job). Once the hub gang has
finished there is no cohort to come back to: a gang that is due to start
again then is not started and costs no restart, and the job ends with status
1 and that gang's cause when every other gang has ended. When the hub fails
every gang of the job ends, and all of them start again under the next
*epoch* of the job, for one restart, unless a member of one of them had said
it was refused: the job ends there with status 78 and the restart is kept.
A member that finds its refusal only after the launcher has hung up on it is
not heard, and is refused again in the next epoch. A gang that falls while the hub is
failing, or in the two seconds before the launcher sees the hub fail, goes
with the hub and costs no restart of its own. No process of an earlier epoch
can join a gang of the new one or call its hub.

Each member keeps a *lifeline* to its launcher and sends a sign of life over
it ten times a second, from a thread of its own, so a member stopped as a whole
is told apart from one whose owner thread is busy. The sign carries a count of
the waits on a peer the member has begun and ended: that is how a member
stuck outside a hand-off is seen. The member of a gang of one has no peer
until it waits on a member of another gang and is not judged by it before
that, and neither is a member that is [idle](#serve-requests).

A member that has finished stays finished, whatever it does afterwards, and
is not judged by its signs any more: between the last one and the close of
its lifeline its host takes the process apart, which takes as long as the
process has memory to give back. When every member has finished and one of
them has been silent for thirty seconds with its lifeline still open, the
launcher hangs up on it as it does on any member, and the job ends with
status 75 if that does not show it gone.

The launcher answers every sign from a thread of its own. A member that finds
its lifeline closed, or that has heard no answer to a sign it sent in the last
two seconds it ran, leaves at once, or after the second at most it
[waits for its spans](#what-a-set-of-files-does-not-tell) when it writes any:
nobody stands by it any more. That is
also how the launcher ends a member, on whichever host the member runs: it
hangs up. Neither side holds against the other the time it did not run
itself. A process learns of that time from the thread of its lifeline, which
has missed its turns once the process was stopped for more than a second,
and a member counts none of it against a wait on a peer either: the peer was
stopped as well if the job was. So a job that is stopped and continued as a
whole, its launcher with it, goes on, also when the stop is longer than the
pass deadline and a member was waiting on a peer all the while. The members
of a launcher that is stopped alone for more than two seconds leave, and a
member that is stopped alone for as long ends its gang: each is a failure
like any other, and the table below says what the launcher makes of it. The
time the members of one gang have to meet is counted as the clock has it: a job that
is stopped before every member of a gang was told to go can run out of its
rendezvous deadline.

On Linux the host also kills every run of the launcher's own once the
launcher is gone. A run that is no member, a shell or a batch step that waits
for its turn, has no lifeline to find that out by, and a member that is
stopped runs nothing, the thread of its lifeline included. A member the
launcher started itself therefore goes with a launcher that is killed, and
has no time for a line of its own.

How long a fault takes to end a gang is its *failure budget*: the time to see
the fault, two seconds for the others to end on their own, and five for every
member to be gone once the launcher has hung up.

| Fault | Seen after |
| --- | --- |
| A member is killed, or leaves badly | at once |
| A member is stopped | two seconds |
| A member runs a pass and neither begins nor ends a wait | the pass deadline and two seconds |
| The launcher is killed | at once for the launcher's own runs on Linux, which the host kills, and a tenth of a second by every other member |
| The launcher is stopped alone, or the way to it is cut | two seconds, by each member |
| A member that has finished is silent and its lifeline stays open | thirty seconds of silence, once every member has finished |

A member that fails closes its sessions, so its peers end at once instead of
waiting for it, and each writes its cause to standard error as a line that
starts with `clumsy gang:`. Once one member has failed the launcher gives the
others up to two seconds to end on their own, because the member that knows
the reason is not always the first to exit. Then it hangs up on every member
that is left, which ends each one that runs. Half a second later it asks its
own runs of the program that are still there to end, and a second after that
it kills them. A member whose lifeline has not closed five seconds after the
hang-up was stopped, or its host or the way to it is gone: the launcher
cannot tell which, names the member and leaves with status 75. A run of the
program that is still there five seconds after the hang-up is the launcher's
own failure, with status 1: the launcher leaves it as it is and starts
nothing more.

A member that is refused before it joins has no sessions to close and writes
no such line. Its cause is what its program writes when it leaves.

## Keep a lineage

A job that is to go on after it ended keeps a *lineage*: a directory the
launcher is given with `--lineage` and makes when it is not there.

```console
$ clumsy-gang --slots 2 --gangs 2 --restarts 3 --lineage runs/mlp -- ./train
clumsy gang: epoch 1 of job gang starts from nothing in the lineage at /home/me/runs/mlp
```

The root of the directory holds a *ledger* of small files, each linked into
place once and never written again. `start-<epoch>` is the record of an epoch.
The launcher writes it before any member of the epoch starts, and the epoch
takes its number from it, so a job launched again on the directory goes on
after the epochs it finds there. `done-<epoch>-<window>` is the mark of a
window that is complete, with a token chosen by whoever completed it. An
epoch marks its windows while it is the newest. Once another epoch has begun
in the directory, `Ledger::mark` refuses a mark of the earlier one, and a
member that leaves with that refusal ends its job with status 78.

Each epoch resumes from a *base*: the highest marked window of the epoch
before it, or the base of that epoch when it marked none, so an epoch that
fell before its first complete window loses nothing that was kept. The
launcher says the base of each epoch in one line on standard error and
records it in `start-<epoch>`. `--base EPOCH-WINDOW` names another marked
window for the first epoch of a launch, which is the way back from a window
that is complete and unwanted. A window without a mark is refused with
status 78, and no member starts.

A member finds the directory, as an absolute path, in `Bootstrap::lineage`,
and the record of its own epoch with
`Ledger::started`. The runtime keeps the ledger and nothing else. What a mark
stands for is written, made durable and read by the program, which calls
`Ledger::mark` once all of it is durable. A mesh program that trains leaves
that to [its driver](../training/mesh-training.md#keep-a-lineage-and-go-on-from-a-checkpoint),
which marks the window of each checkpoint and resumes from the base. The
[`ledger` module](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/gang/ledger.rs)
has the rules for names and for what counts as newest.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--slots N` | required | The number of members of a gang |
| `--gangs N` | 1 | The number of gangs, each with the same members. Gang 0 is the [hub](#run-several-gangs-as-one-job) the others join |
| `--starts N` | the number of slots | How many times the program is run for each gang, each run [starting one member or several](#start-the-members-anywhere) |
| `--memory-node-per-run` | off | Keep each run of the program, and all it starts, to [a memory node of its own](#keep-each-member-to-a-memory-node): the node's CPUs and its memory |
| `--fabric NETWORK` | `127.0.0.0/8` | The network the members reach each other and the launcher over, as `ADDRESS/PREFIX`. Every host of the job has exactly one address inside it, and a member that listens outside it is refused |
| `--job NAME` | `gang` | The name the members know the job by |
| `--setting NAME=VALUE` | none | A setting every member is handed alike. Repeatable |
| `--member SLOT:NAME=VALUE` | none | A setting of one member, published to the others. Repeatable |
| `--record` | off | Say on standard error [who the members of each gang were](#read-the-record) once it has ended |
| `--rendezvous-deadline-ms MS` | 60000 | How long the members have to meet, prepare and start |
| `--pass-deadline-ms MS` | 60000 | How long a member waits on a peer inside a pass, [of the time it runs](#what-ends-a-gang). A running member that computes for two seconds longer than this without reaching a wait is taken for stuck |
| `--restarts N` | 0 | How many times a gang that failed is started again, over all the gangs of the job. The hub starts again with every other gang. Another gang starts again alone and, once the hub's publisher has gathered, [waits at the hub](#limits) until the program takes it back |
| `--lineage DIRECTORY` | none | Where the job keeps what it [resumes from](#keep-a-lineage), made when it is not there. Without one a job numbers its epochs from 1 and keeps nothing |
| `--base EPOCH-WINDOW` | the last epoch's last mark, or else its base | The marked window of the lineage that the first epoch of this launch resumes from |
| `--hold [SLOT:]POINT[=MS]` | none | Have every member, or the member in one slot, [hold at a point](#hold-a-member-at-a-point) when it reaches it. It goes on after `MS`, or without one when the launcher gets `SIGUSR1`. Repeatable |
| `--trace FILE` | none | Write [what the launcher learns of the job](#read-the-trace) to a file as it learns it |
| `-h`, `--help` | | Print the usage and start nothing |

A name holds no `=` or comma and a value no comma. A `World` publishes
settings of its own under the names `mesh` and `build`, so a job gives neither
with `--setting`. Everything after `--` is
the program and its arguments, the same for every run. The runs inherit the
launcher's environment, standard output and standard error, and read nothing
from standard input.

The launcher is also a function, `clumsy_runtime::gang::launch`, for a
program that starts its own members. The
[`gang` module](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/src/gang.rs)
holds the rest: the invitation a program is started with, the bootstrap a
member is answered, the meeting point, and the sessions and routes between
members.

## Start the members anywhere

The launcher does not start members: it runs a program and seats whoever
arrives. Every run of the program gets the same *invitation* in its
environment, and a process that takes it calls the launcher, is given a slot
and learns the rest from the answer.

| Variable | Meaning |
| --- | --- |
| `CLUMSY_INVITATION` | `ADDRESS:PORT,INCARNATION,CREDENTIAL`: where the launcher listens, which incarnation of the gang the run is for, and the word of the job. One value, to pass on whole |
| `CLUMSY_SLOT` | Optional. The slot this process claims. Without it the launcher gives it the lowest slot that is free when it arrives |

A run is also told in `CLUMSY_GANG` which gang of the job it starts the members
of, counted from 0. It is for a run that chooses where they start, a host for
each gang, say. A gang that starts again has a new incarnation and keeps its
number, so its run places it where it was. A member does not read it: the
launcher answers it its gang.

With the default `--starts`, the program is run once per slot and each run is
a member, which is a gang on one host. With `--starts 1` the program is run
once and starts every member itself, wherever it likes:

```console
$ clumsy-gang --slots 4 --fabric 10.80.0.0/24 --starts 1 -- srun -n 4 target/debug/examples/mesh_mlp
```

Whatever carries a start to its member has to carry the invitation with it.
A batch step and a shell do. A carrier that drops the environment takes it as
words instead, `env CLUMSY_INVITATION=... program`.

- **A run lasts as long as the members it started.** The launcher reads a run
  that ends before the gang has started as a gang that will not start, and a
  run that ends badly after every member has finished fails the gang.
- **A program that was not invited is alone.** With neither `CLUMSY_INVITATION`
  nor `CLUMSY_SLOT` a process runs every coordinate itself. A program started beside a gang without its
  invitation is therefore no member: the launcher says that its run ended and
  no member arrived.
- **Every start claims a slot, or none does.** A claim to a slot that is
  taken, and one program more than the gang has slots, end the gang.
- **Settings follow the slot.** A `--member SLOT:NAME=VALUE` reaches whichever
  process is seated in that slot.
- **The invitation is for the member alone.** A process a member starts
  inherits the member's environment, the invitation with it. If it enters a
  mesh itself it arrives as one program more and ends the gang, so a member
  takes `CLUMSY_INVITATION` and `CLUMSY_SLOT` out of the environment of what
  it starts.

### Under Slurm

A batch script runs the launcher, and the launcher runs one step:

```sh
#!/bin/sh
#SBATCH --nodes=2 --ntasks=2
exec clumsy-gang --slots 2 --fabric 10.80.0.0/24 --starts 1 --record -- \
    srun --nodes 2 --ntasks 2 \
    sh -c 'CLUMSY_SLOT=$SLURM_PROCID exec target/debug/examples/mesh_mlp'
```

`srun` hands its own environment on to every task, which is the one the
launcher gave it, the invitation with it. The `--fabric` is the network the nodes reach each other
over, and the launcher listens on the first node's address in it.

- **A member's rank is its slot only when the program says so.** Seats go by
  arrival otherwise, and the task of the second node may be seated first.
  `CLUMSY_SLOT=$SLURM_PROCID` deals them by rank.
- **`srun -n 2 program` without the launcher is no gang.** It is two
  programs alone, each running every coordinate and each with the right
  answer. The launcher's [record](#read-the-record) is what tells the two
  apart: two slots, a process on each node, and bytes that crossed.
- **Run the launcher in the batch script.** `scontrol suspend` stops every
  step of a job, the batch step with it, and a launcher that is stopped
  with its members [goes on](#what-ends-a-gang) with them when the job is
  resumed. A launcher outside the job, one that a login shell started around
  `srun`, is not stopped: it finds its members silent after two seconds and
  ends the gang with status 1. A job of two nodes has gone on after eight
  seconds of suspension with a pass deadline of three.
- **A member that fails costs a restart and no new allocation.** The next
  incarnation is a new step of the same job.
- **A node that is lost ends the job.** The launcher names the member and
  its node inside the [failure budget](#what-ends-a-gang): with status 1
  when the node's end closes its connections, `slot 1 left without a word,
  process 131 on node-b`, and with status 75 when the node only falls
  silent. Slurm takes the node for down later, when the cluster's
  `SlurmdTimeout` has passed. Submit the job again over its
  [lineage](#keep-a-lineage).
- **A restart was not seen to run in the allocation that is left.** A node
  whose end closes its connections looks like a member that left badly, so a
  launcher with a restart left spends it, in a job that `--no-kill` kept
  alive. With Slurm 23.11 on two nodes of one processor each, where the step
  asks for both, the launcher had ended its run of `srun` by then and the
  controller still held that step on both nodes: `squeue --steps` listed it
  until the job ended, and no step of the next incarnation was created. A
  step that is given `--immediate`, as in
  `srun --immediate=5 --nodes 2 --ntasks 2`, leaves when it has not started
  after that many seconds, there with `Requested nodes are busy`, and the job
  ended 9 seconds after the node was lost: `the run of the program left with
  exit status: 1 and no member arrived; the gang had been started again
  after: … slot 1 left without a word, process 40 on node-b`. Without it the
  step waits out the rendezvous deadline, and the job ended 66 seconds after
  the loss with a deadline of 60: `the gang did not start: the gang was not
  complete at the rendezvous deadline, not arrived: slot 0, 1; the gang had
  been started again after: …` and the same member. Either way the launcher's
  last word names the node, since it [says what the gang was started again
  after](#what-ends-a-gang). A node that only falls silent costs no restart:
  a member that was not seen gone ends the job.
- **A stopped member is ended by its step.** The launcher asks its run of
  `srun` to end, and `srun` ends the tasks of its step with it, a stopped
  one included, where a member that a shell started on another host is
  [only named](#limits).
- **What a member writes comes through `srun`.** The last line of a member
  is lost when `srun` goes with a launcher that was killed, and when the
  node is cut off.

## Keep each member to a memory node

A host with several memory nodes is several small machines on one board:
each node has CPUs and memory of its own, and reaching the memory of another
costs more. With `--memory-node-per-run` the launcher starts each run of the
program on a node of its own, so a gang with a member for each node computes
as it would on as many hosts:

```console
$ CLUMSY_DEVICE=cpu clumsy-gang --slots 2 --memory-node-per-run --trace job.trace -- target/debug/examples/mesh_mlp
$ grep 'kept to' job.trace
0.004485 job gang epoch 1 gang 0 incarnation 1: run 0 of its program is process 1499168, kept to memory node 0 and CPUs 0-7,16-23
0.004730 job gang epoch 1 gang 0 incarnation 1: run 1 of its program is process 1499169, kept to memory node 1 and CPUs 8-15,24-31
```

A run has the CPUs of its node that the launcher itself may use, and every
page it is first to write is on the node and on no other. The launcher starts
the run so, and everything the run starts inherits both. The program needs no
change: a member counts the CPUs of its node as all there are, and its pages
are on the node whichever of its threads writes them first.

Two kinds of memory are not a run's own. A page of a file that was in memory
before the run came to it stays where it is, so two runs of one program share
its text and a data file both read. And one member writes a
[slot of their route](#how-a-payload-crosses) and the other reads it, so a
page of it is on the node of one of the two.

- **The runs take the nodes in order.** Run 0 of gang 0 has the first node,
  and the runs of each gang after it follow. An incarnation of a gang that
  starts again has the nodes its gang had.
- **A node counts when the launcher can use it.** It has memory, the
  launcher's control group may allocate from it, and the launcher's own CPUs
  hold one of the node's. A memory policy the launcher runs under itself, as
  `numactl --membind` gives one, does not count: a run is put under its own. A
  launcher that was itself moved to one node has that one node to give,
  whether `taskset`, a batch system or a daemon such as `numad` moved it.
  Start it with the CPUs the gang is to have, as `taskset -c 0-31
  clumsy-gang ...` does on a machine of 32.
- **A job with more runs than nodes is refused**, before anything starts and
  with status 78. No two runs of a job share a node, and two jobs on one host
  both begin at its first node unless each launcher is started on other CPUs:

  ```text
  clumsy-gang: the job has 2 runs of its program to keep to a memory node each, and its launcher has one memory node to give: node 1 with CPUs 8-15,24-31
  ```

- **A member that fills its node is out of memory.** The kernel reclaims
  memory on the node, and failing that ends a process, rather than place a
  page on another node: what [`PagePolicy::Bind`](index.md#where-a-domains-memory-goes)
  is for one block, for everything the member allocates.
- **A slot is on no chosen node.** A run takes its slot when it arrives, so
  a `--member SLOT:NAME=VALUE` does not say which node that member is on.
- **What is kept is a run.** With `--starts 1` the one run of a gang has one
  node, and so has what it starts itself. A member that another service
  starts for it, as a step of a batch system is started, is no child of the
  run and keeps to what that service gives it.
- **A run is started on its node and not fenced in.** Whatever may set the
  CPUs of a process later can move it, a daemon that balances memory nodes
  for one, and so can the program itself.
- **Linux only**, and where a thread may set its CPUs and its memory policy.
  Elsewhere a job that asks for it is refused before anything starts. A
  Docker container with the default profile refuses it until it is given
  `--cap-add SYS_NICE`:

  ```text
  clumsy-gang: the launcher cannot keep a thread to memory node 0 and CPUs 0-7,16-23, as it would each run: Operation not permitted (os error 1)
  ```

## Read the record

A program that was started beside a gang without its invitation computes the
same numbers alone, so a right answer does not show that a gang ran. The
launcher's record does. With `--record` the launcher writes one line per slot
to standard error when a gang incarnation has ended, however it ended:

```console
$ CLUMSY_DEVICE=cpu clumsy-gang --slots 2 --record -- target/debug/examples/mesh_mlp
clumsy gang: record of job gang epoch 1 gang 0 incarnation 1: slot 0 was process 302424 on node-a at 127.0.0.1:49542, listened at 127.0.0.1:43163, sent 128 bytes, received 128 bytes and finished
clumsy gang: record of job gang epoch 1 gang 0 incarnation 1: slot 1 was process 302425 on node-a at 127.0.0.1:49544, listened at 127.0.0.1:36797, sent 128 bytes, received 128 bytes and finished
```

The lines of a gang are written when that gang has ended: after everything
its own members print, unless one of them was not seen gone.

A line says the process and the host the member said it is, the address its
lifeline came from, where it listened for its sessions, the bytes its
transfers sent and received, and how it left: `finished`, `was refused` or
`failed` with what the member said, `left without a word`, `was hung up on`
when the launcher ended it, or `was not seen gone`, which also follows what a
member said before it stayed. A slot nobody arrived for `was not taken`.

The record is the evidence that one gang ran, and not as many programs alone:
every slot is on a line once, each with a process of its own and `finished`,
and the bytes sent add up to the bytes received. How many bytes a member
moves is its program's: a member that only sends shows none received, and the
one member of a gang of one shows none at all. A process that ran the program
without arriving is on no line. Neither is one that arrived and was turned
away. When it held the invitation of this incarnation the gang fails over it,
and the launcher names it in the reason.

The bytes are those of the transfers a member sent and received in full
chunks, as its last sign of life said. The sums agree when every line says
`finished`, because a member finishes only once each of its peers has said
goodbye. They need not when a member was lost: it may have moved a tenth of a
second more than its line says, and what one member counts as sent its peer
may never have landed. In a job of several gangs a member's bytes include
what it exchanged with the other gangs, so the sums are taken over every line
of the job and need not agree over one gang.

## Read the trace

The record says who the members were once a gang has ended. With `--trace
FILE` the launcher also writes what it learns while the job runs, one line
for each thing, as it learns it:

```console
$ CLUMSY_DEVICE=cpu clumsy-gang --slots 2 --trace job.trace -- target/debug/examples/mesh_mlp
$ cat job.trace
0.000004 job gang: begins: gangs 1, slots 2
0.000023 job gang: epoch 1 begins
0.000135 job gang epoch 1 gang 0 incarnation 1: begins, its lifelines at 127.0.0.1:35429 and its meeting point at 127.0.0.1:39231
0.000344 job gang epoch 1 gang 0 incarnation 1: run 0 of its program is process 831855
0.002728 job gang epoch 1 gang 0 incarnation 1: run 1 of its program is process 831856
0.003382 job gang epoch 1 gang 0 incarnation 1: slot 0 is seated, process 831855 on node-a at 127.0.0.1:38072
0.003894 job gang epoch 1 gang 0 incarnation 1: slot 1 is seated, process 831856 on node-a at 127.0.0.1:38084
2.242479 job gang epoch 1 gang 0 incarnation 1: every member is told to go
2.243972 job gang epoch 1 gang 0 incarnation 1: slot 0 has finished
2.243972 job gang epoch 1 gang 0 incarnation 1: slot 1 has finished
2.244674 job gang epoch 1 gang 0 incarnation 1: slot 0 is gone: it finished
2.244674 job gang epoch 1 gang 0 incarnation 1: slot 1 is gone: it finished
2.246617 job gang epoch 1 gang 0 incarnation 1: run 0 of its program left with exit status: 0
2.246630 job gang epoch 1 gang 0 incarnation 1: run 1 of its program left with exit status: 0
2.246642 job gang epoch 1 gang 0 incarnation 1: every member has finished
2.248704 job gang epoch 1 gang 0 incarnation 1: its members are hung up on
2.248709 job gang epoch 1 gang 0 incarnation 1: ends: finished
2.248745 job gang: ends: finished
```

A line is the seconds since the launcher began, then what the line is about,
a job or one incarnation of a gang, then what happened to it. A gang that
fails has a line with what it failed over, then the hang-up, each run of its
program that was asked to end or killed, each member as it is gone with how
it left in the words of the [record](#read-the-record), a member that was
not seen gone, and the restart. A member that
[holds at a point](#hold-a-member-at-a-point) has a line when it holds and
one when it is released.

The times are the launcher's own, counted on a clock that does not jump, and
no time of another host is in the file. The launcher hears of a member over
that member's lifeline, so a line about a member has the time the launcher
heard it, which is later than when it happened by the way between them. What
the launcher's thread of the lifelines saw is written when the launcher next
looks at that gang, with the time it was seen. That is milliseconds later as
a rule and seconds while the launcher ends another gang, so a line can be
older than the one before it: sorted by their times, the lines are in order.
The file is made anew by each launch. A line that cannot
be written is left out, and nothing the launcher decides reads the trace.

The trace is the launcher's alone, and in its words. Built for it and asked
to, the launcher and the members also write what they did as
[spans of one trace](#follow-a-job-across-its-processes).

## Follow a job across its processes

Built with the feature `fastrace-enable`, the launcher and the program of a
gang collect [fastrace](https://docs.rs/fastrace) spans that belong to one
trace, and a process that is asked to writes its own into a file. The
directory is the one `CLUMSY_GANG_SPANS` names, which is made when it is not
there:

```console
$ cargo build --locked -p clumsy-runtime --features fastrace-enable --bin clumsy-gang --example gang_paces
$ CLUMSY_GANG_SPANS=$PWD/spans target/debug/clumsy-gang --slots 2 --setting rounds=3 -- target/debug/examples/gang_paces
$ ls spans
node-4101-18f3c2928d5df339.jsonl  node-4107-18f3c2928ea23ed2.jsonl  node-4108-18f3c2928ea3a78a.jsonl
```

A file is named for the host and the process that wrote it and for when it
was made, and no file that is there is written over. So the processes of a
job share one directory, on one host or on a file system their hosts share,
and so do the jobs that come after. Each process looks for a directory that
is not absolute from where it runs. A line is one span, a JSON object with
the fields of a [raw record](../development/profiling.md#stream-raw-records-to-json-lines).
The file holds every span its process collects, those below among them.
When [native GPU recording](../development/profiling.md#record-gpu-activity)
is on, keep each `.jsonl.gpu` attachment next to its `.jsonl`. Read only
`*.jsonl` as text. Join submissions by trace and parent; device counters
are independent intervals in the same process file, not children of a pass.
To see overlapping work, [convert the whole directory to Perfetto](../development/profiling.md#open-a-trace-in-perfetto)
and follow a `gang.announce` flow across slots. See also
[how to follow a wait to the peer's kernels](../development/profiling.md#follow-a-waiting-member-to-its-peer).

| Span | Written by | Under | What it holds |
| --- | --- | --- | --- |
| `gang.job.begins` | The launcher | Nothing: it begins the trace | The job and how many gangs it has. It takes no time and is written as the job begins |
| `gang.job` | The launcher | `gang.job.begins` | The same, for as long as the launcher has the job. Its events are what the [launcher's trace](#read-the-trace) says of the job, a gang that starts again among them |
| `gang.incarnation.begins` | The launcher | `gang.job.begins` | The job, the gang, the epoch and the incarnation. It takes no time and is written as the incarnation begins |
| `gang.incarnation` | The launcher | Its `gang.incarnation.begins` | The same, for as long as the launcher has the incarnation. Its events are what the launcher's trace says of it: who was seated, who left and how, what it failed over |
| `gang.join` | Each member | The `gang.incarnation.begins` of the incarnation it was seated in | The same and the slot, from the call of `join` until the member is in session with every other member, or `join` fails |
| `gang.agree` | Both ends | [Where the caller is](#where-a-span-goes) | One agreement with one peer: `what` is compared and how many `bytes` of it |
| `gang.send`, `gang.receive` | The end that sends, the end that receives | Where the caller is | One transfer with one peer: its `label`, the `bytes` asked for and how many `moved` |
| `gang.announce` | The member that announces | Where the caller is | One call of `begin`, until the announcement is handed over for every other member, which does not say that they heard it: the `pass` and the `bytes` of its note |
| `gang.gather`, `gang.call` | Each member of the hub, each member of another gang | Where the caller is | Joining the [cohort](#run-several-gangs-as-one-job), from the call until the member holds the sessions it gathers or the session to the hub it calls |
| `gang.window` | The member of the hub that opens a window | Where the caller is | The opening of a window, from when its gangs are sealed until that member has handed it to the gangs in its own slot and to the other members of the hub, or has lost the ones it could not reach: the `window`, its `generation` and `state`, how many `gangs` it is sealed with, the gangs that are `taken_back` with it and the `bytes` of its note |
| `gang.report` | Every member but the one that opened the window | The `gang.window` of the window | One call of `report`: the `window`, its `generation`, the member's own `finding` and the `bytes` of its note. A member of the hub hears the gangs in its slot first |
| `gang.decide` | The member that opened the window | The `gang.window` of the window | One call of `decide`, from the wait for the reports until the outcome is handed on: the member's own `finding`, the `verdict` (`commit`, `skip` or `void`) and the `bytes` of the note on it |
| `gang.outcome` | Every member but the one that opened the window | The `gang.window` of the window | One call of `outcome`, the wait for the decision: the `verdict` and the `bytes` of its note. A member of the hub hands the decision on to the gangs in its slot before the call ends |
| `mesh.forward`, `mesh.backward` | Each member | The `gang.announce` of the pass or the `gang.window` of the window it runs under, and where the caller is for a pass with neither | One direction of a pass of a [region](../tensors/mesh.md) at one coordinate: `pass` and `coord` |
| `mesh.transition` | Each member | The direction it belongs to | One exchanging transition of that pass: `pass`, `coord`, the `entry` of the row and its `kind` |
| `mesh.checkpoint` | Each process that stands | The `gang.window` of the window | Its part of a [checkpoint](../training/mesh-training.md#take-a-checkpoint), from reading its stores until it has the decision: the `window`, the `version` and `cursor` it is of, and whether it was `kept`, with the `cause` when it was not |
| `mesh.publish` | The process that decides the window | The `gang.window` of the window | The publication of a checkpoint, in which that process sees that the parts are one state, lists them and marks the window in the lineage: whether it was `kept`, with the `cause` when it was not |
| `mesh.restore` | Each process of a gang that is [taken back](../training/mesh-training.md#take-a-lost-gang-back) | The `gang.window` of the window that takes it back | The restore of the checkpoint of window `base`, and the `version` and `cursor` it leaves the process at |

An event has the time the launcher wrote it. Where the launcher's trace has
the earlier time [something was seen](#read-the-trace), the event has that
time as its property `seen_unix_ns`, read from the clock when the event was
written: after the clock was set, it can come out later than the event.

An agreement and a transfer say `here` and `there`, the two ends in the words
their route has for them: `slot 0` within a gang, and a name with the gang in
it on a route between the gangs of a job. They and an announcement say how
they `ended`: `done`, `failed:` with the error, or `dropped`. An agreement
and a transfer have two times in nanoseconds beside their length. `turn_ns` is how long it waited
for the route, which carries one send, one receive and one agreement at a
time. `wait_ns` is how long it waited for its peer: a send to be asked for
each chunk, a receive for each chunk it asked for, the way between them
included, and an agreement for the peer's word.

What one member sends is what another receives, and the two spans say so: the
`label` is the same at both ends, and within a gang `here` and `there` change
places. A
label that is plain text is written as it is and any other in hexadecimal. A
transfer of a region has the 36 bytes of its key for a label: the pass, the
entry, the sender and the receiver.

```console
$ cargo build --locked -p clumsy-tensor --no-default-features --features fastrace --example mesh_mlp
$ CLUMSY_DEVICE=cpu CLUMSY_GANG_SPANS=$PWD/spans target/debug/clumsy-gang --slots 2 -- target/debug/examples/mesh_mlp
```

Each member's file then holds the two agreements on its rows, and for the
pass a `mesh.forward` with one `mesh.transition` under it and a
`gang.send` and a `gang.receive` under that, and the same under
`mesh.backward`. One more `mesh.forward`, of pass 0, has no transition under
it: it draws the weights. The spans of the tensor operations of the process
are in the file as well.

### Where a span goes

A span that another process writes under ends at once or soon, so it is
written while what it stands for still runs. The launcher makes two spans of
a job and two of each incarnation. One takes no time: it is written as the
job or the incarnation begins, and it is the one others write under. The
other lasts as long as the launcher has the job or the incarnation and holds
what the launcher says of it.

The launcher answers every program it seats with the context of the span its
incarnation began with, beside the bootstrap. A span of a member goes under
the span its caller runs in, when that span is of the job's trace: a
transition under its direction, a transfer under its transition. Any other
goes under `gang.incarnation.begins`, and says which member wrote it: the
job, the gang, the epoch, the incarnation and the slot. A span of another
trace that the caller runs in, as the one `clumsy_tensor::block_on` makes for
a program, is kept as a link.

A pass that a member [announces](#serve-requests) is one tree across the
gang. The announcement is a span, `gang.announce`, and it carries the context
of that span to every other member. Each direction of the pass goes under it
at every member, the one that announced among them, and says which member
wrote it. A span the caller runs in is kept as a link there. The announcement
ends when it has been handed over and not with the pass, so an announcer that
is lost during the pass has written it, unless it is lost within 50 ms of
announcing. A span of a program's own for its part of a pass is made with
`clumsy_runtime::gang::pass_span`, and what the program moves inside it goes
under it.

A window of one gang or several is such a tree across the job. The
member of the hub that opens it does so in a span, `gang.window`, and the
window carries the context of that span to every member of every gang it is
sealed with. What a member does of the window under the window's number goes
under it: `pass_span` with that number, and so each direction of a region
that is followed under it, each member's report on the window, its decision
and the wait for it, and in a job that
[trains](../training/mesh-training.md) the parts of a checkpoint, its
publication and the restore of a gang that is taken back.

These spans say how their step `ended`, as `done`, `failed:` with the error,
or `dropped` for a step that was given up before it ended: `gang.announce`,
`gang.gather`, `gang.call`, `gang.window`, `gang.report`, `gang.decide`,
`gang.outcome`, `gang.agree`, `gang.send`, `gang.receive`, `mesh.checkpoint`,
`mesh.publish` and `mesh.restore`. The other spans have no `ended`.

A process knows the span of the last 64 passes and windows it announced,
opened or took, by their numbers, and the last of a number is the one that
counts. Passes and windows share those numbers, and a window's number is the
cohort's, which counts from zero. A pass that takes the number of an earlier
one and is not announced itself goes under the earlier span: give it a
number that no announced pass and no window had.

A pass that no member announced, and that runs under no window, has no such
span: its directions go where the caller is, and those of two members are
tied by their pass number and by their transfers. So is a pass whose
announcer, or a window whose opener, was built without the feature.

Each of these spans is collected by itself and written when it ends, whether
or not the span above it has ended.

A launcher built without `fastrace-enable` answers with no context. The spans
of its members are then in no one trace: each goes under the span its program
runs in, and there is none where there is no such span. An announced pass
and a window are the exceptions. The announcement or the opening goes under
the span its program runs in, and what the other members do of the pass or
the window joins it there, in the trace of the member that announced or
opened it. One built with it answers whether or not it was asked to write its own
spans: members that write theirs are then in one trace, under spans that no
file holds. A member built without the feature takes no notice of what it is
answered, so the launcher and the program need not be built alike.

A process that no launcher seated has no trace of a job. Its spans go under
the span its caller runs in, and there are none where there is no such span.
The slices of a World alone hand their bytes over in memory, which is no
transfer and has no span.

A program writes its spans when it asks to: `gang_paces` and `mesh_mlp` call
`clumsy_runtime::gang::report_spans_from_env` and, before they leave,
`flush_spans`. `clumsy-gang` does the same for the launcher. The library
writes nothing by itself, and a process has one reporter: a program that
chooses another after the call has its spans go there. A span of a program's
own that is to go where these do is made with `clumsy_runtime::gang::span`.
A program of `clumsy-runtime` built with `fastrace` and without
`fastrace-enable` has the spans compiled in and nothing collects them; built
with neither, there are none, and the crate does not depend on fastrace. An
example of `clumsy-tensor` built with `fastrace` collects: that package
builds its examples and tests with the collector on.

### What a set of files does not tell

- A span is written within 50 ms of its end, and not before. A process that
  is killed loses the spans it was still in and those that ended in its last
  50 ms, and so does a member its launcher hangs up on: it leaves the moment
  it hears. A member that finds its launcher gone writes what had ended
  before it leaves, waits a second for that at most, and loses the spans it
  was still in.
- A launcher that is killed or interrupted has written `gang.job.begins` and
  the `gang.incarnation.begins` of every incarnation it started more than
  50 ms before, so what its members wrote is under spans its file holds. It
  has not written `gang.job`, nor the `gang.incarnation` of an incarnation
  that still ran: what it said of those is in its [trace](#read-the-trace),
  when it writes one.
- A process waits a second at most for its file to be made when it starts. A
  directory that has not answered by then is an error, and the process
  writes no spans.
- `flush_spans` waits a second at most. What a file system that does not
  answer has not taken by then is lost, and a line that could not be written
  ends the file: one line on standard error says so.
- A member tells its launcher why it leaves before it waits for its spans.
  `clumsy_tensor::block_on` flushes as it returns, so a program that leaves
  over an error tells its launcher inside what it hands to `block_on`, as
  `mesh_mlp` does.
- The flush of `clumsy_tensor::block_on` waits until the trace is written in
  a process that no launcher seated, and thirty seconds at most in a member.
  A gang that has failed is hung up on two seconds later, but a member that
  has finished is [left alone](#what-ends-a-gang) while it shows signs of
  life, so one that waited without end for a directory that does not answer
  would hold its job without end. What is not written by then is lost.
- The times are those of each host's clock. Nothing here orders what
  happened on one host against what happened on another.

Nothing the launcher or a member decides reads a span.

## Hold a member at a point

Some faults only count when they land between two steps that follow each
other in no time: after a launcher has looked at its lineage and before it
has written to it, for one. A *point* is such a place with a name. The code
passes it in one branch, and a job that is run to see how it takes a fault
there asks for its members to hold at it:

```console
$ clumsy-gang --slots 2 --hold 1:the.point -- member &
clumsy gang: job gang epoch 1 gang 0 incarnation 1 slot 1 holds at the.point
$ kill -USR1 $!
```

`--hold POINT` holds every member that reaches the point, `--hold
SLOT:POINT` the member in that slot of every gang, and `--hold POINT=MS` has
a member go on by itself after that many milliseconds. A member that holds
tells its launcher, which says so in one line on standard error. `SIGUSR1`
to the launcher releases everything it has said holds: a member that comes
to hold later, at the same point again for one, waits for the next signal.
The signal goes to the launcher alone, as `$!` names it here: one sent to
its whole process group, which `%1` names in a shell that controls its jobs,
reaches the members too and ends them. A release and a hold with a time both
wait while the launcher ends another gang. A launcher that was given no
`--hold` leaves the signal alone, and it ends that launcher as it ends any
program.

A point does nothing but that. No member kills, stops or delays itself, and
what happens to one that holds, a kill or a pulled cable, is done from
outside, as [`cargo xtask gang-fault`](#hurt-a-gang-on-purpose) does it. A
hold moves no deadline either. A member that holds is idle: its launcher
does not take it for stuck, and a peer whose wait on it has a deadline gives
up at that deadline. A member of the hub waits for a spoke that long, and a
spoke waits for its hub as long as their session stands. A member that no
launcher stands by holds nowhere.

A program names the points between its own pieces with `Attempt::point`:

```rust,ignore
attempt.point("checkpoint.written").await?;
```

The runtime has these of its own. The last one holds the launcher itself:

| Point | Who passes it | Where |
| --- | --- | --- |
| `cohort.call.before` | a member of a gang other than the hub | Before it calls the hub's member in its slot, which waits for the call while it gathers, up to the rendezvous deadline |
| `window.share.before` | the same member, in a [window](#run-several-gangs-as-one-job) | Before joining the reduction of an entry |
| `window.result.after` | the same member | Once it holds the result of that reduction |
| `window.outcome.after` | the same member | Once it has the decision on the window |
| `window.hub.result.before` | the hub's member in a slot where a spoke reduces | Before asking the reducer for the result, without holding up the hub's outgoing share |
| `mint.looked` | the launcher of a job with a [lineage](#keep-a-lineage) | Between its look at the epochs of the lineage and the link of the record of the next one. A second launcher that begins an epoch meanwhile takes the name, and the one that held begins nothing |

A [mesh program](../tensors/mesh.md#replicas-in-gangs) passes a point with
`World::point`, which a process alone goes straight through. The step driver
of `clumsy-nn` has one point of its own, `checkpoint.manifest.after`, where
[a checkpoint](../training/mesh-training.md#take-a-checkpoint) has its
manifest and not yet its mark.

A name that no member passes holds nobody. A program that launches a job
itself gives the holds in `Job::holds` and releases them with
`clumsy_runtime::gang::release`.

## Hurt a gang on purpose

Most of what this page says of a fault is checked by doing it. `cargo xtask
gang-fault` runs a gang of two whose members exchange blocks for a minute,
[`gang_paces`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-runtime/examples/gang_paces.rs),
does one thing to it from outside, and holds how the job ends against the
[statuses and the failure budget](#what-ends-a-gang): the launcher's status,
the cause it names, its record, the time from the fault to the end, and
whether a process is left.

```console
$ cargo xtask gang-fault host stop-member
host stop-member: a gang of two, started by the launcher
  ok    the launcher left with status 1 (exit status: 1)
  ok    its cause says `slot 1 has been silent for 2s`
  ok    the launcher left 5.49 s after the fault, and the guide gives it 9.0 s
  ok    its record says slot 1 `was hung up on`
  ok    every process is gone
        clumsy-gang: slot 1 has been silent for 2s, process 390136 on node-a
        record: slot 0 was process 390135 on node-a at 127.0.0.1:35540, listened at 127.0.0.1:44035, sent 5120 bytes, received 5120 bytes and was hung up on
        record: slot 1 was process 390136 on node-a at 127.0.0.1:35548, listened at 127.0.0.1:45129, sent 5120 bytes, received 5120 bytes and was hung up on
```

The first word is the place, the second the fault. Without a fault the
command runs every fault the place has, and it fails when one check of one
of them does.

| Place | The gang |
| --- | --- |
| `host` | Every process on this host, over its loopback |
| `netns` | The launcher and slot 0 in one network namespace, slot 1 in a second, and a virtual pair between them. The command makes both and removes them, which takes `sudo` without a password and `ip` |
| `containers` | The launcher and slot 0 in one container, slot 1 in a second, each with a host name and a count of processes of its own, and a virtual pair between them. The command makes both and removes them, which takes Docker on this machine and what `netns` takes |
| `slurm` | The two containers as the two nodes of a Slurm cluster, the first its controller as well. The launcher runs in the first and starts both members as one step, with `srun`. Takes what `containers` takes, and Slurm with munge under this machine's `/usr` |
| `guests` | The launcher and slot 0 in one guest under KVM, slot 1 in a second: two machines with a kernel and a clock each, and a link between their emulators that nothing of this machine is on. The command boots both from one image that it makes and removes. Takes `/dev/kvm`, `qemu-system-x86_64`, `busybox`, `mke2fs`, `setpriv` and a kernel image named with `--kernel`, and no root |

| Fault | What is done | How the job has to end |
| --- | --- | --- |
| `none` | Nothing | Status 0, and the [record](#read-the-record) of one gang: both slots, two processes, the bytes of every round both ways, in every place but `host` a member at each address, and in `containers`, `slurm` and `guests` each on a host of its own. When a shell starts the members, a second gang follows in every place but `guests`, in which it hands the invitation to slot 0 only: status 1, slot 1 `was not taken`, and the program that was not invited says it is alone |
| `kill-member` | Slot 1 is killed | Status 1, and the cause names slot 1 |
| `stop-member` | Slot 1 is stopped | Status 1 when the launcher started the member, which it kills. Status 75 when a shell did: the member is named and is still there. Continued, it leaves by itself. In `containers` its container is killed instead, which ends it. In `slurm` the step ends with the launcher's run of `srun`, the stopped member with it: status 1 |
| `kill-launcher` | The launcher is killed. Where the launcher started the members, slot 1 is stopped first | Every process of the job is gone, the stopped member with it |
| `stop-launcher` | The launcher is stopped until its members are gone | Both members are gone after two seconds, and the launcher leaves with status 1 once it is continued |
| `cut-link` | Every place but `host`: the link of slot 1's namespace is taken down, in `guests` its guest's end of the link by its emulator | Status 75. Slot 1 is named, and leaves by itself after two seconds |
| `kill-node` | Every place but `host`: the link is taken down and every process in that namespace is killed, in `containers` and `slurm` by `docker kill`. In `guests` the emulator of slot 1's guest is killed | Status 75, and slot 1 is named |

`guests` has `none`, `cut-link` and `kill-node` and no other fault: a guest
shows this machine no process to kill or to stop.

`--started-by run` has one shell start both members, as a batch step would,
where the launcher runs the program once per slot otherwise. In every place
but `host` a shell always does. `--verbose` prints everything the launcher
and the members wrote.

In `containers` the shell starts slot 1 with `docker exec`, which is told to
hand on `CLUMSY_INVITATION` and `CLUMSY_SLOT` and stays for as long as that
member: the shape of a remote shell, and of a batch system's step. The
containers run an image without a file of its own, on this machine's `/usr`
and the launcher and member that were built here, so nothing is pulled. The
first container has the Docker socket, for that one `docker exec`.

In `slurm` the shell is `srun`, and a member's rank in the step is its slot.
Each container is made a node first: it gets a key of the cluster, a
configuration that names both nodes by their addresses on the link, and the
daemons of Slurm and munge from this machine's `/usr`, which the containers
are privileged for. On Ubuntu `apt-get install --no-install-recommends
slurm-wlm munge` provides them. Those daemons are the place's and no part of
the job: a row does not count them among the processes that have to be gone.
A member's output reaches the launcher through `srun` there, so
`kill-launcher` and `cut-link` do not look for a member's last line, which
is lost with the `srun` or with the link: `cut-link` times the process of
the member that was cut off instead. The launcher of a row runs in the first
container and outside any job, around `srun`, which is not where
[a batch script](#under-slurm) has it. Every row but `cut-link` and
`kill-node`, which leave the controller a node it cannot reach, also waits
until the controller has no job left.

In `guests` each member has a machine to itself. The command makes one image
of some twenty megabytes, with `busybox` for a userland, the launcher, the member
and the libraries they load, and boots two guests from it, read only, each
with one processor. Their link joins the two emulators and nothing else. The
first guest runs the launcher, whose shell hands the invitation to a
listener in the second, `nc`, which starts slot 1 there. The connection
stays for as long as that member: a remote shell once more. Nothing in a guest is a process of
this machine, so a row reads what the guests write on their serial lines:
everything the launcher and the members wrote, the launcher's status, and
when slot 1 was there and when it was gone. `cut-link` has the emulator take
the second guest's end of the link down, which that guest's kernel sees as a
cable that was pulled. `kill-node` kills that emulator: the guest is gone
between two instructions, and nothing closes its connections.

The guests load no module, so the kernel image has to have virtio block,
virtio net and ext4 built in, and the user that runs the command has to be
able to read it. A guest that does not come up ends its row with everything
it wrote. The image inside Ubuntu's kernel package is such a kernel, and
comes out of the package without an installation. The place ran with QEMU
8.2 and the kernel 6.8 of Ubuntu 24.04:

```sh
sudo apt-get install --no-install-recommends qemu-system-x86 busybox-static
mkdir -p /var/tmp/gang-guests
cd /var/tmp/gang-guests
apt-get download "$(apt-cache depends linux-image-generic | awk '/Depends: linux-image-[0-9]/ { print $2 }')"
dpkg-deb --extract linux-image-*.deb .
cd -
cargo xtask gang-fault guests --kernel /var/tmp/gang-guests/boot/vmlinuz-*-generic
```

`--wire PORT,PORT` joins the two namespaces or containers by two ports of
this machine in place of the virtual pair, one port in each, so that every
byte between the members crosses the cable between them:

```sh
cargo xtask gang-fault containers --wire eno1,eno2
```

Both ports have to be set down, without an address and in no bridge or bond.
They come back to the network namespace the command runs in when a fault is
done, as they were, and a row names the ports it ran over. The command waits
for each port to see a carrier, for a minute at most: a pair takes a few
seconds to agree each time, and now and then several times that. A carrier
does not show that the two see each
other: two ports of one switch pass as well, and the gang then crosses the
switch.

A container shows two things the other places do not:

```console
$ cargo xtask gang-fault containers stop-member
containers stop-member: a gang of two, started by one run of a shell
  ok    the launcher left with status 75 (exit status: 75)
  ok    its cause says `slot 1 has been silent for 2s`
  ok    its cause says `not seen gone`
  ok    the launcher left 9.05 s after the fault, and the guide gives it 9.0 s, which a row may be over by 0.5 s
  ok    its status came 2.00 s after it, through what started the launcher, which may hold it for 2.0 s
  ok    its record says slot 1 `was not seen gone`
  ok    the stopped member is still there
  ok    nothing else is there
  ok    its container killed, it is gone, 0.09 s later
```

The launcher is gone within its budget, and `docker exec` hands its status
on two seconds later: the `docker exec` that waits for the stopped member
still holds the launcher's output, and Docker waits that long for it. A row
times the launcher by its process. A status that came more than half a
second after it is held against those two seconds in `containers`, and fails
the row in the other places, where nothing holds one back. The stopped
member is then ended by the kill its place has, `docker kill` of its
container, where the launcher could only name it.

Who started a member decides the status under `stop-member` only: a launcher
kills its own run and is done after five and a half seconds, and can only
name a member that something else started, which takes the whole budget of
nine. Under `kill-member` it shows in the cause, which has the status of a
run of the launcher's own and `left without a word` for any other member.
Under `kill-launcher` it shows in what ends a member: the host, or the member
itself, which says so. A cut link and a killed namespace take those nine
seconds too, and look the same from the launcher: it cannot tell a host that
is gone from one it cannot reach.

A time may be half a second over its budget, for the signs of life that are a
tenth of a second apart, and the row says so when it is. Two rows of the
[budget table](#what-ends-a-gang) are not among the faults: a member that
runs and moves nothing, and one that has finished and stays silent. The
tests of the runtime run the first. Of the second they check the rule alone:
no test waits out its thirty seconds.

The command runs on Linux and on one machine. A run that is interrupted
leaves what it had. Under `guests` that is its directory in the temporary
directory, `gangfault-` with its process number and `-guests`, which nothing
removes afterwards. Its emulators end with the command, however it ends. In
`netns`, `containers` and `slurm` it is its two
namespaces, named `gangfault-` with its process number, and under
`containers` and `slurm` two containers of the same names. The next run of
any of those places removes the namespaces with whatever is in them, and the
next run under `containers` or `slurm` the containers. A port of `--wire` that was left in one comes
back first, before the run looks for its ports, so the same command works
again. A namespace whose port does not come back is kept, and the run ends
with its name. Do not delete such a namespace by hand: a port that is in a
namespace as it goes is handed to the machine's first network namespace,
which is out of reach of a command that runs in a container. Under
`host` it may be a launcher or a member it had stopped, which nothing looks
for afterwards. `containers` and `slurm` keep their image, `clumsy-gang-fault-root`,
which holds directories and links and no file: `docker image rm` removes it.

## How a payload crosses

A transfer crosses in chunks of 4 MiB, and a receiver asks for four ahead, so
the next chunks are on their way while one lands. Once a chunk of a transfer
has crossed in the memory two cards lend each other, its next chunks are as
long as that memory holds: 32 MiB, or what
[`clumsy.gang.card.chunk_bytes`](../kernels/build-configuration.md#how-a-route-carries-its-chunks)
set when the program was built. A receiver that may be sent such chunks asks
for the first chunk alone when what follows it is longer than a slot, since
where that one crossed says how long the next may be. A sender hears what
it is asked for and fills the next chunk while a finished one is on its way,
and a card copies the chunks it has heard of one behind the other; they land
in the order they were asked for.

Budget four numbered 4 MiB host regions per direction per peer, independent of
the ordinary GPU cache. `World::host_staging_bytes()` counts the two lane
mappings once per peer in this process (32 MiB). When both ends share them,
count the pair only once for physical host memory. A credit can still authorize
a peer write even if the local card is idle. Local transfers cannot use these
regions. Each participating GPU backend registers a lane's backing on first
use, even when multiple execution owners use the lane. Direct card copies do
not stage their payload here.

Two members whose session joins **one address** are on one host and in one
network namespace. Each lends the other four slots of memory that both map,
made once while the session opens. A chunk is written into a slot and read
from it, and only the words that ask for it and say it is filled cross the
session. Every other pair carries each chunk as bytes, through its session
unless the program was [built to carry them over a
fabric](#carry-chunks-over-a-fabric): two hosts, and two members that a
`--wire` or two network namespaces join, whose payload so stays on their
link.

A pair decides while its session opens, before any payload, and no transfer
is tried again another way. The slots are memory that is written again for
the next chunk. The order of the route alone keeps a writer out of a slot
that is read: the file behind the slots is sealed in its length and in
nothing else.

A pair on one address that cannot share its slots carries bytes like any
other pair. The end whose own step failed says so in one line on standard
error, once for its process and with the reason, because nothing else would
show that it is slower than where it runs allows:

```text
clumsy gang: slot 1 and slot 0 are joined by one address and share no memory, so their chunks cross as bytes: it could not take the other end's slots: a file of slots is not sealed in its length
```

Two members that share their slots and each named a card as they
[entered](#write-a-program-for-a-gang) also try to lend each other memory of
those cards while the session opens. Each allocates room for four chunks on
its card, 128 MiB unless
[`clumsy.gang.card.chunk_bytes`](../kernels/build-configuration.md#how-a-route-carries-its-chunks)
set another length, and
hands the other a descriptor for it, each maps what it was handed, and both
check a pattern that was written through the mapping over the first and the
last 4 KiB of the room for each chunk. A chunk of a tensor on
the sender's card that lands in a tensor on the receiver's then crosses in
that memory: the sender's card copies it in and the receiver's card copies it
out, and no host memory is in between. Every other chunk of the pair crosses
in a slot as before. So does a chunk shorter than 1 MiB, a length that
[`clumsy.mesh.card.min_chunk_bytes`](../kernels/build-configuration.md#how-a-route-carries-its-chunks)
sets when the program is built. A pair that linked and hands over short
tensors alone therefore moves nothing from card to card, and nothing is wrong
with it.

A tensor of 4 MiB or more that lands on the card of a linked pair is copied
once, not twice. Its card lends memory for that tensor alone and hands the
sender a descriptor for it with the first credit, the sender's card writes
the tensor there, and the tensor that lands is that memory: the receiver
copies nothing out. A chunk the sender does not write there, because its
tensor is in host memory or the chunk is shorter than 1 MiB, comes in a slot
and is uploaded into the same memory. When the tensor is dropped the memory
waits for the next tensor of as many bytes from that peer, because lending
memory and letting it go cost more than the copy they save. A member keeps
up to 1 GiB waiting for each direction of a pair and lets go of what has
waited longest. A HIP member under ROCm older than 7.12.0 cannot let go:
there a card holds what its process borrowed until the process ends,
whatever the process unmaps. Such a member keeps all that it may lend again,
and lends up to 1 GiB in all for each direction: after that a tensor lands so
only where memory of its length waits, and every other lands as a shorter one
does. A member asks the runtime it loaded which rule is its own, so two
members on one HIP card are to load one ROCm release.
[`clumsy.mesh.card.idle_block_bytes`](../kernels/build-configuration.md#how-a-route-carries-its-chunks)
sets that length. Memory that a member lets go of stays on its card until
the sender has unmapped it, which the sender does with the next tensor it
sends that way.

So for each direction of a pair a member's card holds lent, at rest, the
memory that waits, up to 1 GiB, and what the member let go of and the sender
has not unmapped yet. At its peak it holds the memory of every live tensor
that landed so as well. No setting bounds what live tensors hold or what
waits for the sender to unmap it: a program that keeps the tensors it
receives keeps their memory lent, and one that drops them and is sent no more
that way keeps what it let go of until the route ends. Under ROCm older than
7.12.0 a HIP member's card holds all that it ever lent for that direction, at
rest as at its peak. A
card lends whole units of its own, so memory may be longer than its tensor.
Beside this each end holds the memory
[it lent as the pair linked](../kernels/build-configuration.md#how-a-route-carries-its-chunks),
128 MiB unless the build set another length.

A sender whose card set out to map what it was lent and
could not says so in one line on standard error, once for its process, and
its tensors land through the memory the pair lent each other when it linked,
as a shorter tensor does. So does a member whose card set out to lend memory
for a tensor and could not.

Two members on one card can link. Two CUDA cards link where the driver
lets one reach the other. On HIP only two members on one card do. A CUDA and
a HIP card never do, and neither do two HIP cards or two CUDA cards that
their driver keeps apart, which is no failure and prints nothing: two
pairs of RTX 4090 were such, one under a host bridge and one across two. A pair that set out to link
and could not says so in one line on standard error, once for its process.
`World::card_bytes()` counts what crossed from card to card,
`World::block_bytes()` how much of it this process received in the tensor it
is, `Route::apart()` says why a pair did not link, and
[`clumsy.gang.cards`](../kernels/build-configuration.md#how-a-route-carries-its-chunks)
builds a program that never links.

The example `mesh_rate` [times the route](#compare-rates-on-one-host).
Its first slice sends the second tensors of
one size after another, and the second prints how fast they landed, how many
of their bytes crossed from card to card and how many of those it received in
the tensor they are. With `enters=host` its members
name no card as they enter, so the same tensors cross in the host memory of
the route, in the same build. A tensor shorter than 1 MiB crosses there in
both runs unless the example was built with
`CLUMSY_CONFIG_SET=clumsy.mesh.card.min_chunk_bytes=0`:

```console
$ cargo build --locked -p clumsy-runtime --bin clumsy-gang
$ cargo build --locked -p clumsy-tensor --features cuda --example mesh_rate
$ target/debug/clumsy-gang --slots 2 --setting device=cuda -- target/debug/examples/mesh_rate
$ target/debug/clumsy-gang --slots 2 --setting device=cuda --setting enters=host \
    -- target/debug/examples/mesh_rate
```

`Route::staged()` tells a program whether a route carries its chunks as
bytes, and why, and `Route::fabric()` names the fabric that carries them when
one does. [`clumsy.gang.route`](../kernels/build-configuration.md#how-a-route-carries-its-chunks)
builds a program whose routes all carry bytes.

A route keeps its slots for as long as it stands, 16 MiB each way, of which a
page counts once it was written. A pair that linked keeps what each
member allocated on its card, 128 MiB by default, for as long too, whether or not a tensor ever
crosses there, and outside the pool its tensors come from. A session that carries chunks as bytes in
its stream keeps up to 32 MiB of buffers for the frames it reads besides.

### Compare rates on one host

For a local TCP comparison on Linux, give `gang_rate` and `mesh_rate` the same
pair of CPUs every time. In `lscpu`, look for two allowed CPUs with **different
core IDs but the same last-level cache ID and memory node**. CPUs 2 and 3 are
an example. Neighbouring numbers need not mean neighbouring cores.

```console
$ taskset -pc $$
$ lscpu -e=CPU,CORE,SOCKET,NODE,CACHE
$ CLUMSY_CONFIG_SET=clumsy.gang.route=Staged \
    cargo build --release --locked -p clumsy-runtime --bin clumsy-gang --example gang_rate
$ taskset -c 2,3 target/release/clumsy-gang --slots 2 --setting sizes=4194304 \
    --setting landing=kept -- target/release/examples/gang_rate
```

This times 4 MiB transfers over the TCP stream, reusing the receiving buffer.
Put the same `taskset` before the launcher for `mesh_rate`, even for tensors
on a card. To measure that stream rather than shared slots, build the **member**
with `clumsy.gang.route=Staged`. `enters=host` alone does not turn off shared slots.

The members inherit a **set** of CPUs, not one each. On Linux both examples
print each member's allowed CPUs before timing. This is not a record of where
it ran. With CPUs 2 and 10 allowed on a Ryzen 9 9950X3D2, both members
sometimes ran on CPU 10 and sometimes on opposite sides of the L3 and NUMA
boundary. The TCP reader runs on its member's runtime thread, so it moves with
that member. Restricting the pair to CPUs 2 and 3 kept both on the same side.

To fix each member to one CPU, let [one run start both](#start-the-members-anywhere):

```console
$ target/release/clumsy-gang --slots 2 --starts 1 --setting sizes=4194304 \
    --setting landing=kept -- sh -c '
      CLUMSY_SLOT=0 taskset -c 2 "$@" & sender=$!
      CLUMSY_SLOT=1 taskset -c 3 "$@"; status=$?
      wait "$sender" && exit "$status"
    ' pair target/release/examples/gang_rate
```

Moving only the receiver across that boundary slowed both examples. These
are ranges across runs on that host, in the release profile over staged TCP:

| Transfer | Both allowed 2,3 | Sender 2, receiver 3 | Sender 2, receiver 10 |
| --- | ---: | ---: | ---: |
| `gang_rate`, 4 MiB, mean of 256 transfers, six runs | 295–351 µs | 288–395 µs | 554–659 µs |
| `mesh_rate`, 256 MiB, median of 32 tensors, four runs | 26.02–26.15 ms | 25.82–26.05 ms | 46.38–46.82 ms |

Both slices used one RTX 4080 (`sizes=268435456`, `budget=8589934592`).
Affinity doesn't reserve a core or eliminate other load: with just eight
tensors one run under the `2,3` mask had a median of 59.7 ms.

Record the placement with the rates. To measure a pair *across* nodes, choose
one CPU on each explicitly or use [`--memory-node-per-run`](#keep-each-member-to-a-memory-node)
with two runs. That option also places memory; it is a different experiment.

### Carry chunks over a fabric

A program built with
[`clumsy.gang.transport`](../kernels/build-configuration.md#how-a-route-carries-its-chunks)
set to `Ofi` carries the chunks of every pair that shares no slots over
[tagged messages](index.md#tagged-host-messages) of libfabric, and not through
the pair's session:

```console
$ CLUMSY_CONFIG_SET=clumsy.gang.route=Staged,clumsy.gang.transport=Ofi \
    cargo build -p clumsy-runtime --bin clumsy-gang --example gang_rate
$ target/debug/clumsy-gang --slots 2 -- target/debug/examples/gang_rate
```

Two members on one address share their slots, so a trial on one machine also
sets `clumsy.gang.route` to `Staged`, as this one does. Members on two
addresses need only the transport.

The second member then prints what carries its chunks, with the provider
libfabric chose:

```text
slot 1: chunks from slot 0 cross as bytes over the fabric tcp;ofi_rxm: this build hands no chunk over in memory
```

Each such pair opens one endpoint a member while its session opens, and sends
one empty message each way before the route stands. The fabric carries the
chunks and the receiver's request for each, which names the transfer, its
length, where the chunk begins, how long it is and the slot it lands in. The session stays
for what is neither: the goodbye, the announcement of a pass and what two
members [agree](#write-a-program-for-a-gang) on. A receiver
hands a slot of its own to the fabric before it asks for the chunk that lands
there, so a chunk never waits in the provider's memory for someone to take
it. A landing that keeps memory of its own takes the chunk out of that slot
with one copy, as it does from a slot that two members share.

A pair that shares its slots has no chunk to carry and opens no endpoint. A
member is [refused](#what-ends-a-gang), and its gang ends with status 78, when
it meets a member built with the other value, when the two end up with no
fabric between them, or when theirs holds less than a chunk in one message.
An end that could open no endpoint of its own, whatever kept it from that, is
told the same way, with the reason in its line. No pair
falls back to its stream: a job that asked for a fabric and runs without one
would be slower than it was built to be, and nothing would show it.

The session and the fabric end each other. Once either stops, every transfer
of the route fails with the first cause, and the member ends as it does
[when a session is lost](#what-ends-a-gang). When the fabric is what stopped,
the member's line gives what its provider reported, after
`tagged fabric stopped:`.

An endpoint has a price. With the provider `tcp;ofi_rxm` of libfabric 1.17 a
member keeps about 68 MiB for each, which is one for every other member it
shares no slots with, and `FI_OFI_RXM_MSG_RX_SIZE=128` in the environment of
the job brings that to about 18 MiB. An endpoint that opens while its process
holds no other takes about half a second, which is libfabric looking for its
providers, and about 13 ms beside one that stands. A member pays the longer
one once for each attempt.

## Limits

- **Chunks over a fabric have run on one software provider.** A gang built to
  [carry its chunks over a fabric](#carry-chunks-over-a-fabric) has run with
  libfabric 1.17 and its provider `tcp;ofi_rxm`, on one machine over loopback,
  and with nothing else: no hardware provider, no second host. That provider
  is TCP underneath, so the run shows that the route works over a fabric and
  not that one is faster. The endpoint takes a provider with tagged messages,
  in send order, with tags of 32 bits or more and an address that is an IP
  address; here `sockets` and `udp;ofi_rxd` do not open under it. A message
  that a fabric drops in silence is a chunk that does not come: the member
  that asked for it waits as it does for a peer that says nothing. Inside a
  gang its attempt fails at the pass deadline, and between the gangs of a job
  the hub's end of the session is the one that gives up.
- **Members on several hosts are tested on one machine.** The launcher, the
  members and every listener between them stay inside the job's `--fabric`,
  and a member is seated and takes its part whoever started it. What a
  launcher can do about a member does depend on that: it kills a run of its
  own and reads how it left, and has only the lifeline of any other. What is
  checked so far is members started by another process than the launcher, and
  one gang with a member in each of two network namespaces of one machine,
  which share no loopback: the launcher's [record](#read-the-record) shows a
  member at each address, and when the invitation is not handed on to the
  second namespace the launcher fails the gang and records that slot as not
  taken. The same holds with a member in each of two containers, which
  `docker exec` starts the second of, and with a cable between two ports of
  the machine as the only way from one member to the other.
  Each of those places ends as this page says under every
  [fault of the harness](#hurt-a-gang-on-purpose).
  Two such containers have also run
  [the example of this page](#write-a-program-for-a-gang) as one gang with a
  card each, an NVIDIA card that only the first could see and an AMD card
  that only the second could, over a virtual pair. A
  [job that trains](../training/mesh-training.md#replicas-on-other-devices)
  ran in two such containers by hand as well, over a virtual pair and over
  the cable, as three gangs, its program placing each gang in a container by
  `CLUMSY_GANG`, with one directory of the machine that both containers hold
  for the spans and the checkpoints: the launcher and every member wrote one
  trace, and a gang that was lost came back in its own container.
  A [Slurm job](#under-slurm) has run a gang, and the feed-forward block of
  [the example](#write-a-program-for-a-gang) as one, over two nodes that are
  two containers of one machine, and its step ends as this page says under
  every fault of the harness, whose launcher runs around `srun` and in no
  batch script. The batch script, suspension, a lost node and a restart
  were looked at by hand there and are no test, with Slurm 23.11, and a
  launcher outside a suspended job on one node only.
  Two guests under KVM, each with a kernel of its own and a clock that
  starts at its boot, end as this page says under the faults of a machine: a
  link that goes down, and a machine that is gone. By hand,
  [the example](#write-a-program-for-a-gang) has run as one gang with a CPU
  member in each of two guests under KVM, and both slices held the sum they
  hold on one host. A guest that was frozen for three seconds and then went
  on, tried once by hand, ended its gang inside the failure budget: the
  launcher said that slot 1 had been silent for two seconds, and left with
  status 1 once the guest ran again and its member had left.
  Gang time-slicing, a stop of more than seconds, and separate machines are
  not qualified yet.
- **Unix hosts.** The launcher and the members have run on Linux. On a host
  that is no unix host the launcher starts nothing and a program that was
  invited joins nothing, and each says so. A program that was not invited runs
  alone there as anywhere.
- **A member the launcher cannot reach is named, not ended.** Hanging up ends
  a member that runs. One that is stopped on another host, or cut off, is
  left to whatever started it, and the job ends with status 75.
- **A launcher's status passes through what started it.** `docker exec` hands
  it on up to two seconds after the launcher has left, for as long as a
  process the job left behind holds the launcher's output. What waits for a
  stopped member does.
- **Only Linux ends a killed launcher's runs for it.** On another unix host a
  member that is stopped, and a run that is no member, outlive a launcher
  that is killed. On Linux a run that changes its user on the way, as `sudo`
  does, sheds the tie, and so does whatever a run starts. Of those, a member
  that runs leaves by its lifeline. One that is stopped, and a process that
  is no member, outlive the launcher there too.
- **The members and the launcher reach each other directly.** A member behind
  an address translation would publish an address nobody else can call.
- **A pass reaches a hand-off within the pass deadline.** A member that
  computes for two seconds longer than that between two waits on a peer is
  taken for stuck, and its gang ends. A peer that waits for it gives up at
  the deadline itself. The first run on a CUDA card can take that long when
  the build holds PTX: the driver
  [compiles it](../backends/cuda.md#first-load-of-a-ptx-image) and keeps the
  result under the user's home, which took more than the default minute in a
  new container. Give that run a longer `--pass-deadline-ms`.
- **A restart keeps what the program marked in its lineage, and nothing
  else.** The launcher starts the same program again and keeps nothing of the
  failed attempt, a request it was answering included. With
  [`--lineage`](#keep-a-lineage) it records each epoch and the window the
  epoch resumes from. Writing and reading what a mark stands for is the
  program's, through `clumsy_runtime::gang::Ledger`. The launcher never
  opens a checkpoint, and the one program in Clumsy that marks a window and
  reads a base is the
  [driver of a mesh program that trains](../training/mesh-training.md#keep-a-lineage-and-go-on-from-a-checkpoint).
- **A second launcher on a lineage is not turned away.** It begins an epoch
  of its own, and both jobs run. The job whose epoch is no longer the newest
  ends where it would mark its next window, which is
  [refused](#keep-a-lineage), or where its launcher would begin its next
  epoch. What it marked before the other began stays. Two launchers that
  begin the same epoch at once are told apart at once, and the one that lost
  ends with an error before it starts a member.
- **A lineage is on a filesystem with hard links that every member sees.**
  A record or a mark is a file linked under its name, and a filesystem that
  cannot link fails the launch with the error of the link.
- **Nothing is removed from a lineage.** Records, marks and what the program
  wrote stay until someone deletes the directory.
- **A gang that starts again alone is taken back only by the hub's
  program,** once the publisher has gathered. The hub answers it and holds it, and
  nothing of its state is carried over or checked by the cohort. A window a gang was lost in stays
  void for the gangs that are left.
- **A gang that is not taken back waits for the rest of the job.** Its
  processes stay, idle, with whatever they loaded, and cost no further
  restart. So with `--restarts` above 0 a job whose program takes no gang
  back runs to its end without the gang and then ends with status 1. With
  `--restarts 0` it ends when the gang is lost.
- **A gang is taken back in every slot or not at all.** A gang asks only
  while every member of the hub holds its caller, by what each relay told
  the publisher last. One that is lost in a slot after that and before the
  window opens there is sealed into the window all the same. No member of
  the hub waits for a caller: the window is void, and it can take as long as
  the pass deadline, since the members of the gang that were taken may wait
  for the one that was not. The gang is then expelled, which ends its attempt
  and costs the job another restart. The first window can come to the same
  though nobody was lost in between: the publisher's gather does not wait for
  a relay that still gathers, and that relay can end its gather with an
  earlier incarnation of a gang than the publisher seated. Unless the later
  one calls that relay in time, the first window is void when the publisher
  has sealed it by then, and otherwise the publisher expels the gang it
  seated before it opens the window. Either way the gang is lost again, at
  the cost of another restart.
- **Agreements come before the first window.** A gang that asks is held to
  them in order as it makes its own. One that already waits for a window
  answers no agreement made later, and is lost to it at the pass deadline,
  which is how long that agreement takes the hub.
- **The publisher is the hub's member in slot 0.** No setting gives the part
  to another member.
- **A `World` exchanges only [named weights and sums of input
  cotangents](../tensors/mesh.md#replicas-in-gangs) between gangs.** A row that
  moves anything else between gangs is refused. Within one gang the same windows
  are available without that restriction. The cohort carries bytes and no tensor.
- **Serving is the program's.** A gang has its idle time and its announced
  passes from the library, and no more. One member announces, and the gang
  runs one pass at a time. `clumsy-inference` does not run as a gang.
- **A host is divided by whole memory nodes or not at all.** Without
  [`--memory-node-per-run`](#keep-each-member-to-a-memory-node) every member
  uses every core the launcher may. With it a run has one node, and the
  launcher gives no smaller set of CPUs, puts no two runs on one node and
  seats no slot on a node of the job's choosing. Runs on the two nodes of one
  machine are what was tested.
- **A session between every pair.** Each member opens a session with every
  other one, so a gang of `n` members holds `n(n-1)/2` of them. Nothing routes
  a payload through a third member.
- **Host bytes between most members.** A payload is read back from the
  sender's device into host memory and uploaded again by the receiver. The
  host memory a card reads into and uploads from is the slots of the route,
  which it registers once. Where the two are decides
  [how it crosses](#how-a-payload-crosses) from one process to the other.
  Only two members on one host whose cards lend each other memory hand a
  tensor over from card to card.
- **Card to card has run on one card and between two CUDA cards.** Two
  members that share one CUDA card and two that share one HIP card have
  handed tensors over this way, and so have two A100 over NVLink and two over
  PCIe alone, on rented machines
  ([#128](https://github.com/Wireless4024/clumsy-tensor/issues/128)). A
  tensor that lands in memory its card lent for it, with one copy, has run
  between two members on one RTX 4080, on one A100 and on one `gfx1201` card,
  and between two A100 over NVLink and two over PCIe alone
  ([#138](https://github.com/Wireless4024/clumsy-tensor/issues/138)). Two
  RTX 4090 that their driver kept apart crossed in host memory. Cards behind
  an NVSwitch have not been run. Two HIP cards do not link. With ROCm older
  than 7.12.0 a HIP member keeps what it borrowed from a peer until its
  process ends: the 128 MiB of the link, and the memory lent for the tensors
  it sent, up to 1 GiB unless `clumsy.mesh.card.idle_block_bytes` set
  another length
  ([#129](https://github.com/Wireless4024/clumsy-tensor/issues/129)). From
  7.12.0 its card has back what it lets go of. That was run on one `gfx1201`
  card with ROCm 7.2.4 and with the runtime of 7.14.1, both members on one
  release each time. The borrower's runtime decides it: between two plain
  processes a borrower on 7.2.4 that stayed gave back none of what a lender
  on 7.14.1 lent. So a member on 7.12.0 or later whose peer loaded an older
  runtime lets go of memory that the card holds until the peer ends. Nothing
  limits how much, so the card can fill up.
- **Card to card is measured on one card and between two A100.** A tensor of
  4 MiB or more lands with one copy where its card lends memory for it. A
  shorter one crosses through the memory the pair lent each other when it
  linked, copied in by one card and out by the other. With both members on
  one card, `mesh_rate` in the release profile landed a tensor of 4 MiB in 23
  to 28 µs on an RTX 4080 (`sm_89`) in seven of nine runs and in 54 to 55 µs
  in two, and in 47 to 65 µs on a `gfx1201` card, against 0.67 ms and 0.42 ms
  through the slots of host memory, and one of 256 MiB at 226 to 264 and at
  247 to 253 GiB/s against 10 and 12 to 14 GiB/s. Two A100 joined
  by NVLink landed 4 MiB in 89 to 100 µs, 32 MiB in 0.27 to 0.28 ms, 256 MiB
  at 217 to 219 GiB/s and 1 GiB at 238 to 241 GiB/s. A build that copies
  twice took 116 to 127 µs and 0.36 to 0.37 ms in the same run and landed
  the two at 195 and at 225 to 226 GiB/s, so one copy landed 256 MiB 0.13 to
  0.14 ms sooner, and the driver's own copy of 256 MiB from one card to the
  other ran at 248 GiB/s. Two A100 joined by PCIe alone
  landed 4 MiB in 0.34 ms against 0.36 to 0.39 ms with two copies and 32 MiB
  in 1.98 to 1.99 ms against 2.11 ms. From 256 MiB on that pair landed at
  17.6 to 17.9 GiB/s with one copy and within 1% of it with two, beside
  18.1 GiB/s for the driver's copy: there the crossing is nearly all of the
  time. On one card the copy saved is most of it: 1 GiB landed in 3.7 to 4.3
  ms against 9.1 to 9.8 ms on the RTX 4080, and in 1.7 to 1.9 ms against 8.9
  to 11.0 ms on an A100. Lending memory and letting it go for each tensor
  costs more than the copy: built with `clumsy.mesh.card.idle_block_bytes=0`,
  the pair on NVLink landed 4 MiB in 1.2 ms and the pair on PCIe in 2.8 to
  3.0 ms.
- **On HIP under ROCm older than 7.12.0 a long tensor may find no memory
  lent for it.** A HIP member there lends 1 GiB in all for a direction unless
  `clumsy.mesh.card.idle_block_bytes` set another length, and what it lent
  for one length counts against the next. `mesh_rate` holds one tensor while
  the next lands. On the `gfx1201` card with ROCm 7.2.4
  every tensor of 256 MiB it timed landed in lent memory. Of 16 tensors of
  1 GiB, 6 did when no other size was timed before them: the soonest landed
  in 4.2 ms and the median was 9.6 to 10.1 ms, which is what a tensor with no
  such memory mostly takes. After tensors of 256 MiB none of the 16 did.
  Built with `clumsy.mesh.card.idle_block_bytes=3221225472`, 11 of the 16
  landed so after the same tensors of 256 MiB, and the median was 4.2 to 4.3
  ms. With the runtime of ROCm 7.14.1 on that card all 16 landed so after the
  same tensors of 256 MiB, at a median of 4.3 ms against 9.3 to 9.5 ms for a
  build that kept the older rule there. Tensors of 1.5 GiB, each longer than
  what a member keeps waiting, landed so at 6.5 to 6.6 ms against 14.0 to
  14.1 ms, and 42 of them, 63 GiB in all, each landed in memory lent for it
  alone on the card's 15.9 GiB.
- **On the `gfx1201` card a tensor of 1 GiB with no memory lent for it
  mostly lands about 8% later than one earlier build landed it.** Built with
  `clumsy.mesh.card.idle_block_bytes=0`, which lends none under the ROCm
  7.2.4 that all of this was timed with, it took 9.7
  to 10.1 ms in 65 of 68 runs and 9.0 to 9.1 ms in three. One build from
  before a card lent memory for a tensor, which copies twice as that one
  does, took 8.9 to 9.3 ms in 81 of 98 runs and 9.5 to 10.0 ms in 17. Two
  later builds, also from before such memory, took 9.4 to 10.1 ms in 54 of
  78 runs and 9.0 to 9.3 ms in 24, so that memory is not the whole of it. Why
  is not known
  ([#144](https://github.com/Wireless4024/clumsy-tensor/issues/144)). On the
  RTX 4080 those three builds landed 1 GiB in 9.1 to 9.9 ms; the present
  build was not timed there without lent memory.
- **Short tensors are timed through the memory a pair lent as it linked.**
  A chunk shorter than 1 MiB crosses in a slot. One length serves
  both cards: built with `clumsy.mesh.card.min_chunk_bytes=0`, a tensor of 64
  KiB took 136 µs from card to card against 31 to 35 µs through a slot on the
  RTX 4080, one of 512 KiB 137 µs against 105 to 106 µs, and one of 1 MiB 138
  µs against 188 to 198 µs. On the `gfx1201` card a tensor of 256 KiB, of 512
  KiB and of 1 MiB took about one time from card to card within a run, and
  another from one run to the next: between 62 and 100 µs in eight runs.
  Through a slot they took 57 to 63 µs, 78 to 83 µs and 115 to 119 µs, so there
  a chunk of 256 KiB lands sooner through a slot, one of 512 KiB goes either
  way and one of 1 MiB lands sooner through the card. Between two cards the
  memory of the cards won from a chunk of 256 KiB over NVLink and from one
  of 512 KiB over PCIe
  ([#128](https://github.com/Wireless4024/clumsy-tensor/issues/128)).
- **The length of a chunk is compared for tensors that are copied twice.**
  A tensor that crosses through the memory a pair lent as it linked, and is
  copied out of it, landed between two A100 on NVLink at 180 to 184 GiB/s
  for 256 MiB and at 210 to 221 GiB/s for 1 GiB. A build whose chunks there
  are up to 64 MiB long (`clumsy.gang.card.chunk_bytes`) landed them at 192
  to 194 and at 230 to 233 GiB/s, with twice the memory of each card lent.
  Chunks of up to 128 MiB landed about what the default did, chunks of up to
  256 MiB landed 256 MiB at 157 GiB/s, and chunks of 4 MiB landed it at 73 to
  78 GiB/s. A tensor that lands with one copy is timed with the default
  length alone.
- **One gang is tested on cards.** A gated feed-forward block in F32, with
  CUDA at slot 0 and HIP at slot 1, agrees with the CPU within the
  [F32 reference bound](../development/testing.md#non-text-bf16-and-f32-references),
  also after the member on either card was killed and the gang started again,
  in one run and in the middle of a request it served. The example above ran
  on the two cards by hand. The same block is tested with both members on one
  CUDA card and on one HIP card, where they also hand each other a value of
  32 MiB and 12 bytes in two chunks, both from card to card: one that a slot
  would hold and one for the rest.
  No other element type and no other seating of
  cards is tested in a job of one gang. The gangs of a job that trains have run with
  [a card for each replica](../training/mesh-training.md#replicas-on-other-devices).
- **The example opens its device before the gang starts**, inside the
  rendezvous deadline. The development
  [device lock](../getting-started/environment.md#queue-gpu-jobs-across-checkouts)
  admits one process per card on its default path, so two members cannot
  share a card under it.

## Non-goals

A gang fails as a whole and starts again as a whole, and each member holds its
own tensors. The following are left out on purpose.

- **Transactions around single tensor operations.** Nothing is committed or
  rolled back per operation. A pass ends for every member, or the gang ends.
- **Recovering a lost shard in place.** A member that is lost takes its
  tensors with it. The members that are left do not rebuild its share: the gang
  ends with it.
- **Moving ownership while a gang runs.** A coordinate belongs to one slot
  from the start of an incarnation to its end.
- **Distributed reference counting.** A tensor is owned by the process that
  holds it, and what crosses a route is a copy.
- **A global autograd graph.** Each member records a tape of its own, and the
  backward entries of the row say where a cotangent crosses between them.
- **Automatic failover.** No member takes over the part of one that failed,
  whatever part the program gave it: accepting the requests, or deciding for
  the other members. The gang ends with it.
- **A cluster scheduler of its own.** The launcher starts the members of one
  job and ends them. It does not queue jobs, pick machines or share them
  between jobs.
- **Resuming a collective part-way.** A hand-off that fails or is dropped
  part-way ends the gang. It is not tried again, and the next incarnation takes
  up nothing of it.
- **Moving a request's caches to another member.** The runtime keeps nothing
  of a request. What a program keeps for one in a member, the keys and values
  of attention in a model that has them, ends with that member, and a client
  that asks again makes [a new request](#serve-requests) to the next
  incarnation.

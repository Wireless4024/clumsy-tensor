//! Gangs of one member or two, as tasks of one thread, joined into a cohort over loopback TCP.
use clumsy_runtime::{
    gang::{
        Attempt,
        Bootstrap,
        Counterpart,
        Entries,
        Finding,
        Identity,
        Member,
        OUTCOME_NOTE_MAX,
        Outcome,
        Publisher,
        Relay,
        Reports,
        Spoke,
        Verdict,
        Window,
        join,
        refusal,
        report_note_max,
        serve,
        window_note_max,
    },
    time::sleep,
};
use futures_util::future::{
    join as both,
    join_all,
    join3,
    try_join,
    try_join_all,
    try_join3,
};
use std::{
    cell::Cell,
    io,
    thread::JoinHandle,
    time::{
        Duration,
        Instant,
    },
};

const LONG: Duration = Duration::from_secs(20);
const GANGS: u32 = 3;

fn member(gang: u32) -> Member {
    Member {
        gang,
        incarnation: 5 + u64::from(gang),
    }
}

/// The gang `gang` of the job, which has one member.
fn identity(gang: u32) -> Identity {
    Identity {
        job: "tests".into(),
        epoch: 3,
        gang,
        incarnation: member(gang).incarnation,
        slots: 1,
        credential: "let me in".into(),
    }
}

/// Where a member of the hub listens for the other gangs, as a launcher hands it to the
/// members in its slot, with the incarnation of the hub they are to mean.
fn hub_of(hub: &Attempt, incarnation: u64) -> Counterpart {
    let listens = hub.table().seats()[hub.slot() as usize].cohort.clone();
    Counterpart {
        incarnation,
        address: listens.expect("a member of the hub says where it listens"),
    }
}

/// The one member of the gang `identity`, started, and the thread that hosts its meeting
/// point. A member of another gang than the hub is handed `hub`.
async fn seated(
    identity: Identity,
    hub: Option<Counterpart>,
    pass_deadline: Duration,
) -> (Attempt, JoinHandle<io::Result<()>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let bootstrap = Bootstrap {
        gang: identity.clone(),
        slot: 0,
        gangs: GANGS,
        hub,
        rendezvous: listener.local_addr().unwrap().to_string().into(),
        rendezvous_deadline: LONG,
        pass_deadline,
        lineage: None,
        job: Entries::default(),
        member: Entries::default(),
        holds: Box::default(),
    };
    let host = std::thread::spawn(move || serve(listener, identity, LONG));
    let attempt = join(&bootstrap, &Entries::default(), None).await.unwrap();
    attempt.start().await.unwrap();
    (attempt, host)
}

/// A cohort of three gangs. Gang 0 is the hub, and `spokes[at]` is gang `at + 1`.
struct Cast {
    hub: Publisher,
    spokes: Vec<Spoke>,
    attempts: Vec<Attempt>,
}

/// Run `windows` on a cohort that is in session, with a deadline on the waits of the hub
/// gang and another on those of the spoke gangs.
fn cohort<T>(hub_deadline: Duration, spoke_deadline: Duration, windows: impl AsyncFnOnce(Cast) -> T) -> T {
    let mut hosts = Vec::new();
    let done = clumsy_runtime::run(async {
        let mut attempts: Vec<Attempt> = Vec::new();
        for number in 0..GANGS {
            let deadline = if number == 0 { hub_deadline } else { spoke_deadline };
            // The hub is started first, and the others are handed where it listens.
            let hub = attempts.first().map(|hub| hub_of(hub, member(0).incarnation));
            let (attempt, host) = seated(identity(number), hub, deadline).await;
            attempts.push(attempt);
            hosts.push(host);
        }
        let calls = try_join_all(attempts[1..].iter().map(Spoke::call));
        let (hub, spokes) = try_join(Publisher::gather(&attempts[0]), calls).await.unwrap();
        windows(Cast { hub, spokes, attempts }).await
    });
    for host in hosts {
        host.join().unwrap().unwrap();
    }
    done
}

/// What a member holds: a total of what the committed windows summed, under a version.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct State {
    version: u64,
    total: u64,
}

impl State {
    fn apply(&mut self, outcome: &Outcome, sum: (u64, u64)) {
        if outcome.verdict == Verdict::Commit {
            self.total += sum.0;
            self.version += 1;
        }
    }
}

/// A gang's share of a window: its number and one more, and a count of one.
fn share(gang: u32) -> Vec<u8> {
    [(u64::from(gang) + 1).to_be_bytes(), 1u64.to_be_bytes()].concat()
}

fn read(sum: &[u8]) -> (u64, u64) {
    let half = |at: usize| u64::from_be_bytes(sum[at..at + 8].try_into().unwrap());
    (half(0), half(8))
}

async fn add(shares: Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>> {
    assert!(shares.is_sorted_by_key(|(gang, _)| *gang));
    assert_eq!(shares[0].0, 0);
    let shares = shares.iter().map(|(_, share)| share);
    let (numbers, counts): (Vec<u64>, Vec<u64>) = shares.map(|share| read(share)).unzip();
    Ok([
        numbers.iter().sum::<u64>().to_be_bytes(),
        counts.iter().sum::<u64>().to_be_bytes(),
    ]
    .concat())
}

type Seen = (Window, (u64, u64), Outcome);

/// The hub's part of one window.
async fn lead(hub: &Publisher, state: &mut State) -> io::Result<Seen> {
    let window = hub.open(state.version, b"go").await?;
    let sum = read(&hub.reduce(&window, 0, share(0), add).await?);
    let outcome = hub.decide(&window, Finding::Holds, &says(0, 0), noted).await?;
    state.apply(&outcome, sum);
    Ok((window, sum, outcome))
}

/// What a member says with its report: its gang and its slot.
fn says(gang: u32, slot: u32) -> [u8; 2] {
    [gang as u8, slot as u8]
}

/// The record of a decision that puts every note it is handed on the outcome, in the order
/// it is handed them, so every member sees what the publisher's program was told.
async fn noted(reports: &Reports<'_>) -> io::Result<Vec<u8>> {
    Ok(reports.notes().flat_map(|(_, _, note)| note.to_vec()).collect())
}

/// A spoke's part of one window, which it reports on with `finding`.
async fn follow(spoke: &Spoke, gang: u32, state: &mut State, finding: Finding) -> io::Result<Seen> {
    let window = spoke.opened().await?.expect("the hub parted");
    let sum = read(&spoke.reduce(&window, 0, share(gang), add).await?);
    spoke.report(&window, state.version, finding, &says(gang, 0)).await?;
    let outcome = spoke.outcome(&window).await?;
    state.apply(&outcome, sum);
    Ok((window, sum, outcome))
}

/// One window in which the hub and gang 1 are all that stand.
async fn two_stand(cast: &Cast, hub: &mut State, spoke: &mut State) -> Seen {
    let (led, followed) = both(lead(&cast.hub, hub), follow(&cast.spokes[0], 1, spoke, Finding::Holds)).await;
    let (led, followed) = (led.unwrap(), followed.unwrap());
    assert_eq!(led, followed);
    led
}

/// Wait until the hub counts `standing` gangs: it hears of a session that ended when its
/// watcher next runs.
async fn noticed(hub: &Publisher, standing: usize) {
    let began = Instant::now();
    while hub.standing().len() != standing {
        assert!(began.elapsed() < LONG, "the hub still counts {:?}", hub.standing());
        sleep(Duration::from_millis(5)).await;
    }
}

/// Part the hub from the spokes `living`, and each of their gangs.
async fn part(cast: &Cast, living: &[usize]) {
    let spokes = try_join_all(living.iter().map(|&at| cast.spokes[at].finish()));
    let (hub, spokes) = both(cast.hub.finish(), spokes).await;
    hub.unwrap();
    spokes.unwrap();
    cast.attempts[0].finish().await.unwrap();
    for &at in living {
        cast.attempts[at + 1].finish().await.unwrap();
    }
}

#[test]
fn a_cohort_reduces_a_window_and_commits_it() {
    cohort(LONG, LONG, async |cast| {
        let [mut hub, mut first, mut second] = [State::default(); 3];
        for number in 0..2 {
            let (led, one, two) = join3(
                lead(&cast.hub, &mut hub),
                follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
                follow(&cast.spokes[1], 2, &mut second, Finding::Holds),
            )
            .await;
            let (window, sum, outcome) = led.unwrap();
            let sealed: Box<[Member]> = (0..GANGS).map(member).collect();
            let opened = Window {
                generation: 0,
                number,
                sealed,
                state: number,
                note: (*b"go").into(),
            };
            assert_eq!(window, opened);
            assert_eq!((sum, outcome.verdict), ((6, 3), Verdict::Commit));
            // The publisher's program was handed the note of every gang, in their order.
            assert_eq!(*outcome.note, [0, 0, 1, 0, 2, 0]);
            assert_eq!(one.unwrap(), (window.clone(), sum, outcome.clone()));
            assert_eq!(two.unwrap(), (window, sum, outcome));
        }
        let twice = State { version: 2, total: 12 };
        assert_eq!([hub, first, second], [twice; 3]);
        part(&cast, &[0, 1]).await;
    });
}

#[test]
fn a_gang_that_holds_other_bytes_is_refused_and_the_hub_goes_on() {
    cohort(LONG, LONG, async |cast| {
        let [mut hub, mut first] = [State::default(); 2];
        // What every gang holds alike is no news to anybody.
        let alike = try_join_all(cast.spokes.iter().map(|spoke| spoke.agree("plan digest", b"one")));
        let (hub_agreed, spokes) = both(cast.hub.agree("plan digest", b"one"), alike).await;
        hub_agreed.unwrap();
        spokes.unwrap();

        // A gang that holds something else is refused at its own end. At the hub it is lost.
        let (hub_agreed, same, other) = join3(
            cast.hub.agree("plan digest", b"two"),
            cast.spokes[0].agree("plan digest", b"two"),
            cast.spokes[1].agree("plan digest", b"three"),
        )
        .await;
        hub_agreed.unwrap();
        same.unwrap();
        let refused = other.unwrap_err();
        let reason = refusal(&refused).expect("a refusal").to_string();
        assert!(
            reason.contains("gang 0 slot 0 holds another plan digest than gang 2 slot 0"),
            "{reason}"
        );
        assert!(cast.attempts[2].check().is_err());
        noticed(&cast.hub, 2).await;
        assert_eq!(cast.hub.standing()[..], [member(0), member(1)]);

        let (window, sum, outcome) = two_stand(&cast, &mut hub, &mut first).await;
        assert_eq!(
            (window.generation, &window.sealed[..]),
            (1, &[member(0), member(1)][..])
        );
        assert_eq!((sum, outcome.verdict), ((3, 2), Verdict::Commit));
        part(&cast, &[0]).await;
    });
}

#[test]
fn losing_the_spoke_doing_the_fold_voids_the_window_not_the_other_spoke() {
    cohort(LONG, LONG, async |cast| {
        let mut hub = State::default();
        let mut second = State::default();
        let reducer = async {
            let first = &cast.spokes[0];
            let window = first.opened().await?.unwrap();
            let fail = async |shares: Vec<(u32, Vec<u8>)>| {
                assert_eq!(shares, vec![(0, share(0)), (1, share(1)), (2, share(2))]);
                Err(io::Error::other("lost in the fold"))
            };
            first.reduce(&window, 0, share(1), fail).await
        };
        let (led, failed, followed) = join3(
            lead(&cast.hub, &mut hub),
            reducer,
            follow(&cast.spokes[1], 2, &mut second, Finding::Holds),
        )
        .await;
        assert!(failed.unwrap_err().to_string().contains("lost in the fold"));
        assert_eq!(led.unwrap().2.verdict, Verdict::Void);
        assert_eq!(followed.unwrap().2.verdict, Verdict::Void);
        let (led, followed) = both(
            lead(&cast.hub, &mut hub),
            follow(&cast.spokes[1], 2, &mut second, Finding::Holds),
        )
        .await;
        let next = led.unwrap();
        assert_eq!(next, followed.unwrap());
        assert_eq!((next.1, next.2.verdict), ((4, 2), Verdict::Commit));
        part(&cast, &[1]).await;
    });
}

#[test]
fn a_broken_direct_transfer_cannot_commit_even_when_every_gang_reports() {
    cohort(LONG, LONG, async |cast| {
        let [mut hub, mut first] = [State::default(); 2];
        // Only the direct route from gang 2 to the reducer (gang 1) sees the
        // wrong-sized share. Every member still reports Holds on its control link.
        let short = async {
            let spoke = &cast.spokes[1];
            let window = spoke.opened().await?.unwrap();
            spoke.reduce(&window, 0, vec![0], add).await?;
            spoke.report(&window, 0, Finding::Holds, b"").await?;
            spoke.outcome(&window).await
        };
        let (led, reducer, spoke) = join3(
            lead(&cast.hub, &mut hub),
            follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
            short,
        )
        .await;
        assert_eq!(led.unwrap().2.verdict, Verdict::Void);
        assert_eq!(spoke.unwrap().verdict, Verdict::Void);
        assert!(reducer.is_err());
        assert_eq!([hub, first], [State::default(); 2]);
        part(&cast, &[1]).await;
    });
}

#[test]
fn a_broadcast_finishes_on_the_surviving_links_and_follows_the_next_seal() {
    cohort(LONG, LONG, async |cast| {
        let first = &cast.spokes[0];
        for verdict in [Verdict::Void, Verdict::Commit] {
            let (opened, followed) = both(cast.hub.open(0, b""), first.opened()).await;
            let window = opened.unwrap();
            assert_eq!(followed.unwrap().as_ref(), Some(&window));
            if verdict == Verdict::Void {
                assert_eq!(window.sealed.len(), 3);
                assert_eq!(cast.spokes[1].opened().await.unwrap().as_ref(), Some(&window));
                cast.attempts[2].poison("lost before receiving the weight");
            } else {
                assert_eq!(*window.sealed, [member(0), member(1)]);
            }
            let weight = window.number.to_be_bytes();
            let (sent, received) = both(
                cast.hub.broadcast(&window, 0, &weight),
                first.broadcast(&window, 0, weight.len()),
            )
            .await;
            sent.unwrap();
            assert_eq!(received.unwrap(), weight);
            first.report(&window, 0, Finding::Holds, b"").await.unwrap();
            let (decided, heard) = both(
                cast.hub.decide(&window, Finding::Holds, b"", noted),
                first.outcome(&window),
            )
            .await;
            assert_eq!(decided.unwrap().verdict, verdict);
            assert_eq!(heard.unwrap().verdict, verdict);
        }
        part(&cast, &[0]).await;
    });
}

#[test]
fn a_spoke_lost_before_its_share_voids_the_window() {
    cohort(LONG, LONG, async |cast| {
        let [mut hub, mut first] = [State::default(); 2];
        let lost = async {
            let window = cast.spokes[1].opened().await?;
            cast.attempts[2].poison("killed");
            io::Result::Ok(window)
        };
        let (led, followed, lost) = join3(
            lead(&cast.hub, &mut hub),
            follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
            lost,
        )
        .await;
        // The transfer ran to its end for the two that stand, with the lost term left out.
        let (window, sum, outcome) = led.unwrap();
        assert_eq!((window.sealed.len(), sum, outcome.verdict), (3, (3, 2), Verdict::Void));
        assert_eq!(followed.unwrap(), (window.clone(), sum, outcome));
        assert_eq!(lost.unwrap(), Some(window));
        assert_eq!([hub, first], [State::default(); 2]);

        let (window, sum, outcome) = two_stand(&cast, &mut hub, &mut first).await;
        assert_eq!((window.generation, window.number, window.state), (1, 1, 0));
        assert_eq!(*window.sealed, [member(0), member(1)]);
        assert_eq!((sum, outcome.verdict), ((3, 2), Verdict::Commit));
        assert_eq!([hub, first], [State { version: 1, total: 3 }; 2]);
        assert!(cast.spokes[1].opened().await.is_err());
        part(&cast, &[0]).await;
    });
}

#[test]
fn a_spoke_lost_after_the_result_voids_the_window() {
    cohort(LONG, LONG, async |cast| {
        let [mut hub, mut first] = [State::default(); 2];
        let lost = async {
            let window = cast.spokes[1].opened().await?.expect("the hub parted");
            let sum = read(&cast.spokes[1].reduce(&window, 0, share(2), add).await?);
            cast.attempts[2].poison("killed");
            io::Result::Ok(sum)
        };
        let (led, followed, lost) = join3(
            lead(&cast.hub, &mut hub),
            follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
            lost,
        )
        .await;
        // Every gang held the whole sum, and nobody applies it.
        let (window, sum, outcome) = led.unwrap();
        assert_eq!((sum, outcome.verdict), ((6, 3), Verdict::Void));
        assert_eq!(followed.unwrap(), (window, sum, outcome));
        assert_eq!(lost.unwrap(), sum);
        assert_eq!([hub, first], [State::default(); 2]);

        let (window, sum, outcome) = two_stand(&cast, &mut hub, &mut first).await;
        assert_eq!((window.generation, window.number, window.state), (1, 1, 0));
        assert_eq!((sum, outcome.verdict), ((3, 2), Verdict::Commit));
        assert_eq!([hub, first], [State { version: 1, total: 3 }; 2]);
        part(&cast, &[0]).await;
    });
}

#[test]
fn a_spoke_lost_after_the_outcome_is_expelled_before_the_next_window() {
    cohort(LONG, LONG, async |cast| {
        let [mut hub, mut first, mut second] = [State::default(); 3];
        let (led, one, two) = join3(
            lead(&cast.hub, &mut hub),
            follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
            follow(&cast.spokes[1], 2, &mut second, Finding::Holds),
        )
        .await;
        let committed = led.unwrap();
        assert_eq!(committed.2.verdict, Verdict::Commit);
        assert_eq!((one.unwrap(), two.unwrap()), (committed.clone(), committed));

        cast.attempts[2].poison("killed");
        noticed(&cast.hub, 2).await;
        assert_eq!(*cast.hub.standing(), [member(0), member(1)]);

        // The window that was committed stays applied, and the next one counts two gangs.
        let (window, sum, outcome) = two_stand(&cast, &mut hub, &mut first).await;
        assert_eq!((window.generation, window.number, window.state), (1, 1, 1));
        assert_eq!(*window.sealed, [member(0), member(1)]);
        assert_eq!((sum, outcome.verdict), ((3, 2), Verdict::Commit));
        assert_eq!([hub, first], [State { version: 2, total: 9 }; 2]);
        part(&cast, &[0]).await;
    });
}

#[test]
fn a_veto_or_another_state_skips_the_window() {
    cohort(LONG, LONG, async |cast| {
        let [mut hub, mut first, mut second] = [State::default(); 3];
        let window = async |hub: &mut State, first: &mut State, second: &mut State, finding| {
            let (led, one, two) = join3(
                lead(&cast.hub, hub),
                follow(&cast.spokes[0], 1, first, finding),
                follow(&cast.spokes[1], 2, second, Finding::Holds),
            )
            .await;
            let led = led.unwrap();
            assert_eq!((one.unwrap(), two.unwrap()), (led.clone(), led.clone()));
            led
        };
        let (vetoed, _, outcome) = window(&mut hub, &mut first, &mut second, Finding::Veto).await;
        assert_eq!(outcome.verdict, Verdict::Skip);
        assert_eq!([hub, first, second], [State::default(); 3]);

        // A gang that computed from a state the window was not opened on skips it as well.
        second.version = 7;
        let (_, _, outcome) = window(&mut hub, &mut first, &mut second, Finding::Holds).await;
        assert_eq!(outcome.verdict, Verdict::Skip);
        second.version = 0;

        // So does a window the hub itself would not apply.
        let vetoes = async {
            let window = cast.hub.open(hub.version, b"go").await?;
            cast.hub.reduce(&window, 0, share(0), add).await?;
            cast.hub.decide(&window, Finding::Veto, b"", noted).await
        };
        let (decided, one, two) = join3(
            vetoes,
            follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
            follow(&cast.spokes[1], 2, &mut second, Finding::Holds),
        )
        .await;
        let skipped = [decided.unwrap().verdict, one.unwrap().2.verdict, two.unwrap().2.verdict];
        assert_eq!(skipped, [Verdict::Skip; 3]);

        // Nobody was lost, so the membership and its generation stand.
        let (held, sum, outcome) = window(&mut hub, &mut first, &mut second, Finding::Holds).await;
        assert_eq!((held.generation, held.number, held.sealed), (0, 3, vetoed.sealed));
        assert_eq!((sum, outcome.verdict), ((6, 3), Verdict::Commit));
        assert_eq!([hub, first, second], [State { version: 1, total: 6 }; 3]);
        part(&cast, &[0, 1]).await;
    });
}

#[test]
fn the_hub_times_a_spoke_and_a_spoke_waits_for_the_hub() {
    let pass = Duration::from_millis(300);
    cohort(pass, Duration::from_millis(40), async |cast| {
        let [mut hub, mut first] = [State::default(); 2];
        let led = async {
            let window = cast.hub.open(hub.version, b"go").await?;
            // The spokes wait for their shares to be asked for, past the deadline of their own
            // gangs.
            sleep(Duration::from_millis(160)).await;
            let sum = read(&cast.hub.reduce(&window, 0, share(0), add).await?);
            let outcome = cast.hub.decide(&window, Finding::Holds, b"", noted).await?;
            io::Result::Ok((window, sum, outcome))
        };
        let silent = async {
            let window = cast.spokes[1].opened().await?.expect("the hub parted");
            cast.spokes[1].reduce(&window, 0, share(2), add).await?;
            cast.spokes[1].outcome(&window).await
        };
        let (led, followed, silent) = join3(led, follow(&cast.spokes[0], 1, &mut first, Finding::Holds), silent).await;
        let (window, sum, outcome) = led.unwrap();
        assert_eq!((sum, outcome.verdict), ((6, 3), Verdict::Void));
        assert_eq!(followed.unwrap(), (window, sum, outcome));
        let ended = silent.unwrap_err().to_string();
        assert!(ended.contains("the hub is gone"), "{ended}");
        assert_eq!(*cast.hub.standing(), [member(0), member(1)]);

        let (window, _, outcome) = two_stand(&cast, &mut hub, &mut first).await;
        assert_eq!((window.generation, outcome.verdict), (1, Verdict::Commit));
        part(&cast, &[0]).await;
    });
}

#[test]
fn the_hub_times_a_spoke_inside_a_transfer() {
    cohort(Duration::from_millis(300), LONG, async |cast| {
        let [mut hub, mut first] = [State::default(); 2];
        // This gang never sends the share the hub asks it for.
        let silent = async {
            let window = cast.spokes[1].opened().await?.expect("the hub parted");
            cast.spokes[1].outcome(&window).await
        };
        let (led, followed, silent) = join3(
            lead(&cast.hub, &mut hub),
            follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
            silent,
        )
        .await;
        let (window, sum, outcome) = led.unwrap();
        assert_eq!((sum, outcome.verdict), ((3, 2), Verdict::Void));
        assert_eq!(followed.unwrap(), (window, sum, outcome));
        let ended = silent.unwrap_err().to_string();
        assert!(ended.contains("the hub is gone"), "{ended}");

        let (window, _, outcome) = two_stand(&cast, &mut hub, &mut first).await;
        assert_eq!((window.generation, outcome.verdict), (1, Verdict::Commit));
        part(&cast, &[0]).await;
    });
}

#[test]
fn the_end_of_the_hub_ends_the_spokes_that_wait_for_it() {
    cohort(LONG, LONG, async |cast| {
        let ends = async {
            sleep(Duration::from_millis(20)).await;
            cast.attempts[0].poison("killed");
        };
        let (one, two, ()) = join3(cast.spokes[0].opened(), cast.spokes[1].opened(), ends).await;
        for (waited, attempt) in [one, two].into_iter().zip(&cast.attempts[1..]) {
            let ended = waited.unwrap_err().to_string();
            assert!(ended.contains("the hub is gone"), "{ended}");
            assert!(attempt.check().is_err());
        }
        assert!(cast.hub.open(0, b"").await.is_err());
    });
}

#[test]
fn a_spoke_whose_own_attempt_ends_stops_waiting_and_the_hub_goes_on() {
    cohort(LONG, LONG, async |cast| {
        let ends = async {
            sleep(Duration::from_millis(20)).await;
            cast.attempts[2].poison("killed");
        };
        let (waited, ()) = both(cast.spokes[1].opened(), ends).await;
        let ended = waited.unwrap_err().to_string();
        assert!(ended.contains("killed"), "{ended}");

        noticed(&cast.hub, 2).await;
        let [mut hub, mut first] = [State::default(); 2];
        let (window, sum, outcome) = two_stand(&cast, &mut hub, &mut first).await;
        assert_eq!((window.generation, window.number), (1, 0));
        assert_eq!((sum, outcome.verdict), ((3, 2), Verdict::Commit));
        part(&cast, &[0]).await;
    });
}

#[test]
fn a_note_too_long_to_say_ends_the_attempt_of_the_hub() {
    // A window whose note is one byte too long to say with every gang is not opened.
    cohort(LONG, LONG, async |cast| {
        let long = vec![0; window_note_max(3) + 1];
        let told = cast.hub.open(0, &long).await.unwrap_err().to_string();
        assert!(told.contains("the note of a window takes"), "{told}");
        assert!(cast.spokes[0].opened().await.is_err());
        let ended = cast.attempts[1].check().unwrap_err().to_string();
        assert!(ended.contains("the hub is gone"), "{ended}");
    });
    // A hub whose outcome is too long to say says nothing, and the gangs that wait for it hear
    // that it is gone.
    cohort(LONG, LONG, async |cast| {
        let [hub, mut first, mut second] = [State::default(); 3];
        let wordy = async {
            // The longest note a window takes is said.
            let window = cast.hub.open(hub.version, &vec![0; window_note_max(3)]).await?;
            cast.hub.reduce(&window, 0, share(0), add).await?;
            let long = async |_: &Reports<'_>| Ok(vec![0; OUTCOME_NOTE_MAX + 1]);
            cast.hub.decide(&window, Finding::Holds, b"", long).await
        };
        let (decided, one, two) = join3(
            wordy,
            follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
            follow(&cast.spokes[1], 2, &mut second, Finding::Holds),
        )
        .await;
        let told = decided.unwrap_err().to_string();
        assert!(told.contains("the note of an outcome takes"), "{told}");
        // What a gang's own wait says depends on what it was doing when the hub went. What
        // ended its attempt does not.
        for (followed, attempt) in [one, two].into_iter().zip(&cast.attempts[1..]) {
            followed.unwrap_err();
            let ended = attempt.check().unwrap_err().to_string();
            assert!(ended.contains("the hub is gone"), "{ended}");
        }
        assert_eq!([first, second], [State::default(); 2]);
    });
}

#[test]
fn a_decision_is_recorded_before_any_member_hears_it() {
    // The record is made once, with the verdict, while every gang still waits for the outcome.
    cohort(LONG, LONG, async |cast| {
        let [mut first, mut second] = [State::default(); 2];
        let [made, reached] = [const { std::cell::Cell::new(0) }; 2];
        let recorded = async {
            let window = cast.hub.open(0, b"go").await?;
            cast.hub.reduce(&window, 0, share(0), add).await?;
            let record = async |reports: &Reports<'_>| {
                made.set(made.get() + 1);
                assert_eq!(reports.verdict(), Verdict::Commit);
                // The gangs have the time to hear an outcome that was said too early.
                sleep(Duration::from_millis(100)).await;
                assert_eq!(reached.get(), 0, "a gang heard the outcome before its record was made");
                Ok(vec![made.get()])
            };
            cast.hub.decide(&window, Finding::Holds, b"", record).await
        };
        let heard = async |spoke: usize, state: &mut State| {
            let seen = follow(&cast.spokes[spoke], spoke as u32 + 1, state, Finding::Holds).await;
            // Whoever hears the outcome hears it after its record.
            reached.set(reached.get() + 1);
            assert_eq!(made.get(), 1);
            seen
        };
        let (decided, one, two) = join3(recorded, heard(0, &mut first), heard(1, &mut second)).await;
        let decided = decided.unwrap();
        assert_eq!((decided.verdict, &*decided.note), (Verdict::Commit, &[1][..]));
        assert_eq!((one.unwrap().2, two.unwrap().2), (decided.clone(), decided));
        part(&cast, &[0, 1]).await;
    });
    // A record that cannot be made ends the hub with nothing said: no gang applies the window.
    cohort(LONG, LONG, async |cast| {
        let [mut first, mut second] = [State::default(); 2];
        let unrecorded = async {
            let window = cast.hub.open(0, b"go").await?;
            cast.hub.reduce(&window, 0, share(0), add).await?;
            let full = async |_: &Reports<'_>| Err(io::Error::other("the disk is full"));
            cast.hub.decide(&window, Finding::Holds, b"", full).await
        };
        let (decided, one, two) = join3(
            unrecorded,
            follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
            follow(&cast.spokes[1], 2, &mut second, Finding::Holds),
        )
        .await;
        let told = decided.unwrap_err().to_string();
        assert!(told.contains("the disk is full"), "{told}");
        for (followed, attempt) in [one, two].into_iter().zip(&cast.attempts[1..]) {
            followed.unwrap_err();
            let ended = attempt.check().unwrap_err().to_string();
            assert!(ended.contains("the hub is gone"), "{ended}");
        }
        assert_eq!([first, second], [State::default(); 2]);
    });
}

/// One window that the three gangs commit.
async fn committed(cast: &Cast, states: &mut [State; 3]) -> Window {
    let [hub, first, second] = states;
    let (led, one, two) = join3(
        lead(&cast.hub, hub),
        follow(&cast.spokes[0], 1, first, Finding::Holds),
        follow(&cast.spokes[1], 2, second, Finding::Holds),
    )
    .await;
    let led = led.unwrap();
    assert_eq!(led.2.verdict, Verdict::Commit);
    assert_eq!((one.unwrap(), two.unwrap()), (led.clone(), led.clone()));
    led.0
}

/// Have the hub decide `window` once more, which is how its outcome is said again over the
/// sessions that stand. No program does it: each spoke reports on the window again, so that
/// the hub has what a decision takes.
async fn decided_again(cast: &Cast, window: &Window) {
    let reports = (cast.spokes.iter().zip(1..)).map(async |(spoke, gang)| {
        let note = says(gang, 0);
        spoke.report(window, window.state, Finding::Holds, &note).await
    });
    let own = says(0, 0);
    let decision = cast.hub.decide(window, Finding::Holds, &own, noted);
    let (decided, reported) = both(decision, try_join_all(reports)).await;
    reported.unwrap();
    let decided = decided.unwrap();
    assert_eq!((decided.window, decided.verdict), (window.number, Verdict::Commit));
}

#[test]
fn an_outcome_that_comes_again_or_late_changes_nothing() {
    cohort(LONG, LONG, async |cast| {
        let mut states = [State::default(); 3];
        let first = committed(&cast, &mut states).await;
        // The outcome of the window comes a second time. The next word that asks something
        // of a gang is the next window.
        decided_again(&cast, &first).await;
        let second = committed(&cast, &mut states).await;
        assert_eq!((first.number, second.number), (0, 1));
        // The outcome of a window that was passed comes late, after that of a later one, and
        // the last one comes again behind it.
        decided_again(&cast, &first).await;
        decided_again(&cast, &second).await;
        let third = committed(&cast, &mut states).await;
        assert_eq!((third.number, third.state), (2, 2));
        // Every gang applied each of the three windows once.
        let thrice = State { version: 3, total: 18 };
        assert_eq!(states, [thrice; 3]);
        part(&cast, &[0, 1]).await;
    });
}

#[test]
fn a_caller_that_is_no_spoke_of_the_cohort_is_left_out() {
    let mut hosts = Vec::new();
    clumsy_runtime::run(async {
        let mut started = async |identity: Identity, hub: Option<Counterpart>| {
            let (attempt, host) = seated(identity, hub, LONG).await;
            hosts.push(host);
            attempt
        };
        let hub = started(identity(0), None).await;
        let listens = |incarnation: u64| Some(hub_of(&hub, incarnation));
        let here = listens(member(0).incarnation);
        let other = |change: fn(&mut Identity)| {
            let mut stranger = identity(1);
            change(&mut stranger);
            stranger
        };
        let strangers = [
            other(|stranger| stranger.credential = "another".into()),
            other(|stranger| stranger.epoch = 4),
            other(|stranger| stranger.job = "another".into()),
            // No gang of a job of three, and the hub's own number.
            other(|stranger| stranger.gang = GANGS),
            other(|stranger| (stranger.gang, stranger.incarnation) = (0, 9)),
        ];
        let mut callers = Vec::new();
        for stranger in strangers {
            callers.push(started(stranger, here.clone()).await);
        }
        // A gang of the cohort that means another incarnation of the hub.
        callers.push(started(identity(1), listens(4)).await);
        let first = started(identity(1), here.clone()).await;
        // The gang that is seated calls again while its hub still gathers, as the incarnation
        // a launcher starts in its place does, and then once more as the one that is over.
        let again = started(other(|stranger| stranger.incarnation = 60), here.clone()).await;
        let stale = started(identity(1), here.clone()).await;
        let second = started(identity(2), here.clone()).await;

        let calls = async {
            for caller in &callers {
                assert!(Spoke::call(caller).await.is_err());
                assert!(caller.check().is_err());
            }
            let first = Spoke::call(&first).await?;
            // A later incarnation says that the earlier one is over: it is seated in its
            // place, and the hub's session with the earlier one ends.
            let again = Spoke::call(&again).await?;
            assert!(first.opened().await.is_err());
            assert!(Spoke::call(&stale).await.is_err());
            let second = Spoke::call(&second).await?;
            io::Result::Ok((again, second))
        };
        let (gathered, (one, two)) = try_join(Publisher::gather(&hub), calls).await.unwrap();
        let later = Member {
            gang: 1,
            incarnation: 60,
        };
        assert_eq!(*gathered.standing(), [member(0), later, member(2)]);
        // A hub gathers once, and a member that was handed no hub has none to call.
        assert!(
            Publisher::gather(&hub)
                .await
                .is_err_and(|error| refusal(&error).is_some())
        );
        assert!(Spoke::call(&hub).await.is_err_and(|error| refusal(&error).is_some()));

        let [mut led, mut first, mut second] = [State::default(); 3];
        let (led, one, two) = join3(
            lead(&gathered, &mut led),
            follow(&one, 1, &mut first, Finding::Holds),
            follow(&two, 2, &mut second, Finding::Holds),
        )
        .await;
        let committed = led.unwrap();
        assert_eq!((committed.1, committed.2.verdict), ((6, 3), Verdict::Commit));
        assert_eq!((one.unwrap(), two.unwrap()), (committed.clone(), committed));
    });
    for host in hosts {
        host.join().unwrap().unwrap();
    }
}

const SLOTS: u32 = 2;

/// Every member of the gang `number`, which has two, started, and the thread that hosts its
/// meeting point. The members of another gang than the hub are handed where those of `hub`
/// listen.
async fn pair(
    number: u32,
    hub: Option<&[Attempt]>,
    pass_deadline: Duration,
) -> (Vec<Attempt>, JoinHandle<io::Result<()>>) {
    let identity = Identity {
        slots: SLOTS,
        ..identity(number)
    };
    pair_as(identity, hub, pass_deadline).await
}

/// Every member of a gang of two that is `identity`, as [`pair`] starts one.
async fn pair_as(
    identity: Identity,
    hub: Option<&[Attempt]>,
    pass_deadline: Duration,
) -> (Vec<Attempt>, JoinHandle<io::Result<()>>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let bootstrap = |slot: u32| Bootstrap {
        gang: identity.clone(),
        slot,
        gangs: GANGS,
        hub: hub.map(|hub| hub_of(&hub[slot as usize], member(0).incarnation)),
        rendezvous: listener.local_addr().unwrap().to_string().into(),
        rendezvous_deadline: LONG,
        pass_deadline,
        lineage: None,
        job: Entries::default(),
        member: Entries::default(),
        holds: Box::default(),
    };
    let bootstraps: Vec<Bootstrap> = (0..SLOTS).map(bootstrap).collect();
    let host = std::thread::spawn(move || serve(listener, identity, LONG));
    let published = Entries::default();
    let joins = bootstraps.iter().map(|bootstrap| join(bootstrap, &published, None));
    let attempts = try_join_all(joins).await.unwrap();
    try_join_all(attempts.iter().map(Attempt::start)).await.unwrap();
    (attempts, host)
}

/// A cohort of three gangs of two members. The publisher is the hub's member in slot 0 and
/// the relay its member in slot 1. `spokes[at][slot]` is a member of gang `at + 1`, and
/// `attempts[gang][slot]` one of any gang.
struct Wide {
    hub: Publisher,
    relay: Relay,
    spokes: Vec<Vec<Spoke>>,
    attempts: Vec<Vec<Attempt>>,
}

/// Run `gathers` on the members of three gangs of two that have started and whose cohort has
/// yet to gather, with a deadline on the waits of the hub gang. `attempts[gang][slot]` is a
/// member of any gang.
fn started<T>(hub_deadline: Duration, gathers: impl AsyncFnOnce(Vec<Vec<Attempt>>) -> T) -> T {
    let mut hosts = Vec::new();
    let done = clumsy_runtime::run(async {
        let mut attempts: Vec<Vec<Attempt>> = Vec::new();
        for number in 0..GANGS {
            let deadline = if number == 0 { hub_deadline } else { LONG };
            let (members, host) = pair(number, attempts.first().map(Vec::as_slice), deadline).await;
            attempts.push(members);
            hosts.push(host);
        }
        gathers(attempts).await
    });
    for host in hosts {
        host.join().unwrap().unwrap();
    }
    done
}

/// Run `windows` on a cohort of gangs of two that is in session, with a deadline on the waits
/// of the hub gang.
fn wide<T>(hub_deadline: Duration, windows: impl AsyncFnOnce(Wide) -> T) -> T {
    started(hub_deadline, async |attempts| {
        // Either member of the hub has one part, and the other is not its to take.
        let [publisher, relay] = &attempts[0][..] else {
            unreachable!("the hub has two members");
        };
        assert!(
            Publisher::gather(relay)
                .await
                .is_err_and(|error| refusal(&error).is_some())
        );
        assert!(
            Relay::gather(publisher)
                .await
                .is_err_and(|error| refusal(&error).is_some())
        );
        // A caller that says nothing holds up nobody.
        let listens = publisher.table().seats()[0].cohort.clone().unwrap();
        let silent = std::net::TcpStream::connect(&*listens).unwrap();

        let calls = attempts[1..]
            .iter()
            .map(|gang| try_join_all(gang.iter().map(Spoke::call)));
        let gathered = try_join3(Publisher::gather(publisher), Relay::gather(relay), try_join_all(calls));
        let (hub, relay, spokes) = gathered.await.unwrap();
        drop(silent);
        windows(Wide {
            hub,
            relay,
            spokes,
            attempts,
        })
        .await
    })
}

/// What the member in `slot` of `gang` adds to a window: the slots reduce numbers of their
/// own, so a sum tells which slot it was reduced in.
fn part_of(gang: u32, slot: u32) -> Vec<u8> {
    share(gang + 10 * slot)
}

/// The relay's part of one window, which it reports on with `finding`.
async fn pass_on(relay: &Relay, state: &mut State, finding: Finding) -> io::Result<Seen> {
    let window = relay.opened().await?.expect("the publisher parted");
    let sum = read(&relay.reduce(&window, 0, part_of(0, 1), add).await?);
    relay.report(&window, state.version, finding, &says(0, 1)).await?;
    let outcome = relay.outcome(&window).await?;
    state.apply(&outcome, sum);
    Ok((window, sum, outcome))
}

/// One window of the gangs `stand` besides the hub, in which the member `vetoes` reports a
/// veto, if any does. The answer is what the two slots saw, each the same at every member.
async fn round(cast: &Wide, states: &mut [[State; 2]], stand: &[u32], vetoes: Option<(u32, u32)>) -> [Seen; 2] {
    let finding = |gang: u32, slot: u32| match vetoes {
        Some(member) if member == (gang, slot) => Finding::Veto,
        _ => Finding::Holds,
    };
    let (hub, others) = states.split_first_mut().unwrap();
    let [publisher, relay] = hub;
    let follows = others.iter_mut().zip(1..).filter(|(_, gang)| stand.contains(gang));
    let follows =
        follows.flat_map(|(state, gang)| state.iter_mut().zip(0..).map(move |(state, slot)| (state, gang, slot)));
    let follows = follows.map(|(state, gang, slot)| async move {
        let spoke = &cast.spokes[gang as usize - 1][slot as usize];
        let window = spoke.opened().await?.expect("the hub parted");
        let sum = read(&spoke.reduce(&window, 0, part_of(gang, slot), add).await?);
        spoke
            .report(&window, state.version, finding(gang, slot), &says(gang, slot))
            .await?;
        let outcome = spoke.outcome(&window).await?;
        state.apply(&outcome, sum);
        io::Result::Ok((slot, (window, sum, outcome)))
    });
    let (led, passed, followed) = join3(
        lead(&cast.hub, publisher),
        pass_on(&cast.relay, relay, finding(0, 1)),
        join_all(follows),
    )
    .await;
    let seen = [led.unwrap(), passed.unwrap()];
    for followed in followed {
        let (slot, followed) = followed.unwrap();
        assert_eq!(followed, seen[slot as usize]);
    }
    // One window and one outcome for both slots, and a sum for each.
    assert_eq!((&seen[0].0, &seen[0].2), (&seen[1].0, &seen[1].2));
    seen
}

#[test]
fn every_slot_commits_what_the_publisher_decides() {
    wide(LONG, async |cast| {
        let mut states = [[State::default(); 2]; 3];
        for number in 0..2 {
            let [first, second] = round(&cast, &mut states, &[1, 2], None).await;
            let sealed: Box<[Member]> = (0..GANGS).map(member).collect();
            assert_eq!(
                (first.0.generation, first.0.number, first.0.sealed),
                (0, number, sealed)
            );
            assert_eq!((first.1, second.1), ((6, 3), (36, 3)));
            assert_eq!(first.2.verdict, Verdict::Commit);
            // The note of every member reached the decision, by gang and then by slot.
            assert_eq!(*first.2.note, [0, 0, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1]);
        }
        let twice = |total: u64| State { version: 2, total };
        assert_eq!(states, [[twice(12), twice(72)]; 3]);

        let spokes = cast.spokes.iter().flatten().map(Spoke::finish);
        let (hub, relay, spokes) = join3(cast.hub.finish(), cast.relay.finish(), join_all(spokes)).await;
        hub.unwrap();
        relay.unwrap();
        spokes.into_iter().for_each(|parted| parted.unwrap());
        // The members of a gang part from each other at once.
        let parts = cast.attempts.iter().flatten().map(Attempt::finish);
        try_join_all(parts).await.unwrap();
    });
}

#[test]
fn a_veto_in_any_slot_skips_the_window_in_every_slot() {
    wide(LONG, async |cast| {
        let mut states = [[State::default(); 2]; 3];
        // A spoke in the relay's slot, and the relay itself.
        for vetoes in [(2, 1), (0, 1)] {
            let [first, second] = round(&cast, &mut states, &[1, 2], Some(vetoes)).await;
            assert_eq!((first.1, second.1), ((6, 3), (36, 3)));
            assert_eq!(first.2.verdict, Verdict::Skip);
        }
        // A member of the relay's slot that computed from another state.
        states[1][1].version = 7;
        let [first, _] = round(&cast, &mut states, &[1, 2], None).await;
        assert_eq!(first.2.verdict, Verdict::Skip);
        states[1][1].version = 0;
        states[0][1].version = 7;
        let [first, _] = round(&cast, &mut states, &[1, 2], None).await;
        assert_eq!(first.2.verdict, Verdict::Skip);
        states[0][1].version = 0;
        assert_eq!(states, [[State::default(); 2]; 3]);

        // Nobody was lost, so the membership and its generation stand.
        let [first, _] = round(&cast, &mut states, &[1, 2], None).await;
        assert_eq!(
            (first.0.generation, first.0.number, first.2.verdict),
            (0, 4, Verdict::Commit)
        );
        let once = |total: u64| State { version: 1, total };
        assert_eq!(states, [[once(6), once(36)]; 3]);
    });
}

#[test]
fn a_gang_lost_in_one_slot_is_void_and_expelled_in_every_slot() {
    wide(Duration::from_millis(300), async |cast| {
        let mut states = [[State::default(); 2]; 3];
        let (hub, others) = states.split_first_mut().unwrap();
        let [publisher, relay] = hub;
        let [first, _] = others else {
            unreachable!("there are two spoke gangs");
        };
        let [upper, lower] = first;
        let follow = async |slot: u32, state: &mut State| {
            let spoke = &cast.spokes[0][slot as usize];
            let window = spoke.opened().await?.expect("the hub parted");
            let sum = read(&spoke.reduce(&window, 0, part_of(1, slot), add).await?);
            spoke
                .report(&window, state.version, Finding::Holds, &says(1, slot))
                .await?;
            let outcome = spoke.outcome(&window).await?;
            state.apply(&outcome, sum);
            io::Result::Ok((window, sum, outcome))
        };
        // Gang 2 does its whole part in slot 0. In slot 1 it sends its share and never
        // reports, so the relay loses it at the deadline of a pass.
        let whole = async {
            let spoke = &cast.spokes[1][0];
            let window = spoke.opened().await?.expect("the hub parted");
            spoke.reduce(&window, 0, part_of(2, 0), add).await?;
            spoke.report(&window, 0, Finding::Holds, &says(2, 0)).await?;
            spoke.outcome(&window).await
        };
        let silent = async {
            let spoke = &cast.spokes[1][1];
            let window = spoke.opened().await?.expect("the hub parted");
            spoke.reduce(&window, 0, part_of(2, 1), add).await?;
            spoke.outcome(&window).await
        };
        let hub = both(lead(&cast.hub, publisher), pass_on(&cast.relay, relay, Finding::Holds));
        let gang = both(follow(0, upper), follow(1, lower));
        let ((led, passed), (one, two), (_, silent)) = join3(hub, gang, both(whole, silent)).await;
        // Every share was reduced in both slots, and the window is void in both.
        let (led, passed) = (led.unwrap(), passed.unwrap());
        assert_eq!((led.1, passed.1), ((6, 3), (36, 3)));
        assert_eq!((led.2.verdict, &passed.2), (Verdict::Void, &led.2));
        // The gang that is out has no note, in the slot it reported in either.
        assert_eq!(*led.2.note, [0, 0, 0, 1, 1, 0, 1, 1]);
        assert_eq!((one.unwrap(), two.unwrap()), (led, passed));
        let ended = silent.unwrap_err().to_string();
        assert!(ended.contains("the hub is gone"), "{ended}");
        assert_eq!(states, [[State::default(); 2]; 3]);

        // The next window is sealed without the gang in both slots, and its member that did
        // nothing wrong was parted from as well.
        let [first, second] = round(&cast, &mut states, &[1], None).await;
        assert_eq!((first.0.generation, first.0.number), (1, 1));
        assert_eq!(*first.0.sealed, [member(0), member(1)]);
        assert_eq!((first.1, second.1), ((3, 2), (23, 2)));
        assert_eq!(first.2.verdict, Verdict::Commit);
        assert!(cast.attempts[2].iter().all(|attempt| attempt.check().is_err()));
        assert!(cast.spokes[1][0].opened().await.is_err());
    });
}

#[test]
fn a_report_holds_a_note_that_every_gang_can_say_in_one_slot() {
    let longest = report_note_max(GANGS);
    wide(Duration::from_millis(500), async |cast| {
        let (full, long) = (&vec![7; longest], &vec![7; longest + 1]);
        let seats = [(1, 0), (1, 1), (2, 0), (2, 1)];
        // One window in which every member says `full`, but for the member `wordy`, which
        // says a note one byte longer and is told why it cannot.
        let window = async |state: u64, wordy: Option<(u32, u32)>| {
            let follows = cast
                .spokes
                .iter()
                .flatten()
                .zip(seats)
                .map(|(spoke, (gang, slot))| async move {
                    let window = spoke.opened().await?.expect("the hub parted");
                    spoke.reduce(&window, 0, part_of(gang, slot), add).await?;
                    if wordy == Some((gang, slot)) {
                        let told = spoke.report(&window, state, Finding::Holds, long).await;
                        let told = told.unwrap_err().to_string();
                        assert!(told.contains("the note of a report takes"), "{told}");
                        return Err(io::Error::other(told));
                    }
                    spoke.report(&window, state, Finding::Holds, full).await?;
                    spoke.outcome(&window).await
                });
            let leads = async {
                let window = cast.hub.open(state, b"go").await?;
                cast.hub.reduce(&window, 0, share(0), add).await?;
                let counted = async |reports: &Reports<'_>| {
                    let whole = reports.notes().filter(|(_, _, note)| note.len() == longest);
                    Ok(vec![whole.count() as u8])
                };
                cast.hub.decide(&window, Finding::Holds, full, counted).await
            };
            let relays = async {
                let window = cast.relay.opened().await?.expect("the publisher parted");
                cast.relay.reduce(&window, 0, part_of(0, 1), add).await?;
                cast.relay.report(&window, state, Finding::Holds, full).await?;
                cast.relay.outcome(&window).await
            };
            let (led, passed, followed) = join3(leads, relays, join_all(follows)).await;
            let led = led.unwrap();
            assert_eq!(passed.unwrap(), led);
            (led, followed)
        };
        // Six notes as long as a report holds fit what a relay says of its slot.
        let (led, followed) = window(0, None).await;
        assert_eq!((led.verdict, &*led.note), (Verdict::Commit, &[6][..]));
        followed.into_iter().for_each(|heard| assert_eq!(heard.unwrap(), led));
        // A note that is longer ends the attempt of the member that says it, and its gang's.
        // The hub stands, and so does the other gang.
        let (led, followed) = window(1, Some((2, 1))).await;
        assert_eq!((led.verdict, &*led.note), (Verdict::Void, &[4][..]));
        assert_eq!(followed[0].as_ref().unwrap(), &led);
        assert_eq!(followed[1].as_ref().unwrap(), &led);
        assert!(cast.attempts[2][1].check().is_err());
        assert!(
            cast.attempts[0]
                .iter()
                .chain(&cast.attempts[1])
                .all(|attempt| attempt.check().is_ok())
        );
    });
}

#[test]
fn the_end_of_a_relay_ends_the_hub_and_every_spoke() {
    wide(LONG, async |cast| {
        let ends = async {
            sleep(Duration::from_millis(20)).await;
            cast.attempts[0][1].poison("killed");
        };
        let waits = join_all(cast.spokes.iter().flatten().map(Spoke::opened));
        let (waited, ()) = both(waits, ends).await;
        for (waited, attempt) in waited.into_iter().zip(cast.attempts[1..].iter().flatten()) {
            waited.unwrap_err();
            let ended = attempt.check().unwrap_err().to_string();
            assert!(ended.contains("the hub is gone"), "{ended}");
        }
        assert!(cast.hub.open(0, b"").await.is_err());
        assert!(cast.relay.opened().await.is_err());
    });
}

/// A later incarnation of gang 1.
const LATER: Member = Member {
    gang: 1,
    incarnation: 50,
};

/// End gang 1 of the job whose members are `attempts` and start the gang of two that is its
/// `incarnation`, as a launcher does once it has seen every member of the earlier one gone.
async fn again(attempts: &[Vec<Attempt>], incarnation: u64) -> (Vec<Attempt>, JoinHandle<io::Result<()>>) {
    for attempt in &attempts[1] {
        attempt.poison("killed");
    }
    let identity = Identity {
        slots: SLOTS,
        incarnation,
        ..identity(1)
    };
    pair_as(identity, Some(&attempts[0]), LONG).await
}

/// Wait until the gangs that ask the publisher are `asking`: it holds a caller once the task
/// that answers has run, and knows whom a relay holds once that relay's word has come.
async fn asked(hub: &Publisher, asking: &[Member]) {
    let began = Instant::now();
    while *hub.asking() != *asking {
        assert!(began.elapsed() < LONG, "the hub is asked by {:?}", hub.asking());
        sleep(Duration::from_millis(5)).await;
    }
}

#[test]
fn a_gang_that_calls_again_is_taken_back_in_the_order_of_the_gangs() {
    let host = wide(LONG, async |mut cast| {
        let mut states = [[State::default(); 2]; 3];
        let spokes = cast.spokes.iter().flatten().map(|spoke| spoke.agree("plan", b"one"));
        let hub = both(cast.hub.agree("plan", b"one"), cast.relay.agree("plan", b"one"));
        let (hub, spokes) = both(hub, try_join_all(spokes)).await;
        hub.0.unwrap();
        hub.1.unwrap();
        spokes.unwrap();
        round(&cast, &mut states, &[1, 2], None).await;

        // The next incarnation calls before the hub has opened another window: nobody has
        // expelled its gang yet, and the caller is held all the same, and held to what the
        // hub agreed before it called. A caller that says nothing holds up nobody, at either
        // member of the hub.
        let seats = cast.attempts[0][0].table().seats();
        let listens = seats.iter().map(|seat| seat.cohort.clone().unwrap());
        let silent: Vec<_> = listens
            .map(|listens| std::net::TcpStream::connect(&*listens).unwrap())
            .collect();
        let (members, host) = again(&cast.attempts, LATER.incarnation).await;
        let called = try_join_all(members.iter().map(Spoke::call)).await.unwrap();
        let agreed = try_join_all(called.iter().map(|spoke| spoke.agree("plan", b"one")));
        agreed.await.unwrap();
        asked(&cast.hub, &[LATER]).await;

        // A gang that asks is no part of a window: the next one is sealed without its gang.
        let [first, _] = round(&cast, &mut states, &[2], None).await;
        assert_eq!((first.0.generation, &*first.0.sealed), (1, &[member(0), member(2)][..]));
        assert_eq!(*cast.hub.asking(), [LATER]);

        // Taken back, it is sealed under a later generation with what the hub holds, and
        // both slots add in the order of the gangs.
        assert!(cast.hub.admit(LATER));
        cast.spokes[0] = called;
        states[1] = states[0];
        let [first, second] = round(&cast, &mut states, &[1, 2], None).await;
        let sealed = [member(0), LATER, member(2)];
        assert_eq!((first.0.generation, &*first.0.sealed), (2, &sealed[..]));
        assert_eq!((first.1, second.1), ((6, 3), (36, 3)));
        assert_eq!(first.2.verdict, Verdict::Commit);
        assert!(cast.hub.asking().is_empty() && !cast.hub.admit(LATER));
        assert_eq!(states[1], states[0]);
        drop(silent);
        (members, host).1
    });
    host.join().unwrap().unwrap();
}

#[test]
fn a_gang_asks_once_every_slot_of_the_hub_holds_its_caller() {
    let deadline = Duration::from_secs(1);
    let host = wide(deadline, async |mut cast| {
        let mut states = [[State::default(); 2]; 3];
        // Only the member in slot 0 of the next incarnation calls. The publisher holds it and
        // the relay holds nobody of its gang, so the gang does not ask, for longer here than
        // half the deadline of a pass.
        let (members, host) = again(&cast.attempts, LATER.incarnation).await;
        let first = Spoke::call(&members[0]).await.unwrap();
        round(&cast, &mut states, &[2], None).await;
        let began = Instant::now();
        while began.elapsed() < deadline * 4 / 5 {
            assert!(cast.hub.asking().is_empty() && !cast.hub.admit(LATER));
            sleep(Duration::from_millis(20)).await;
        }
        // A window meanwhile is that of the gangs that stand.
        let [seen, _] = round(&cast, &mut states, &[2], None).await;
        assert_eq!(
            (&*seen.0.sealed, seen.2.verdict),
            (&[member(0), member(2)][..], Verdict::Commit)
        );

        // The member in slot 1 calls, and the gang asks. Taken back, it is in the next window
        // in both slots, which no member of the hub opens any later for it.
        let second = Spoke::call(&members[1]).await.unwrap();
        asked(&cast.hub, &[LATER]).await;
        assert!(cast.hub.admit(LATER));
        cast.spokes[0] = vec![first, second];
        states[1] = states[0];
        let began = Instant::now();
        let [first, second] = round(&cast, &mut states, &[1, 2], None).await;
        assert!(began.elapsed() < deadline / 2, "{:?}", began.elapsed());
        assert_eq!(*first.0.sealed, [member(0), LATER, member(2)]);
        assert_eq!((first.1, second.1), ((6, 3), (36, 3)));
        assert_eq!(first.2.verdict, Verdict::Commit);
        assert_eq!(states[1], states[0]);
        (members, host).1
    });
    host.join().unwrap().unwrap();
}

#[test]
fn a_gang_that_is_gone_in_one_slot_asks_no_longer() {
    let host = wide(LONG, async |cast| {
        let mut states = [[State::default(); 2]; 3];
        let (members, host) = again(&cast.attempts, LATER.incarnation).await;
        let mut called = try_join_all(members.iter().map(Spoke::call)).await.unwrap();
        asked(&cast.hub, &[LATER]).await;
        assert!(cast.hub.admit(LATER));

        // Its member in slot 1 alone says goodbye. The one in slot 0 stands, and the publisher
        // holds it. The relay says that it holds the gang no longer, so the gang asks no
        // longer and the window it was taken back for is sealed without it.
        let second = called.pop().unwrap();
        let leaving = clumsy_runtime::spawn(async move { second.finish().await });
        asked(&cast.hub, &[]).await;
        assert!(!cast.hub.admit(LATER));
        let [seen, _] = round(&cast, &mut states, &[2], None).await;
        assert_eq!(
            (seen.0.generation, &*seen.0.sealed, seen.2.verdict),
            (1, &[member(0), member(2)][..], Verdict::Commit)
        );
        drop((leaving, called));
        (members, host).1
    });
    host.join().unwrap().unwrap();
}

#[test]
fn a_gang_lost_as_it_is_taken_back_voids_its_window_and_nobody_waits_for_it() {
    let deadline = Duration::from_secs(4);
    let host = wide(deadline, async |cast| {
        let mut states = [[State::default(); 2]; 3];
        let (members, host) = again(&cast.attempts, LATER.incarnation).await;
        let called = try_join_all(members.iter().map(Spoke::call)).await.unwrap();
        asked(&cast.hub, &[LATER]).await;
        round(&cast, &mut states, &[2], None).await;

        // The gang asks, is taken back, and is lost before any member of the hub has heard of
        // it: the window is sealed with it on what every slot said last. It is void for the
        // gangs that stand, at once: a member of the hub that holds no caller of the gang as
        // the window opens waits for none.
        assert!(cast.hub.admit(LATER));
        members[1].poison("killed");
        let began = Instant::now();
        let [first, second] = round(&cast, &mut states, &[2], None).await;
        assert!(began.elapsed() < deadline / 2, "{:?}", began.elapsed());
        assert_eq!(*first.0.sealed, [member(0), LATER, member(2)]);
        assert_eq!((first.2.verdict, second.2.verdict), (Verdict::Void, Verdict::Void));

        // The gang is expelled before the next window, and the cohort goes on.
        for number in 2..4 {
            let [first, _] = round(&cast, &mut states, &[2], None).await;
            assert_eq!(
                (first.0.number, &*first.0.sealed, first.2.verdict),
                (number, &[member(0), member(2)][..], Verdict::Commit)
            );
        }
        assert!(cast.hub.asking().is_empty());
        drop(called);
        (members, host).1
    });
    host.join().unwrap().unwrap();
}

#[test]
fn a_publisher_gathers_until_a_relay_that_has_gathered_holds_what_it_seated() {
    let host = started(LONG, async |attempts| {
        let gathered = Cell::new(false);
        let gathers = async {
            let hub = Publisher::gather(&attempts[0][0]).await;
            gathered.set(true);
            hub
        };
        let calls = async {
            // The relay gathers gang 1 and gang 2 and says so. Gang 1 ends, and its next
            // incarnation and gang 2 call the publisher.
            let lower = try_join(Spoke::call(&attempts[1][1]), Spoke::call(&attempts[2][1]));
            let (relay, (_, lower)) = try_join(Relay::gather(&attempts[0][1]), lower).await.unwrap();
            let (later, host) = again(&attempts, LATER.incarnation).await;
            // Time for the relay's word to reach the publisher before its last place is taken.
            // Nothing shows that it has: were this too short, the gather would end as these
            // calls are answered.
            sleep(Duration::from_millis(200)).await;
            let upper = try_join(Spoke::call(&later[0]), Spoke::call(&attempts[2][0]));
            let (upper, second) = upper.await.unwrap();
            // Every place of the publisher is taken, one by an incarnation of gang 1 that the
            // relay does not say it holds: the gather is not whole.
            sleep(Duration::from_millis(300)).await;
            assert!(!gathered.get());
            // The member in slot 1 of that incarnation calls the relay, which says so, and the
            // gather ends.
            let last = Spoke::call(&later[1]).await.unwrap();
            (relay, vec![vec![upper, last], vec![second, lower]], later, host)
        };
        let (hub, (relay, spokes, later, host)) = both(gathers, calls).await;
        let cast = Wide {
            hub: hub.unwrap(),
            relay,
            spokes,
            attempts,
        };
        // The first window is sealed with that incarnation in both slots, and commits.
        let mut states = [[State::default(); 2]; 3];
        let [first, second] = round(&cast, &mut states, &[1, 2], None).await;
        assert_eq!(
            (first.0.number, &*first.0.sealed),
            (0, &[member(0), LATER, member(2)][..])
        );
        assert_eq!((first.1, second.1), ((6, 3), (36, 3)));
        assert_eq!(first.2.verdict, Verdict::Commit);
        (later, host).1
    });
    host.join().unwrap().unwrap();
}

#[test]
fn a_relay_that_gathers_late_waits_for_no_gang_its_first_window_is_sealed_with() {
    let deadline = Duration::from_secs(4);
    let host = started(deadline, async |attempts| {
        // The relay answers gang 1, which then ends, and goes on gathering: gang 2 has yet to
        // call it. Once it has gathered it takes the window the publisher opened meanwhile.
        let relays = async {
            let relay = Relay::gather(&attempts[0][1]).await?;
            let began = Instant::now();
            let window = relay.opened().await?.expect("the publisher parted");
            let waited = began.elapsed();
            let sum = read(&relay.reduce(&window, 0, part_of(0, 1), add).await?);
            relay.report(&window, 0, Finding::Holds, &says(0, 1)).await?;
            let outcome = relay.outcome(&window).await?;
            io::Result::Ok((relay, waited, (window, sum, outcome)))
        };
        let leads = async {
            let _gone = Spoke::call(&attempts[1][1]).await?;
            let (later, host) = again(&attempts, LATER.incarnation).await;
            // The publisher gathers the next incarnation of gang 1 and gang 2 while the relay
            // has said nothing, and seals its first window with them.
            let calls = try_join(Spoke::call(&later[0]), Spoke::call(&attempts[2][0]));
            let (hub, (first, second)) = try_join(Publisher::gather(&attempts[0][0]), calls).await?;
            let window = hub.open(0, b"go").await?;
            // Only now does gang 2 call the relay, whose gather ends without the incarnation of
            // gang 1 that the window is sealed with.
            let lower = Spoke::call(&attempts[2][1]).await?;
            let follows = [(&first, 1, 0), (&second, 2, 0), (&lower, 2, 1)].map(|(spoke, gang, slot)| async move {
                let window = spoke.opened().await?.expect("the hub parted");
                spoke.reduce(&window, 0, part_of(gang, slot), add).await?;
                spoke.report(&window, 0, Finding::Holds, &says(gang, slot)).await?;
                spoke.outcome(&window).await
            });
            let decides = async {
                let sum = read(&hub.reduce(&window, 0, share(0), add).await?);
                let outcome = hub.decide(&window, Finding::Holds, &says(0, 0), noted).await?;
                io::Result::Ok((sum, outcome))
            };
            let (decided, followed) = both(decides, join_all(follows)).await;
            let (sum, outcome) = decided?;
            for followed in followed {
                assert_eq!(followed?, outcome);
            }
            io::Result::Ok((hub, (window, sum, outcome), later, host))
        };
        let (relayed, led) = both(relays, leads).await;
        let (_relay, waited, passed) = relayed.unwrap();
        let (_hub, led, later, host) = led.unwrap();
        // The relay waited for nobody, and reported the gang out of the cohort in its slot,
        // where the window has no term of it. The window is void in both slots.
        assert!(waited < deadline / 4, "{waited:?}");
        assert_eq!(*led.0.sealed, [member(0), LATER, member(2)]);
        assert_eq!((led.1, passed.1), ((6, 3), (24, 2)));
        assert_eq!((led.2.verdict, &passed.2, &passed.0), (Verdict::Void, &led.2, &led.0));
        (later, host).1
    });
    host.join().unwrap().unwrap();
}

#[test]
fn a_gang_that_a_relay_holds_no_longer_is_expelled_before_the_next_window() {
    wide(LONG, async |mut cast| {
        let mut states = [[State::default(); 2]; 3];
        // The member of gang 1 in slot 1 alone says goodbye, with no window open. The relay
        // says that it holds the gang no longer, so the gang stands no longer for the
        // publisher, whose own session with it stands.
        let second = cast.spokes[0].pop().unwrap();
        let leaving = clumsy_runtime::spawn(async move { second.finish().await });
        noticed(&cast.hub, 2).await;
        assert_eq!(*cast.hub.standing(), [member(0), member(2)]);
        // The next window expels the gang in every slot, and is that of the gangs that stand.
        let [seen, _] = round(&cast, &mut states, &[2], None).await;
        assert_eq!(
            (seen.0.generation, seen.0.number, &*seen.0.sealed, seen.2.verdict),
            (1, 0, &[member(0), member(2)][..], Verdict::Commit)
        );
        assert!(cast.spokes[0][0].opened().await.is_err());
        drop(leaving);
    });
}

/// Let the other tasks of the runtime run `times` times.
async fn turns(times: u32) {
    for _ in 0..times {
        let mut turned = false;
        std::future::poll_fn(|cx| {
            if std::mem::replace(&mut turned, true) {
                return std::task::Poll::Ready(());
            }
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        })
        .await;
    }
}

#[test]
fn a_hub_finishes_well_while_a_relay_says_whom_it_holds() {
    // The relay says whom it holds as a caller comes, by a task of its own. Wherever that
    // task is when the hub finishes, both members of the hub and the gang that stands finish
    // well.
    for wait in 0..8 {
        let host = wide(LONG, async |cast| {
            let (members, host) = again(&cast.attempts, LATER.incarnation).await;
            let called = try_join_all(members.iter().map(Spoke::call)).await.unwrap();
            turns(wait).await;
            let spokes = cast.spokes[1].iter().map(Spoke::finish);
            let hub = both(cast.hub.finish(), cast.relay.finish());
            let ((publisher, relay), spokes) = both(hub, join_all(spokes)).await;
            publisher.unwrap();
            relay.unwrap();
            assert!(spokes.iter().all(Result::is_ok), "after {wait} turns: {spokes:?}");
            drop(called);
            (members, host).1
        });
        host.join().unwrap().unwrap();
    }
}

#[test]
fn a_caller_that_holds_other_bytes_or_is_gone_when_its_window_opens_is_not_sealed() {
    let hosts = wide(LONG, async |cast| {
        let mut states = [[State::default(); 2]; 3];
        let spokes = cast.spokes.iter().flatten().map(|spoke| spoke.agree("plan", b"one"));
        let hub = both(cast.hub.agree("plan", b"one"), cast.relay.agree("plan", b"one"));
        let (hub, spokes) = both(hub, try_join_all(spokes)).await;
        hub.0.unwrap();
        hub.1.unwrap();
        spokes.unwrap();

        // A later incarnation that holds something else than the hub agreed is refused at
        // its own end, where the refusal of one member ends its gang, and never asks.
        let (members, first) = again(&cast.attempts, LATER.incarnation).await;
        let called = try_join_all(members.iter().map(Spoke::call)).await.unwrap();
        let refused = called[0].agree("plan", b"two").await.unwrap_err();
        assert!(refusal(&refused).is_some(), "{refused}");
        assert!(called[1].agree("plan", b"two").await.is_err());
        let [seen, _] = round(&cast, &mut states, &[2], None).await;
        assert_eq!((seen.0.generation, &*seen.0.sealed), (1, &[member(0), member(2)][..]));
        assert!(cast.hub.asking().is_empty());

        // One that asks, is taken back and is gone when the window opens is sealed into
        // nothing: the window is that of the gangs that stand, under their generation.
        let last = Member {
            gang: 1,
            incarnation: 60,
        };
        let (members, second) = again(&cast.attempts, last.incarnation).await;
        let called = try_join_all(members.iter().map(Spoke::call)).await.unwrap();
        let agreed = try_join_all(called.iter().map(|spoke| spoke.agree("plan", b"one")));
        agreed.await.unwrap();
        asked(&cast.hub, &[last]).await;
        assert!(cast.hub.admit(last));
        members[0].poison("killed");
        asked(&cast.hub, &[]).await;
        let [seen, _] = round(&cast, &mut states, &[2], None).await;
        assert_eq!((seen.0.generation, &*seen.0.sealed), (1, &[member(0), member(2)][..]));
        assert_eq!(seen.2.verdict, Verdict::Commit);
        [first, second]
    });
    for host in hosts {
        host.join().unwrap().unwrap();
    }
}

#[test]
fn a_caller_that_a_later_incarnation_overtook_as_it_was_held_to_the_agreements_never_asks() {
    let hosts = cohort(LONG, LONG, async |cast| {
        let agreed = try_join_all(cast.spokes.iter().map(|spoke| spoke.agree("plan", b"one")));
        let (hub, spokes) = both(cast.hub.agree("plan", b"one"), agreed).await;
        hub.unwrap();
        spokes.unwrap();
        let of = |incarnation: u64| Identity {
            incarnation,
            ..identity(1)
        };
        let hub = || hub_of(&cast.attempts[0], member(0).incarnation);
        // One incarnation calls and has yet to make the agreement, so the hub still holds it
        // to that. The next one calls and agrees, and is the one the hub holds.
        let (first, one) = seated(of(50), Some(hub()), LONG).await;
        let slow = Spoke::call(&first).await.unwrap();
        let last = Member {
            gang: 1,
            incarnation: 60,
        };
        let (second, two) = seated(of(60), Some(hub()), LONG).await;
        let held = Spoke::call(&second).await.unwrap();
        held.agree("plan", b"one").await.unwrap();
        asked(&cast.hub, &[last]).await;
        // The earlier one agrees at last. It was overtaken meanwhile: it never asks, and the
        // hub ends its session. The wait gives a hub that held it time to show that.
        drop(slow.agree("plan", b"one").await);
        sleep(Duration::from_millis(100)).await;
        assert_eq!(*cast.hub.asking(), [last]);
        assert!(slow.opened().await.is_err());
        drop((first, second, held));
        [one, two]
    });
    for host in hosts {
        host.join().unwrap().unwrap();
    }
}

#[test]
fn a_caller_is_held_only_as_a_later_incarnation_of_a_gang_and_waits_to_be_taken_back() {
    let hosts = cohort(LONG, LONG, async |cast| {
        let mut hosts = Vec::new();
        let hub = |incarnation: u64| hub_of(&cast.attempts[0], incarnation);
        let own = member(0).incarnation;
        let of = |incarnation: u64| Identity {
            incarnation,
            ..identity(1)
        };
        let mut calls = async |identity: Identity, hub: Counterpart| {
            let (attempt, host) = seated(identity, Some(hub), LONG).await;
            hosts.push(host);
            let called = Spoke::call(&attempt).await;
            (attempt, called)
        };
        // The incarnation that stands, another job's credential and a caller that means
        // another hub are turned away, and the gang that stands is not disturbed.
        let stranger = Identity {
            credential: "or else".into(),
            ..of(50)
        };
        for (identity, hub) in [
            (of(member(1).incarnation), hub(own)),
            (stranger, hub(own)),
            (of(50), hub(own + 1)),
        ] {
            assert!(calls(identity, hub).await.1.is_err());
        }
        assert!(cast.hub.asking().is_empty());
        assert_eq!(*cast.hub.standing(), [member(0), member(1), member(2)]);

        // A later incarnation is held, and the one before it is gone from the hub. A still
        // later one takes its place, and an earlier one is turned away from then on.
        let (_first, held) = calls(of(50), hub(own)).await;
        let held = held.unwrap();
        asked(&cast.hub, &[LATER]).await;
        assert!(cast.spokes[0].opened().await.is_err());
        let last = Member {
            gang: 1,
            incarnation: 60,
        };
        let (_second, waits) = calls(of(60), hub(own)).await;
        let waits = waits.unwrap();
        asked(&cast.hub, &[last]).await;
        assert!(held.opened().await.is_err());
        assert!(calls(of(55), hub(own)).await.1.is_err());

        // Nobody takes the gang back: the windows go on without it, the hub finishes well,
        // and the caller it held ends as one that lost its hub.
        let (mut led, mut followed) = (State::default(), State::default());
        let window = both(
            lead(&cast.hub, &mut led),
            follow(&cast.spokes[1], 2, &mut followed, Finding::Holds),
        );
        let (seen, _) = window.await;
        let seen = seen.unwrap();
        assert_eq!(
            (&*seen.0.sealed, seen.2.verdict),
            (&[member(0), member(2)][..], Verdict::Commit)
        );
        assert_eq!(*cast.hub.asking(), [last]);
        let (hub, spoke) = both(cast.hub.finish(), cast.spokes[1].finish()).await;
        hub.unwrap();
        spoke.unwrap();
        let ended = waits.opened().await.unwrap_err().to_string();
        assert!(ended.contains("the hub is gone"), "{ended}");
        hosts
    });
    for host in hosts {
        host.join().unwrap().unwrap();
    }
}

//! Gangs of one member each, as tasks of one thread, joined into a cohort over loopback TCP.
use clumsy_runtime::{
    gang::{
        Attempt,
        Bootstrap,
        Counterpart,
        Entries,
        Finding,
        Hub,
        Identity,
        Member,
        NOTE_MAX,
        Outcome,
        Spoke,
        Verdict,
        Window,
        join,
        refusal,
        serve,
    },
    time::sleep,
};
use futures_util::future::{
    join as both,
    join3,
    try_join,
    try_join_all,
};
use std::{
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

/// One gang of one member that has started, and the thread that hosts its meeting point.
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

/// Where the one member of the hub listens for the other gangs, as a launcher hands it to
/// them, with the incarnation of the hub they are to mean.
fn hub_of(hub: &Attempt, incarnation: u64) -> Counterpart {
    let listens = hub.table().seats()[0].cohort.clone();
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
        lifeline: None,
        job: Entries::default(),
        member: Entries::default(),
    };
    let host = std::thread::spawn(move || serve(listener, identity, LONG));
    let attempt = join(&bootstrap, &Entries::default()).await.unwrap();
    attempt.start().await.unwrap();
    (attempt, host)
}

/// A cohort of three gangs. Gang 0 is the hub, and `spokes[at]` is gang `at + 1`.
struct Cast {
    hub: Hub,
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
        let (hub, spokes) = try_join(Hub::gather(&attempts[0]), calls).await.unwrap();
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

fn add(shares: &[(u32, Vec<u8>)]) -> io::Result<Vec<u8>> {
    assert!(
        shares.is_sorted_by_key(|(gang, _)| *gang),
        "the shares are out of order"
    );
    let (numbers, counts): (Vec<u64>, Vec<u64>) = shares.iter().map(|(_, share)| read(share)).unzip();
    Ok([
        numbers.iter().sum::<u64>().to_be_bytes(),
        counts.iter().sum::<u64>().to_be_bytes(),
    ]
    .concat())
}

type Seen = (Window, (u64, u64), Outcome);

/// The hub's part of one window.
async fn lead(hub: &Hub, state: &mut State) -> io::Result<Seen> {
    let window = hub.open(state.version, b"go").await?;
    let sum = read(&hub.reduce(&window, 0, &share(0), add).await?);
    let outcome = hub.decide(&window, Finding::Holds, b"").await?;
    state.apply(&outcome, sum);
    Ok((window, sum, outcome))
}

/// A spoke's part of one window, which it reports on with `finding`.
async fn follow(spoke: &Spoke, gang: u32, state: &mut State, finding: Finding) -> io::Result<Seen> {
    let window = spoke.opened().await?.expect("the hub parted");
    let sum = read(&spoke.share(&window, 0, &share(gang)).await?);
    spoke.report(window.number, state.version, finding, b"").await?;
    let outcome = spoke.outcome(window.number).await?;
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
async fn noticed(hub: &Hub, standing: usize) {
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
            assert_eq!(one.unwrap(), (window.clone(), sum, outcome.clone()));
            assert_eq!(two.unwrap(), (window, sum, outcome));
        }
        let twice = State { version: 2, total: 12 };
        assert_eq!([hub, first, second], [twice; 3]);
        part(&cast, &[0, 1]).await;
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
            let sum = read(&cast.spokes[1].share(&window, 0, &share(2)).await?);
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
            cast.hub.reduce(&window, 0, &share(0), add).await?;
            cast.hub.decide(&window, Finding::Veto, b"").await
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
            let sum = read(&cast.hub.reduce(&window, 0, &share(0), add).await?);
            let outcome = cast.hub.decide(&window, Finding::Holds, b"").await?;
            io::Result::Ok((window, sum, outcome))
        };
        let silent = async {
            let window = cast.spokes[1].opened().await?.expect("the hub parted");
            cast.spokes[1].share(&window, 0, &share(2)).await?;
            cast.spokes[1].outcome(window.number).await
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
            cast.spokes[1].outcome(window.number).await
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
fn a_word_too_long_to_say_ends_the_attempt_of_who_says_it() {
    cohort(LONG, LONG, async |cast| {
        let long = [0; NOTE_MAX];
        let [mut hub, mut first] = [State::default(); 2];
        let wordy = async {
            let window = cast.spokes[1].opened().await?.expect("the hub parted");
            cast.spokes[1].share(&window, 0, &share(2)).await?;
            let state = window.state;
            cast.spokes[1].report(window.number, state, Finding::Holds, &long).await
        };
        let (led, followed, wordy) = join3(
            lead(&cast.hub, &mut hub),
            follow(&cast.spokes[0], 1, &mut first, Finding::Holds),
            wordy,
        )
        .await;
        let told = wordy.unwrap_err().to_string();
        assert!(told.contains("bytes to say"), "{told}");
        assert!(cast.attempts[2].check().is_err());
        // The hub heard no report from that gang and lost it.
        let (window, sum, outcome) = led.unwrap();
        assert_eq!(outcome.verdict, Verdict::Void);
        assert_eq!(followed.unwrap(), (window, sum, outcome));

        // A hub whose outcome is too long to say decides nothing, and the gang that waits for
        // it hears that it is gone.
        let wordy = async {
            let window = cast.hub.open(hub.version, b"go").await?;
            cast.hub.reduce(&window, 0, &share(0), add).await?;
            cast.hub.decide(&window, Finding::Holds, &long).await
        };
        let (decided, followed) = both(wordy, follow(&cast.spokes[0], 1, &mut first, Finding::Holds)).await;
        let told = decided.unwrap_err().to_string();
        assert!(told.contains("bytes to say"), "{told}");
        // What the gang's own wait says depends on what it was doing when the hub went. What
        // ended its attempt does not.
        followed.unwrap_err();
        let ended = cast.attempts[1].check().unwrap_err().to_string();
        assert!(ended.contains("the hub is gone"), "{ended}");
        assert_eq!([hub, first], [State::default(); 2]);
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
        // The gang that is seated calls again, as a later incarnation of it would.
        let again = started(other(|stranger| stranger.incarnation = 60), here.clone()).await;
        let second = started(identity(2), here.clone()).await;

        let calls = async {
            for caller in &callers {
                assert!(Spoke::call(caller).await.is_err());
                assert!(caller.check().is_err());
            }
            let first = Spoke::call(&first).await?;
            assert!(Spoke::call(&again).await.is_err());
            let second = Spoke::call(&second).await?;
            io::Result::Ok((first, second))
        };
        let (gathered, (one, two)) = try_join(Hub::gather(&hub), calls).await.unwrap();
        assert_eq!(*gathered.standing(), [member(0), member(1), member(2)]);
        // A hub gathers once, and a member that was handed no hub has none to call.
        assert!(Hub::gather(&hub).await.is_err_and(|error| refusal(&error).is_some()));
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

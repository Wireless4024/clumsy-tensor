//! Gangs whose members are tasks of one thread, in session over loopback TCP.
use clumsy_runtime::{
    gang::{
        Attempt,
        Bootstrap,
        Counterpart,
        Entries,
        Fabric,
        Hello,
        HostLanding,
        Identity,
        Invitation,
        MeetingPoint,
        Mismatch,
        NOTE_MAX,
        Seat,
        join,
        refusal,
        serve,
    },
    time::sleep,
};
use futures_util::{
    FutureExt as _,
    future::{
        join as both,
        join3,
        try_join,
        try_join_all,
    },
};
use std::{
    io,
    net::TcpListener,
    thread::JoinHandle,
    time::Duration,
};

const LONG: Duration = Duration::from_secs(20);

fn identity(slots: u32) -> Identity {
    Identity {
        job: "tests".into(),
        epoch: 3,
        gang: 1,
        incarnation: 7,
        slots,
        credential: "let me in".into(),
    }
}

/// A meeting point on a thread of its own, as a launcher hosts it.
fn meeting(gang: &Identity, deadline: Duration) -> (Box<str>, JoinHandle<io::Result<()>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string().into();
    let gang = gang.clone();
    (address, std::thread::spawn(move || serve(listener, gang, deadline)))
}

fn bootstrap(gang: &Identity, slot: u32, rendezvous: &str) -> Bootstrap {
    Bootstrap {
        gang: gang.clone(),
        slot,
        gangs: 2,
        hub: Some(Counterpart {
            incarnation: 4,
            address: "127.0.0.1:5".into(),
        }),
        rendezvous: rendezvous.into(),
        rendezvous_deadline: LONG,
        pass_deadline: LONG,
        lineage: None,
        job: Entries::parse("mesh=1x1x2").unwrap(),
        member: Entries::new([("device", format!("card{slot}"))]).unwrap(),
        holds: Box::default(),
    }
}

/// Run `passes` on a gang of two that has started, with `pass_deadline` on its waits.
fn pair<T>(pass_deadline: Duration, passes: impl AsyncFnOnce(Attempt, Attempt) -> T) -> T {
    let gang = identity(2);
    let (rendezvous, host) = meeting(&gang, LONG);
    let member = async |slot| {
        let bootstrap = Bootstrap {
            pass_deadline,
            ..bootstrap(&gang, slot, &rendezvous)
        };
        let attempt = join(&bootstrap, &Entries::default(), None).await?;
        attempt.start().await?;
        io::Result::Ok(attempt)
    };
    let done = clumsy_runtime::run(async {
        let (first, second) = try_join(member(0), member(1)).await.unwrap();
        passes(first, second).await
    });
    host.join().unwrap().unwrap();
    done
}

fn refused(error: &io::Error) -> String {
    refusal(error)
        .unwrap_or_else(|| panic!("no refusal: {error}"))
        .to_string()
}

async fn received(attempt: &Attempt, peer: u32, label: &[u8], bytes: usize) -> io::Result<Vec<u8>> {
    let mut landing = HostLanding::new(bytes);
    attempt.route(peer)?.receive(label, bytes, &mut landing).await?;
    Ok(landing.into_bytes())
}

#[test]
fn an_invitation_reads_whole_or_not_at_all() {
    assert!(Invitation::read(|_| None).unwrap().is_none());
    let whole = Invitation {
        launcher: "[fd00::1]:4100".into(),
        incarnation: 7,
        credential: "let me in, please".into(),
        slot: Some(2),
    };
    let variables = whole.variables();
    assert_eq!(
        variables[0],
        ("CLUMSY_INVITATION", "[fd00::1]:4100,7,let me in, please".to_owned())
    );
    let read = |hidden: &str, changed: Option<(&str, &str)>| {
        Invitation::read(|name| {
            let given = variables.iter().find(|(known, _)| *known == name && name != hidden);
            let changed = changed.filter(|(known, _)| *known == name);
            changed
                .map(|(_, value)| value.to_owned())
                .or(given.map(|(_, value)| value.clone()))
        })
    };
    assert_eq!(read("", None).unwrap(), Some(whole.clone()));
    // A program that claims no slot is seated where its launcher has one.
    assert_eq!(
        read("CLUMSY_SLOT", None).unwrap(),
        Some(Invitation { slot: None, ..whole })
    );

    // A claim alone is an invitation in part, not a process alone.
    let told = refused(&read("CLUMSY_INVITATION", None).unwrap_err());
    assert_eq!(told, "CLUMSY_SLOT is set and CLUMSY_INVITATION is not");
    let told = refused(&read("", Some(("CLUMSY_INVITATION", "127.0.0.1:9,7"))).unwrap_err());
    assert!(told.ends_with("is not ADDRESS:PORT,INCARNATION,CREDENTIAL"), "{told}");
    let told = refused(&read("", Some(("CLUMSY_INVITATION", "127.0.0.1:9,soon,word"))).unwrap_err());
    assert!(told.starts_with("CLUMSY_INVITATION=`soon`"), "{told}");
    let told = refused(&read("", Some(("CLUMSY_SLOT", "two"))).unwrap_err());
    assert!(told.starts_with("CLUMSY_SLOT=`two`"), "{told}");
}

#[test]
fn a_pass_is_announced_to_a_peer_that_waits_for_it() {
    // A request is longer in coming than a pass may take.
    let (deadline, request) = (Duration::from_millis(100), Duration::from_millis(400));
    let (_, seen) = pair(deadline, async |first, second| {
        let accepts = async {
            for (pass, sent) in [(5u64, &b"five"[..]), (6, b"")] {
                first.idle(sleep(request)).await?;
                first.begin(pass, sent).await?;
                first.route(1)?.send(&pass.to_be_bytes(), &sent).await?;
            }
            first.finish().await
        };
        let follows = async {
            let mut seen = Vec::new();
            while let Some(announced) = second.announced().await? {
                let label = announced.pass.to_be_bytes();
                let moved = received(&second, announced.from, &label, announced.note.len()).await?;
                assert_eq!(*moved, *announced.note);
                seen.push((announced.pass, announced.from, announced.note));
            }
            // The peer said goodbye, and says so again however often it is asked.
            assert_eq!(second.announced().await?, None);
            second.finish().await?;
            io::Result::Ok(seen)
        };
        try_join(accepts, follows).await.unwrap()
    });
    assert_eq!(seen, [(5, 0, b"five"[..].into()), (6, 0, [][..].into())]);
}

#[test]
fn a_member_that_is_idle_learns_that_its_gang_has_ended() {
    for waits_for_a_pass in [false, true] {
        let ended = pair(LONG, async |first, second| {
            let waits = async {
                if waits_for_a_pass {
                    first.announced().await.map(drop)
                } else {
                    first.idle(std::future::pending::<()>()).await
                }
            };
            let leaves = async {
                sleep(Duration::from_millis(50)).await;
                drop(second);
            };
            both(waits, leaves).await.0
        });
        let told = ended.unwrap_err().to_string();
        assert!(
            told.contains("the session with slot 1 ended before its goodbye"),
            "{told}"
        );
    }
}

#[test]
fn a_note_has_a_longest_length() {
    let longest = [7; NOTE_MAX];
    let told = pair(LONG, async |first, second| {
        first.begin(1, &longest).await?;
        let announced = second.announced().await?.expect("a pass");
        assert_eq!((announced.pass, &*announced.note), (1, &longest[..]));
        first.begin(2, &[7; NOTE_MAX + 1]).await
    });
    let told = told.unwrap_err().to_string();
    assert!(told.contains("the note of pass 2 is longer than 4096 bytes"), "{told}");
}

#[test]
fn settings_read_back_from_their_text() {
    let settings = Entries::new([("mesh", "1x1x2"), ("build", "a=b"), ("empty", "")]).unwrap();
    assert_eq!(settings.to_string(), "build=a=b,empty=,mesh=1x1x2");
    assert_eq!(Entries::parse(&settings.to_string()).unwrap(), settings);

    // What would read back as other settings is no setting.
    for name in ["", "a=b", "a,b"] {
        let told = refused(&Entries::new([(name, "1")]).unwrap_err());
        assert_eq!(told, format!("`{name}` is no name for a setting"));
    }
    let told = refused(&Entries::new([("cpus", "0,1")]).unwrap_err());
    assert_eq!(told, "the setting `cpus` has a comma in its value");
    assert!(refusal(&Entries::parse("=1").unwrap_err()).is_some());
    let told = refused(&Entries::new([("mesh", "1"), ("mesh", "2")]).unwrap_err());
    assert_eq!(told, "the setting `mesh` is given twice");
}

#[test]
fn the_meeting_point_names_what_it_refuses() {
    let gang = identity(2);
    let hello = |gang: &Identity, slot| Hello {
        gang: gang.clone(),
        slot,
        seat: Seat {
            session: format!("127.0.0.1:{slot}").into(),
            job: Entries::default(),
            member: Entries::default(),
            cohort: None,
        },
    };
    let mut point = MeetingPoint::new(gang.clone());
    let strangers = [
        (
            "job",
            Identity {
                job: "other".into(),
                ..gang.clone()
            },
        ),
        (
            "job epoch",
            Identity {
                epoch: 2,
                ..gang.clone()
            },
        ),
        (
            "gang",
            Identity {
                gang: 0,
                ..gang.clone()
            },
        ),
        // A member the launcher started for the attempt before this one.
        (
            "gang incarnation",
            Identity {
                incarnation: 6,
                ..gang.clone()
            },
        ),
        (
            "slot count",
            Identity {
                slots: 3,
                ..gang.clone()
            },
        ),
        (
            "credential",
            Identity {
                credential: "guess".into(),
                ..gang.clone()
            },
        ),
    ];
    for (field, stranger) in strangers {
        let told = point.arrive(hello(&stranger, 0)).unwrap_err().to_string();
        assert!(
            told.starts_with(&format!("the {field} is not that of job tests")),
            "{told}"
        );
    }
    assert_eq!(
        point.arrive(hello(&gang, 2)).unwrap_err().to_string(),
        "a gang of 2 has no slot 2"
    );
    assert_eq!(point.arrive(hello(&gang, 1)).unwrap(), None);
    assert_eq!(
        point.arrive(hello(&gang, 1)).unwrap_err().to_string(),
        "slot 1 is taken"
    );
    assert_eq!(point.absent().collect::<Vec<_>>(), [0]);
    assert!(
        point
            .bind(1)
            .unwrap_err()
            .to_string()
            .ends_with("before the gang is complete")
    );
    assert_eq!(point.bind(2).unwrap_err().to_string(), "a gang of 2 has no slot 2");

    let table = point.arrive(hello(&gang, 0)).unwrap().expect("every slot has arrived");
    assert_eq!(&*table.seats()[1].session, "127.0.0.1:1");
    assert!(!point.bind(1).unwrap());
    assert_eq!(point.bind(1).unwrap_err().to_string(), "slot 1 is bound twice");
    assert_eq!(point.unbound().collect::<Vec<_>>(), [0]);
    assert!(point.bind(0).unwrap());
}

#[test]
fn a_meeting_point_within_a_fabric_refuses_a_member_that_listens_outside_it() {
    let gang = identity(2);
    let hello = |slot, session: &str, cohort: Option<&str>| Hello {
        gang: gang.clone(),
        slot,
        seat: Seat {
            session: session.into(),
            job: Entries::default(),
            member: Entries::default(),
            cohort: cohort.map(Into::into),
        },
    };
    let fabric: Fabric = "10.80.0.0/24".parse().unwrap();
    let mut point = MeetingPoint::new(gang.clone()).within(fabric);
    let refused = [
        (hello(0, "127.0.0.1:7", None), "127.0.0.1:7"),
        (hello(0, "10.80.0.1:7", Some("10.80.1.1:8")), "10.80.1.1:8"),
        // A name is no address: nothing is resolved to seat a member.
        (hello(0, "wire-a:7", None), "wire-a:7"),
    ];
    for (hello, listens) in refused {
        assert_eq!(
            point.arrive(hello).unwrap_err().to_string(),
            format!("slot 0 listens at {listens}, outside the fabric 10.80.0.0/24")
        );
    }
    // A refused arrival leaves its slot free.
    assert!(
        point
            .arrive(hello(0, "10.80.0.1:7", Some("10.80.0.1:8")))
            .unwrap()
            .is_none()
    );
    assert!(point.arrive(hello(1, "10.80.0.2:7", None)).unwrap().is_some());
}

#[test]
fn a_member_of_an_earlier_incarnation_is_turned_away() {
    let gang = identity(2);
    let (rendezvous, host) = meeting(&gang, LONG);
    // A member of the incarnation before this one, which knows where this one meets.
    let ghost = Identity {
        incarnation: gang.incarnation - 1,
        ..gang.clone()
    };
    clumsy_runtime::run(async {
        let turned_away = join(&bootstrap(&ghost, 0, &rendezvous), &Entries::default(), None).await;
        let told = refused(&turned_away.err().expect("the ghost is no member"));
        assert!(told.contains("the gang incarnation is not that of job tests"), "{told}");
        // The slot it asked for is still free, and the gang meets, starts and parts.
        let member = async |slot| {
            let attempt = join(&bootstrap(&gang, slot, &rendezvous), &Entries::default(), None).await?;
            attempt.start().await?;
            attempt.finish().await
        };
        try_join(member(0), member(1)).await.unwrap();
    });
    host.join().unwrap().unwrap();
}

#[test]
fn three_members_meet_move_bytes_and_part() {
    let gang = identity(3);
    let (rendezvous, host) = meeting(&gang, LONG);
    let member = async |slot: u32| {
        let build = Entries::new([("build", "abc")])?;
        let attempt = join(&bootstrap(&gang, slot, &rendezvous), &build, None).await?;
        assert_eq!(attempt.table().seats().len(), 3);
        let peers = || (0..3).filter(|peer| *peer != slot);
        for peer in peers() {
            let seat = &attempt.table().seats()[peer as usize];
            assert_eq!(seat.member.get("device"), Some(&*format!("card{peer}")));
            assert_eq!(seat.job.get("build"), Some("abc"));
            attempt.route(peer)?.agree("plan digest", b"one plan").await?;
        }
        assert!(attempt.route(slot).is_err());
        attempt.start().await?;

        // Every member sends to every other while it receives from them in turn.
        let payload = [slot as u8; 5];
        let sends = try_join_all(peers().map(|peer| {
            let attempt = &attempt;
            async move { attempt.route(peer)?.send(&[slot as u8, peer as u8], &payload).await }
        }));
        let receives = async {
            for peer in peers() {
                let label = [peer as u8, slot as u8];
                assert_eq!(received(&attempt, peer, &label, 5).await?, [peer as u8; 5]);
            }
            Ok(())
        };
        try_join(sends, receives).await?;
        // A transfer of nothing still meets its receiver.
        let next = (slot + 1) % 3;
        let before = (slot + 2) % 3;
        let nothing = attempt.route(next)?.send(b"nothing", b"");
        let (_, landed) = try_join(nothing, received(&attempt, before, b"nothing", 0)).await?;
        assert!(landed.is_empty());
        attempt.finish().await
    };
    let (first, second, third) = clumsy_runtime::run(join3(member(0), member(1), member(2)));
    for done in [first, second, third] {
        done.unwrap();
    }
    host.join().unwrap().unwrap();
}

#[test]
fn more_than_an_inbox_crosses_both_ways_to_a_late_receiver() {
    // More than a session buffers for a receiver that does not read.
    const BYTES: usize = 36 << 20;
    let pattern = |slot: u8| -> Vec<u8> { (0..BYTES).map(|at| (at % 251) as u8 ^ slot).collect() };
    pair(LONG, async |first, second| {
        let crossing = async |attempt: &Attempt, slot: u8, peer: u32| {
            let payload = pattern(slot);
            let sent = attempt.route(peer)?.send(b"big", &payload);
            let landed = async {
                sleep(Duration::from_millis(50)).await;
                received(attempt, peer, b"big", BYTES).await
            };
            let ((), landed) = try_join(sent, landed).await?;
            assert!(landed == pattern(peer as u8), "slot {slot} holds other bytes");
            io::Result::Ok(())
        };
        try_join(crossing(&first, 0, 1), crossing(&second, 1, 0)).await.unwrap();
        // A member that parts twice at once parts once, and so does one that parts again.
        try_join(try_join(first.finish(), first.finish()), second.finish())
            .await
            .unwrap();
        first.finish().await.unwrap();
        first.check().unwrap();
    });
}

#[test]
fn a_setting_or_a_plan_that_differs_is_refused_by_name() {
    let gang = identity(2);
    let (rendezvous, host) = meeting(&gang, LONG);
    let member = async |slot: u32| {
        let build = Entries::new([("build", format!("build{slot}"))])?;
        join(&bootstrap(&gang, slot, &rendezvous), &build, None).await.map(drop)
    };
    let (first, second) = clumsy_runtime::run(both(member(0), member(1)));
    for refusal in [first.unwrap_err(), second.unwrap_err()] {
        let told = refused(&refusal);
        assert!(told.ends_with("differ in the job-wide setting `build`"), "{told}");
    }
    // Both left before the word to go.
    assert!(host.join().unwrap().is_err());

    let (rendezvous, host) = meeting(&gang, LONG);
    let member = async |slot: u32| {
        let attempt = join(&bootstrap(&gang, slot, &rendezvous), &Entries::default(), None).await?;
        attempt.route(1 - slot)?.agree("plan digest", &[slot as u8]).await
    };
    let (first, second) = clumsy_runtime::run(both(member(0), member(1)));
    assert_eq!(
        refused(&first.unwrap_err()),
        "slot 1 holds another plan digest than slot 0"
    );
    assert_eq!(
        refused(&second.unwrap_err()),
        "slot 0 holds another plan digest than slot 1"
    );
    assert!(host.join().unwrap().is_err());
}

#[test]
fn a_gang_that_is_not_complete_ends_at_its_deadline() {
    let gang = identity(2);
    let short = Duration::from_millis(300);
    let arrive = async |rendezvous: &str, rendezvous_deadline| {
        let bootstrap = Bootstrap {
            rendezvous_deadline,
            ..bootstrap(&gang, 0, rendezvous)
        };
        join(&bootstrap, &Entries::default(), None).await.map(drop)
    };

    // The meeting point gives up first. Two members came for one slot and nobody for the other;
    // which of the two it seats is the order their hellos reach it.
    let (rendezvous, host) = meeting(&gang, short);
    let (first, second) = clumsy_runtime::run(both(arrive(&rendezvous, LONG), arrive(&rendezvous, LONG)));
    let (first, second) = (first.unwrap_err(), second.unwrap_err());
    let (seated, late) = if refusal(&first).is_some() {
        (second, first)
    } else {
        (first, second)
    };
    let seated = seated.to_string();
    assert!(
        seated.starts_with("the meeting point closed before the table came"),
        "{seated}"
    );
    assert_eq!(refused(&late), "the meeting point turned slot 0 away: slot 0 is taken");
    let host = host.join().unwrap().unwrap_err();
    assert_eq!(host.kind(), io::ErrorKind::TimedOut);
    assert!(host.to_string().ends_with("not arrived: slot 1"), "{host}");

    // The member gives up first, and the meeting point sees it leave.
    let (rendezvous, host) = meeting(&gang, LONG);
    let alone = clumsy_runtime::run(arrive(&rendezvous, short)).unwrap_err();
    assert_eq!(alone.kind(), io::ErrorKind::TimedOut, "{alone}");
    assert!(
        alone.to_string().starts_with("slot 0 reached its rendezvous deadline"),
        "{alone}"
    );
    let host = host.join().unwrap().unwrap_err().to_string();
    assert!(
        host.starts_with("slot 0 left the meeting point before the word to go"),
        "{host}"
    );
}

#[test]
fn another_transfer_is_named_and_ends_the_attempt() {
    pair(LONG, async |first, second| {
        let sent = async { first.route(1)?.send(b"pass 1", b"12345678").await };
        let (sent, landed) = both(sent, received(&second, 0, b"pass 2", 8)).await;
        let sent = sent.unwrap_err();
        let mismatch: &Mismatch = sent.get_ref().unwrap().downcast_ref().expect("a mismatch");
        assert_eq!(mismatch.receiver, 1);
        assert_eq!(
            (&*mismatch.sent.0, &*mismatch.asked.0),
            (&b"pass 1"[..], &b"pass 2"[..])
        );
        let told = "slot 1 waits for transfer 706173732032 of 8 bytes at byte 0, and is sent transfer 706173732031 of 8 \
                    bytes";
        assert_eq!(sent.to_string(), told);
        // Nothing landed under the other name, and neither member carries on.
        landed.unwrap_err();
        assert!(first.check().unwrap_err().to_string().ends_with(told));
        let ended = second.check().unwrap_err().to_string();
        assert!(
            ended.contains("the session with slot 0 ended before its goodbye"),
            "{ended}"
        );
    });
}

#[test]
fn an_attempt_that_ended_does_not_start() {
    let gang = identity(2);
    let (rendezvous, host) = meeting(&gang, LONG);
    let joined = async |slot| join(&bootstrap(&gang, slot, &rendezvous), &Entries::default(), None).await;
    let told = clumsy_runtime::run(async {
        let (first, second) = try_join(joined(0), joined(1)).await.unwrap();
        // The first member's attempt ends while it waits for the word to go, which still comes.
        let ending = async { first.poison("stop") };
        let (started, (), _) = join3(first.start(), ending, second.start()).await;
        started.unwrap_err().to_string()
    });
    host.join().unwrap().unwrap();
    assert!(told.ends_with("stop"), "{told}");
}

#[test]
fn an_exchange_given_up_part_way_ends_the_attempt() {
    pair(LONG, async |first, second| {
        let mut landing = HostLanding::new(8);
        // Polled once, the receive has asked for its chunk. Then it is dropped.
        let given_up = first.route(1).unwrap().receive(b"half", 8, &mut landing).now_or_never();
        assert!(given_up.is_none());
        let told = first.check().unwrap_err().to_string();
        assert!(told.ends_with("slot 0 gave up receiving from slot 1"), "{told}");
        // The peer's side of the transfer ends with it.
        second.route(0).unwrap().send(b"half", b"12345678").await.unwrap_err();
    });

    // A name too long for a credit ends the attempt as any other failure does.
    pair(LONG, async |first, _second| {
        let told = received(&first, 1, &[0; 257], 0).await.unwrap_err().to_string();
        assert!(told.ends_with("a transfer label is too long"), "{told}");
        first.check().unwrap_err();
    });
}

#[test]
fn a_wait_past_its_deadline_ends_the_attempt() {
    pair(Duration::from_millis(100), async |first, second| {
        let waited = received(&first, 1, b"never sent", 8).await.unwrap_err();
        assert_eq!(waited.kind(), io::ErrorKind::TimedOut);
        let told = waited.to_string();
        assert!(told.starts_with("slot 0 receiving from slot 1: it waited "), "{told}");
        assert!(told.ends_with(" for a chunk it asked for"), "{told}");
        // The member that was waited for learns of it with nothing in flight.
        sleep(Duration::from_millis(50)).await;
        let ended = second.check().unwrap_err().to_string();
        assert!(
            ended.contains("the session with slot 0 ended before its goodbye"),
            "{ended}"
        );
        assert!(second.finish().await.is_err());
    });
}

#[test]
fn a_member_that_leaves_ends_the_wait_of_its_peer() {
    pair(LONG, async |first, second| {
        let leaving = async {
            sleep(Duration::from_millis(20)).await;
            drop(second);
        };
        let (waited, ()) = both(received(&first, 1, b"left behind", 8), leaving).await;
        let told = waited.unwrap_err().to_string();
        assert!(
            told.contains("the session with slot 1 ended before its goodbye"),
            "{told}"
        );
    });
}

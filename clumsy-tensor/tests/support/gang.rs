//! A gang whose members are tasks of one thread, in session over loopback TCP.

use std::rc::Rc;
use std::time::Duration;

use clumsy_runtime::gang::{
    Attempt,
    Bootstrap,
    Entries,
    Identity,
    join,
    serve,
};
use clumsy_tensor::mesh::{
    GangExchange,
    MeshShape,
    Seating,
};
use futures_util::future::join_all;

const LONG: Duration = Duration::from_secs(20);

/// Run `member` at every coordinate of `mesh`, each at its own slot of a gang that is in
/// session and with the hand-off of its own attempt. The member starts the gang itself. The outcomes come back by slot
/// once the members have parted.
pub fn gang_of<T>(mesh: MeshShape, member: impl AsyncFn(Rc<GangExchange>) -> T) -> Vec<T> {
    let seating = Seating::in_order(mesh);
    let gang = Identity {
        job: "mesh".into(),
        epoch: 1,
        gang: 0,
        incarnation: 1,
        slots: seating.slots(),
        credential: "tests".into(),
    };
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let rendezvous = listener.local_addr().unwrap().to_string();
    let host = {
        let gang = gang.clone();
        std::thread::spawn(move || serve(listener, gang, LONG))
    };
    let seated = async |slot: u32| {
        let bootstrap = Bootstrap {
            gang: gang.clone(),
            slot,
            rendezvous: rendezvous.as_str().into(),
            rendezvous_deadline: LONG,
            pass_deadline: LONG,
            lifeline: None,
            job: Entries::default(),
            member: Entries::default(),
        };
        let attempt = Rc::new(join(&bootstrap, &Entries::default()).await.unwrap());
        let exchange = Rc::new(GangExchange::new(attempt.clone(), seating.clone()).unwrap());
        (member(exchange).await, attempt)
    };
    let outcomes = clumsy_runtime::run(async {
        let members = join_all((0..gang.slots).map(&seated)).await;
        let (outcomes, attempts): (Vec<T>, Vec<Rc<Attempt>>) = members.into_iter().unzip();
        // Nothing else holds an attempt once its hand-off is gone.
        let part = async |attempt: Rc<Attempt>| match Rc::try_unwrap(attempt) {
            Ok(attempt) => attempt.finish().await,
            Err(_) => panic!("a hand-off outlived its member"),
        };
        // A member whose pass failed has ended its attempt, and its goodbye fails with it.
        let _ = join_all(attempts.into_iter().map(part)).await;
        outcomes
    });
    let _ = host.join().unwrap();
    outcomes
}

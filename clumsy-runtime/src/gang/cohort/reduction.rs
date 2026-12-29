//! Data routes are not control sessions. The hub times readiness in its slot and
//! introduces the reducer; the shares and their result go straight to and from it.

use std::net::SocketAddr;

use super::*;

impl Window {
    /// Rotate the work across slots and windows. With just two gangs the only edge
    /// is already open. A seal, not the original job size, names the candidates.
    pub(super) fn reducer(&self, slot: u32) -> Member {
        let n = self.sealed.len() as u64;
        let at = if n > 2 {
            (self.number % n + u64::from(slot) + 1) % n
        } else {
            0
        };
        self.sealed[at as usize]
    }
}

impl Link {
    /// A spoke waits idle for its hub, whichever end does the fold. Guard just
    /// that link's transfer: direct peers keep their deadlines and the reducer
    /// runs while folding. A contributor's two directions share one guard.
    async fn transfer<T>(&self, exchange: impl Future<Output = T>) -> T {
        let _idle = self.end.deadline().is_none().then(|| self.end.own.waiting());
        exchange.await
    }

    /// Exchange one share for the result on the very same route.
    async fn contribute(&self, window: &Window, entry: u32, share: &[u8]) -> io::Result<Vec<u8>> {
        let mut landing = HostLanding::new(share.len());
        let (term, sum) = (label(TERM, window, entry), label(SUM, window, entry));
        let sent = self.route.send(&term, &share);
        let taken = async {
            // Hold only the hub's request for the result, not its outgoing share.
            if self.end.kind == Peer::Spoke {
                self.end.own.point("window.hub.result.before").await?;
            }
            self.route.receive(&sum, share.len(), &mut landing).await
        };
        self.transfer(try_join(sent, taken)).await?;
        Ok(landing.into_bytes())
    }
}

/// Only the reducer calls the program. Its own position in the fold is independent
/// of whose device does the work and the order in which the shares arrive.
async fn collect(
    own: &Shared,
    peers: &[&Link],
    window: &Window,
    entry: u32,
    share: Vec<u8>,
    fold: impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>>,
) -> io::Result<(Vec<u8>, bool)> {
    let bytes = share.len();
    let asked = label(TERM, window, entry);
    let taken = peers.iter().map(|link| async {
        let mut landing = HostLanding::new(bytes);
        link.transfer(link.route.receive(&asked, bytes, &mut landing))
            .await
            .ok()?;
        Some((link.end.peer.gang, landing.into_bytes()))
    });
    let mut shares: Vec<_> = join_all(taken).await.into_iter().flatten().collect();
    own.check()?;
    shares.push((own.gang.gang, share));
    shares.sort_unstable_by_key(|(gang, _)| *gang);
    let whole = shares.len() == window.sealed.len();
    let reduced = fold(shares).await.map_err(|error| own.failed(error))?;
    if reduced.len() != bytes {
        let length = format!("the reduction of entry {entry} is not as long as a share");
        return Err(own.failed(io::Error::other(length)));
    }
    let given = label(SUM, window, entry);
    let sent = peers
        .iter()
        .map(|link| link.transfer(link.route.send(&given, &reduced)));
    let sent = join_all(sent).await;
    own.check()?;
    Ok((reduced, whole && sent.iter().all(Result::is_ok)))
}

impl Column {
    pub(super) async fn broadcast(&self, window: &Window, entry: u32, bytes: &[u8]) -> io::Result<()> {
        self.own.check()?;
        let tag = label(BROADCAST, window, entry);
        // Each failed route loses its spoke. As for a sum, finish the row on
        // the other links and let the window verdict account for the loss.
        join_all(self.sealed(window).iter().map(|link| link.route.send(&tag, &bytes))).await;
        self.own.check()
    }

    pub(super) async fn reduce(
        &self,
        window: &Window,
        entry: u32,
        share: Vec<u8>,
        fold: impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        self.own.check()?;
        let sealed = self.sealed(window);
        let peers: Vec<_> = sealed.iter().map(Rc::as_ref).collect();
        let reducer = window.reducer(self.own.slot);
        if reducer.gang != 0 {
            // Don't send a healthy spoke off to wait on a missing peer. The hub's
            // existing sessions already detect a late, lost or out-of-order caller.
            let ready = label(READY, window, entry);
            let ports = join_all(peers.iter().map(|link| async {
                let mut landing = HostLanding::new(2);
                link.route.receive(&ready, 2, &mut landing).await.ok()?;
                let port = u16::from_be_bytes(landing.into_bytes().try_into().unwrap());
                Some((*link, port))
            }))
            .await;
            let complete = peers.len() + 1 == window.sealed.len()
                && ports.iter().all(|port| port.is_some_and(|(link, _)| !link.end.gone()));
            let chosen = ports
                .into_iter()
                .flatten()
                .find(|(link, _)| complete && link.end.peer == reducer);
            // An empty word keeps the remaining shares on the hub's links in a void
            // window. Otherwise the port is on the same interface as the control session.
            let mut address = Vec::new();
            if let Some((link, port)) = chosen {
                let mut endpoint = link.address;
                endpoint.set_port(port);
                address = endpoint.to_string().into_bytes();
            }
            join_all(peers.iter().map(|peer| peer.say(address.clone()))).await;
            if let Some((link, _)) = chosen {
                let result = link.contribute(window, entry, &share).await;
                self.own.check()?;
                // Route::guarded loses this control session on any transfer error.
                // Complete the row with a placeholder; the verdict can only be Void.
                return Ok(result.unwrap_or(share));
            }
        }
        Ok(collect(&self.own, &peers, window, entry, share, fold).await?.0)
    }
}

impl Spoke {
    pub(super) async fn reducing(
        &self,
        window: &Window,
        entry: u32,
        share: Vec<u8>,
        fold: impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        let hub = &self.hub;
        let own = &hub.own;
        let reducer = window.reducer(own.slot);
        if reducer.gang == 0 {
            return hub.link.contribute(window, entry, &share).await;
        }

        let mut direct = self.direct.take();
        let listener = if direct.is_none() && self.me() == reducer {
            Some(TcpListener::bind((hub.link.end.session.local_addr()?.ip(), 0)).await?)
        } else {
            None
        };
        let port = listener
            .as_ref()
            .map(TcpListener::local_addr)
            .transpose()?
            .map_or(0, |addr| addr.port());
        let ready = label(READY, window, entry);
        let address = hub
            .idle(async {
                hub.link.route.send(&ready, &&port.to_be_bytes()[..]).await?;
                hub.link
                    .hear()
                    .await?
                    .ok_or_else(|| hub.out("the hub parted inside a reduction"))
            })
            .await?;
        if address.is_empty() {
            self.direct.set(direct);
            return hub.link.contribute(window, entry, &share).await;
        }

        if direct.is_none() {
            let address = std::str::from_utf8(&address)
                .ok()
                .and_then(|text| text.parse().ok())
                .ok_or_else(|| hub.out("the hub gave no reducer address"))?;
            let joining = self.connect(window, reducer, listener, address);
            direct = Some(match own.within(own.pass_deadline, joining).await {
                Some(Ok(links)) => links,
                _ => {
                    self.incomplete.set(true);
                    Box::default()
                }
            });
        }
        let links = direct.as_deref().expect("the slot has connected or failed");
        let result = if reducer == self.me() {
            let peers: Vec<_> = std::iter::once(&*hub.link).chain(links.iter()).collect();
            let (result, whole) = collect(own, &peers, window, entry, share, fold).await?;
            if !whole {
                self.incomplete.set(true);
            }
            result
        } else if let Some(link) = links.first() {
            link.contribute(window, entry, &share).await.unwrap_or_else(|_| {
                self.incomplete.set(true);
                share
            })
        } else {
            share
        };
        self.direct.set(direct);
        own.check()?;
        Ok(result)
    }

    /// Peer sessions last through all entries of this window, never across a new
    /// seal. Check the job, epoch, slot and both incarnations before opening a route.
    async fn connect(
        &self,
        window: &Window,
        reducer: Member,
        listener: Option<TcpListener>,
        address: SocketAddr,
    ) -> io::Result<Box<[Link]>> {
        let own = &self.hub.own;
        let hello = preamble(&own.gang, own.slot, reducer);
        let mut links = Vec::new();
        if let Some(listener) = listener {
            while links.len() + 2 < window.sealed.len() {
                let (session, _) = listener.accept().await?;
                session.set_nodelay(true)?;
                let (peer, slot, meant) = introduced(&session, &own.gang).await?;
                if slot != own.slot
                    || meant != reducer
                    || peer.gang == 0
                    || peer == reducer
                    || !window.sealed.contains(&peer)
                    || links.iter().any(|link: &Link| link.end.peer == peer)
                {
                    return Err(malformed("unexpected caller at a slot's reducer"));
                }
                send_frame(&session, hello.clone()).await?;
                links.push(Link::open(own, session, peer, slot, Peer::Direct).await?);
            }
        } else {
            let session = TcpStream::connect(address).await?;
            session.set_nodelay(true)?;
            send_frame(&session, hello).await?;
            if introduced(&session, &own.gang).await? != (reducer, own.slot, reducer) {
                return Err(malformed("unexpected reducer in this slot"));
            }
            links.push(Link::open(own, session, reducer, own.slot, Peer::Direct).await?);
        }
        Ok(links.into())
    }
}

//! Transpose one column on its existing hub links. A two-gang column moves
//! just the remote pieces. With more gangs the hub relays a piece at a time,
//! never a stack of whole gradients. Arithmetic belongs to the destination.

use super::*;

/// Traffic for a column with one shard per gang. All lists are in gang order.
#[derive(Clone, Copy)]
pub enum Shards<'a> {
    /// Send the local shard once and receive the other shards.
    /// A committed update has no later verdict to discard placeholders:
    /// losing a source must fail the exchange instead.
    Gather {
        local: &'a [u8],
        lengths: &'a [usize],
        committed: bool,
    },
    /// Send each other gang its term and receive all terms for our `bytes`.
    /// `parts` has an empty slot for this gang, which keeps its term locally.
    Scatter { parts: &'a [Vec<u8>], bytes: usize },
}

impl Shards<'_> {
    fn check(self, window: &Window, own: &Shared, gangs: u32) -> io::Result<usize> {
        own.check()?;
        let n = gangs as usize;
        let me = own.gang.gang as usize;
        let fits = match self {
            Self::Gather { local, lengths, .. } => lengths.len() == n && lengths.get(me) == Some(&local.len()),
            Self::Scatter { parts, .. } => parts.len() == n && parts.get(me).is_some_and(Vec::is_empty),
        };
        if !fits
            || window.sealed.len() != n
            || window
                .sealed
                .iter()
                .enumerate()
                .any(|(i, member)| member.gang as usize != i)
        {
            return Err(own.failed(io::Error::other("a shard exchange needs every gang in the window")));
        }
        Ok(n)
    }
}

impl Link {
    async fn shard(&self, tag: &[u8], bytes: usize) -> io::Result<Vec<u8>> {
        let mut landing = HostLanding::new(bytes);
        self.route.receive(tag, bytes, &mut landing).await?;
        Ok(landing.into_bytes())
    }
}

impl Column {
    async fn shards(&self, window: &Window, entry: u32, shards: Shards<'_>) -> io::Result<Vec<Vec<u8>>> {
        let n = shards.check(window, &self.own, self.gangs)?;
        let links = self.sealed(window);
        let mut peers = vec![None; n];
        for link in &links {
            peers[link.end.peer.gang as usize] = Some(link.as_ref());
        }
        // As for broadcast, a lost spoke voids this window. Keep the remaining
        // routes in lockstep with correctly shaped placeholders until verdict.
        let mut mine = Vec::with_capacity(n);
        match shards {
            Shards::Gather {
                local,
                lengths,
                committed,
            } => {
                let tag = label(GATHER, window, entry);
                mine.push(Vec::new());
                for (owner, &bytes) in lengths.iter().enumerate() {
                    let part = if owner == 0 {
                        local
                    } else {
                        let received = match peers[owner] {
                            Some(link) => link.shard(&tag, bytes).await,
                            None => Err(io::Error::other("lost a weight shard owner")),
                        };
                        mine.push(if committed {
                            received.map_err(|error| self.own.failed(error))?
                        } else {
                            received.unwrap_or_else(|_| vec![0; bytes])
                        });
                        &mine[owner]
                    };
                    let others = links.iter().filter(|link| link.end.peer.gang as usize != owner);
                    let sent = join_all(others.map(|link| link.route.send(&tag, &part))).await;
                    if committed {
                        for result in sent {
                            result.map_err(|error| self.own.failed(error))?;
                        }
                    }
                }
            }
            Shards::Scatter { parts, bytes } => {
                let tag = label(SCATTER, window, entry);
                for (owner, part) in parts.iter().enumerate() {
                    let len = if owner == 0 { bytes } else { part.len() };
                    let terms = join_all(peers.iter().enumerate().map(|(source, peer)| async move {
                        if source == 0 || source == owner {
                            return Vec::new();
                        }
                        if let Some(link) = peer
                            && let Ok(term) = link.shard(&tag, len).await
                        {
                            return term;
                        }
                        vec![0; len]
                    }))
                    .await;
                    if owner == 0 {
                        mine = terms;
                    } else if let Some(link) = peers[owner] {
                        let _ = link.route.send(&tag, part).await;
                        for (source, term) in terms.iter().enumerate().skip(1) {
                            if source != owner {
                                let _ = link.route.send(&tag, term).await;
                            }
                        }
                    }
                }
            }
        }
        self.own.check()?;
        Ok(mine)
    }
}

impl Publisher {
    /// Exchange unequal shards between corresponding slots of a full window.
    /// Returns one payload per source, empty for this gang. A lost source can
    /// leave placeholders; as with [`Self::reduce`], await the verdict before use.
    pub async fn shards(&self, window: &Window, entry: u32, shards: Shards<'_>) -> io::Result<Vec<Vec<u8>>> {
        self.column.shards(window, entry, shards).await
    }
}

impl Relay {
    /// Exchange shards in this slot as the [publisher](Publisher::shards) does.
    pub async fn shards(&self, window: &Window, entry: u32, shards: Shards<'_>) -> io::Result<Vec<Vec<u8>>> {
        self.column.shards(window, entry, shards).await
    }
}

impl Spoke {
    /// Exchange shards in this slot as the [publisher](Publisher::shards) does.
    pub async fn shards(&self, window: &Window, entry: u32, shards: Shards<'_>) -> io::Result<Vec<Vec<u8>>> {
        let n = shards.check(window, &self.hub.own, self.gangs)?;
        let me = self.me().gang as usize;
        let link = &self.hub.link;
        self.hub
            .idle(async {
                let mut mine = Vec::with_capacity(n);
                match shards {
                    Shards::Gather { local, lengths, .. } => {
                        let tag = label(GATHER, window, entry);
                        for (owner, &bytes) in lengths.iter().enumerate() {
                            if owner == me {
                                link.route.send(&tag, &local).await?;
                                mine.push(Vec::new());
                            } else {
                                mine.push(link.shard(&tag, bytes).await?);
                            }
                        }
                    }
                    Shards::Scatter { parts, bytes } => {
                        let tag = label(SCATTER, window, entry);
                        for (owner, part) in parts.iter().enumerate() {
                            if owner != me {
                                link.route.send(&tag, part).await?;
                            } else {
                                for source in 0..n {
                                    mine.push(if source == me {
                                        Vec::new()
                                    } else {
                                        link.shard(&tag, bytes).await?
                                    });
                                }
                            }
                        }
                    }
                }
                Ok(mine)
            })
            .await
    }
}

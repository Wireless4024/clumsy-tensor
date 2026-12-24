//! The memory that two members on one host hand the chunks of a transfer over in: slots of a
//! file that both map, and how the two ends of a session come to share them.
//!
//! The end that receives makes the file and the end that sends maps it too. A slot is
//! written by the sender from the credit that lends it until the sender says it is filled,
//! and read by the receiver from then until the receiver lends it again. Nothing but that
//! order keeps a writer out of a slot that is read: the file is sealed in its length only.
//!
//! The two ends agree while their session opens, before it carries anything. An end whose
//! session joins one address offers the name of a socket that only its own network namespace
//! reaches; each end hands the descriptor of its file to the other's socket, maps what it was
//! handed and says whether that holds. Only two ends that both say yes share. Every other
//! pair carries its chunks as bytes, over what its [build](TransportChoice) chose, and no
//! transfer finds out part-way.

use super::wire::{
    Reader,
    Writer,
    malformed,
    receive_frame,
    send_frame,
};
use crate::{
    buf::ReadBuffers,
    net::TcpStream,
};
use std::io;

/// How many chunks one direction of a route holds between their source and where they land.
/// A receiver asks for that many ahead, so the next chunk is filled while one lands.
pub(super) const SLOTS: usize = 4;

/// Whether a route may hand its chunks over in memory. `clumsy.gang.route` selects it when
/// this crate is built.
#[clumsy_compute_macros::clumsy_config("clumsy.gang.route")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum RouteChoice {
    /// The two ends of a session that joins one address share the slots of each direction,
    /// and a chunk crosses in them. Every other session carries its chunks as bytes.
    #[default]
    Shared,
    /// Every session carries its chunks as bytes.
    Staged,
}

/// What carries the chunks of a session whose two ends share no slots. `clumsy.gang.transport`
/// selects it when this crate is built, and the two ends of a session must have been built
/// with the same choice.
#[clumsy_compute_macros::clumsy_config("clumsy.gang.transport")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum TransportChoice {
    /// The session's own stream, as frames.
    #[default]
    Tcp,
    /// A libfabric endpoint that the session opens for its chunks. A pair that cannot open
    /// one is refused: nothing falls back to the stream.
    Ofi,
}

/// Say what carries the chunks of this end of `session`, and take what the other end says.
/// Both ends call it once they have [agreed](agree) on their slots.
pub(super) async fn carried(session: &TcpStream, ours: TransportChoice) -> io::Result<TransportChoice> {
    let mut said = Writer::default();
    said.u8(ours as u8);
    send_frame(session, said.frame()).await?;
    let fields = receive_frame(session).await?;
    let mut heard = Reader(&fields);
    let theirs = heard.u8()?;
    heard.end()?;
    [TransportChoice::Tcp, TransportChoice::Ofi]
        .into_iter()
        .find(|choice| *choice as u8 == theirs)
        .ok_or_else(|| malformed("a session names something else than a stream or a fabric for its chunks"))
}

/// What the two ends of a session agreed their chunks cross in.
pub(super) enum Agreed {
    /// Memory both ends map: the slots this end made, which it receives in, and the slots
    /// the other end made, which it sends in.
    Shared { inward: ReadBuffers, outward: ReadBuffers },
    /// Bytes, over what the build chose for them, and why. `failed` when this end set out to
    /// share and could not: the pair is slower than its place allows, which its operator is
    /// told.
    Staged { why: Box<str>, failed: bool },
}

/// One word of the agreement: yes, with what the other end needs for its next step, or no
/// and why.
type Word = Result<Box<str>, Box<str>>;

/// Say `ours` and take what the other end says at the same step. Both ends say theirs
/// first, and a word is far smaller than what a session holds unread.
async fn exchange(session: &TcpStream, ours: &Word) -> io::Result<Word> {
    let mut said = Writer::default();
    let (yes, with) = match ours {
        Ok(with) => (1, with),
        Err(why) => (0, why),
    };
    said.u8(yes);
    said.text(with);
    send_frame(session, said.frame()).await?;
    let fields = receive_frame(session).await?;
    let mut heard = Reader(&fields);
    let yes = heard.u8()?;
    let with = heard.text()?;
    heard.end()?;
    match yes {
        1 => Ok(Ok(with)),
        0 => Ok(Err(with)),
        _ => Err(malformed("a word of a session's agreement is neither yes nor no")),
    }
}

/// Agree with the other end of `session` on what the chunks of its route cross in. Both
/// ends call it once the session has shown whose it is and before it carries anything else.
#[cfg(not(target_os = "linux"))]
pub(super) async fn agree(session: &TcpStream, _: RouteChoice) -> io::Result<Agreed> {
    let why: Box<str> = "this system hands no memory from one process to another".into();
    exchange(session, &Err(why.clone())).await?;
    Ok(Agreed::Staged { why, failed: false })
}

/// Agree with the other end of `session` on what the chunks of its route cross in. Both
/// ends call it once the session has shown whose it is and before it carries anything else.
///
/// Each step is one word from each end, so both know after it whether the next one comes.
#[cfg(target_os = "linux")]
pub(super) async fn agree(session: &TcpStream, choice: RouteChoice) -> io::Result<Agreed> {
    let staged = |why: Box<str>, failed| Ok(Agreed::Staged { why, failed });
    let theirs = |why: &str| -> Box<str> { format!("the other end shares none: {why}").into() };

    // What this end lends, and where it takes what the other end lends. One address is one
    // host and one network namespace, which is as far as the name of a door reaches. A
    // pair that a cable or two namespaces join has two, and its bytes stay on its link.
    let own: Result<linux::Own, (Box<str>, bool)> = match choice {
        RouteChoice::Staged => Err(("this build hands no chunk over in memory".into(), false)),
        RouteChoice::Shared if session.local_addr()?.ip() != session.peer_addr()?.ip() => {
            Err(("the session joins two addresses".into(), false))
        }
        RouteChoice::Shared => {
            linux::Own::make().map_err(|error| (format!("it has no slots to lend: {error}").into(), true))
        }
    };
    let offer: Word = match &own {
        Ok(own) => Ok(own.name.clone()),
        Err((why, _)) => Err(why.clone()),
    };
    let (own, door) = match (own, exchange(session, &offer).await?) {
        (Err((why, failed)), _) => return staged(why, failed),
        (Ok(_), Err(why)) => return staged(theirs(&why), false),
        (Ok(own), Ok(door)) => (own, door),
    };

    // Each end hands its file to the other's door, and says so: nothing waits at a door.
    let handed = own.hand(&door);
    let said: Word = match &handed {
        Ok(_) => Ok(Box::default()),
        Err(error) => Err(format!("it could not hand its slots over: {error}").into()),
    };
    let heard = exchange(session, &said).await?;
    match (said, heard) {
        (Err(why), _) => return staged(why, true),
        (Ok(_), Err(why)) => return staged(theirs(&why), false),
        (Ok(_), Ok(_)) => {}
    }

    // Each end maps what it was handed, and says whether that is the slots of a route.
    let taken = own.take();
    let said: Word = match &taken {
        Ok(_) => Ok(Box::default()),
        Err(error) => Err(format!("it could not take the other end's slots: {error}").into()),
    };
    let heard = exchange(session, &said).await?;
    match (taken, said, heard) {
        (Ok(outward), _, Ok(_)) => Ok(Agreed::Shared {
            inward: own.slots,
            outward,
        }),
        (_, Err(why), _) => staged(why, true),
        (_, Ok(_), Err(why)) => staged(theirs(&why), false),
        (Err(error), Ok(_), Ok(_)) => Err(error),
    }
}

#[cfg(test)]
mod built {
    use super::{
        RouteChoice,
        TransportChoice,
    };

    /// Check that the build chose `built` for the setting `name`, whose source default is
    /// `default`.
    fn chosen(name: &str, built: String, default: &str) {
        let set = std::env::var("CLUMSY_CONFIG_SET").unwrap_or_default();
        let asked = (set.split(',').filter_map(|setting| setting.trim().split_once('=')))
            .find(|(key, _)| key.trim() == name)
            .map(|(_, choice)| choice.trim().trim_matches(['"', '\'']).to_owned());
        // The test reads the environment it runs in, which is the one its crate was built in
        // when Cargo runs it. A choice of null is no choice.
        match asked.as_deref().filter(|asked| *asked != "null") {
            Some(asked) => assert_eq!(built, asked, "CLUMSY_CONFIG_SET must rebuild what {name} chose"),
            // A file may choose as well. Without one the source says.
            None if std::env::var_os("CLUMSY_CONFIG").is_none() => assert_eq!(built, default),
            None => {}
        }
    }

    #[test]
    fn the_build_says_whether_a_route_may_share() {
        chosen("clumsy.gang.route", format!("{:?}", RouteChoice::default()), "Shared");
    }

    #[test]
    fn the_build_says_what_carries_the_chunks_of_a_pair_that_shares_none() {
        chosen(
            "clumsy.gang.transport",
            format!("{:?}", TransportChoice::default()),
            "Tcp",
        );
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{
        super::route::CHUNK,
        SLOTS,
    };
    use crate::buf::ReadBuffers;
    use std::{
        fs::File,
        hash::{
            BuildHasher,
            Hasher,
            RandomState,
        },
        io,
        os::{
            fd::{
                AsRawFd,
                FromRawFd,
            },
            linux::net::SocketAddrExt,
            unix::net::{
                SocketAddr,
                UnixListener,
                UnixStream,
            },
        },
    };

    /// What one end of a session lends the other: the slots it receives in, and the door it
    /// takes the other end's slots at.
    pub struct Own {
        file: File,
        pub slots: ReadBuffers,
        door: UnixListener,
        /// The name of the door, which only this end's network namespace reaches and which
        /// is told to the other end alone.
        pub name: Box<str>,
    }

    /// A door that takes one file, under a name that nothing else on the host has. Nothing
    /// waits at it: an end takes what was handed there once it is told that it was.
    fn door() -> io::Result<(UnixListener, Box<str>)> {
        let word = || RandomState::new().build_hasher().finish();
        let name: Box<str> = format!("clumsy-gang-slots-{:016x}{:016x}", word(), word()).into();
        let door = UnixListener::bind_addr(&SocketAddr::from_abstract_name(&*name)?)?;
        door.set_nonblocking(true)?;
        Ok((door, name))
    }

    impl Own {
        pub fn make() -> io::Result<Self> {
            let file = make(CHUNK, SLOTS)?;
            // SAFETY: the other end writes these slots as the route orders, which is what
            // its end of the session is held to.
            let slots = unsafe { slots(&file, CHUNK, SLOTS)? };
            let (door, name) = door()?;
            Ok(Self {
                file,
                slots,
                door,
                name,
            })
        }

        /// Hand the file of this end's slots to the door the other end named. The connection
        /// is kept until the agreement ends, so that what it carries is there to take.
        pub fn hand(&self, door: &str) -> io::Result<UnixStream> {
            let there = UnixStream::connect_addr(&SocketAddr::from_abstract_name(door)?)?;
            hand(&there, &self.file)?;
            Ok(there)
        }

        /// The slots the other end handed to this end's door, which it has said it did.
        pub fn take(&self) -> io::Result<ReadBuffers> {
            let (here, _) = self.door.accept()?;
            // SAFETY: the other end writes and reads these slots as the route orders.
            unsafe { slots(&taken(&here)?, CHUNK, SLOTS) }
        }
    }

    /// The seals of a file of slots: its length stays what it is, so no access to a mapping of it
    /// is past its end, and the seals stay what they are.
    const SEALS: libc::c_int = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;

    /// A new file of `slots` slots of `slot_bytes`, which no path names and which lives as long
    /// as a descriptor or a mapping of it does.
    fn make(slot_bytes: usize, slots: usize) -> io::Result<File> {
        let flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
        // SAFETY: the name is a C string. The call makes a descriptor or fails.
        let made = unsafe { libc::memfd_create(c"clumsy-gang-slots".as_ptr(), flags) };
        if made < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `made` is a new descriptor that nothing else owns.
        let file = unsafe { File::from_raw_fd(made) };
        file.set_len((slot_bytes * slots) as u64)?;
        // SAFETY: the descriptor is open, and the seals are flags.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, SEALS) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(file)
    }

    /// The slots of `file`, once it is seen to be what [`make`] makes for `slots` slots of
    /// `slot_bytes`: that long and sealed in its length. A file a peer hands over is checked
    /// before a byte of it is mapped.
    ///
    /// # Safety
    /// The other end of the session keeps to the order of the route: it writes a slot only while
    /// it is lent to it, and reads one only once it is said to be filled.
    unsafe fn slots(file: &File, slot_bytes: usize, slots: usize) -> io::Result<ReadBuffers> {
        let wrong = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("a file of slots {what}"));
        if file.metadata()?.len() != (slot_bytes * slots) as u64 {
            return Err(wrong("has another length than its slots"));
        }
        // SAFETY: the descriptor is open, and the call only reads its seals.
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 {
            return Err(io::Error::last_os_error());
        }
        if seals & SEALS != SEALS {
            return Err(wrong("is not sealed in its length"));
        }
        // SAFETY: the file keeps its length, and the caller answers for the other end.
        unsafe { ReadBuffers::mapped(file, slot_bytes, slots) }
    }

    /// Room for the control message of one descriptor, aligned as its header is.
    #[repr(C, align(8))]
    struct Control([u8; 32]);

    impl Control {
        /// The room, and how much of it a message of one descriptor takes with its padding.
        fn new() -> (Self, usize) {
            // SAFETY: the length of a control message that carries one descriptor is a constant.
            let space = unsafe { libc::CMSG_SPACE(size_of::<libc::c_int>() as u32) } as usize;
            let control = Self([0; 32]);
            assert!(space <= control.0.len() && align_of::<libc::cmsghdr>() <= align_of::<Self>());
            (control, space)
        }
    }

    /// Hand the descriptor of `file` to the other end of `socket`, beside one byte.
    fn hand(socket: &UnixStream, file: &File) -> io::Result<()> {
        let mut byte = [1u8];
        let mut part = libc::iovec {
            iov_base: byte.as_mut_ptr().cast(),
            iov_len: 1,
        };
        let (mut control, space) = Control::new();
        // SAFETY: an all-zero message header is valid, and every pointer set below outlives the call.
        let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
        message.msg_iov = &mut part;
        message.msg_iovlen = 1;
        message.msg_control = control.0.as_mut_ptr().cast();
        message.msg_controllen = space as _;
        // SAFETY: the control buffer is aligned for its header and holds one header and one
        // descriptor, as its length says.
        unsafe {
            let header = libc::CMSG_FIRSTHDR(&message);
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(size_of::<libc::c_int>() as u32) as _;
            libc::CMSG_DATA(header)
                .cast::<libc::c_int>()
                .write_unaligned(file.as_raw_fd());
            if libc::sendmsg(socket.as_raw_fd(), &message, libc::MSG_NOSIGNAL) != 1 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    /// Take the descriptor the other end of `socket` handed over. Nothing waits here: the other
    /// end says on the session that it has handed it, and only then is it taken.
    fn taken(socket: &UnixStream) -> io::Result<File> {
        let mut byte = [0u8];
        let mut part = libc::iovec {
            iov_base: byte.as_mut_ptr().cast(),
            iov_len: 1,
        };
        let (mut control, _) = Control::new();
        // SAFETY: as in `hand`.
        let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
        message.msg_iov = &mut part;
        message.msg_iovlen = 1;
        message.msg_control = control.0.as_mut_ptr().cast();
        // The room is for one descriptor and no padding, so a second one that was sent beside
        // it is installed nowhere.
        // SAFETY: the length of a control message that carries one descriptor is a constant.
        message.msg_controllen = unsafe { libc::CMSG_LEN(size_of::<libc::c_int>() as u32) } as _;
        let flags = libc::MSG_DONTWAIT | libc::MSG_CMSG_CLOEXEC;
        // SAFETY: the buffers are as long as the header says and the control buffer is aligned
        // for its header, and a descriptor that came is owned by the file made of it alone.
        unsafe {
            match libc::recvmsg(socket.as_raw_fd(), &mut message, flags) {
                1 => {}
                0 => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "the other end closed and handed nothing over",
                    ));
                }
                _ => return Err(io::Error::last_os_error()),
            }
            let header = libc::CMSG_FIRSTHDR(&message);
            if header.is_null() || (*header).cmsg_level != libc::SOL_SOCKET || (*header).cmsg_type != libc::SCM_RIGHTS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "no descriptor was handed over",
                ));
            }
            Ok(File::from_raw_fd(
                libc::CMSG_DATA(header).cast::<libc::c_int>().read_unaligned(),
            ))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{
            super::{
                Agreed,
                RouteChoice,
                agree,
                exchange,
            },
            *,
        };
        use crate::net::{
            TcpListener,
            TcpStream,
        };
        use futures_util::future::try_join;

        /// The two ends of a session, the second of which was called at `address`.
        async fn session(address: &str) -> io::Result<(TcpStream, TcpStream)> {
            let listener = TcpListener::bind((address, 0)).await?;
            let called = listener.local_addr()?;
            let (caller, (answerer, _)) = try_join(TcpStream::connect(called), listener.accept()).await?;
            Ok((caller, answerer))
        }

        fn staged(agreed: Agreed) -> (Box<str>, bool) {
            match agreed {
                Agreed::Staged { why, failed } => (why, failed),
                Agreed::Shared { .. } => panic!("the ends share"),
            }
        }

        /// A slot of `ours` reads what was written to the slot of that number of `theirs`.
        fn seen(ours: &ReadBuffers, theirs: &ReadBuffers, mark: u8) -> io::Result<()> {
            let mut written = ours.acquire(CHUNK)?;
            let number = ours.number(&written);
            written.as_bytes_mut()[..2].copy_from_slice(&[mark, mark]);
            let read: Vec<_> = (0..SLOTS).map(|_| theirs.acquire(CHUNK)).collect::<io::Result<_>>()?;
            let read = read.iter().find(|slot| theirs.number(slot) == number).unwrap();
            assert_eq!(read.as_bytes()[..3], [mark, mark, 0]);
            Ok(())
        }

        #[test]
        fn two_ends_on_one_address_share_the_slots_of_each_direction() -> io::Result<()> {
            crate::block_on(async {
                let (caller, answerer) = session("127.0.0.1").await?;
                let agreed = try_join(
                    agree(&caller, RouteChoice::Shared),
                    agree(&answerer, RouteChoice::Shared),
                );
                let (
                    Agreed::Shared { inward, outward },
                    Agreed::Shared {
                        inward: at,
                        outward: to,
                    },
                ) = agreed.await?
                else {
                    panic!("two ends on one address share");
                };
                // What one end sends in is what the other receives in, each way.
                seen(&outward, &at, 4)?;
                seen(&to, &inward, 6)?;
                assert!(!outward.shares_memory(&inward));
                Ok(())
            })
        }

        #[test]
        fn an_end_that_shares_none_keeps_both_in_the_session() -> io::Result<()> {
            crate::block_on(async {
                let (caller, answerer) = session("127.0.0.1").await?;
                let agreed = try_join(
                    agree(&caller, RouteChoice::Shared),
                    agree(&answerer, RouteChoice::Staged),
                );
                let (shares, shares_none) = agreed.await?;
                let (why, failed) = staged(shares);
                assert!(why.starts_with("the other end shares none: this build"), "{why}");
                assert!(!failed);
                let (why, failed) = staged(shares_none);
                assert!(why.starts_with("this build"), "{why}");
                assert!(!failed);
                Ok(())
            })
        }

        #[test]
        fn two_addresses_keep_both_ends_in_the_session() -> io::Result<()> {
            crate::block_on(async {
                // A call to another address of the loopback leaves from the first one.
                let (caller, answerer) = session("127.0.0.2").await?;
                assert_ne!(caller.local_addr()?.ip(), caller.peer_addr()?.ip());
                let agreed = try_join(
                    agree(&caller, RouteChoice::Shared),
                    agree(&answerer, RouteChoice::Shared),
                );
                let (caller, answerer) = agreed.await?;
                for end in [caller, answerer] {
                    let (why, failed) = staged(end);
                    assert_eq!(&*why, "the session joins two addresses");
                    assert!(!failed);
                }
                Ok(())
            })
        }

        /// What an end that keeps to the agreement makes of one that does not: the other end
        /// offers a door of its own, then hands over `handed` when it hands anything, and
        /// says that it did when `says` is so.
        async fn lied_to(handed: Option<File>, says: bool) -> io::Result<(Box<str>, bool)> {
            let (honest, liar) = session("127.0.0.1").await?;
            let lies = async {
                let (door, name) = door()?;
                let theirs = exchange(&liar, &Ok(name)).await?.unwrap();
                let there = UnixStream::connect_addr(&SocketAddr::from_abstract_name(&*theirs)?)?;
                if let Some(handed) = &handed {
                    hand(&there, handed)?;
                }
                let said = if says {
                    Ok(Box::default())
                } else {
                    Err("it would not".into())
                };
                if exchange(&liar, &said).await?.is_ok() && says {
                    // It takes what the honest end lent, and hears what that end made of it.
                    taken(&door.accept()?.0)?;
                    assert!(exchange(&liar, &Ok(Box::default())).await?.is_err());
                }
                Ok(())
            };
            let (agreed, ()) = try_join(agree(&honest, RouteChoice::Shared), lies).await?;
            Ok(staged(agreed))
        }

        #[test]
        fn an_end_is_not_fooled_into_slots_that_are_none() -> io::Result<()> {
            crate::block_on(async {
                // A file of another length, a file whose length may change, and no file.
                let (why, failed) = lied_to(Some(make(CHUNK, SLOTS - 1)?), true).await?;
                assert!(
                    why.contains("could not take") && why.contains("another length"),
                    "{why}"
                );
                assert!(failed);
                // SAFETY: the name is a C string, and the new descriptor is the file's alone.
                let plain = unsafe { File::from_raw_fd(libc::memfd_create(c"plain".as_ptr(), libc::MFD_CLOEXEC)) };
                plain.set_len((CHUNK * SLOTS) as u64)?;
                let (why, failed) = lied_to(Some(plain), true).await?;
                assert!(why.contains("could not take") && why.contains("not sealed"), "{why}");
                assert!(failed);
                let (why, failed) = lied_to(None, true).await?;
                assert!(why.contains("could not take"), "{why}");
                assert!(failed);
                // An end that says it handed nothing over is believed, and is the one at fault.
                let (why, failed) = lied_to(None, false).await?;
                assert_eq!(&*why, "the other end shares none: it would not");
                assert!(!failed);
                Ok(())
            })
        }

        #[test]
        fn a_file_of_slots_keeps_its_length_and_another_file_is_no_slots() -> io::Result<()> {
            const SLOT: usize = 1 << 16;
            let file = make(SLOT, 4)?;
            assert!(file.set_len(SLOT as u64).is_err());
            assert!(file.set_len(8 * SLOT as u64).is_err());
            // SAFETY: this test is both ends.
            let (ours, theirs) = unsafe { (slots(&file, SLOT, 4)?, slots(&file.try_clone()?, SLOT, 4)?) };
            let mut written = ours.acquire(SLOT)?;
            let number = ours.number(&written).unwrap();
            written.as_bytes_mut().fill(5);
            drop(written);
            let read: Vec<_> = (0..4).map(|_| theirs.acquire(SLOT)).collect::<io::Result<_>>()?;
            let filled = read.iter().find(|slot| theirs.number(slot) == Some(number)).unwrap();
            assert!(filled.as_bytes().iter().all(|byte| *byte == 5));
            // Slots of another size, and a file nothing sealed.
            let error = unsafe { slots(&file, SLOT, 2) }.err().unwrap();
            assert!(error.to_string().contains("another length"), "{error}");
            // SAFETY: the name is a C string, and the new descriptor is the file's alone.
            let plain = unsafe { File::from_raw_fd(libc::memfd_create(c"plain".as_ptr(), libc::MFD_CLOEXEC)) };
            plain.set_len(4 * SLOT as u64)?;
            let error = unsafe { slots(&plain, SLOT, 4) }.err().unwrap();
            assert!(error.to_string().contains("not sealed"), "{error}");
            Ok(())
        }

        #[test]
        fn a_descriptor_handed_over_is_the_same_file() -> io::Result<()> {
            const SLOT: usize = 1 << 16;
            let (here, there) = UnixStream::pair()?;
            // Nothing was handed over yet, and nothing waits for it.
            assert!(taken(&there).is_err());
            let file = make(SLOT, 2)?;
            hand(&here, &file)?;
            let theirs = taken(&there)?;
            // SAFETY: this test is both ends.
            let (ours, theirs) = unsafe { (slots(&file, SLOT, 2)?, slots(&theirs, SLOT, 2)?) };
            let mut written = ours.acquire(SLOT)?;
            let number = ours.number(&written).unwrap();
            written.as_bytes_mut().fill(3);
            drop(written);
            let read: Vec<_> = (0..2).map(|_| theirs.acquire(SLOT)).collect::<io::Result<_>>()?;
            let filled = read.iter().find(|slot| theirs.number(slot) == Some(number)).unwrap();
            assert!(filled.as_bytes().iter().all(|byte| *byte == 3));
            Ok(())
        }
    }
}

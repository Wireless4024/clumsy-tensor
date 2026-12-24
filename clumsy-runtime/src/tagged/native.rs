//! Linux libfabric ABI. All provider calls and handle destruction stay on the endpoint's owner thread.
use super::{
    DeviceRegistration,
    Direction,
    abi::*,
};
pub(super) mod memory;
use memory::Payload;
use std::{
    ffi::{
        CStr,
        CString,
        c_char,
        c_void,
    },
    io,
    mem,
    net::IpAddr,
    ptr::{
        self,
        null,
        null_mut,
    },
    rc::Rc,
};

struct Library(*mut c_void);
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            libc::dlclose(self.0);
        }
    }
}
type Get = unsafe extern "C" fn(u32, *const c_char, *const c_char, u64, *const fi_info, *mut *mut fi_info) -> i32;
type Dup = unsafe extern "C" fn(*const fi_info) -> *mut fi_info;
type Free = unsafe extern "C" fn(*mut fi_info);
type Fabric = unsafe extern "C" fn(*mut fi_fabric_attr, *mut *mut fid_fabric, *mut c_void) -> i32;
type Version = unsafe extern "C" fn() -> u32;
type Dlvsym = unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> *mut c_void;
const REQUESTED_API: u32 = (1 << 16) | 17;
struct Api {
    _lib: Library,
    version: u32,
    get: Get,
    dup: Dup,
    free: Free,
    fabric: Fabric,
}
impl Api {
    fn load() -> io::Result<Rc<Self>> {
        unsafe {
            let h = libc::dlopen(c"libfabric.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if h.is_null() {
                return Err(io::Error::new(io::ErrorKind::NotFound, "libfabric.so.1 unavailable"));
            }
            let lib = Library(h);
            // The API request to fi_getinfo does not select the ELF ABI of fi_info.
            let resolver = libc::dlsym(libc::RTLD_DEFAULT, c"dlvsym".as_ptr());
            if resolver.is_null() {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "OFI needs versioned symbol lookup",
                ));
            }
            let resolve = mem::transmute::<*mut c_void, Dlvsym>(resolver);
            // Some loaders accept *any* version string for a completely unversioned DSO.
            if !resolve(h, c"fi_version".as_ptr(), c"CLUMSY_UNDEFINED_ABI".as_ptr()).is_null() {
                return Err(io::Error::new(io::ErrorKind::Unsupported, "unversioned libfabric ABI"));
            }
            macro_rules! sym {
                ($s:expr,$abi:expr,$t:ty) => {{
                    let p = resolve(h, $s.as_ptr(), $abi.as_ptr());
                    if p.is_null() {
                        return Err(io::Error::new(
                            io::ErrorKind::Unsupported,
                            format!(
                                "missing libfabric symbol {}@{}",
                                $s.to_string_lossy(),
                                $abi.to_string_lossy()
                            ),
                        ));
                    }
                    mem::transmute::<*mut c_void, $t>(p)
                }};
            }
            let version = sym!(c"fi_version", c"FABRIC_1.0", Version)();
            if version < REQUESTED_API {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "libfabric API {}.{} is older than 1.17",
                        version >> 16,
                        version & 0xffff
                    ),
                ));
            }
            // Keep allocation, discovery and release on the same ABI. The
            // library owns the complete domain attributes (1.20 extends the
            // 1.17 prefix); Rust never allocates or copies them by value.
            let info_abi = if version >= memory::DMA_BUF_API {
                c"FABRIC_1.7"
            } else {
                c"FABRIC_1.3"
            };
            Ok(Rc::new(Self {
                version,
                get: sym!(c"fi_getinfo", info_abi, Get),
                dup: sym!(c"fi_dupinfo", info_abi, Dup),
                free: sym!(c"fi_freeinfo", info_abi, Free),
                fabric: sym!(c"fi_fabric", c"FABRIC_1.1", Fabric),
                _lib: lib,
            }))
        }
    }
}
struct Info(*mut fi_info, Free);
impl Drop for Info {
    fn drop(&mut self) {
        unsafe { (self.1)(self.0) }
    }
}
fn check(n: i32) -> io::Result<()> {
    if n < 0 {
        Err(io::Error::other(format!("libfabric status {n}")))
    } else {
        Ok(())
    }
}

pub(super) struct Completion {
    len: usize,
    overflow: usize,
    pub result: io::Result<()>,
}
impl Completion {
    fn error(entry: &fi_cq_err_entry) -> Self {
        Self {
            len: entry.len,
            overflow: if entry.err == FI_ETRUNC as i32 { entry.olen } else { 0 },
            result: Err(io::Error::other(format!(
                "OFI operation error {} (provider {}, len {}, overflow {})",
                entry.err, entry.prov_errno, entry.len, entry.olen
            ))),
        }
    }

    pub fn received(self, cap: usize, completed: &mut usize) -> io::Result<usize> {
        if self.len <= cap {
            *completed = self.len;
            return self.result.map(|()| self.len);
        }
        // RxM can report the full message length instead of the copied prefix.
        // Count a truncation only if the overflow accounts for the excess.
        // No error count ever authorizes extending an initialized Rust slice.
        if self.overflow == self.len - cap {
            *completed = cap;
        }
        self.result?;
        Err(super::invalid("invalid tagged receive length"))
    }
}
impl From<io::Error> for Completion {
    fn from(error: io::Error) -> Self {
        Self {
            len: 0,
            overflow: 0,
            result: Err(error),
        }
    }
}
// Every embedded fid is the first member of its typed handle. On close failure retain
// its library and parent graph: failed cleanup does not end native ownership.
unsafe fn close<T>(p: *mut T) -> bool {
    if p.is_null() {
        return true;
    }
    unsafe {
        let f = p.cast::<fid>();
        ((*(*f).ops).close.unwrap())(f) == 0
    }
}
pub(super) struct Native {
    api: Rc<Api>,
    pub info: super::OfiInfo,
    fabric: *mut fid_fabric,
    domain: *mut fid_domain,
    cq: *mut fid_cq,
    av: *mut fid_av,
    ep: *mut fid_ep,
    peer: u64,
    pub fd: i32,
    pub addr: Box<[u8]>,
    pub identity: Box<[u8]>,
    pub limit: usize,
    pub tag_bits: u8,
    /// The session's stamps, each already above the caller's tag: what this end receives under, and what its
    /// peer receives under. Zero until [`Native::stamps`] sets them.
    ours: u64,
    theirs: u64,
    next_key: u64,
}
/// Bits of a posted tag that hold the caller's tag. The session's stamp sits above them.
const CALLER_BITS: u8 = 16;
/// How many low bits of a tag a provider compares, out of the format it reports.
fn tag_width(format: u64) -> u8 {
    (u64::BITS - format.leading_zeros()) as u8
}
/// How many bits the stamp of a session has on a provider with `width` usable tag bits: what the width leaves
/// above the caller's tag, at most 32. `None` when fewer than 16 are left, which is too few to keep a stray out.
pub fn stamp_bits(width: u8) -> Option<u8> {
    let bits = width.checked_sub(CALLER_BITS)?.min(32);
    (bits >= 16).then_some(bits)
}
/// The stamp a session posts under, out of the 32 random bits one end drew and the bits the session has for it.
/// It is never zero, so nothing that posts a small plain tag to this endpoint can match a receive of the session.
pub fn stamp(drawn: u32, bits: u8) -> u64 {
    let kept = u64::from(drawn) & (u64::MAX >> (u64::BITS - u32::from(bits)));
    kept.max(1) << CALLER_BITS
}
impl Drop for Native {
    fn drop(&mut self) {
        unsafe {
            if !(close(self.ep) && close(self.av) && close(self.cq) && close(self.domain) && close(self.fabric)) {
                mem::forget(self.api.clone())
            }
        }
    }
}
impl Native {
    pub fn open(local: IpAddr, registration: Option<DeviceRegistration>) -> io::Result<Self> {
        let api = Api::load()?;
        let node = CString::new(local.to_string()).unwrap();
        // Never give up a working host session for an optional registration.
        if let Some(kind) = registration
            && let Ok(native) = Self::discover(&api, &node, Some(kind))
        {
            return Ok(native);
        }
        Self::discover(&api, &node, None)
    }
    fn discover(api: &Rc<Api>, node: &CStr, registration: Option<DeviceRegistration>) -> io::Result<Self> {
        let request = memory::Request::new(api.version, registration)?;
        let mut last = io::Error::other("no compatible FI_TAGGED provider");
        for model in [FI_THREAD_COMPLETION, FI_THREAD_UNSPEC] {
            unsafe {
                let h = Info((api.dup)(null()), api.free);
                if h.0.is_null() {
                    return Err(io::ErrorKind::OutOfMemory.into());
                }
                (*h.0).caps = request.caps;
                (*h.0).mode = FI_CONTEXT;
                (*(*h.0).ep_attr).type_ = FI_EP_RDM;
                (*(*h.0).domain_attr).threading = model;
                (*(*h.0).domain_attr).mr_mode = request.modes;
                (*(*h.0).tx_attr).msg_order = FI_ORDER_SAS;
                (*(*h.0).rx_attr).msg_order = FI_ORDER_SAS;
                let mut list = null_mut();
                let rc = (api.get)(request.version, node.as_ptr(), c"0".as_ptr(), FI_SOURCE, h.0, &mut list);
                if rc < 0 {
                    last = io::Error::other(format!("fi_getinfo: {rc}"));
                    continue;
                }
                let _list = Info(list, api.free);
                while !list.is_null() {
                    let i = &*list;
                    let attrs = &*i.ep_attr;
                    let d = &*i.domain_attr;
                    // The owner serializes *all* accesses to its private graph,
                    // including CQ progress, even for less restrictive providers.
                    if request.accepts(i.caps, d.mr_mode)
                        && attrs.type_ == FI_EP_RDM
                        && matches!(
                            d.threading,
                            FI_THREAD_SAFE
                                | FI_THREAD_FID
                                | FI_THREAD_DOMAIN
                                | FI_THREAD_COMPLETION
                                | FI_THREAD_ENDPOINT
                        )
                        && i.mode & !FI_CONTEXT == 0
                        && stamp_bits(tag_width(attrs.mem_tag_format)).is_some()
                        && (*i.tx_attr).msg_order & (*i.rx_attr).msg_order & FI_ORDER_SAS != 0
                        && matches!(i.addr_format, FI_SOCKADDR_IN | FI_SOCKADDR_IN6)
                    {
                        match Self::from_info(api.clone(), list, registration) {
                            Ok(v) => return Ok(v),
                            Err(e) => last = e,
                        }
                    }
                    list = i.next;
                }
            }
        }
        Err(last)
    }
    unsafe fn from_info(
        api: Rc<Api>,
        info: *mut fi_info,
        registration: Option<DeviceRegistration>,
    ) -> io::Result<Self> {
        unsafe {
            let i = &*info;
            let addrlen = i.src_addrlen;
            if !(1..=128).contains(&addrlen) {
                return Err(io::Error::other("unsupported OFI socket address"));
            }
            let a = &*i.ep_attr;
            let name = CStr::from_ptr((*i.fabric_attr).prov_name).to_bytes();
            let domain = (*i.domain_attr).name;
            let info_local = super::OfiInfo {
                provider: String::from_utf8_lossy(name).into(),
                domain: if domain.is_null() {
                    "".into()
                } else {
                    CStr::from_ptr(domain).to_string_lossy().into()
                },
                api_version: ((api.version >> 16) as u16, api.version as u16),
                device_registration: registration,
                stamp_bits: 0,
            };
            let mut id = name.to_vec();
            for n in [i.addr_format, a.protocol, a.protocol_version] {
                id.extend(n.to_be_bytes())
            }
            let mut s = Self {
                info: info_local,
                api,
                fabric: null_mut(),
                domain: null_mut(),
                cq: null_mut(),
                av: null_mut(),
                ep: null_mut(),
                peer: u64::MAX,
                fd: -1,
                addr: vec![0; addrlen].into(),
                identity: id.into(),
                limit: a.max_msg_size,
                // Internal zeros delimit fields; exact receives ignore no fields.
                tag_bits: tag_width(a.mem_tag_format),
                ours: 0,
                theirs: 0,
                next_key: u64::from((*i.domain_attr).mr_mode & memory::FI_MR_PROV_KEY == 0),
            };
            check((s.api.fabric)(i.fabric_attr, &mut s.fabric, null_mut()))?;
            check(((*(*s.fabric).ops).domain.unwrap())(
                s.fabric,
                info,
                &mut s.domain,
                null_mut(),
            ))?;
            if registration.is_some() {
                s.check_registration()?;
            }
            let mut cq: fi_cq_attr = mem::zeroed();
            cq.format = FI_CQ_FORMAT_TAGGED;
            cq.wait_obj = FI_WAIT_FD;
            cq.size = 256;
            check(((*(*s.domain).ops).cq_open.unwrap())(
                s.domain,
                &mut cq,
                &mut s.cq,
                null_mut(),
            ))?;
            let mut av: fi_av_attr = mem::zeroed();
            av.type_ = FI_AV_MAP;
            av.count = 1;
            check(((*(*s.domain).ops).av_open.unwrap())(
                s.domain,
                &mut av,
                &mut s.av,
                null_mut(),
            ))?;
            check(((*(*s.domain).ops).endpoint.unwrap())(
                s.domain,
                info,
                &mut s.ep,
                null_mut(),
            ))?;
            let ep = s.ep.cast::<fid>();
            let ops = &*(*ep).ops;
            check((ops.bind.unwrap())(ep, s.av.cast(), 0))?;
            check((ops.bind.unwrap())(ep, s.cq.cast(), (FI_SEND | FI_RECV).into()))?;
            check((ops.control.unwrap())(ep, FI_ENABLE as _, null_mut()))?;
            let f = s.cq.cast::<fid>();
            check(((*(*f).ops).control.unwrap())(
                f,
                FI_GETWAIT as _,
                ptr::from_mut(&mut s.fd).cast(),
            ))?;
            let mut len = addrlen;
            check(((*(*s.ep).cm).getname.unwrap())(
                ep,
                s.addr.as_mut_ptr().cast(),
                &mut len,
            ))?;
            if len != addrlen || s.fd < 0 {
                return Err(io::Error::other("invalid OFI wait fd or endpoint address"));
            }
            // FI_WAIT_FD can signal readability, writability or errors. An
            // already-writable idle fd would spin when monitored for all three.
            let mut p = libc::pollfd {
                fd: s.fd,
                events: libc::POLLOUT,
                revents: 0,
            };
            if libc::poll(&mut p, 1, 0) < 0 {
                return Err(io::Error::last_os_error());
            }
            if p.revents != 0 {
                return Err(io::Error::other("OFI wait fd does not quiesce"));
            }
            Ok(s)
        }
    }
    /// Give the session its stamps: the 32 bits this end drew for what it receives, the 32 its peer drew, and the
    /// tag width the two ends agreed on.
    pub fn stamps(&mut self, ours: u32, theirs: u32, width: u8) -> io::Result<()> {
        let bits = stamp_bits(width).ok_or_else(|| io::Error::other("too few tag bits for a session stamp"))?;
        self.ours = stamp(ours, bits);
        self.theirs = stamp(theirs, bits);
        self.info.stamp_bits = bits;
        Ok(())
    }
    pub fn insert(&mut self, addr: &[u8]) -> bool {
        if addr.len() != self.addr.len()
            || addr.len() > mem::size_of::<libc::sockaddr_storage>()
            || addr.get(..2) != self.addr.get(..2)
        {
            return false;
        }
        unsafe {
            // The address follows a variable-length identity on the bootstrap
            // stream. Do not pass its potentially unaligned bytes as a sockaddr.
            let mut aligned = mem::MaybeUninit::<libc::sockaddr_storage>::zeroed();
            ptr::copy_nonoverlapping(addr.as_ptr(), aligned.as_mut_ptr().cast(), addr.len());
            (((*(*self.av).ops).insert.unwrap())(self.av, aligned.as_ptr().cast(), 1, &mut self.peer, 0, null_mut()))
                == 1
        }
    }
    pub fn prepare_wait(&self) -> io::Result<bool> {
        unsafe {
            let mut cq = self.cq.cast::<fid>();
            let r = ((*(*self.fabric).ops).trywait.unwrap())(self.fabric, &mut cq, 1);
            if r == -libc::EAGAIN {
                Ok(false)
            } else {
                check(r)?;
                Ok(true)
            }
        }
    }
    // The caller pins the context and byte allocation until a terminal CQ event or successful endpoint close.
    //
    // Every message of the session is posted here and nowhere else, under the session's stamp above the caller's
    // tag, with every bit compared. A receive matches any source: an address can be taken over by a later endpoint
    // and a provider may not keep a source filter, so the stamp alone decides what belongs to the session.
    pub unsafe fn post(&self, tag: u16, payload: &Payload, ctx: *mut fi_context) -> io::Result<bool> {
        unsafe {
            let ops = &*(*self.ep).tagged;
            let Payload {
                address,
                len,
                descriptor,
                direction,
            } = *payload;
            let r = match direction {
                Direction::Send => {
                    let tag = self.theirs | u64::from(tag);
                    (ops.send.unwrap())(self.ep, address, len, descriptor, self.peer, tag, ctx.cast())
                }
                Direction::Receive => {
                    let tag = self.ours | u64::from(tag);
                    (ops.recv.unwrap())(self.ep, address, len, descriptor, u64::MAX, tag, 0, ctx.cast())
                }
            };
            if r == -(libc::EAGAIN as isize) {
                return Ok(false);
            }
            check(r as i32)?;
            Ok(true)
        }
    }
    pub fn next(&self) -> io::Result<Option<(usize, Completion)>> {
        unsafe {
            let mut entry: fi_cq_tagged_entry = mem::zeroed();
            let ops = &*(*self.cq).ops;
            let r = (ops.read.unwrap())(self.cq, ptr::from_mut(&mut entry).cast(), 1);
            if r == 1 {
                return Ok(Some((
                    entry.op_context as usize,
                    Completion {
                        len: entry.len,
                        overflow: 0,
                        result: Ok(()),
                    },
                )));
            }
            if r == -(libc::EAGAIN as isize) || r == 0 {
                return Ok(None);
            }
            if r == -(FI_EAVAIL as isize) {
                // API 1.20 appends a source address to the 1.17 error entry.
                #[repr(C)]
                struct ErrorEntry {
                    entry: fi_cq_err_entry,
                    source: u64,
                }
                let mut err = ErrorEntry {
                    entry: mem::zeroed(),
                    source: u64::MAX, // FI_ADDR_NOTAVAIL for older providers
                };
                let n = (ops.readerr.unwrap())(self.cq, ptr::from_mut(&mut err).cast(), 0);
                if n == 1 {
                    return Ok(Some((err.entry.op_context as usize, Completion::error(&err.entry))));
                }
                return Err(io::Error::other(format!("fi_cq_readerr: {n}")));
            }
            Err(io::Error::other(format!("fi_cq_read: {r}")))
        }
    }
    pub fn cancel(&self, ctx: usize) {
        unsafe {
            let _ = ((*(*self.ep).ops).cancel.unwrap())(self.ep.cast(), ctx as *mut _);
        }
    }
    pub fn stop(&mut self) -> bool {
        unsafe {
            if close(self.ep) {
                self.ep = null_mut();
                true
            } else {
                false
            }
        }
    }
}

#[test]
fn error_counts_only_reported_receive_bytes_within_capacity() {
    let mut entry: fi_cq_err_entry = unsafe { mem::zeroed() };
    entry.err = FI_ETRUNC as i32;
    entry.len = 1;
    entry.olen = 7;
    let mut completed = 0;
    assert!(Completion::error(&entry).received(1, &mut completed).is_err());
    assert_eq!(completed, 1);
    entry.len = 8;
    let mut completed = 0;
    assert!(Completion::error(&entry).received(1, &mut completed).is_err());
    assert_eq!(completed, 1);
    entry.len = 9;
    let mut completed = 0;
    assert!(Completion::error(&entry).received(1, &mut completed).is_err());
    assert_eq!(completed, 0);
}

#[cfg(test)]
mod session {
    use std::{
        io,
        time::Duration,
    };

    use super::Native;
    use crate::{
        net::{
            TcpListener,
            TcpStream,
        },
        tagged::{
            MAX_MESSAGE,
            PROTOCOL,
            Policy,
            TaggedEndpoint,
            read_exact,
            tests::{
                heard,
                pair,
            },
        },
        time::timeout,
    };

    const TAG: u16 = 7;
    /// What a fabric that these tests stop gives as its cause.
    const GONE: &str = "tagged fabric stopped: its provider is gone";

    /// Run `crossed` over the two ends of one session on the fabric. A session that stalls fails the test.
    fn fabric<T>(crossed: impl AsyncFnOnce(TaggedEndpoint, TaggedEndpoint) -> io::Result<T>) -> io::Result<T> {
        crate::run(over_fabric(crossed))
    }
    /// [`fabric`], in a runtime that is built on io_uring or not at all: its owned writes go through the ring.
    fn fabric_on_a_ring<T>(
        crossed: impl AsyncFnOnce(TaggedEndpoint, TaggedEndpoint) -> io::Result<T>,
    ) -> io::Result<T> {
        let mut runtime = crate::Runtime::builder().backend(crate::Backend::IoUring).build()?;
        runtime.block_on(over_fabric(crossed))
    }
    async fn over_fabric<T>(
        crossed: impl AsyncFnOnce(TaggedEndpoint, TaggedEndpoint) -> io::Result<T>,
    ) -> io::Result<T> {
        let crossed = async {
            let (one, other) = pair(Policy::RequireOfi).await?;
            crossed(one, other).await
        };
        timeout(Duration::from_secs(20), crossed)
            .await
            .expect("the session stalled")
    }
    async fn take(end: &TaggedEndpoint) -> io::Result<Vec<u8>> {
        let (taken, bytes) = end.recv_tagged(TAG, Vec::with_capacity(8)).await;
        taken.map(|_| bytes)
    }
    fn stamp(end: &TaggedEndpoint) -> u64 {
        end.queue().unwrap().native.borrow().ours
    }

    // The sender of another session reaches this session's endpoint when that endpoint took over the address its
    // own peer had, and its message is under the caller's tag this session waits on. That sender then sends a
    // second message under this session's stamp, and messages of one sender arrive in the order it sent them: a
    // receive that took the first one that fits the caller's tag would take the earlier session's. The stamp is
    // what a message must carry to be taken, and one that carries it is taken whoever sent it: it keeps an
    // accident out, not an attacker.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn a_message_of_an_earlier_session_is_not_taken() -> io::Result<()> {
        fabric(async |live, live_peer| {
            let (earlier, earlier_peer) = pair(Policy::RequireOfi).await?;
            let (old, new) = (stamp(&earlier), stamp(&live));
            assert_ne!(old, new, "two sessions drew one stamp");
            let reached = live.queue().unwrap().native.borrow().addr.clone();
            let stray = earlier_peer.queue().unwrap();
            assert!(stray.native.borrow_mut().insert(&reached));
            earlier_peer.send_tagged(TAG, b"old".to_vec()).await.0?;
            stray.native.borrow_mut().theirs = new;
            earlier_peer.send_tagged(TAG, b"late".to_vec()).await.0?;
            assert_eq!(take(&live).await?, b"late");
            // Under the earlier session's stamp the same endpoint finds the message it left alone.
            live.queue().unwrap().native.borrow_mut().ours = old;
            assert_eq!(take(&live).await?, b"old");
            live.queue().unwrap().native.borrow_mut().ours = new;
            // The earlier session hangs up, and the live one carries on.
            drop((earlier, earlier_peer));
            live_peer.send_tagged(TAG, b"live".to_vec()).await.0?;
            assert_eq!(take(&live).await?, b"live");
            Ok(())
        })
    }

    // Two ends that agreed on a tag of 32 bits keep 16 of what each drew. A width under that leaves too few.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn a_session_on_a_narrow_tag_keeps_its_stamp_in_sixteen_bits() -> io::Result<()> {
        fabric(async |one, other| {
            let (ours, theirs) = (0xdead_beef, 0x1234_5678);
            let (sender, receiver) = (one.queue().unwrap(), other.queue().unwrap());
            assert!(sender.native.borrow_mut().stamps(ours, theirs, 31).is_err());
            sender.native.borrow_mut().stamps(ours, theirs, 32)?;
            receiver.native.borrow_mut().stamps(theirs, ours, 32)?;
            assert_eq!(other.ofi_info().unwrap().stamp_bits, 16);
            assert_eq!(stamp(&other), 0x5678 << 16);
            // The stamp beside it, then the session's own: the first is left alone and the second taken.
            sender.native.borrow_mut().theirs = 0x5679 << 16;
            one.send_tagged(TAG, b"beside".to_vec()).await.0?;
            sender.native.borrow_mut().theirs = 0x5678 << 16;
            one.send_tagged(TAG, b"narrow".to_vec()).await.0?;
            assert_eq!(take(&other).await?, b"narrow");
            Ok(())
        })
    }

    // A word and a message under one tag do not meet on a fabric: each is taken from its own carrier.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn words_cross_the_stream_beside_a_fabric() -> io::Result<()> {
        fabric(async |one, other| {
            one.say(TAG, b"word".to_vec()).await.0?;
            one.send_tagged(TAG, b"message".to_vec()).await.0?;
            assert_eq!(take(&other).await?, b"message");
            assert_eq!(heard(&other, TAG).await?, b"word");
            // An end that leaves is heard out, and then both carriers of the other end have ended.
            one.say(TAG, b"goodbye".to_vec()).await.0?;
            drop(one);
            assert_eq!(heard(&other, TAG).await?, b"goodbye");
            // The stream ended first, and the fabric gives the stream's cause for its own end.
            let words = heard(&other, TAG).await.unwrap_err();
            let messages = take(&other).await.unwrap_err();
            assert_eq!(messages.to_string(), words.to_string());
            Ok(())
        })
    }

    // The word is written before the fabric stops and read after: nothing has taken it off the stream yet when
    // the queue ends. The session ends for the fabric's sake once the peer has closed in answer.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn a_fabric_that_stops_ends_the_session_after_the_words_already_said() -> io::Result<()> {
        fabric(async |one, other| {
            other.say(TAG, b"last".to_vec()).await.0?;
            one.stop_fabric(GONE);
            assert_eq!(heard(&one, TAG).await?, b"last");
            // The task that saw the fabric stop has marked the session by the time this one runs again. This
            // end then says no more, and is told why without the stream being cut for it.
            crate::yield_now().await;
            let refused = one.say(TAG, b"more".to_vec()).await.0.unwrap_err();
            assert_eq!(refused.to_string(), GONE);
            let ended = heard(&one, TAG).await.unwrap_err();
            assert_eq!(ended.to_string(), GONE);
            assert!(take(&other).await.is_err());
            assert!(heard(&other, TAG).await.is_err());
            Ok(())
        })
    }

    // The word starts before anything has marked the session, and the session closes its writing half under it:
    // what the socket says of a closed half is not the answer. A ring takes the word on the turn after the one
    // it starts in, which is when the half is closed already; a socket that is written at once has sent a word
    // of this length by then.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED, FI_WAIT_FD and io_uring"]
    fn a_word_under_way_when_the_fabric_stops_is_told_why() -> io::Result<()> {
        fabric_on_a_ring(async |one, _other| {
            one.stop_fabric(GONE);
            let cut = one.say(TAG, b"more".to_vec()).await.0.unwrap_err();
            assert_eq!(cut.to_string(), GONE);
            Ok(())
        })
    }

    // The receive was posted before the fabric stopped and the others come after: each is told what stopped it.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn a_fabric_that_stops_tells_every_operation_why() -> io::Result<()> {
        fabric(async |one, _other| {
            let held = one.post_recv(TAG, Vec::<u8>::with_capacity(8)).await;
            let held = held.map_err(|(refused, _)| refused)?;
            one.stop_fabric(GONE);
            let pending = held.taken().await.0.unwrap_err();
            assert_eq!(pending.to_string(), GONE);
            let sent = one.send_tagged(TAG, b"late".to_vec()).await.0.unwrap_err();
            assert_eq!(sent.to_string(), GONE);
            let taken = take(&one).await.unwrap_err();
            assert_eq!(taken.to_string(), GONE);
            let Err((posted, _)) = one.post_recv(TAG, Vec::<u8>::with_capacity(8)).await else {
                panic!("a fabric that stopped took a receive");
            };
            assert_eq!(posted.to_string(), GONE);
            // A second cause changes nothing: the first is the one that stays.
            one.stop_fabric("another cause");
            let sent = one.send_tagged(TAG, b"later".to_vec()).await.0.unwrap_err();
            assert_eq!(sent.to_string(), GONE);
            Ok(())
        })
    }

    // The handshake of a peer written by hand: it requires a fabric, offers the provider `identity` with messages
    // of `limit` bytes at `address`, takes the real end's offer and votes `bits`. Gives the real end's vote.
    async fn greet(stream: &TcpStream, identity: &[u8], limit: usize, address: &[u8], bits: u8) -> io::Result<u8> {
        let mut offer = vec![identity.len() as u8];
        offer.extend(identity);
        offer.extend((limit as u32).to_be_bytes());
        offer.extend(7u32.to_be_bytes());
        offer.extend(address);
        let mut hello = PROTOCOL.to_vec();
        hello.push(1);
        hello.extend((offer.len() as u16).to_be_bytes());
        hello.extend(offer);
        stream.write_all(hello).await.0?;
        let header = read_exact(stream, 8).await?;
        read_exact(stream, u16::from_be_bytes([header[6], header[7]]) as usize).await?;
        stream.write_all(vec![bits]).await.0?;
        Ok(read_exact(stream, 1).await?[0])
    }

    // A fabric whose messages hold less than the session needs is none the two ends have in common. The end
    // that needs more says so in its vote, before any message of the fabric, so its peer is told the same and
    // neither waits for an opening message.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn a_fabric_whose_messages_are_too_short_is_voted_out() -> io::Result<()> {
        crate::run(async {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let called = listener.local_addr()?;
            let other = Native::open(called.ip(), None)?;
            let peer = async {
                let (stream, _) = listener.accept().await?;
                let vote = greet(&stream, &other.identity, 4096, &other.addr, other.tag_bits).await?;
                assert_eq!(vote, 0, "an end voted for a fabric whose messages are too short for it");
                io::Result::Ok(())
            };
            let opened = async {
                let stream = TcpStream::connect(called).await?;
                io::Result::Ok(TaggedEndpoint::open_for(stream, Policy::RequireOfi, 4097).await)
            };
            let (opened, ()) = futures_util::future::try_join(opened, peer).await?;
            let refused = opened
                .err()
                .expect("a session opened on messages shorter than it needs");
            assert_eq!(refused.kind(), io::ErrorKind::Unsupported, "{refused}");
            assert!(refused.to_string().contains("holds 4096 bytes"), "{refused}");
            Ok(())
        })
    }

    // A peer that keeps to the handshake, offers the address of an endpoint that is gone and then hangs up, as an
    // end does whose own open was given up at its caller's deadline. This end's opening message cannot be
    // delivered and none comes for it, and a provider may report nothing for either. The stream's end is then what
    // ends the open.
    #[test]
    #[ignore = "requires libfabric with FI_TAGGED and FI_WAIT_FD"]
    fn an_opening_that_cannot_cross_ends_when_the_peer_hangs_up() -> io::Result<()> {
        crate::run(async {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let called = listener.local_addr()?;
            let gone = Native::open(called.ip(), None)?;
            let (identity, address, bits) = (gone.identity.clone(), gone.addr.clone(), gone.tag_bits);
            drop(gone);
            let peer = async {
                let (stream, _) = listener.accept().await?;
                // The real end votes for the fabric too, so what follows is its opening and not a refusal.
                assert_eq!(greet(&stream, &identity, MAX_MESSAGE, &address, bits).await?, bits);
                io::Result::Ok(())
            };
            let opened = async {
                let stream = TcpStream::connect(called).await?;
                io::Result::Ok(TaggedEndpoint::open(stream, Policy::RequireOfi).await)
            };
            let (opened, ()) = timeout(Duration::from_secs(20), futures_util::future::try_join(opened, peer))
                .await
                .expect("the open outlasted its session's stream")?;
            assert!(opened.is_err());
            Ok(())
        })
    }
}

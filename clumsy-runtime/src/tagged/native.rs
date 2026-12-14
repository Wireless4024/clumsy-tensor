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
    next_key: u64,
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
                        && attrs.mem_tag_format != 0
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
                tag_bits: (u64::BITS - a.mem_tag_format.leading_zeros()) as u8,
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
    pub unsafe fn post(&self, tag: u64, payload: &Payload, ctx: *mut fi_context) -> io::Result<bool> {
        unsafe {
            let ops = &*(*self.ep).tagged;
            let Payload {
                address,
                len,
                descriptor,
                direction,
            } = *payload;
            let r = match direction {
                Direction::Send => (ops.send.unwrap())(self.ep, address, len, descriptor, self.peer, tag, ctx.cast()),
                Direction::Receive => {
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

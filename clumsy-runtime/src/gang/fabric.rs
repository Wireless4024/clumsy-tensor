//! The network the members of a job reach each other over.

use super::refuse;
use std::{
    fmt,
    io,
    net::{
        IpAddr,
        Ipv4Addr,
    },
    str::FromStr,
};

/// A subnet that every listener of a job binds inside: the meeting point, the lifelines and
/// what each member listens on for its sessions.
///
/// A host has one address inside the fabric of a job it takes part in. The lifelines share
/// the fabric with the sessions, so a member the launcher hears is one its peers reach the
/// same way.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fabric {
    network: IpAddr,
    prefix: u8,
}

impl Fabric {
    /// The loopback network, where every member is a process of one host.
    pub const LOOPBACK: Self = Self {
        network: IpAddr::V4(Ipv4Addr::new(127, 0, 0, 0)),
        prefix: 8,
    };

    /// Whether `address` is inside the fabric.
    pub fn contains(&self, address: IpAddr) -> bool {
        match (bits(self.network), bits(address)) {
            ((network, width), (address, other)) if width == other => {
                leading(network, width, self.prefix) == leading(address, width, self.prefix)
            }
            _ => false,
        }
    }

    /// The one address of this host inside the fabric, on an interface that is up.
    ///
    /// A host with none is [refused](super::Refusal), and so is a host with several: a
    /// narrower fabric says which of them is meant.
    pub fn local(&self) -> io::Result<IpAddr> {
        let mut inside: Vec<IpAddr> = addresses()?
            .into_iter()
            .filter(|address| self.contains(*address))
            .collect();
        inside.sort_unstable();
        inside.dedup();
        match inside.as_slice() {
            [address] => Ok(*address),
            [] => Err(refuse(format!("this host has no address in the fabric {self}"))),
            several => {
                let named: Vec<String> = several.iter().map(IpAddr::to_string).collect();
                Err(refuse(format!(
                    "this host has {} addresses in the fabric {self}, which a narrower one tells apart: {}",
                    several.len(),
                    named.join(", ")
                )))
            }
        }
    }
}

impl fmt::Display for Fabric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.network, self.prefix)
    }
}

impl FromStr for Fabric {
    type Err = io::Error;

    /// A network as `address/prefix`, such as `10.80.0.0/24`. The bits beyond the prefix are
    /// zero: an address of a host is not taken for the network it is in.
    fn from_str(text: &str) -> io::Result<Self> {
        let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidInput, reason);
        let (network, prefix) = text
            .split_once('/')
            .ok_or_else(|| invalid(format!("`{text}` is no network: it reads `address/prefix`")))?;
        let network: IpAddr = network
            .parse()
            .map_err(|_| invalid(format!("`{network}` in `{text}` is no address")))?;
        let (value, width) = bits(network);
        let prefix: u8 = prefix
            .parse()
            .ok()
            .filter(|prefix| *prefix <= width)
            .ok_or_else(|| invalid(format!("`{prefix}` in `{text}` is no prefix of at most {width} bits")))?;
        if prefix < width && value << prefix << (128 - width) != 0 {
            return Err(invalid(format!(
                "`{text}` has bits set beyond its prefix of {prefix}: it names a host, not a network"
            )));
        }
        Ok(Self { network, prefix })
    }
}

/// An address as a number, and how many bits it has.
fn bits(address: IpAddr) -> (u128, u8) {
    match address {
        IpAddr::V4(address) => (u128::from(u32::from(address)), 32),
        IpAddr::V6(address) => (u128::from(address), 128),
    }
}

/// The first `prefix` bits of a number of `width` bits.
fn leading(value: u128, width: u8, prefix: u8) -> u128 {
    match width - prefix {
        128 => 0,
        beyond => value >> beyond,
    }
}

/// The addresses of this host's interfaces that are up.
#[cfg(not(unix))]
fn addresses() -> io::Result<Vec<IpAddr>> {
    Err(super::elsewhere())
}

/// The addresses of this host's interfaces that are up.
#[cfg(unix)]
fn addresses() -> io::Result<Vec<IpAddr>> {
    let mut list = std::ptr::null_mut();
    // SAFETY: `list` is a valid place for the head of the list.
    if unsafe { libc::getifaddrs(&mut list) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let mut found = Vec::new();
    let mut next = list;
    while !next.is_null() {
        // SAFETY: `next` is a node of the list `getifaddrs` returned, which lives until it is
        // freed below.
        let entry = unsafe { &*next };
        next = entry.ifa_next;
        if entry.ifa_addr.is_null() || entry.ifa_flags & libc::IFF_UP as libc::c_uint == 0 {
            continue;
        }
        // SAFETY: `ifa_addr` is not null and points to a socket address, whose family says
        // which structure it is. The structure is copied out, so its alignment is not relied on.
        match libc::c_int::from(unsafe { (*entry.ifa_addr).sa_family }) {
            libc::AF_INET => {
                // SAFETY: an address of this family is a `sockaddr_in`.
                let address = unsafe { entry.ifa_addr.cast::<libc::sockaddr_in>().read_unaligned() };
                found.push(IpAddr::V4(Ipv4Addr::from(u32::from_be(address.sin_addr.s_addr))));
            }
            libc::AF_INET6 => {
                // SAFETY: an address of this family is a `sockaddr_in6`.
                let address = unsafe { entry.ifa_addr.cast::<libc::sockaddr_in6>().read_unaligned() };
                found.push(IpAddr::V6(address.sin6_addr.s6_addr.into()));
            }
            _ => {}
        }
    }
    // SAFETY: `list` came from `getifaddrs`, and no reference into it is left.
    unsafe { libc::freeifaddrs(list) };
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gang::refusal;

    #[test]
    fn a_fabric_reads_as_it_is_written_and_a_host_is_no_network() {
        for text in [
            "127.0.0.0/8",
            "10.80.0.0/24",
            "192.168.3.2/32",
            "0.0.0.0/0",
            "fd00::/8",
            "::1/128",
        ] {
            let fabric: Fabric = text.parse().unwrap();
            assert_eq!(fabric.to_string(), text);
        }
        assert_eq!("127.0.0.0/8".parse::<Fabric>().unwrap(), Fabric::LOOPBACK);
        for text in [
            "10.80.0.0",
            "10.80.0.1/24",
            "10.80.0.0/33",
            "fd00::1/64",
            "fd00::/129",
            "wire/24",
            "10.80.0.0/x",
        ] {
            let error = text.parse::<Fabric>().unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{text}: {error}");
        }
    }

    #[test]
    fn a_fabric_holds_the_addresses_under_its_prefix_and_none_of_another_family() {
        let fabric: Fabric = "10.80.0.0/24".parse().unwrap();
        assert!(fabric.contains("10.80.0.1".parse().unwrap()));
        assert!(fabric.contains("10.80.0.255".parse().unwrap()));
        assert!(!fabric.contains("10.80.1.1".parse().unwrap()));
        assert!(!fabric.contains("::ffff:10.80.0.1".parse().unwrap()));
        let every: Fabric = "0.0.0.0/0".parse().unwrap();
        assert!(every.contains("203.0.113.9".parse().unwrap()));
        assert!(!every.contains("::1".parse().unwrap()));
        let one: Fabric = "::1/128".parse().unwrap();
        assert!(one.contains("::1".parse().unwrap()));
        assert!(!one.contains("::2".parse().unwrap()));
    }

    #[test]
    fn a_host_has_one_address_in_the_loopback_and_none_in_a_network_it_is_not_on() {
        assert_eq!(Fabric::LOOPBACK.local().unwrap(), IpAddr::V4(Ipv4Addr::LOCALHOST));
        // A network reserved for documentation, which no interface is on.
        let absent: Fabric = "192.0.2.0/24".parse().unwrap();
        let error = absent.local().unwrap_err();
        assert!(refusal(&error).is_some(), "{error}");
        assert!(
            error.to_string().contains("no address in the fabric 192.0.2.0/24"),
            "{error}"
        );
    }
}

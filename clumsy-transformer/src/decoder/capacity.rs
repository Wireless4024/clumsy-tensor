//! Capacity failures are admission outcomes, separate from numerical failures.
use std::fmt;

// CLI spelling and saved profile names are the same contract for these policies.
macro_rules! policy {
    ($(#[$doc:meta])* $name:ident { $($(#[$attr:meta])* $variant:ident => $text:literal),+ } $error:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        pub enum $name {
            $($(#[$attr])* #[serde(rename = $text)] $variant),+
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(match self { $(Self::$variant => $text),+ })
            }
        }
        impl std::str::FromStr for $name {
            type Err = anyhow::Error;
            fn from_str(value: &str) -> Result<Self, Self::Err> {
                match value {
                    $($text => Ok(Self::$variant),)+
                    _ => anyhow::bail!($error),
                }
            }
        }
    };
}

policy! {
    /// Optional work beyond preservation demanded by a request or owner release.
    HostBackupPolicy {
        Pressure => "pressure",
        #[default] Early => "early"
    }
    "host backup policy must be pressure or early"
}

policy! {
    /// Where the decoder may preserve KV outside its execution allocation. CPU
    /// execution remains resident execution; Host permits additional CPU checkpoints.
    CacheMode {
        #[default] Resident => "resident",
        Host => "host",
        Disk => "disk"
    }
    "cache mode must be resident, host or disk"
}

/// A caller can retry `Waiting` after live work advances, or select a smaller
/// append batch. `Impossible` requires a smaller request or a larger pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityError {
    Waiting {
        required: usize,
        available: usize,
    },
    Impossible {
        required: usize,
        capacity: usize,
    },
    QueueFull {
        requests: usize,
        tokens: usize,
    },
    BackingBudget {
        required_bytes: u64,
        capacity_bytes: u64,
    },
    BackingFiles {
        required_files: usize,
        capacity_files: usize,
    },
}
impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Waiting { required, available } => write!(
                f,
                "KV capacity temporarily unavailable: {required} pages required, {available} available"
            ),
            Self::Impossible { required, capacity } => write!(
                f,
                "request needs {required} KV pages including its operational reserve; pool capacity is {capacity}"
            ),
            Self::QueueFull { requests, tokens } => write!(
                f,
                "generation queue is full ({requests} requests, {tokens} prompt tokens)"
            ),
            Self::BackingBudget {
                required_bytes,
                capacity_bytes,
            } => write!(
                f,
                "KV preservation needs {required_bytes} bytes; backing budget is {capacity_bytes} bytes"
            ),
            Self::BackingFiles {
                required_files,
                capacity_files,
            } => write!(
                f,
                "KV preservation needs {required_files} files; backing file budget is {capacity_files} files"
            ),
        }
    }
}
impl std::error::Error for CapacityError {}

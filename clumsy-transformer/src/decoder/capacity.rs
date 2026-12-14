//! Capacity failures are admission outcomes, separate from numerical failures.
use std::fmt;

/// Optional work beyond preservation demanded by a request or owner release.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostBackupPolicy {
    Pressure,
    #[default]
    Early,
}
impl fmt::Display for HostBackupPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pressure => "pressure",
            Self::Early => "early",
        })
    }
}
impl std::str::FromStr for HostBackupPolicy {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "pressure" => Ok(Self::Pressure),
            "early" => Ok(Self::Early),
            _ => anyhow::bail!("host backup policy must be pressure or early"),
        }
    }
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

/// Where the decoder may preserve KV outside its execution allocation. CPU
/// execution remains resident execution; Host permits additional CPU snapshots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheMode {
    #[default]
    Resident,
    Host,
    Disk,
}
impl fmt::Display for CacheMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Resident => "resident",
            Self::Host => "host",
            Self::Disk => "disk",
        })
    }
}
impl std::str::FromStr for CacheMode {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "resident" => Ok(Self::Resident),
            "host" => Ok(Self::Host),
            "disk" => Ok(Self::Disk),
            _ => anyhow::bail!("cache mode must be resident, host or disk"),
        }
    }
}

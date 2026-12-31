//! Explicit caller-selected policy. No source-header or neighboring-file discovery.
use crate::{
    Device,
    ResidencyGroup,
    Result,
};
use anyhow::{
    Context,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    io::Read,
    num::NonZeroU64,
    path::Path,
    sync::Arc,
};

/// One existing execution owner and a hard limit for its immutable weight replicas.
/// Activations, workspace, driver allocations and host staging are not this budget.
#[derive(Clone, Debug)]
pub struct PlacementOwner {
    /// Shared with reports and cache entries without tying the owner to a thread.
    pub id: Arc<str>,
    pub device: Device,
    pub weight_budget: u64,
}
impl PlacementOwner {
    pub fn new(id: impl Into<Arc<str>>, device: Device, weight_budget: u64) -> Self {
        Self {
            id: id.into(),
            device,
            weight_budget,
        }
    }
}
/// Deferred means first-use loading with no eviction, not an oversubscribed cache.
/// Resident/deferred stay protected; Streamed uses bounded group admission.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Residency {
    #[default]
    Resident,
    Deferred,
    Streamed,
}
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PlacementSelector {
    Group(Box<str>),
    Kind(Box<str>),
    Prefix(Box<str>),
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlacementRule {
    pub select: PlacementSelector,
    pub compute: Box<str>,
    #[serde(default)]
    pub residency: Residency,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PlacementFormat {
    #[default]
    #[serde(rename = "clumsy.placement.v1")]
    V1,
}
impl<'de> Deserialize<'de> for PlacementFormat {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        // An externally tagged unit variant would also accept {"clumsy.placement.v1": null}.
        match Box::<str>::deserialize(deserializer)?.as_ref() {
            "clumsy.placement.v1" => Ok(Self::V1),
            other => Err(serde::de::Error::unknown_variant(other, &["clumsy.placement.v1"])),
        }
    }
}

/// Complete weights share aligned storage up to the selected byte limit.
/// Oversized tensors keep dedicated allocations. This is not an upload chunk size.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum WeightBlocks {
    /// Charge the full block to the execution owner. Native uploads omit the
    /// unused tail; Dynamic providers upload the full zero-extended block.
    Fixed(NonZeroU64),
    /// Allocate and charge only the populated extent, including alignment gaps.
    Compact(NonZeroU64),
}
impl WeightBlocks {
    pub fn compact(bytes: u64) -> Result<Self> {
        Ok(Self::Compact(
            NonZeroU64::new(bytes).context("weight block size must be positive")?,
        ))
    }
    /// Allocation limit in bytes, checked before opening execution owners or planning blocks.
    pub fn capacity(self) -> Result<usize> {
        let (Self::Fixed(bytes) | Self::Compact(bytes)) = self;
        ensure!(
            bytes.get() <= isize::MAX as u64,
            "weight block size exceeds the addressable allocation size"
        );
        Ok(bytes.get() as usize)
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlacementProfile {
    pub format: PlacementFormat,
    /// Optional bounded immutable source-byte retention; zero keeps archive-only demand.
    #[serde(default)]
    pub host_cache_bytes: u64,
    /// Register cached bytes once for queued native uploads. Requires a local
    /// executor; the same host_cache_bytes limit includes in-flight retention.
    #[serde(default)]
    pub pin_host_cache: bool,
    /// Optional cap on source/upload staging. A selected WeightLoader uses its
    /// fixed slots per used owner; ordinary loading uses whole-weight scratch.
    #[serde(default)]
    pub staging_bytes: Option<u64>,
    /// Pack complete tensors with at least 16-byte alignment. `None` preserves
    /// individual allocations.
    #[serde(default)]
    pub weight_blocks: Option<WeightBlocks>,
    #[serde(default)]
    pub default_compute: Option<Box<str>>,
    #[serde(default)]
    pub default_residency: Residency,
    #[serde(default)]
    pub rules: Vec<PlacementRule>,
    /// Optional stricter caps; profiles cannot exceed the caller's owner limits.
    #[serde(default)]
    pub weight_budgets: BTreeMap<Box<str>, u64>,
}
impl<'de> Deserialize<'de> for PlacementProfile {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        // Profiles are named policies, not positional sequences of settings.
        struct Object;
        impl<'de> serde::de::Visitor<'de> for Object {
            type Value = PlacementProfile;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a placement profile object")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(self, map: M) -> std::result::Result<Self::Value, M::Error> {
                #[derive(Deserialize)]
                #[serde(remote = "PlacementProfile", deny_unknown_fields)]
                struct Fields {
                    format: PlacementFormat,
                    #[serde(default)]
                    host_cache_bytes: u64,
                    #[serde(default)]
                    pin_host_cache: bool,
                    staging_bytes: Option<u64>,
                    weight_blocks: Option<WeightBlocks>,
                    default_compute: Option<Box<str>>,
                    #[serde(default)]
                    default_residency: Residency,
                    #[serde(default)]
                    rules: Vec<PlacementRule>,
                    #[serde(default, deserialize_with = "crate::model::archive::unique_map")]
                    weight_budgets: BTreeMap<Box<str>, u64>,
                }
                Fields::deserialize(serde::de::value::MapAccessDeserializer::new(map))
            }
        }
        deserializer.deserialize_map(Object)
    }
}
impl PlacementProfile {
    /// True when every group is resident regardless of which rule matches.
    pub fn fully_resident(&self) -> bool {
        self.default_residency == Residency::Resident
            && self.rules.iter().all(|rule| rule.residency == Residency::Resident)
    }

    /// Semicolon-separated group-prefix assignments, for example
    /// `model.layers.[18..36]=hip(0)`. Ranges select decimal path components
    /// with an exclusive end; omitted bounds mean zero/no upper bound.
    /// Exact group rules override prefix rules, then kind/default policy applies.
    pub fn from_spec(spec: &str) -> Result<Self> {
        let mut profile = Self::default();
        if spec.trim().is_empty() {
            return Ok(profile);
        }
        for assignment in spec.split(';') {
            let (prefix, device) = assignment
                .trim()
                .split_once('=')
                .context("placement requires group-prefix=device assignments separated by ';'")?;
            let prefix = prefix.trim();
            GroupPrefix::parse(prefix)?;
            let device = device.trim().parse::<clumsy_tensor::DeviceSelector>()?;
            profile.rules.push(PlacementRule {
                select: PlacementSelector::Prefix(prefix.into()),
                compute: device.to_string().into(),
                residency: Residency::Resident,
            });
        }
        Ok(profile)
    }
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json).context("parse external placement profile")
    }
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
    /// Read an explicitly selected profile synchronously, bounded to 1 MiB even if
    /// the file changes. It cannot select/create devices or redirect the weight source.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let mut json = String::new();
        std::fs::File::open(path)?.take(1_048_577).read_to_string(&mut json)?;
        ensure!(json.len() <= 1_048_576, "placement profile exceeds 1 MiB");
        Self::from_json(&json)
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct ResolvedGroup {
    pub id: std::rc::Rc<str>,
    pub kind: std::rc::Rc<str>,
    pub compute: Arc<str>,
    pub residency: Residency,
    pub members: Box<[std::rc::Rc<str>]>,
    pub weight_bytes: u64,
}
#[derive(Clone, Debug, Serialize)]
pub struct ResolvedBlock {
    pub compute: Arc<str>,
    pub bytes: u64,
    /// Populated extent, including only necessary inter-member alignment.
    pub payload_bytes: u64,
    /// Canonical weight names and byte offsets within this allocation.
    pub members: BTreeMap<std::rc::Rc<str>, u64>,
}
#[derive(Clone, Debug, Serialize)]
pub struct ResolvedPlacement {
    pub format: &'static str,
    pub groups: Box<[ResolvedGroup]>,
    /// Profile owner IDs (also used for budgets) to actual device names.
    pub owner_devices: BTreeMap<Arc<str>, Box<str>>,
    pub weight_bytes: BTreeMap<Arc<str>, u64>,
    pub weight_budgets: BTreeMap<Arc<str>, u64>,
    pub blocks: Box<[ResolvedBlock]>,
}
impl ResolvedPlacement {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

pub(super) fn validate_owners(owners: &[PlacementOwner]) -> Result<()> {
    ensure!(
        !owners.is_empty(),
        "placement needs at least one caller-supplied execution owner"
    );
    let mut ids = BTreeSet::new();
    for (i, owner) in owners.iter().enumerate() {
        ensure!(
            owner.device.supports_blocking_drain(),
            "placement requires cancellation-safe cleanup on {}",
            owner.device
        );
        ensure!(
            !owner.id.is_empty() && ids.insert(&owner.id),
            "empty or duplicate placement owner {}",
            owner.id
        );
        ensure!(
            !owners[..i].iter().any(|old| old.device.same_device(&owner.device)),
            "duplicate execution owner under different aliases: {}",
            owner.id
        );
    }
    Ok(())
}
pub(super) struct Policies {
    pub choices: Vec<(usize, Residency)>,
    pub budgets: Vec<u64>,
}
pub(super) fn policies(
    profile: &PlacementProfile,
    owners: &[PlacementOwner],
    groups: &[ResidencyGroup],
) -> Result<Policies> {
    let owner = |id: &str| {
        owners
            .iter()
            .position(|o| o.id.as_ref() == id)
            .with_context(|| format!("missing caller-supplied placement owner {id}"))
    };
    let default = profile.default_compute.as_deref().map(owner).transpose()?.unwrap_or(0);
    let prefixes = profile
        .rules
        .iter()
        .filter_map(|rule| match &rule.select {
            PlacementSelector::Prefix(prefix) => Some(GroupPrefix::parse(prefix).map(|prefix| (rule, prefix))),
            _ => None,
        })
        .collect::<Result<Vec<_>>>()?;
    let mut seen = BTreeSet::new();
    for rule in &profile.rules {
        owner(&rule.compute)?;
        ensure!(
            seen.insert(&rule.select),
            "ambiguous duplicate placement selector {:?}",
            rule.select
        );
        ensure!(
            groups.iter().any(|g| match &rule.select {
                PlacementSelector::Group(id) => g.id.as_ref() == id.as_ref(),
                PlacementSelector::Kind(kind) => g.kind.as_ref() == kind.as_ref(),
                PlacementSelector::Prefix(_) => prefixes
                    .iter()
                    .any(|(candidate, prefix)| std::ptr::eq(*candidate, rule) && prefix.matches(&g.id)),
            }),
            "unmatched placement selector {:?}; member-level group splits are not supported",
            rule.select
        );
    }
    let mut budgets: Vec<_> = owners.iter().map(|o| o.weight_budget).collect();
    for (id, &budget) in &profile.weight_budgets {
        let index = owner(id)?;
        ensure!(
            budget <= budgets[index],
            "profile weight budget exceeds caller limit for {id}"
        );
        budgets[index] = budget;
    }
    let choices = groups
        .iter()
        .map(|group| {
            let exact = profile
                .rules
                .iter()
                .find(|r| matches!(&r.select, PlacementSelector::Group(id) if id.as_ref() == group.id.as_ref()));
            let mut matched = prefixes.iter().filter(|(_, prefix)| prefix.matches(&group.id));
            let prefix = matched.next().map(|(rule, _)| *rule);
            ensure!(
                matched.next().is_none(),
                "overlapping placement prefixes select group {}",
                group.id
            );
            let kind = profile
                .rules
                .iter()
                .find(|r| matches!(&r.select, PlacementSelector::Kind(kind) if kind.as_ref() == group.kind.as_ref()));
            exact
                .or(prefix)
                .or(kind)
                .map(|rule| Ok((owner(&rule.compute)?, rule.residency)))
                .unwrap_or(Ok((default, profile.default_residency)))
        })
        .collect::<Result<_>>()?;
    Ok(Policies { choices, budgets })
}

enum PrefixPart<'a> {
    Name(&'a str),
    Range(usize, Option<usize>),
}
struct GroupPrefix<'a>(Vec<PrefixPart<'a>>);
impl<'a> GroupPrefix<'a> {
    fn parse(mut text: &'a str) -> Result<Self> {
        ensure!(!text.is_empty(), "empty placement prefix");
        let mut parts = Vec::new();
        loop {
            let suffix = if let Some(range) = text.strip_prefix('[') {
                let (range, suffix) = range.split_once(']').context("unterminated placement range")?;
                let (start, end) = range.split_once("..").context("placement range requires start..end")?;
                let number = |value: &str| -> Result<usize> {
                    ensure!(
                        !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()),
                        "placement range bounds must be nonnegative integers"
                    );
                    Ok(value.parse()?)
                };
                let start = if start.is_empty() { 0 } else { number(start)? };
                let end = if end.is_empty() { None } else { Some(number(end)?) };
                ensure!(end.is_none_or(|end| end > start), "empty or reversed placement range");
                parts.push(PrefixPart::Range(start, end));
                suffix
            } else {
                let end = text.find('.').unwrap_or(text.len());
                let name = &text[..end];
                ensure!(
                    !name.is_empty() && !name.contains(['[', ']']) && !name.chars().any(char::is_whitespace),
                    "invalid placement path component"
                );
                parts.push(PrefixPart::Name(name));
                &text[end..]
            };
            if suffix.is_empty() {
                return Ok(Self(parts));
            }
            text = suffix
                .strip_prefix('.')
                .context("placement path components require '.'")?;
            ensure!(!text.is_empty(), "placement prefix ends with '.'");
        }
    }
    fn matches(&self, path: &str) -> bool {
        let mut path = path.split('.');
        self.0.iter().all(|part| match (part, path.next()) {
            (PrefixPart::Name(expected), Some(value)) => *expected == value,
            (PrefixPart::Range(start, end), Some(value)) => {
                !value.is_empty()
                    && value.bytes().all(|b| b.is_ascii_digit())
                    && value
                        .parse::<usize>()
                        .is_ok_and(|value| value >= *start && end.is_none_or(|end| value < end))
            }
            _ => false,
        })
    }
}

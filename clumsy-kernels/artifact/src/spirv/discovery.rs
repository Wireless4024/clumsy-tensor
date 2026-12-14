//! Source registration, diagnostic selection, and complete build accounting.
use super::{
    BuiltSpirv,
    EntryWorkgroup,
    symbol,
    workgroup,
};
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::{
    Value,
    json,
};
use std::path::Path;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Registration {
    entry: Box<str>,
    #[serde(default)]
    bindings: Option<u32>,
    #[serde(default)]
    workgroup_size: Option<[u32; 3]>,
    #[serde(default)]
    exclusion: Option<Box<str>>,
}

pub(super) fn read(bytes: &[u8]) -> Result<Box<[Registration]>> {
    let mut entries: Vec<Registration> =
        serde_json::from_slice(bytes).context("read generated shader registrations")?;
    entries.sort_by(|left, right| left.entry.cmp(&right.entry));
    ensure!(
        entries.windows(2).all(|pair| pair[0].entry != pair[1].entry),
        "duplicate shader registration"
    );
    for entry in &entries {
        ensure!(
            symbol(&entry.entry),
            "invalid registered shader export {:?}",
            entry.entry
        );
        match (&entry.exclusion, entry.workgroup_size) {
            (Some(reason), None) => ensure!(!reason.trim().is_empty(), "shader exclusion has no reason"),
            (None, Some(size)) => {
                if size != [0; 3] {
                    workgroup(&size).with_context(|| format!("source workgroup for {}", entry.entry))?;
                }
            }
            _ => bail!("incomplete shader registration for {}", entry.entry),
        }
    }
    Ok(entries.into_boxed_slice())
}

pub(super) struct Candidate {
    pub entry: Box<str>,
    pub dimensions: [u32; 3],
    pub refusal: Option<Box<str>>,
    row: usize,
}

pub(super) struct Plan {
    pub candidates: Box<[Candidate]>,
    inventory: Value,
}

impl Plan {
    pub fn new(
        source: &[Registration],
        requested: &[String],
        common: [u32; 3],
        overrides: &[EntryWorkgroup],
    ) -> Result<Self> {
        let mut unique: Vec<_> = requested.iter().collect();
        unique.sort();
        unique.dedup();
        ensure!(unique.len() == requested.len(), "duplicate shader exports");
        for entry in requested {
            ensure!(
                symbol(entry),
                "invalid shader export {entry:?}; use an unmangled identifier other than main"
            );
        }
        let mut sizes = Vec::new();
        for own in overrides {
            ensure!(
                requested.iter().any(|entry| entry == &*own.entry),
                "--entry-workgroup-size names {:?}, which is not a selected --entry",
                own.entry
            );
            ensure!(
                sizes.iter().all(|(entry, _)| entry != &own.entry),
                "duplicate workgroup override for {}",
                own.entry
            );
            sizes.push((own.entry.clone(), workgroup(&own.size)?));
        }
        let mut rows = Vec::new();
        let mut candidates = Vec::new();
        let mut add = |registration: Registration, generated: bool| -> Result<()> {
            let entry = &registration.entry;
            let selected = if requested.is_empty() {
                registration.bindings.is_some() && registration.exclusion.is_none()
            } else {
                requested.iter().any(|name| name == &**entry)
            };
            let refusal = registration.exclusion.clone().or_else(|| {
                (generated && registration.bindings.is_none()).then(|| "packet has no ShaderArg form".into())
            });
            let declared = registration.workgroup_size.filter(|size| *size != [0; 3]);
            let overridden = sizes.iter().find_map(|(name, size)| (name == entry).then_some(*size));
            let dimensions = declared.or(overridden).unwrap_or(common);
            let mut row = serde_json::to_value(&registration)?;
            row["source"] = json!(if generated { "generated" } else { "diagnostic" });
            row["status"] = json!(if selected {
                "pending"
            } else if registration.exclusion.is_some() {
                "excluded"
            } else if generated && registration.bindings.is_none() {
                "unavailable-packet"
            } else {
                "not-selected"
            });
            if let Some(reason) = &refusal {
                row["reason"] = json!(reason);
            }
            if selected {
                let refusal = refusal.or_else(|| {
                    declared
                        .zip(overridden)
                        .filter(|(declared, chosen)| declared != chosen)
                        .map(|(declared, chosen)| {
                            format!("source requires workgroup {declared:?}, diagnostic override requests {chosen:?}")
                                .into()
                        })
                });
                row["workgroup_size"] = json!(dimensions);
                candidates.push(Candidate {
                    entry: entry.clone(),
                    dimensions,
                    refusal,
                    row: rows.len(),
                });
            }
            rows.push(row);
            Ok(())
        };
        for registration in source {
            add(registration.clone(), true)?;
        }
        // Explicit raw exports remain useful compiler diagnostics. They never
        // become default publications just because they are externally visible.
        for entry in requested
            .iter()
            .filter(|entry| !source.iter().any(|registration| &*registration.entry == *entry))
        {
            add(
                Registration {
                    entry: entry.as_str().into(),
                    bindings: None,
                    workgroup_size: None,
                    exclusion: None,
                },
                false,
            )?;
        }
        Ok(Self {
            candidates: candidates.into_boxed_slice(),
            inventory: json!({ "schema": 1, "selection": if requested.is_empty() { "all-generated" } else { "diagnostic" }, "entries": rows }),
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        super::publish_changed(path, &serde_json::to_vec_pretty(&self.inventory)?)
    }

    pub fn finish(mut self, results: Vec<Result<BuiltSpirv>>, path: &Path) -> Result<Vec<BuiltSpirv>> {
        ensure!(
            results.len() == self.candidates.len(),
            "incomplete shader build accounting"
        );
        let mut built = Vec::new();
        let mut failures = Vec::new();
        for (candidate, result) in self.candidates.iter().zip(results) {
            let row = &mut self.inventory["entries"][candidate.row];
            match result {
                Ok(entry) => {
                    row["status"] = json!("compiled");
                    row["records"] = json!(
                        entry
                            .records
                            .iter()
                            .map(|record| &record.requirements)
                            .collect::<Vec<_>>()
                    );
                    built.push(entry);
                }
                Err(error) => {
                    let reason = format!("{error:#}");
                    row["status"] = json!("failed");
                    row["reason"] = json!(reason);
                    failures.push(format!("{}: {reason}", candidate.entry));
                }
            }
        }
        self.save(path)?;
        ensure!(
            failures.is_empty(),
            "{} shader entries failed; inventory {}:\n{}",
            failures.len(),
            path.display(),
            failures.join("\n")
        );
        Ok(built)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> Box<[Registration]> {
        read(
            br#"[
            {"entry":"flexible","bindings":2,"workgroup_size":[0,0,0]},
            {"entry":"collective","bindings":1,"workgroup_size":[32,1,1]},
            {"entry":"missing_packet","workgroup_size":[0,0,0]},
            {"entry":"exact_grid","exclusion":"requires an uncapped two-dimensional grid"}
        ]"#,
        )
        .unwrap()
    }

    #[test]
    fn discovery_selects_all_bound_wrappers_and_preserves_fixed_geometry() {
        let plan = Plan::new(&source(), &[], [64, 1, 1], &[]).unwrap();
        assert_eq!(
            plan.candidates
                .iter()
                .map(|entry| (&*entry.entry, entry.dimensions))
                .collect::<Vec<_>>(),
            [("collective", [32, 1, 1]), ("flexible", [64, 1, 1])]
        );
        let rows = plan.inventory["entries"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        assert!(
            rows.iter()
                .any(|row| row["entry"] == "missing_packet" && row["status"] == "unavailable-packet")
        );
        assert!(
            rows.iter()
                .any(|row| row["entry"] == "exact_grid" && row["status"] == "excluded")
        );
    }

    #[test]
    fn diagnostics_cannot_override_source_contracts_or_hide_refusals() {
        let names = ["collective", "exact_grid", "missing_packet", "raw_helper"].map(str::to_owned);
        let sizes = [EntryWorkgroup {
            entry: "collective".into(),
            size: Box::new([64, 1, 1]),
        }];
        let plan = Plan::new(&source(), &names, [64, 1, 1], &sizes).unwrap();
        assert_eq!(plan.candidates.len(), 4);
        assert!(plan.candidates[..3].iter().all(|candidate| candidate.refusal.is_some()));
        assert_eq!(&*plan.candidates[3].entry, "raw_helper");
        assert!(plan.candidates[3].refusal.is_none());
    }

    #[test]
    fn all_failures_are_retained_before_publication_is_refused() {
        let plan = Plan::new(&source(), &[], [64, 1, 1], &[]).unwrap();
        let path = std::env::temp_dir().join(format!("clumsy-shader-discovery-{}.json", std::process::id()));
        let error = plan
            .finish(
                vec![
                    Err(anyhow::anyhow!("first failure")),
                    Err(anyhow::anyhow!("second failure")),
                ],
                &path,
            )
            .err()
            .expect("both failures must refuse publication");
        assert!(error.to_string().contains("2 shader entries failed"));
        let inventory: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(
            inventory["entries"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|row| row["status"] == "failed")
                .count(),
            2
        );
    }
}

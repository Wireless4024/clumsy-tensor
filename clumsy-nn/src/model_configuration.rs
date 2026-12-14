//! JSON object projection and merging for `#[derive(ModelConfiguration)]`.
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use serde::{
    Serialize,
    de::DeserializeOwned,
};
use serde_json::{
    Map,
    Value,
};

pub fn read_part<T: DeserializeOwned>(doc: &Value, name: &str, path: &[&str], keys: &[&str]) -> Result<T> {
    let mut node = doc;
    for key in path {
        node = node
            .get(key)
            .with_context(|| format!("{name}: missing config path {path:?}"))?;
    }
    let object = node
        .as_object()
        .with_context(|| format!("{name}: expected a config object"))?;
    let result = if keys.is_empty() {
        T::deserialize(node)
    } else {
        let fields = object.iter().filter(|(k, _)| keys.contains(&k.as_str()));
        T::deserialize(serde::de::value::MapDeserializer::<_, serde_json::Error>::new(
            fields.map(|(k, v)| (k.as_str(), v)),
        ))
    };
    result
        .with_context(|| format!("invalid config for {name}"))
        .map_err(|e| anyhow::anyhow!("{e:#}"))
}

#[derive(Default)]
pub struct Document {
    root: Map<String, Value>,
    // Track provenance only while exporting, so conflict diagnostics name both writers.
    owners: std::collections::BTreeMap<String, &'static str>,
}

impl Document {
    pub fn write_part(
        &mut self,
        name: &'static str,
        path: &[&str],
        keys: &[&str],
        part: &impl Serialize,
    ) -> Result<()> {
        let Value::Object(mut object) = serde_json::to_value(part)? else {
            bail!("{name}: expected a config object");
        };
        if !keys.is_empty() {
            ensure!(
                object.keys().all(|k| keys.contains(&k.as_str())),
                "{name}: serialized an unmapped config key"
            );
        }
        for key in path.iter().rev() {
            object = Map::from_iter([(key.to_string(), Value::Object(object))]);
        }
        merge(&mut self.root, object, "", name, &mut self.owners)
    }
    pub fn finish(self) -> Value {
        Value::Object(self.root)
    }
}

fn merge(
    dst: &mut Map<String, Value>,
    src: Map<String, Value>,
    parent: &str,
    writer: &'static str,
    owners: &mut std::collections::BTreeMap<String, &'static str>,
) -> Result<()> {
    for (key, incoming) in src {
        let path = format!("{parent}/{}", key.replace('~', "~0").replace('/', "~1"));
        let first = *owners.entry(path.clone()).or_insert(writer);
        let existing = dst.entry(key);
        if let Value::Object(children) = incoming {
            let target = existing.or_insert_with(|| Value::Object(Map::new()));
            let target = target
                .as_object_mut()
                .with_context(|| format!("conflicting config {path}: {first} and {writer}"))?;
            merge(target, children, &path, writer, owners)?;
        } else {
            match existing {
                serde_json::map::Entry::Vacant(entry) => {
                    entry.insert(incoming);
                }
                serde_json::map::Entry::Occupied(entry) => {
                    ensure!(
                        *entry.get() == incoming,
                        "conflicting config {path}: {first} and {writer}"
                    );
                }
            }
        }
    }
    Ok(())
}

use serde::{
    Deserialize,
    Deserializer,
    de::{
        IgnoredAny,
        MapAccess,
        SeqAccess,
        Visitor,
    },
};
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    env,
    fmt,
    fs,
    path::PathBuf,
};

// Bake values directly rather than passing through serde_json::Value, which
// maps JSON5's NaN/Infinity to null and would incorrectly activate defaults.
enum Value {
    Leaf(String),
    Object(BTreeMap<String, Value>),
}

fn number(value: impl fmt::Debug) -> Value {
    // Debug preserves the decimal point for floating-point values such as 1.0.
    Value::Leaf(format!("ConfigValue::Number({:?})", format!("{value:?}")))
}

impl<'de> Deserialize<'de> for Value {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ValueVisitor;
        impl<'de> Visitor<'de> for ValueVisitor {
            type Value = Value;
            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a JSON5 value")
            }
            fn visit_unit<E>(self) -> Result<Value, E> {
                Ok(Value::Leaf("ConfigValue::Null".into()))
            }
            fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
                Ok(Value::Leaf(format!("ConfigValue::Bool({value})")))
            }
            fn visit_str<E>(self, value: &str) -> Result<Value, E> {
                Ok(Value::Leaf(format!("ConfigValue::String({value:?})")))
            }
            fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
                Ok(number(value))
            }
            fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
                Ok(number(value))
            }
            fn visit_i128<E>(self, value: i128) -> Result<Value, E> {
                Ok(number(value))
            }
            fn visit_u128<E>(self, value: u128) -> Result<Value, E> {
                Ok(number(value))
            }
            fn visit_f64<E>(self, value: f64) -> Result<Value, E> {
                Ok(if value.is_finite() {
                    number(value)
                } else {
                    Value::Leaf("ConfigValue::NonFinite".into())
                })
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Value, A::Error> {
                while sequence.next_element::<IgnoredAny>()?.is_some() {}
                Ok(Value::Leaf("ConfigValue::Array".into()))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
                let mut object = BTreeMap::new();
                while let Some((key, value)) = map.next_entry()? {
                    object.insert(key, value);
                }
                Ok(Value::Object(object))
            }
        }
        deserializer.deserialize_any(ValueVisitor)
    }
}

fn collect(value: &Value, path: &mut Vec<String>, entries: &mut Vec<(Vec<String>, String)>) {
    match value {
        Value::Leaf(literal) => entries.push((path.clone(), literal.clone())),
        Value::Object(object) => {
            entries.push((path.clone(), "ConfigValue::Object".into()));
            for (key, value) in object {
                path.push(key.clone());
                collect(value, path, entries);
                path.pop();
            }
        }
    }
}

fn absolute_path(variable: &str) -> Result<Option<PathBuf>, String> {
    env::var_os(variable)
        .map(|path| {
            let path = PathBuf::from(path);
            if path.is_absolute() {
                Ok(path)
            } else {
                Err(format!(
                    "{variable} must be an absolute path; Cargo [env] supports relative = true"
                ))
            }
        })
        .transpose()
}

/// Apply flat command-line overrides after the JSON5 file. Values are JSON5
/// scalar literals when parseable, otherwise bare strings (e.g. On, Approx).
/// These are paths, not literal JSON keys containing dots.
fn set_path(root: &mut Value, segments: &[&str], value: Value) -> Result<(), String> {
    let Value::Object(table) = root else {
        return Err(format!(
            "CLUMSY_CONFIG_SET cannot traverse non-object prefix of {}",
            segments.join(".")
        ));
    };
    if segments.len() == 1 {
        table.insert(segments[0].to_string(), value);
        return Ok(());
    }
    let next = table
        .entry(segments[0].to_string())
        .or_insert_with(|| Value::Object(BTreeMap::new()));
    set_path(next, &segments[1..], value)
}

fn inline_value(raw: &str) -> Result<Value, String> {
    if raw.starts_with('"') || raw.starts_with('\'') {
        let parsed: String =
            json5::from_str(raw).map_err(|error| format!("CLUMSY_CONFIG_SET invalid quoted value {raw:?}: {error}"))?;
        return Ok(Value::Leaf(format!("ConfigValue::String({parsed:?})")));
    }
    match json5::from_str::<Value>(raw) {
        Ok(Value::Leaf(value)) if value == "ConfigValue::Array" => {
            Err("CLUMSY_CONFIG_SET values must be scalar".into())
        }
        Ok(Value::Leaf(value)) => Ok(Value::Leaf(value)),
        Ok(Value::Object(_)) => Err("CLUMSY_CONFIG_SET values must be scalar".into()),
        Err(_) => Ok(Value::Leaf(format!("ConfigValue::String({raw:?})"))),
    }
}

fn apply_inline(root: &mut Value, input: &str) -> Result<(), String> {
    if input.trim().is_empty() {
        return Ok(());
    }
    let mut seen = BTreeSet::new();
    for assignment in input.split(',') {
        let (key, raw) = assignment
            .split_once('=')
            .ok_or_else(|| format!("CLUMSY_CONFIG_SET expected path=value, got {assignment:?}"))?;
        let key = key.trim();
        let raw = raw.trim();
        if key.is_empty()
            || key
                .split('.')
                .any(|segment| segment.is_empty() || segment.trim() != segment)
        {
            return Err(format!("CLUMSY_CONFIG_SET invalid dotted path {key:?}"));
        }
        if raw.is_empty() {
            return Err(format!("CLUMSY_CONFIG_SET empty value for {key}"));
        }
        if !seen.insert(key) {
            return Err(format!("CLUMSY_CONFIG_SET duplicate path {key}"));
        }
        set_path(root, &key.split('.').collect::<Vec<_>>(), inline_value(raw)?)?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=CLUMSY_CONFIG");
    println!("cargo::rerun-if-env-changed=CLUMSY_CONFIG_SET");
    println!("cargo::rerun-if-env-changed=CLUMSY_CONFIG_GENERATE");
    let mut config = match absolute_path("CLUMSY_CONFIG")? {
        None => Value::Object(Default::default()),
        Some(path) => {
            println!("cargo::rerun-if-changed={}", path.display());
            let text =
                fs::read_to_string(&path).map_err(|error| format!("CLUMSY_CONFIG {}: {error}", path.display()))?;
            json5::from_str(&text).map_err(|error| format!("CLUMSY_CONFIG {}: {error}", path.display()))?
        }
    };
    if let Some(sets) = env::var_os("CLUMSY_CONFIG_SET") {
        let sets = sets.into_string().map_err(|_| "CLUMSY_CONFIG_SET must be UTF-8")?;
        apply_inline(&mut config, &sets)?;
    }
    let mut entries = Vec::new();
    collect(&config, &mut Vec::new(), &mut entries);
    // Segment keys distinguish a literal JSON key containing '.' from nesting.
    entries.sort_by(|(left, _), (right, _)| left.cmp(right));
    let mut generated = String::from("const CONFIG: &[(&[&str], ConfigValue)] = &[\n");
    for (path, value) in entries {
        generated.push_str(&format!("    (&{path:?}, {value}),\n"));
    }
    generated.push_str("];\n");
    let directory = absolute_path("CLUMSY_CONFIG_GENERATE")?;
    let directory = directory
        .as_ref()
        .map(|path| path.to_str().ok_or("CLUMSY_CONFIG_GENERATE must be UTF-8"))
        .transpose()?;
    generated.push_str(&format!("const GENERATE: Option<&str> = {directory:?};\n"));
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("config.rs"),
        generated,
    )?;
    Ok(())
}

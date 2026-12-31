//! Schemas describe the wire types. Admission and inspected capabilities remain live facts.
use super::*;
use schemars::{
    Schema,
    SchemaGenerator,
    json_schema,
};

// Nullability only describes accepted JSON. Each request owner also declares
// what null does after saved preferences and request values are combined.
pub(super) fn null_inherit() -> Value {
    json!({"meaning":"inherit",
        "description":"Uses the inherited setting, just like leaving this setting out."})
}
pub(super) fn null_unset() -> Value {
    json!({"meaning":"unset", "action":"Leave unset", "placeholder":"Not set",
        "description":"Unset for this load. This setting is not saved with model preferences."})
}
pub(super) fn null_default() -> Value {
    json!({"meaning":"reset", "action":"Use default", "placeholder":"Default",
        "description":"Uses the default for this load instead of the inherited setting."})
}
pub(super) fn null_automatic() -> Value {
    json!({"meaning":"reset", "action":"Use automatic", "placeholder":"Automatic",
        "description":"Automatic for this load; the inherited setting is not used."})
}
pub(super) fn null_clear() -> Value {
    json!({"meaning":"reset", "action":"Clear value", "placeholder":"Not set",
        "description":"Cleared for this load; the inherited setting is not used."})
}

pub(super) fn device(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type":"string", "title":"Device", "pattern":"^\\s*(cpu|(cuda|hip)(:[0-9]+|\\([0-9]+\\))?)\\s*$",
        "description":"cpu, cuda or hip. GPU indices accept cuda:0 or cuda(0), likewise for hip. Loading checks build support and available memory.",
        "x-widget":"device"})
}
pub(super) fn kv(_: &mut SchemaGenerator) -> Schema {
    json_schema!({"type":["string","null"], "title":"KV format",
        "pattern":"^\\s*(bf16|q8_0|fp8|turboquant:\\+?0*[1-8]:\\+?0*[1-8])\\s*$", "x-widget":"kv", "x-automatic":"default_kv_format",
        "description":"Null selects automatic KV. TurboQuant uses turboquant:KEY_BITS:VALUE_BITS. Architecture support is checked on load."})
}
pub(super) fn cache_mode(_: &mut SchemaGenerator) -> Schema {
    use clumsy_transformer::decoder::CacheMode::{
        Disk,
        Host,
        Resident,
    };
    json_schema!({"type":"string", "enum":[Resident,Host,Disk], "title":"KV preservation",
        "description":"Resident keeps KV only in its execution allocation. Host permits bounded CPU snapshots. Disk preserves encoded state through reusable staging into a managed directory."})
}
pub(super) fn host_backup_policy(_: &mut SchemaGenerator) -> Schema {
    use clumsy_transformer::decoder::HostBackupPolicy::{
        Early,
        Pressure,
    };
    json_schema!({"type":"string","enum":[Pressure,Early],"title":"Cache backup policy",
        "description":"Pressure preserves on demand. Early also backs up eligible idle contexts with bounded jobs and backing headroom. Applies to Host and Disk modes."})
}
pub(super) fn spec_type(_: &mut SchemaGenerator) -> Schema {
    use clap::ValueEnum;
    json_schema!({"type":"string", "enum": configuration::SpecType::value_variants(), "title":"Drafter",
        "description":"What proposes tokens ahead of the model for a lone greedy request. Auto uses the draft model when one is named, else the checkpoint's own drafting head, when the load can use it. None loads no drafter. Draft-mtp requires a multi-token prediction head and draft-dspark a DSpark draft model. FP8 KV or host or disk backing disables automatic drafting and rejects explicit drafters and draft models."})
}
pub(super) fn response() -> Response<ResponseBody> {
    json_response(StatusCode::OK, schemas())
}
fn schemas() -> Value {
    // Serde defaults on an override DTO mean omission, not a literal value to
    // submit. Effective defaults come from the profile resolver instead.
    fn remove_defaults(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.remove("default");
                for value in map.values_mut() {
                    remove_defaults(value);
                }
            }
            Value::Array(items) => {
                for value in items {
                    remove_defaults(value);
                }
            }
            _ => (),
        }
    }
    let mut schemas = json!({
        "version":1,
        "text":schemars::schema_for!(configuration::LoadRequest),
        "image":schemars::schema_for!(image_profiles::RequestSettings),
        "image_enabled":cfg!(feature = "image-io"),
        "speech_enabled":cfg!(feature = "audio-io"),
        "hub_enabled":cfg!(feature = "hf-hub")
    });
    #[cfg(feature = "audio-io")]
    {
        schemas["speech"] =
            serde_json::to_value(schemars::schema_for!(speech_profiles::RequestSettings)).expect("speech schema");
    }
    remove_defaults(&mut schemas);
    schemas
}

#[test]
fn load_schema_enums_match_flags_and_saved_spellings() {
    use clap::ValueEnum;
    use clumsy_transformer::decoder::{
        CacheMode,
        HostBackupPolicy,
    };
    use configuration::SpecType;

    let schema = schemas();
    let fields = &schema["text"]["$defs"]["Overrides"]["properties"];
    // Keep these matches exhaustive: a new decoder variant needs a form entry too.
    let mut cache = [false; 3];
    for name in fields["cache_mode"]["enum"].as_array().unwrap() {
        let mode = name.as_str().unwrap().parse::<CacheMode>().unwrap();
        assert_eq!(name, &json!(mode));
        assert_eq!(name, &mode.to_string());
        cache[match mode {
            CacheMode::Resident => 0,
            CacheMode::Host => 1,
            CacheMode::Disk => 2,
        }] = true;
    }
    assert!(cache.into_iter().all(|listed| listed));
    let mut backup = [false; 2];
    for name in fields["host_backup_policy"]["enum"].as_array().unwrap() {
        let policy = name.as_str().unwrap().parse::<HostBackupPolicy>().unwrap();
        assert_eq!(name, &json!(policy));
        assert_eq!(name, &policy.to_string());
        backup[match policy {
            HostBackupPolicy::Pressure => 0,
            HostBackupPolicy::Early => 1,
        }] = true;
    }
    assert!(backup.into_iter().all(|listed| listed));
    for variant in SpecType::value_variants() {
        assert_eq!(json!(variant), variant.to_possible_value().unwrap().get_name());
    }
}

#[test]
fn placement_schema_advertises_one_block_policy() {
    let schema = schemas();
    let defs = &schema["text"]["$defs"];
    let profile = &defs["PlacementProfile"]["properties"];
    assert!(profile.get("weight_blocks").is_some(), "{profile}");
    let blocks = &defs["WeightBlocks"];
    let choices = blocks["oneOf"].as_array().expect("exclusive block modes");
    assert_eq!(choices.len(), 2);
    for mode in ["fixed", "compact"] {
        assert!(
            choices.iter().any(|choice| choice["required"] == json!([mode])
                && choice["properties"][mode]["minimum"].as_f64() == Some(1.)),
            "{blocks}"
        );
    }
}

//! Caller-owned function declarations and their model-facing argument types.
use super::*;

pub(in crate::server) const MAX_FUNCTIONS: usize = 128;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Function {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

impl Function {
    pub fn definition(&self) -> Value {
        json!({"type":"function", "function":self})
    }

    /// XML carries raw parameter text. An explicit string schema preserves that
    /// text; other declared types require JSON values. This is wire decoding,
    /// not JSON-schema validation or constrained generation.
    pub fn arguments(&self, arguments: &BTreeMap<String, String>) -> Result<String, ApiError> {
        let empty = json!({});
        let root = self.parameters.as_ref().unwrap_or(&empty);
        let mut converted = serde_json::Map::new();
        for (name, text) in arguments {
            let schema = root["properties"].get(name).unwrap_or(&Value::Null);
            let types = types(schema, root, 0)?;
            let value = if types.contains("string")
                && types.iter().all(|kind| matches!(*kind, "string" | "null"))
                && !(types.contains("null") && text.trim() == "null")
            {
                Value::String(text.clone())
            } else {
                // A union or unconstrained parameter has no unique XML type.
                // Require a JSON spelling so quoted strings remain unambiguous.
                serde_json::from_str(text).map_err(|_| {
                    ApiError::new(
                        StatusCode::BAD_REQUEST,
                        "invalid_tool_call",
                        format!("function parameter {name} needs a JSON value or an explicit string type"),
                    )
                })?
            };
            converted.insert(name.clone(), value);
        }
        let value = serde_json::to_string(&converted).map_err(ApiError::internal)?;
        if value.len() > MAX_TOOL_JSON_BYTES {
            return Err(ApiError::invalid("arguments", "function arguments are too large"));
        }
        Ok(value)
    }
}

fn resolve<'a>(mut schema: &'a Value, root: &'a Value) -> Result<&'a Value, ApiError> {
    for _ in 0..16 {
        let Some(reference) = schema["$ref"].as_str() else {
            return Ok(schema);
        };
        schema = reference
            .strip_prefix('#')
            .and_then(|pointer| root.pointer(pointer))
            .ok_or_else(|| {
                ApiError::invalid("tools", "function parameter references must resolve within its schema")
            })?;
    }
    Err(ApiError::invalid(
        "tools",
        "function parameter reference cycle or depth exceeds 16",
    ))
}

fn types<'a>(schema: &'a Value, root: &'a Value, depth: usize) -> Result<BTreeSet<&'a str>, ApiError> {
    if depth >= 16 {
        return Err(ApiError::invalid("tools", "function parameter union depth exceeds 16"));
    }
    let schema = resolve(schema, root)?;
    let mut result = BTreeSet::new();
    match &schema["type"] {
        Value::String(kind) => {
            result.insert(kind.as_str());
        }
        Value::Array(kinds) => {
            result.extend(kinds.iter().filter_map(Value::as_str));
        }
        _ => {}
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(alternatives) = schema[union].as_array() {
            for alternative in alternatives {
                result.extend(types(alternative, root, depth + 1)?);
            }
        }
    }
    Ok(result)
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Mode {
    None,
    #[default]
    Auto,
    Required,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Named {
    Function { name: String },
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub(crate) enum Choice {
    Mode(Mode),
    Named(Named),
}

impl Default for Choice {
    fn default() -> Self {
        Self::Mode(Mode::Auto)
    }
}

impl Choice {
    pub fn disabled(&self) -> bool {
        matches!(self, Self::Mode(Mode::None))
    }
    pub fn required(&self) -> bool {
        matches!(self, Self::Mode(Mode::Required) | Self::Named(_))
    }
    pub fn permits(&self, name: &str) -> bool {
        match self {
            Self::Mode(mode) => *mode != Mode::None,
            Self::Named(Named::Function { name: selected }) => selected == name,
        }
    }
    pub fn instruction(&self) -> Option<String> {
        match self {
            Self::Mode(Mode::Required) => Some(
                "Call one of the available functions before answering. After receiving its result, answer normally."
                    .into(),
            ),
            Self::Named(Named::Function { name }) => Some(format!(
                "Call the function {name} before answering. After receiving its result, answer normally."
            )),
            _ => None,
        }
    }
}

pub(super) fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 64 && name.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
}

pub(super) fn validate(tools: &[Selection], choice: &Choice) -> Result<(), ApiError> {
    if tools.len() > MAX_FUNCTIONS {
        return Err(ApiError::invalid("tools", "at most 128 tool definitions are supported"));
    }
    let mut names = BTreeSet::new();
    for tool in tools {
        if !names.insert(tool.name()) {
            return Err(ApiError::invalid("tools", "tool names must be unique"));
        }
        if let Selection::Function(function) = tool {
            if !valid_name(&function.name) || matches!(function.name.as_str(), "text_artifact" | "image_generation") {
                return Err(ApiError::invalid(
                    "tools",
                    "function names need 1–64 letters, digits, underscores or hyphens and cannot name a server built-in",
                ));
            }
            if function.strict == Some(true) {
                return Err(ApiError::invalid(
                    "tools",
                    "strict function schemas are not supported; use strict:false",
                ));
            }
            if let Some(schema) = &function.parameters {
                if !schema.is_object()
                    || schema.get("type").is_some_and(|kind| kind != "object")
                    || schema
                        .get("properties")
                        .is_some_and(|properties| !properties.is_object())
                {
                    return Err(ApiError::invalid(
                        "tools",
                        "function parameters must be an object schema",
                    ));
                }
                if let Some(properties) = schema["properties"].as_object() {
                    for property in properties.values() {
                        types(property, schema, 0)?;
                    }
                }
            }
        }
    }
    if choice.required() && !tools.iter().any(|tool| choice.permits(tool.name())) {
        return Err(ApiError::invalid(
            "tool_choice",
            "required function must be declared in tools",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_types_preserve_strings_and_decode_json_values() -> Result<()> {
        let function: Function = serde_json::from_value(json!({
            "name":"lookup", "parameters":{"type":"object", "$defs":{"label":{"type":"string"}},
                "properties":{"label":{"$ref":"#/$defs/label"}, "code":{"type":"string"},
                "count":{"type":"integer"}, "enabled":{"type":"boolean"}, "items":{"type":"array"},
                "options":{"type":"object"}, "optional":{"anyOf":[{"type":"string"},{"type":"null"}]}}}
        }))?;
        let arguments = BTreeMap::from([
            ("label".into(), "false".into()),
            ("code".into(), "007".into()),
            ("count".into(), "7".into()),
            ("enabled".into(), "false".into()),
            ("items".into(), "[1,\"two\"]".into()),
            ("options".into(), "{\"city\":\"Bangkok\"}".into()),
            ("optional".into(), "plain text".into()),
        ]);
        let value: Value = serde_json::from_str(&function.arguments(&arguments)?)?;
        assert_eq!(
            value,
            json!({"label":"false","code":"007","count":7,"enabled":false,
            "items":[1,"two"],"options":{"city":"Bangkok"},"optional":"plain text"})
        );
        for text in ["null", "  null  "] {
            let value: Value =
                serde_json::from_str(&function.arguments(&BTreeMap::from([("optional".into(), text.into())]))?)?;
            assert!(value["optional"].is_null());
        }
        assert!(
            function
                .arguments(&BTreeMap::from([("count".into(), "broken".into())]))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn invalid_declarations_and_strict_claims_are_rejected() -> Result<()> {
        let valid = json!({"type":"function","name":"lookup","strict":false,
            "parameters":{"type":"object","properties":{"code":{"type":"string"}}}});
        let selection: Selection = serde_json::from_value(valid.clone())?;
        assert!(validate(std::slice::from_ref(&selection), &Choice::default()).is_ok());
        assert!(validate(&[selection.clone(), selection], &Choice::default()).is_err());
        for (key, value) in [
            ("name", json!("text_artifact")),
            ("name", json!("image_generation")),
            ("name", json!("bad name")),
            ("strict", json!(true)),
            ("parameters", json!({"type":"array"})),
            (
                "parameters",
                json!({"type":"object","properties":{"x":{"$ref":"#/missing"}}}),
            ),
            (
                "parameters",
                json!({"type":"object","properties":{"x":{"$ref":"#/properties/x"}}}),
            ),
        ] {
            let mut body = valid.clone();
            body[key] = value;
            let selection: Selection = serde_json::from_value(body)?;
            assert!(validate(&[selection], &Choice::default()).is_err(), "{key}");
        }
        assert!(validate(&[], &Choice::Mode(Mode::Required)).is_err());
        Ok(())
    }
}

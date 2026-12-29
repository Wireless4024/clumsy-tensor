//! A generated PNG is output, not a vision attachment or an executable replay.
use super::*;

pub(in crate::server) const SIZE: &str = "512x512";
pub(in crate::server) const MAX_CALLS: u32 = 1;
const MAX_PROMPT_BYTES: usize = 4000;
const MAX_IMAGE_STORE_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Arguments {
    pub prompt: String,
}
impl Arguments {
    pub fn parse(json: &str) -> Result<Self, ApiError> {
        if json.len() > MAX_TOOL_JSON_BYTES {
            return Err(ApiError::invalid("arguments", "image arguments are too large"));
        }
        let arguments: Self =
            serde_json::from_str(json).map_err(|error| ApiError::invalid("arguments", error.to_string()))?;
        arguments.validate()?;
        Ok(arguments)
    }
    fn validate(&self) -> Result<(), ApiError> {
        if self.prompt.trim().is_empty() || self.prompt.len() > MAX_PROMPT_BYTES {
            return Err(ApiError::invalid(
                "arguments",
                "image_generation needs a nonempty prompt of at most 4000 UTF-8 bytes",
            ));
        }
        Ok(())
    }
}
pub(super) fn definition() -> Value {
    json!({"type":"function","function":{
        "name":"image_generation",
        "description":"Generate one 512 by 512 image for the user from a detailed text prompt. The configured image model returns the image directly to the conversation. After a successful result, briefly confirm completion; do not call again or invent an image URL.",
        "parameters":{"type":"object","properties":{"prompt":{"type":"string","description":"Describe the image to generate, at most 4000 UTF-8 bytes"}},"required":["prompt"],"additionalProperties":false}
    }})
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Descriptor {
    pub id: String,
    pub media_type: String,
    pub bytes: usize,
    pub width: usize,
    pub height: usize,
    pub seed: String,
    pub steps: usize,
    pub content_url: String,
}
impl Descriptor {
    fn validate(&self, id: &str) -> Result<(), ApiError> {
        if self.id != id
            || self.media_type != "image/png"
            || self.width != 512
            || self.height != 512
            || self.bytes == 0
            || self.bytes > image_generation::TOOL_PNG_LIMIT
            || self.seed.parse::<u64>().is_err()
            || self.steps != 40
            || self.content_url != format!("/api/artifacts/{id}/content")
        {
            return Err(ApiError::invalid("input", "invalid generated-image metadata"));
        }
        Ok(())
    }
    fn managed_bytes(&self) -> u64 {
        (self.id.capacity() + self.media_type.capacity() + self.seed.capacity() + self.content_url.capacity()) as u64
    }
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    call_id: String,
    artifact: Option<Descriptor>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Failure {
    code: String,
    message: String,
}
pub(super) fn validate_result(call_id: &str, value: &Value) -> Result<(), ApiError> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ResultRecord {
        ok: bool,
        artifact: Option<Descriptor>,
        error: Option<Failure>,
    }
    let record: ResultRecord =
        serde_json::from_value(value.clone()).map_err(|_| ApiError::invalid("input", "invalid image tool result"))?;
    match (record.ok, record.artifact, record.error) {
        (true, Some(artifact), None) => artifact.validate(&format!("artifact_{call_id}")),
        (false, None, Some(error))
            if !error.code.is_empty() && error.code.len() <= 128 && error.message.len() <= 4096 =>
        {
            Ok(())
        }
        _ => Err(ApiError::invalid(
            "input",
            "image tool result needs a matching artifact or bounded error",
        )),
    }
}

/// The large result stays borrowed from the bounded HTTP body and is discarded
/// after validation. Only the prompt and compact result enter model/session text.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Input<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    id: &'a str,
    status: &'a str,
    output_format: &'a str,
    size: &'a str,
    revised_prompt: &'a str,
    result: Option<&'a str>,
    clumsy: Metadata,
    error: Option<Failure>,
}
impl Input<'_> {
    /// A client may send the compact pair, the presentation image, or both.
    /// Consume an adjacent pair only once, without concealing conflicting payloads.
    pub fn append_history<'a>(
        &'a self,
        history: &mut Vec<HistoryItem>,
        seen: &mut BTreeSet<&'a str>,
    ) -> Result<(), ApiError> {
        let replay = self.history()?;
        if !seen.insert(&self.clumsy.call_id) {
            return Err(ApiError::invalid("input", "duplicate generated-image item"));
        }
        if let [.., HistoryItem::Tool(ToolItem::FunctionCall { call_id, .. }), _] = history.as_slice()
            && call_id.as_ref() == self.clumsy.call_id
        {
            let paired = &history[history.len() - 2..];
            if !paired
                .iter()
                .zip(&replay)
                .all(|(a, b)| matches!((a,b), (HistoryItem::Tool(a),HistoryItem::Tool(b)) if a.same_payload(b)))
            {
                return Err(ApiError::invalid(
                    "input",
                    "generated-image item conflicts with its paired tool record",
                ));
            }
        } else {
            history.extend(replay);
        }
        Ok(())
    }
    fn history(&self) -> Result<[HistoryItem; 2], ApiError> {
        if self.kind != "image_generation_call"
            || !valid_id(self.id)
            || !valid_id(&self.clumsy.call_id)
            || self.id != format!("artifact_{}", self.clumsy.call_id)
            || self.output_format != "png"
            || self.size != SIZE
        {
            return Err(ApiError::invalid("input", "invalid generated-image item"));
        }
        if self.revised_prompt.trim().is_empty() || self.revised_prompt.len() > MAX_PROMPT_BYTES {
            return Err(ApiError::invalid(
                "input",
                "generated-image prompt exceeds its text limit",
            ));
        }
        let arguments = Arguments {
            prompt: self.revised_prompt.into(),
        };
        arguments.validate()?;
        let result = match (self.status, self.result, &self.clumsy.artifact, &self.error) {
            ("completed", Some(encoded), Some(artifact), None) => {
                artifact.validate(self.id)?;
                validate_png_result(encoded, artifact.bytes)?;
                json!({"ok":true,"artifact":artifact})
            }
            ("failed", None, None, Some(error)) if error.code.len() <= 128 && error.message.len() <= 4096 => {
                json!({"ok":false,"error":error})
            }
            _ => {
                return Err(ApiError::invalid(
                    "input",
                    "generated-image replay requires a completed image or failed result",
                ));
            }
        };
        Ok(canonical(&self.clumsy.call_id, &arguments, result)?.map(HistoryItem::Tool))
    }
}
fn validate_png_result(encoded: &str, expected: usize) -> Result<(), ApiError> {
    if encoded.len() > output::MAX_IMAGE_BASE64_BYTES {
        return Err(ApiError::invalid(
            "input",
            "generated-image replay exceeds the PNG limit",
        ));
    }
    #[cfg(feature = "image-io")]
    {
        use base64::{
            Engine,
            engine::general_purpose::STANDARD,
        };
        let bytes = STANDARD
            .decode(encoded)
            .map_err(|_| ApiError::invalid("input", "generated-image result must be PNG base64"))?;
        // This is an output record, never numerical input. Bound and recognize
        // its PNG header without invoking the image decoder or retaining pixels.
        if bytes.len() != expected
            || bytes.len() < 24
            || &bytes[..8] != b"\x89PNG\r\n\x1a\n"
            || &bytes[12..16] != b"IHDR"
            || bytes[16..20] != 512u32.to_be_bytes()
            || bytes[20..24] != 512u32.to_be_bytes()
        {
            return Err(ApiError::invalid(
                "input",
                "generated-image result disagrees with its metadata",
            ));
        }
        Ok(())
    }
    #[cfg(not(feature = "image-io"))]
    {
        let _ = expected;
        Err(ApiError::invalid("input", "generated-image replay requires image-io"))
    }
}
fn canonical(call_id: &str, arguments: &Arguments, result: Value) -> Result<[ToolItem; 2], ApiError> {
    let call_id: Rc<str> = call_id.into();
    Ok([
        ToolItem::FunctionCall {
            id: format!("fc_{call_id}").into(),
            call_id: call_id.clone(),
            name: "image_generation".into(),
            arguments: serde_json::to_string(arguments).map_err(ApiError::internal)?.into(),
            status: CallStatus::Completed,
        },
        ToolItem::FunctionCallOutput {
            id: format!("fco_{call_id}").into(),
            call_id,
            output: result.to_string().into(),
            status: CallStatus::Completed,
        },
    ])
}

fn capacity_error() -> ApiError {
    ApiError::new(
        StatusCode::TOO_MANY_REQUESTS,
        "artifact_capacity",
        "the image artifact store is full; delete artifacts and finish outstanding downloads before generating another image",
    )
}
pub(super) struct Artifact {
    descriptor: Descriptor,
    response_id: String,
    pub session_id: Option<String>,
    call_id: String,
    created: i64,
    png: Bytes,
}
impl Artifact {
    pub fn managed_bytes(&self) -> u64 {
        self.descriptor.managed_bytes()
            + (self.response_id.capacity()
                + self.session_id.as_ref().map_or(0, String::capacity)
                + self.call_id.capacity()) as u64
    }
    pub fn value(&self) -> Value {
        let mut value = json!(self.descriptor);
        value["response_id"] = self.response_id.clone().into();
        value["session_id"] = json!(self.session_id);
        value["call_id"] = self.call_id.clone().into();
        value["created"] = self.created.into();
        value["title"] = "Generated image".into();
        value
    }
}
impl ArtifactStore {
    #[cfg(feature = "image-io")]
    fn reserve_png(&self, bytes: usize) -> Result<output::Lease, ApiError> {
        if bytes == 0 || bytes > image_generation::TOOL_PNG_LIMIT {
            return Err(ApiError::internal(
                "PNG backing exceeds its bounded artifact allocation",
            ));
        }
        self.image_budget
            .reserve_bytes(bytes as u64, MAX_IMAGE_STORE_BYTES)
            .ok_or_else(capacity_error)
    }
    pub fn check_image_capacity(&self) -> Result<(), ApiError> {
        if self.entries.len() + self.images.len() >= MAX_ARTIFACTS
            || self.image_budget.managed_bytes() + image_generation::TOOL_PNG_LIMIT as u64 > MAX_IMAGE_STORE_BYTES
        {
            return Err(capacity_error());
        }
        Ok(())
    }
    #[cfg(feature = "image-io")]
    fn publish_image(
        &mut self,
        meta: &engine::ResponseMeta,
        call_id: &str,
        image: image_generation::GeneratedImage,
    ) -> Result<Descriptor, ApiError> {
        let id = format!("artifact_{call_id}");
        if let Some(existing) = self.images.get(&id) {
            return Ok(existing.descriptor.clone());
        }
        self.check_image_capacity()?;
        let lease = self.reserve_png(image.png.capacity())?;
        let descriptor = Descriptor {
            id: id.clone(),
            media_type: "image/png".into(),
            bytes: image.png.len(),
            width: image.width,
            height: image.height,
            seed: image.seed.to_string(),
            steps: image.steps,
            content_url: format!("/api/artifacts/{id}/content"),
        };
        descriptor.validate(&id)?;
        let artifact = Artifact {
            descriptor: descriptor.clone(),
            response_id: meta.id.clone(),
            session_id: meta.session_id.clone(),
            call_id: call_id.into(),
            created: image.created,
            png: lease.into_bytes(image.png)?,
        };
        self.images.insert(id, artifact);
        self.revision += 1;
        Ok(descriptor)
    }
    pub fn image_content(&self, id: &str) -> Result<Bytes, ApiError> {
        self.images
            .get(id)
            .map(|image| image.png.clone())
            .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "artifact_not_found", "image artifact not found"))
    }
}

pub(super) fn complete(
    service: &Service,
    operation: &engine::Operation,
    call_id: &str,
    arguments: &Arguments,
    generated: Result<image_generation::GeneratedImage, ApiError>,
) -> Result<[Item; 3], ApiError> {
    #[cfg(feature = "image-io")]
    let completed = generated.and_then(|image| {
        use base64::{
            Engine,
            engine::general_purpose::STANDARD,
        };
        let encoded = STANDARD.encode(&image.png);
        if encoded.capacity() > output::MAX_IMAGE_BASE64_BYTES {
            return Err(ApiError::internal("image response exceeds its base64 reservation"));
        }
        let descriptor = service
            .artifacts
            .borrow_mut()
            .publish_image(&operation.meta, call_id, image)?;
        Ok((encoded, descriptor))
    });
    #[cfg(not(feature = "image-io"))]
    let completed: Result<(String, Descriptor), ApiError> = {
        let _ = (service, operation, generated);
        Err(ApiError::invalid("tools", "image_generation requires image-io"))
    };
    let (result, encoded, artifact, error) = match completed {
        Ok((encoded, descriptor)) => (
            json!({"ok":true,"artifact":descriptor}),
            Some(encoded),
            Some(descriptor),
            None,
        ),
        Err(error) => {
            let mut message = error.message;
            if message.len() > 4096 {
                let mut end = 4096;
                while !message.is_char_boundary(end) {
                    end -= 1;
                }
                message.truncate(end);
            }
            let error = Failure {
                code: error.code.into(),
                message,
            };
            (json!({"ok":false,"error":error}), None, None, Some(error))
        }
    };
    let [call, result] = canonical(call_id, arguments, result)?;
    let item = json!({"type":"image_generation_call","id":format!("artifact_{call_id}"),
        "status":if error.is_some() {"failed"} else {"completed"},
        "output_format":"png","size":SIZE,"revised_prompt":arguments.prompt,"result":encoded,
        "clumsy":Metadata {call_id:call_id.into(),artifact},"error":error});
    Ok([Item::Tool(call), Item::ImageResult(result), Item::Image(Rc::new(item))])
}

#[cfg(all(test, feature = "image-io"))]
mod tests {
    use super::*;
    use ::image::ImageEncoder;
    use base64::{
        Engine,
        engine::general_purpose::STANDARD,
    };

    fn png() -> Result<Vec<u8>> {
        // Incompressible RGBA exercises the size hidden by flat-color fixtures.
        let mut state = 42u64;
        let pixels = (0..512 * 512 * 4)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect::<Vec<_>>();
        let mut png = Vec::new();
        ::image::codecs::png::PngEncoder::new(&mut png).write_image(
            &pixels,
            512,
            512,
            ::image::ExtendedColorType::Rgba8,
        )?;
        Ok(png.into_boxed_slice().into_vec())
    }
    fn meta() -> engine::ResponseMeta {
        engine::ResponseMeta {
            reasoning: None,
            tools: Policy::default(),
            id: "resp_image_test".into(),
            item_id: "msg_image_test".into(),
            created_at: 0,
            model: "fixture".into(),
            instructions: None,
            max_output_tokens: 128,
            sampling: Sampling::default(),
            session_id: Some("session_image_test".into()),
        }
    }
    fn generated(png: Vec<u8>) -> image_generation::GeneratedImage {
        image_generation::GeneratedImage {
            png,
            width: 512,
            height: 512,
            seed: 42,
            steps: 40,
            created: 0,
        }
    }
    fn replay_item(png: &[u8]) -> Value {
        json!({"type":"image_generation_call","id":"artifact_call_image_test","status":"completed",
            "output_format":"png","size":"512x512","revised_prompt":"A red cube.","result":STANDARD.encode(png),
            "clumsy":{"call_id":"call_image_test","artifact":{
                "id":"artifact_call_image_test","media_type":"image/png","bytes":png.len(),
                "width":512,"height":512,"seed":"42","steps":40,"content_url":"/api/artifacts/artifact_call_image_test/content"}},
            "error":null})
    }
    #[test]
    fn generated_image_replay_drops_large_png_before_canonical_history() -> Result<()> {
        let png = png()?;
        let item = replay_item(&png);
        assert!(item["result"].as_str().unwrap().len() > BODY_LIMIT);
        let request = json!({"model":"fixture","input":[
            {"role":"user","content":"Make a red cube."}, item,
            {"role":"assistant","content":"Here is your image."},
            {"role":"user","content":"What did I ask you to create?"}]});
        let mut body = serde_json::to_vec(&request)?;
        assert!(body.len() < media::IMAGE_BODY_LIMIT);
        let spec = openai::parse_request(&mut body, &mut simd_json::Buffers::default())?;
        let history = openai::history(&spec.input, None)?;
        assert_eq!(history.len(), 5);
        assert!(history.iter().map(HistoryItem::bytes).sum::<usize>() < 2000);
        assert!(!serde_json::to_string(&history)?.contains("iVBOR"));
        validate_history(&history)?;
        // Replay is ordinary paired history and grants no tool selection.
        assert!(
            matches!(&history[1], HistoryItem::Tool(ToolItem::FunctionCall { name, .. }) if name.as_ref() == "image_generation")
        );
        assert!(
            matches!(&history[2], HistoryItem::Tool(ToolItem::FunctionCallOutput { output, .. }) if output.contains("artifact_call_image_test"))
        );
        Ok(())
    }
    #[test]
    fn generated_image_replay_rejects_inconsistent_or_unbounded_payload() -> Result<()> {
        let png = png()?;
        let item = replay_item(&png);
        for (path, value) in [
            ("status", json!("in_progress")),
            ("size", json!("1024x1024")),
            ("result", json!("not base64")),
            ("id", json!("artifact_other")),
            ("result", json!("A".repeat(output::MAX_IMAGE_BASE64_BYTES + 1))),
        ] {
            let mut invalid = item.clone();
            invalid[path] = value;
            let wire = serde_json::to_string(&invalid)?;
            let replay: Input<'_> = serde_json::from_str(&wire)?;
            assert!(replay.history().is_err(), "accepted invalid {path}");
        }
        let mut failed = item;
        failed["status"] = "failed".into();
        failed["result"] = Value::Null;
        failed["clumsy"]["artifact"] = Value::Null;
        failed["error"] = json!({"code":"memory_admission_failed","message":"no room"});
        let wire = serde_json::to_string(&failed)?;
        let replay: Input<'_> = serde_json::from_str(&wire)?;
        validate_history(&replay.history()?)?;
        Ok(())
    }
    #[test]
    fn image_artifact_deletion_keeps_download_bytes_charged_and_publication_once() -> Result<()> {
        let mut store = ArtifactStore::default();
        let png = png()?;
        let capacity = png.capacity() as u64;
        let original = png.clone();
        assert!(
            capacity <= image_generation::TOOL_PNG_LIMIT as u64,
            "PNG fixture: {} encoded bytes retained in {capacity} bytes of backing",
            original.len()
        );
        let first = store.publish_image(&meta(), "call_image_test", generated(png))?;
        let second = store.publish_image(&meta(), "call_image_test", generated(vec![0]))?;
        assert_eq!(first.id, second.id);
        assert_eq!(store.revision, 1);
        assert_eq!(store.list(None).len(), 1);
        assert_eq!(store.list(Some("session_image_test")).len(), 1);
        assert!(store.list(Some("different")).is_empty());
        let bytes = store.image_content(&first.id)?;
        assert_eq!(bytes.as_ref(), original.as_slice());
        let clone = bytes.clone();
        store.remove(&first.id)?;
        assert!(store.get(&first.id).is_err());
        assert_eq!(store.managed_bytes(), capacity);
        drop(bytes);
        assert_eq!(store.managed_bytes(), capacity);
        drop(clone);
        assert_eq!(store.managed_bytes(), 0);
        Ok(())
    }
    #[test]
    fn image_tool_cannot_select_device_size_paths_or_multiple_calls() -> Result<()> {
        for extra in ["device", "size", "steps", "seed", "path", "url"] {
            let mut arguments = json!({"prompt":"A red cube."});
            arguments[extra] = "cuda(0)".into();
            assert!(Arguments::parse(&arguments.to_string()).is_err());
        }
        let selection = || vec![Selection::ImageGeneration];
        assert!(Policy::new(selection(), None, residency::Policy::Resident, None, None).is_err());
        assert!(Policy::new(selection(), Some(2), residency::Policy::ReleaseReplay, None, None).is_err());
        let policy = Policy::new(selection(), None, residency::Policy::ReleaseReplay, None, None)?;
        assert_eq!(policy.max_calls, 1);
        assert!(policy.permits("image_generation"));
        assert!(!policy.permits("text_artifact"));
        Ok(())
    }
    #[test]
    fn direct_and_openwebui_history_keep_one_image_call_and_reject_conflicts() -> Result<()> {
        fn history(items: Vec<Value>) -> Result<Vec<HistoryItem>, ApiError> {
            let request = json!({"model":"fixture","input":items});
            let mut body = serde_json::to_vec(&request).unwrap();
            let spec = openai::parse_request(&mut body, &mut simd_json::Buffers::default())?;
            openai::history(&spec.input, None)
        }
        let image = replay_item(&png()?);
        let wire = serde_json::to_string(&image)?;
        let replay: Input<'_> = serde_json::from_str(&wire)?;
        let canonical = replay.history()?;
        let call = serde_json::to_value(&canonical[0])?;
        let HistoryItem::Tool(record) = &canonical[1] else {
            panic!("missing canonical image result")
        };
        let output = Item::ImageResult(record.clone());
        let result = json!(output);
        assert_eq!(
            result["output"],
            json!([{"type":"input_text","text":json!(record)["output"]}])
        );
        assert_eq!(json!(output.history()), json!(record));
        assert!(Item::Image(Rc::new(image.clone())).history().is_none());
        let first = json!({"role":"user","content":"Draw a cube."});
        let last = json!({"role":"user","content":"What did you generate?"});
        let direct = history(vec![
            first.clone(),
            call.clone(),
            result.clone(),
            image.clone(),
            last.clone(),
        ])?;
        assert_eq!(direct.len(), 4);
        let mut normalized_call = call.clone();
        normalized_call.as_object_mut().unwrap().remove("id");
        normalized_call.as_object_mut().unwrap().remove("status");
        let mut normalized_result = result;
        normalized_result["output"] = normalized_result["output"][0]["text"].take();
        normalized_result.as_object_mut().unwrap().remove("id");
        normalized_result.as_object_mut().unwrap().remove("status");
        let client = history(vec![
            first.clone(),
            normalized_call,
            normalized_result.clone(),
            last.clone(),
        ])?;
        assert_eq!(serde_json::to_value(&direct)?, serde_json::to_value(&client)?);
        let mut invalid_result = normalized_result.clone();
        invalid_result["output"] = json!({"ok":true}).to_string().into();
        assert!(history(vec![first.clone(), call.clone(), invalid_result, last.clone()]).is_err());
        assert!(
            history(vec![
                first.clone(),
                call.clone(),
                normalized_result.clone(),
                image.clone(),
                image.clone(),
                last.clone()
            ])
            .is_err()
        );
        assert!(history(vec![first.clone(), image.clone(), image.clone(), last.clone()]).is_err());
        let mut reformatted = call.clone();
        reformatted["arguments"] = "{ \"prompt\" : \"A red cube.\" }".into();
        assert_eq!(
            history(vec![
                first.clone(),
                reformatted,
                normalized_result.clone(),
                image.clone(),
                last.clone()
            ])?
            .len(),
            4
        );
        let mut conflict = call;
        conflict["arguments"] = json!({"prompt":"A different prompt"}).to_string().into();
        assert!(history(vec![first, conflict, normalized_result, image, last]).is_err());
        Ok(())
    }
    #[test]
    fn retained_downloads_bound_image_store_capacity() -> Result<()> {
        let store = ArtifactStore::default();
        let mut leases = Vec::new();
        for _ in 0..MAX_IMAGE_STORE_BYTES as usize / image_generation::TOOL_PNG_LIMIT {
            leases.push(store.reserve_png(image_generation::TOOL_PNG_LIMIT)?);
        }
        assert_eq!(store.image_budget.managed_bytes(), MAX_IMAGE_STORE_BYTES);
        assert_eq!(store.check_image_capacity().unwrap_err().code, "artifact_capacity");
        leases.pop();
        store.check_image_capacity()?;
        drop(leases);
        assert_eq!(store.managed_bytes(), 0);
        Ok(())
    }
    #[test]
    fn function_result_parts_accept_only_plain_input_text() -> Result<()> {
        let result = json!({"ok":false,"error":{"code":"memory_admission_failed","message":"no room"}}).to_string();
        for output in [json!(result), json!([{"type":"input_text","text":result}])] {
            let item: ToolItem =
                serde_json::from_value(json!({"type":"function_call_output","call_id":"call_test","output":output}))?;
            assert!(
                matches!(item.normalized(), ToolItem::FunctionCallOutput {id,output,status,..}
                if id.as_ref() == "fco_call_test" && output.as_ref() == result && status == CallStatus::Completed)
            );
        }
        for output in [
            json!([{"type":"output_text","text":result}]),
            json!([{"type":"input_image","image_url":"data:image/png;base64,AA=="}]),
            json!([{"type":"input_text","text":result,"extra":true}]),
        ] {
            assert!(
                serde_json::from_value::<ToolItem>(
                    json!({"type":"function_call_output","call_id":"call_test","output":output})
                )
                .is_err()
            );
        }
        for (parts, expected) in [
            (json!([]), ""),
            (
                json!([{"type":"input_text","text":"first"},{"type":"input_text","text":"second"}]),
                "first\nsecond",
            ),
        ] {
            let item: ToolItem = serde_json::from_value(json!({
                "type":"function_call_output","call_id":"call_test","output":parts}))?;
            assert!(matches!(item, ToolItem::FunctionCallOutput { output, .. } if output.as_ref() == expected));
        }
        Ok(())
    }
}

use anyhow::{
    Context,
    Result,
    anyhow,
};
use clumsy_transformer::chat::{
    ChatTokenizer,
    ContentRef,
    Message,
    Role,
    StructuredMessageRef,
    tools::ToolMessageRef,
};
use minijinja::ErrorKind;
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
};
use tokenizers::Tokenizer;

struct Directory(PathBuf);
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn tokenizer(template: &str) -> Result<(Directory, ChatTokenizer)> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let directory = Directory(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target")
            .join(format!("chat-fixture-{}-{stamp}", std::process::id())),
    );
    fs::create_dir_all(&directory.0)?;
    Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default())
        .save(directory.0.join("tokenizer.json"), false)
        .map_err(|error| anyhow!("{error}"))?;
    fs::write(directory.0.join("chat_template.jinja"), template)?;
    let tokenizer = ChatTokenizer::load(&directory.0)?;
    Ok((directory, tokenizer))
}
fn message(role: Role, content: &str) -> Message {
    Message {
        role,
        content: content.to_owned(),
    }
}

#[test]
fn hf_block_whitespace_and_loop_controls_match_prompt_bytes() -> Result<()> {
    let (_directory, tokenizer) = tokenizer(concat!(
        "start\n  {% for m in messages %}\n",
        "    {% if m.role == \"system\" %}{% continue %}{% endif %}\n",
        "    {{ m.content }}\n",
        "    {% if m.role == \"assistant\" %}{% break %}{% endif %}\n",
        "  {% endfor %}\nend\n",
    ))?;
    let messages = [
        message(Role::System, "skip"),
        message(Role::User, "one"),
        message(Role::Assistant, "two"),
        message(Role::User, "stop"),
    ];
    // Transformers 5.20.1 _compile_jinja_template, Jinja 3.1.6.
    let prompt = tokenizer.render(&messages, false, "14 November 2026".parse()?)?;
    assert_eq!(prompt.as_bytes(), b"start\n    one\n    two\nend");
    Ok(())
}

#[test]
fn chat_date_is_validated_and_formatted_by_the_template() -> Result<()> {
    use clumsy_transformer::chat::ChatDate;
    for invalid in [
        "",
        "today",
        "31 April 2024",
        "29 February 1900",
        "1 March 2026",
        "01 March 0000",
    ] {
        assert!(invalid.parse::<ChatDate>().is_err(), "{invalid}");
    }
    let (_dir, chat) = tokenizer("{{ today }}|{{ strftime_now('%a, %d %b %Y | %F | %j %%') }}")?;
    let messages = [message(Role::User, "one")];
    let date = "29 February 2000".parse()?;
    assert_eq!(
        chat.render(&messages, false, date)?,
        "29 February 2000|Tue, 29 Feb 2000 | 2000-02-29 | 060 %"
    );
    let (_dir, with_time) = tokenizer("{{ strftime_now('%H:%M') }}")?;
    assert!(with_time.render(&messages, false, date).is_err());
    Ok(())
}

#[test]
fn templates_see_tools_and_documents_as_none_unless_supplied() -> Result<()> {
    let (_directory, tokenizer) = tokenizer(
        "{% if tools is defined and tools is none and documents is defined and documents is none %}none{% endif %}|\
         {{ tools | tojson }}|{{ documents | tojson }}",
    )?;
    let date = "22 November 2026".parse()?;
    assert_eq!(
        tokenizer.render(&[message(Role::User, "hello")], false, date)?,
        "none|null|null"
    );
    let messages = [ToolMessageRef {
        message: StructuredMessageRef {
            role: Role::User,
            content: ContentRef::Text("hello"),
        },
        reasoning_content: None,
        tool_calls: vec![],
        tool_call_id: None,
    }];
    assert_eq!(
        tokenizer.render_with_tools(&messages, &[], false, date)?,
        "none|null|null"
    );
    assert_eq!(
        tokenizer.render_with_tools(&messages, &[serde_json::json!({"type": "function"})], false, date)?,
        r#"|[{"type": "function"}]|null"#
    );
    Ok(())
}

#[derive(serde::Deserialize)]
struct JsonReference {
    cases: Vec<JsonCase>,
    /// Templates that HF fails to render with the `default_nested` value.
    rejected: Box<[Box<str>]>,
}

#[derive(serde::Deserialize)]
struct JsonCase {
    name: String,
    template: String,
    /// `tools[0]` for the template; null when the template builds its own input.
    value: serde_json::Value,
    expected: String,
}

fn json_reference() -> Result<JsonReference> {
    Ok(serde_json::from_str(include_str!("fixtures/chat_json_hf.json"))?)
}

fn render_json(template: &str, value: &serde_json::Value) -> Result<String> {
    let (_directory, tokenizer) = tokenizer(template)?;
    let messages = [ToolMessageRef {
        message: StructuredMessageRef {
            role: Role::User,
            content: ContentRef::Text("JSON rendering fixture"),
        },
        reasoning_content: None,
        tool_calls: vec![],
        tool_call_id: None,
    }];
    tokenizer.render_with_tools(
        &messages,
        std::slice::from_ref(value),
        false,
        "26 November 2026".parse()?,
    )
}

#[test]
fn chat_tojson_matches_independent_hf_fixture() -> Result<()> {
    let reference = json_reference()?;
    assert!(!reference.cases.is_empty());
    for case in reference.cases {
        assert_eq!(
            render_json(&case.template, &case.value)?,
            case.expected,
            "{}",
            case.name
        );
    }
    Ok(())
}

#[test]
fn chat_tojson_rejects_what_hf_rejects() -> Result<()> {
    let reference = json_reference()?;
    let value = &reference
        .cases
        .iter()
        .find(|case| case.name == "default_nested")
        .context("missing default_nested case")?
        .value;
    assert!(!reference.rejected.is_empty());
    for template in &reference.rejected {
        let Err(error) = render_json(template, value) else {
            return Err(anyhow!("{template} rendered, but HF rejects it"));
        };
        let error = error
            .downcast_ref::<minijinja::Error>()
            .with_context(|| format!("{template} failed outside the template: {error:#}"))?;
        assert!(
            matches!(error.kind(), ErrorKind::TooManyArguments | ErrorKind::InvalidOperation),
            "{template}: {error:#}"
        );
    }
    for (arguments, kind, detail) in [
        (
            "skipkeys=true",
            ErrorKind::TooManyArguments,
            "unknown keyword argument 'skipkeys'",
        ),
        (
            "false, ensure_ascii=true",
            ErrorKind::TooManyArguments,
            "tojson got multiple values for argument 'ensure_ascii'",
        ),
    ] {
        let template = format!("{{{{ tools[0] | tojson({arguments}) }}}}");
        let Err(error) = render_json(&template, value) else {
            return Err(anyhow!("{template} rendered, but HF rejects it"));
        };
        let error = error.downcast_ref::<minijinja::Error>().context("template error")?;
        assert_eq!((error.kind(), error.detail()), (kind, Some(detail)), "{arguments}");
    }
    Ok(())
}

#[test]
fn string_affixes_produce_booleans_for_user_queries() -> Result<()> {
    let (_directory, tokenizer) = tokenizer(
        "{% if messages[0].content.startswith('hé') %}prefix{% else %}no-prefix{% endif %}|\
         {% if messages[0].content.endswith('😀') %}suffix{% else %}no-suffix{% endif %}",
    )?;
    for (content, expected) in [
        ("héllo😀", "prefix|suffix"),
        ("hello😀", "no-prefix|suffix"),
        ("héllo", "prefix|no-suffix"),
        ("", "no-prefix|no-suffix"),
    ] {
        assert_eq!(
            tokenizer.render(&[message(Role::User, content)], false, "16 November 2026".parse()?)?,
            expected
        );
    }
    Ok(())
}

#[test]
fn split_history_supports_positive_and_negative_indices_and_string_chaining() -> Result<()> {
    let (_directory, tokenizer) = tokenizer(
        "{% for message in messages %}{% if message.role == 'assistant' %}\
         {{ message.content.split('</memo>')[0].rstrip('\n').split('<memo>')[-1].lstrip('\n') }}|\
         {{ message.content.split('</memo>')[-1].lstrip('\n').replace('answer', 'reply') }}\
         {% endif %}{% endfor %}",
    )?;
    let messages = [
        message(Role::User, "First question"),
        message(Role::Assistant, "ignored prefix<memo>\nreason 😀\n</memo>\nThe answer."),
        message(Role::User, "Follow-up question"),
    ];
    assert_eq!(
        tokenizer.render(&messages, false, "16 November 2026".parse()?)?,
        "reason 😀|The reply."
    );
    Ok(())
}

#[test]
fn split_arguments_preserve_whitespace_limits_and_empty_fields() -> Result<()> {
    let (_directory, tokenizer) = tokenizer(
        "{{ messages[0].content.split()[0] }}|{{ messages[0].content.split(none, 1)[-1] }}|\
         {{ 'a::b::c'.split('::', 1)[-1] }}|{{ 'a::b::'.split('::')[-1]|length }}",
    )?;
    assert_eq!(
        tokenizer.render(
            &[message(Role::User, "  a  b  c  ")],
            false,
            "16 November 2026".parse()?
        )?,
        "a|b  c  |b::c|0"
    );
    Ok(())
}

#[test]
fn split_rejects_an_empty_separator() -> Result<()> {
    let (_directory, tokenizer) = tokenizer("{{ messages[0].content.split('') }}")?;
    let error = tokenizer
        .render(&[message(Role::User, "Hello")], false, "16 November 2026".parse()?)
        .unwrap_err();
    let error = error.downcast_ref::<minijinja::Error>().expect("template error");
    assert_eq!(error.kind(), ErrorKind::InvalidOperation);
    assert_eq!(error.detail(), Some("split separator must not be empty"));
    Ok(())
}

#[test]
fn template_exceptions_preserve_the_checkpoint_error() -> Result<()> {
    let (_directory, tokenizer) = tokenizer("{{ raise_exception('a user query is required') }}")?;
    let error = tokenizer
        .render(&[message(Role::Assistant, "Hello")], false, "16 November 2026".parse()?)
        .unwrap_err();
    let error = error.downcast_ref::<minijinja::Error>().expect("template error");
    assert_eq!(error.kind(), ErrorKind::InvalidOperation);
    assert_eq!(error.detail(), Some("a user query is required"));
    Ok(())
}

#[test]
fn checkpoint_special_tokens_render_once_without_tokenizer_bos_insertion() -> Result<()> {
    let (directory, _) = tokenizer("{{ bos_token }}{{ messages[0].content }}{{ eos_token }}")?;
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(
            [
                ("[UNK]".into(), 0),
                ("<bos>".into(), 1),
                ("hello".into(), 2),
                ("<end>".into(), 3),
            ]
            .into_iter()
            .collect(),
        )
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut raw = Tokenizer::new(model);
    raw.add_special_tokens(&[
        tokenizers::AddedToken::from("<bos>", true),
        tokenizers::AddedToken::from("<end>", true),
    ]);
    raw.with_post_processor(Some(
        tokenizers::processors::template::TemplateProcessing::builder()
            .try_single("<bos> $A")
            .unwrap()
            .special_tokens(vec![("<bos>", 1)])
            .build()
            .unwrap(),
    ));
    raw.save(directory.0.join("tokenizer.json"), false)
        .map_err(|error| anyhow!("{error}"))?;
    fs::write(
        directory.0.join("tokenizer_config.json"),
        r#"{"bos_token":{"content":"<bos>","special":true},"eos_token":"<end>","pad_token":null}"#,
    )?;
    let tokenizer = ChatTokenizer::load(&directory.0)?;
    let rendered = tokenizer.render(&[message(Role::User, "hello")], false, "15 November 2026".parse()?)?;
    assert_eq!(rendered, "<bos>hello<end>");
    let tokens = tokenizer.encode(&rendered)?;
    assert_eq!(tokens.iter().map(|token| token.get()).collect::<Vec<_>>(), [1, 2, 3]);
    assert_eq!(tokenizer.decode(&tokens)?, "hello");
    Ok(())
}

#[test]
fn mapping_get_preserves_present_values_and_uses_missing_key_defaults() -> Result<()> {
    let (_directory, tokenizer) = tokenizer(
        "{% set fields = {'empty':'', 'null':none, 'zero':0} %}\
         {{ messages[0].get('content') }}|{{ messages[0].get('missing') is none }}|\
         {{ messages[0].get('missing', 'fallback') }}|\
         {{ fields.get('empty', 'fallback') }}|{{ fields.get('null', 'fallback') is none }}|\
         {{ fields.get('zero', 42) }}",
    )?;
    assert_eq!(
        tokenizer.render(&[message(Role::User, "Hello")], false, "15 November 2026".parse()?)?,
        "Hello|true|fallback||true|0"
    );
    Ok(())
}

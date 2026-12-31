use anyhow::{
    Result,
    anyhow,
};
use clumsy_data_loader::{
    Dataset,
    record::{
        ChatExample,
        ChatMessage,
        Role,
        ToolCall,
        TrainingRecord,
    },
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::TransformerModel;
use clumsy_transformer::{
    U24,
    chat::{
        ChatTokenizer,
        Message,
    },
    training::{
        CausalLmPreparer,
        PreparationConfig,
        PreparedSequence,
        Truncation,
    },
};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};
use tokenizers::{
    AddedToken,
    Tokenizer,
};

const VOCAB: [&str; 14] = [
    "[UNK]", "<u>", "<a>", "</t>", "hello", "answer", "follow", "end", "é", "😀", "A", "B", "ab", "<tool>",
];
const TEMPLATE: &str = "{% for message in messages %}{{ '<a>' if message.role == 'assistant' else '<u>' }}{{ message.content | default('') }}{{ '</t>' }}{% endfor %}{% if add_generation_prompt %}{{ '<a>' }}{% endif %}";
fn tokenizer() -> Result<Tokenizer> {
    let vocab = VOCAB
        .into_iter()
        .enumerate()
        .map(|(index, token)| (token.to_owned(), index as u32))
        .collect();
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(vocab)
        .unk_token("[UNK]".into())
        .build()
        .map_err(|error| anyhow!("{error}"))?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::WhitespaceSplit));
    tokenizer.add_special_tokens(&["<u>", "<a>", "</t>", "<tool>"].map(|token| AddedToken::from(token, true)));
    Ok(tokenizer)
}
fn config(max_length: usize) -> PreparationConfig {
    PreparationConfig {
        max_length,
        vocab_size: VOCAB.len(),
        eos_token_id: Some(3),
        truncation: Truncation::Error,
    }
}
fn values(tokens: &[U24]) -> Vec<u32> {
    tokens.iter().map(|token| token.get()).collect()
}
fn labels(tokens: &[U24]) -> Vec<Option<u32>> {
    tokens
        .iter()
        .map(|token| (token.get() != U24::MAX).then_some(token.get()))
        .collect()
}
struct Directory(PathBuf);
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn chat_tokenizer(template: &str) -> Result<(Directory, ChatTokenizer)> {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("target")
        .join(format!(
            "training-data-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
    fs::create_dir_all(&path)?;
    let directory = Directory(path);
    tokenizer()?
        .save(directory.0.join("tokenizer.json"), false)
        .map_err(|error| anyhow!("{error}"))?;
    fs::write(directory.0.join("chat_template.jinja"), template)?;
    let tokenizer = ChatTokenizer::load(&directory.0)?;
    Ok((directory, tokenizer))
}

#[test]
fn windows_cover_each_next_token_once_without_joining_documents() -> Result<()> {
    let preparer = CausalLmPreparer::new(tokenizer()?, config(3))?;
    let windows = preparer
        .text_windows("hello answer follow end")?
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(
        windows.iter().map(|item| values(&item.input_ids)).collect::<Vec<_>>(),
        [vec![4, 5, 6], vec![6, 7, 3]]
    );
    assert_eq!(
        windows.iter().map(PreparedSequence::supervised_tokens).sum::<usize>(),
        4
    );
    assert!(windows.iter().all(|item| item.labels == item.input_ids));
    let next = preparer.text_windows("A B")?.collect::<Result<Vec<_>>>()?;
    assert_eq!(values(&next[0].input_ids), [10, 11, 3]);
    assert!(preparer.text_windows("")?.next().is_none());
    assert!(preparer.text("hello answer follow end").is_err());
    Ok(())
}

#[test]
fn labels_are_unshifted_and_only_effective_targets_count() -> Result<()> {
    let ignored = U24::new(U24::MAX);
    let ids = vec![U24::new(4), U24::new(5)];
    assert!(PreparedSequence::new(ids.clone(), vec![U24::new(4), ignored], &config(2)).is_err());
    assert!(PreparedSequence::new(vec![ignored, U24::new(5)], ids.clone(), &config(2)).is_err());
    let sample = PreparedSequence::new(ids.clone(), vec![ignored, U24::new(5)], &config(2))?;
    assert_eq!(sample.supervised_tokens(), 1);
    assert_eq!(sample.input_ids, ids);
    assert!(PreparedSequence::new(vec![U24::new(4)], vec![U24::new(4)], &config(2)).is_err());
    Ok(())
}

#[test]
fn completion_uses_full_offsets_and_rejects_a_merged_boundary() -> Result<()> {
    let preparer = CausalLmPreparer::new(tokenizer()?, config(8))?;
    let sample = preparer.prompt_completion("hello ", "é 😀")?;
    assert_eq!(values(&sample.input_ids), [4, 8, 9, 3]);
    assert_eq!(labels(&sample.labels), [None, Some(8), Some(9), Some(3)]);
    let error = preparer.prompt_completion("a", "b").unwrap_err();
    assert!(
        error.to_string().contains("crosses a supervision boundary"),
        "{error:#}"
    );
    Ok(())
}

#[test]
fn explicit_truncation_must_leave_supervised_next_token_targets() -> Result<()> {
    let mut policy = config(2);
    policy.truncation = Truncation::Right;
    let preparer = CausalLmPreparer::new(tokenizer()?, policy)?;
    assert!(preparer.prompt_completion("hello follow ", "answer end").is_err());
    policy.truncation = Truncation::Left;
    let preparer = CausalLmPreparer::new(tokenizer()?, policy)?;
    let sample = preparer.prompt_completion("hello follow ", "answer end")?;
    assert_eq!(values(&sample.input_ids), [7, 3]);
    assert_eq!(labels(&sample.labels), [Some(7), Some(3)]);
    assert_eq!(sample.supervised_tokens(), 1);
    Ok(())
}

#[test]
fn training_and_inference_admit_the_same_roles_and_use_the_supplied_date() -> Result<()> {
    let (_directory, tokenizer) = chat_tokenizer("{{ strftime_now('%Y-%m-%d') }} {{ messages[0].role }}")?;
    let date = "03 May 2024".parse()?;
    let preparer = CausalLmPreparer::from_chat(tokenizer.clone(), config(32), false, date)?;
    for roles in [
        [Role::System, Role::User],
        [Role::Developer, Role::User],
        [Role::User, Role::System],
    ] {
        let inference = roles.map(|role| Message {
            role,
            content: "hello".into(),
        });
        let example = ChatExample::new(roles.into_iter().map(|role| ChatMessage::new(role, "hello")).collect());
        let prompt = tokenizer.render(&inference, false, date);
        let training = tokenizer.render_training(&example, false, date);
        if roles[0] == Role::System {
            assert_eq!(prompt?, "2024-05-03 system");
            assert_eq!(training?, "2024-05-03 system");
        } else {
            let error = prompt.unwrap_err().to_string();
            assert_eq!(training.unwrap_err().to_string(), error);
            assert_eq!(preparer.chat(&example).unwrap_err().to_string(), error);
        }
    }
    Ok(())
}

#[test]
fn chat_supervises_assistant_suffixes_and_keeps_weight_zero_as_context() -> Result<()> {
    let (_directory, tokenizer) = chat_tokenizer(TEMPLATE)?;
    let messages = vec![
        ChatMessage::new(Role::User, "hello"),
        ChatMessage::new(Role::Assistant, "answer").with_weight(0)?,
        ChatMessage::new(Role::User, "follow"),
        ChatMessage::new(Role::Assistant, "é 😀"),
    ];
    let example = ChatExample::new(messages);
    let text = tokenizer.render_training(&example, false, "16 November 2026".parse()?)?;
    assert_eq!(text, "<u>hello</t><a>answer</t><u>follow</t><a>é 😀</t>");
    // The inference entry point retains its generation prompt.
    assert_eq!(
        tokenizer.render(
            &[Message {
                role: Role::User,
                content: "hello".into()
            }],
            false,
            "16 November 2026".parse()?
        )?,
        "<u>hello</t><a>"
    );
    let preparer = CausalLmPreparer::from_chat(tokenizer, config(32), false, "16 November 2026".parse()?)?;
    let sample = preparer.chat(&example)?;
    assert_eq!(values(&sample.input_ids), [1, 4, 3, 2, 5, 3, 1, 6, 3, 2, 8, 9, 3]);
    assert_eq!(
        labels(&sample.labels),
        [
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(8),
            Some(9),
            Some(3)
        ]
    );
    assert_eq!(sample.supervised_tokens(), 3);
    let only_ignored = ChatExample::new(vec![ChatMessage::new(Role::Assistant, "answer").with_weight(0)?]);
    assert!(preparer.chat(&only_ignored).is_err());
    Ok(())
}

#[test]
fn stripped_whitespace_and_token_index_zero_do_not_supervise_later_users() -> Result<()> {
    let template = "{% for message in messages %}{% if message.role == 'assistant' %}{{ message.content + ' ' }}{% else %}{{ '<u>' + message.content + '</t>' }}{% endif %}{% endfor %}";
    let (_directory, tokenizer) = chat_tokenizer(template)?;
    let preparer = CausalLmPreparer::from_chat(tokenizer, config(32), false, "16 November 2026".parse()?)?;
    let example = ChatExample::new(vec![
        ChatMessage::new(Role::Assistant, "A B"),
        ChatMessage::new(Role::User, "follow end"),
    ]);
    let sample = preparer.chat(&example)?;
    assert_eq!(values(&sample.input_ids), [10, 11, 1, 6, 7, 3]);
    assert_eq!(labels(&sample.labels), [Some(10), Some(11), None, None, None, None]);
    assert_eq!(sample.supervised_tokens(), 1);
    Ok(())
}

#[test]
fn history_rewriting_templates_and_unsupported_content_fail_explicitly() -> Result<()> {
    let template = "{{ messages | length }}{% for message in messages %}{{ message.content }}{% endfor %}";
    let (_directory, tokenizer) = chat_tokenizer(template)?;
    let preparer = CausalLmPreparer::from_chat(tokenizer, config(32), false, "16 November 2026".parse()?)?;
    let example = ChatExample::new(vec![
        ChatMessage::new(Role::User, "hello"),
        ChatMessage::new(Role::Assistant, "answer"),
    ]);
    assert!(
        preparer
            .chat(&example)
            .unwrap_err()
            .to_string()
            .contains("not prefix-preserving")
    );
    let record: TrainingRecord = serde_json::from_value(serde_json::json!({"messages":[
        {"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/image.png"}}]},
        {"role":"assistant","content":"answer"}
    ]}))?;
    let error = preparer.prepare(record).unwrap_err();
    assert!(error.to_string().contains("unsupported"), "{error:#}");
    Ok(())
}

#[test]
fn training_template_receives_tool_arguments_as_an_object() -> Result<()> {
    let template = "{% for message in messages %}{{ '<a>' if message.role == 'assistant' else '<u>' }}{% if message.tool_calls is defined %}{{ message.tool_calls[0].function.arguments.city }}{% else %}{{ message.content }}{% endif %}{{ '</t>' }}{% endfor %}{% if add_generation_prompt %}{{ '<a>' }}{% endif %}";
    let (_directory, tokenizer) = chat_tokenizer(template)?;
    let example = ChatExample::new(vec![
        ChatMessage::new(Role::User, "hello"),
        ChatMessage::assistant_tool_calls(vec![ToolCall::function("call-1", "weather", r#"{"city":"answer"}"#)]),
    ]);
    assert_eq!(
        tokenizer.render_training(&example, false, "16 November 2026".parse()?)?,
        "<u>hello</t><a>answer</t>"
    );
    let preparer = CausalLmPreparer::from_chat(tokenizer, config(32), false, "16 November 2026".parse()?)?;
    let sample = preparer.chat(&example)?;
    assert_eq!(labels(&sample.labels), [None, None, None, None, Some(5), Some(3)]);
    Ok(())
}

#[test]
fn generation_prompt_must_retain_user_and_weight_zero_history() -> Result<()> {
    for generation in ["", "<u>"] {
        let template = format!("{{% if add_generation_prompt %}}{generation}{{% else %}}{TEMPLATE}{{% endif %}}");
        let (_directory, tokenizer) = chat_tokenizer(&template)?;
        let preparer = CausalLmPreparer::from_chat(tokenizer, config(32), false, "16 November 2026".parse()?)?;
        for messages in [
            vec![
                ChatMessage::new(Role::User, "hello follow"),
                ChatMessage::new(Role::Assistant, "answer"),
            ],
            vec![
                ChatMessage::new(Role::User, "hello"),
                ChatMessage::new(Role::Assistant, "follow").with_weight(0)?,
                ChatMessage::new(Role::User, "A"),
                ChatMessage::new(Role::Assistant, "answer"),
            ],
        ] {
            let error = preparer
                .chat(&ChatExample::new(messages))
                .expect_err("a shortened generation prefix must not turn preceding context into assistant targets");
            assert!(format!("{error:#}").contains("prefix-preserving"), "{error:#}");
        }
    }
    Ok(())
}

#[test]
fn reusable_dataset_preparation_is_lazy_and_preserves_record_order() -> Result<()> {
    clumsy_runtime::block_on(async {
        let records = Dataset::from_iter([
            Ok(TrainingRecord::text("hello answer follow end")),
            Ok(TrainingRecord::text("")),
            Ok(TrainingRecord::prompt_completion("A ", "B")),
        ]);
        let preparer = CausalLmPreparer::new(tokenizer()?, config(3))?;
        let mut dataset = preparer.dataset(records, 2)?;
        let mut actual = Vec::new();
        while let Some(sample) = dataset.next().await {
            actual.push(values(&sample?.input_ids));
        }
        assert_eq!(actual, [vec![4, 5, 6], vec![6, 7, 3], vec![10, 11, 3]]);
        // A later split/epoch reuses the same configuration without moving its
        // tokenizer out of the caller or borrowing it across a worker boundary.
        let mut next_epoch = preparer.dataset(Dataset::from_iter([Ok(TrainingRecord::text("hello answer"))]), 1)?;
        assert_eq!(values(&next_epoch.next().await.unwrap()?.input_ids), [4, 5, 3]);
        assert!(next_epoch.next().await.is_none());
        assert!(preparer.dataset(Dataset::from_iter(std::iter::empty()), 0).is_err());
        Ok(())
    })
}

#[clumsy_compute_macros::test]
async fn prepared_labels_drive_real_smollm_gradients_and_parameter_updates() -> Result<()> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        DType,
        Device,
        Rng,
        VarBuilder,
        VarStore,
    };
    use clumsy_transformer::{
        decoder::KvFormat,
        smollm::smollm3::{
            Config,
            Model,
        },
    };
    let device = Device::from_env()?;
    let store = VarStore::for_training()?;
    let variables = VarBuilder::from_store(store.clone(), DType::BF16, device.clone()).with_rng(Rng::new(42));
    let mut model_config = Config::from_json(serde_json::from_str(include_str!("fixtures/smollm3/config.json"))?)?;
    model_config.decoder.num_hidden_layers = 1;
    model_config.decoder.no_rope_layers = Some(Box::new([1]));
    model_config.decoder.layer_types = Some(Box::new(["full_attention".into()]));
    let model = Model::from_variables(model_config, variables)
        .await?
        .with_kv_format(KvFormat::Bf16);
    let parameters = store.parameters();
    let mut optimizer = AdamW::new(
        parameters.clone(),
        AdamWConfig {
            learning_rate: 0.01,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    let preparer = CausalLmPreparer::new(tokenizer()?, config(8))?;
    let sample = preparer.prompt_completion("hello ", "answer end")?;
    let before = to_le_bytes(&store.get("model.embed_tokens.weight")?).await?;
    let loss = model.sft_loss(&sample.input_ids, &sample.labels).await?;
    assert!(loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0].is_finite());
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    drop(loss);
    let mut nonzero = false;
    for parameter in &parameters {
        let gradient = gradients
            .get(parameter.variable().tensor())?
            .expect("all model parameters have gradients");
        let gradient = gradient.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
        for &value in gradient.as_slice::<f32>()?.iter() {
            assert!(value.is_finite());
            nonzero |= value != 0.;
        }
    }
    assert!(nonzero);
    assert_eq!(optimizer.step(&gradients).await?, parameters.len());
    assert_eq!(optimizer.step_count()?, 1);
    assert_ne!(to_le_bytes(&store.get("model.embed_tokens.weight")?).await?, before);
    Ok(())
}

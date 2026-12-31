//! Greedy chat with any registered generation model, using one BF16 lane.
//! CLUMSY_DEVICE selects CPU or a compiled backend; the checkpoint owns chat and EOS.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::Device;
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::{
    AutoTransformerModel,
    ModelLoadOptions,
    chat::{
        ChatTokenizer,
        Message,
        Role,
    },
    decoder::{
        DecoderConfig,
        FinishReason,
        KvFormat,
    },
};
use std::num::NonZeroUsize;

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = args
        .next()
        .context("usage: auto_decode <model-directory> <prompt> <DD Month YYYY> [max-new-tokens=32]")?;
    let prompt = args.next().context("missing prompt")?;
    let today = args
        .next()
        .context("missing caller-supplied date (DD Month YYYY)")?
        .parse()?;
    let max_new_tokens: u32 = args.next().map(|arg| arg.parse()).transpose()?.unwrap_or(32);
    ensure!(
        args.next().is_none() && max_new_tokens > 0,
        "expected a positive token limit and no extra arguments"
    );
    let tokenizer = ChatTokenizer::load(&directory)?;
    let text = tokenizer.render(
        &[Message {
            role: Role::User,
            content: prompt,
        }],
        false,
        today,
    )?;
    let tokens = tokenizer.encode(&text)?;
    let context = tokens
        .len()
        .checked_add(max_new_tokens as usize)
        .context("context size overflow")?;
    let device = Device::from_env()?;
    eprintln!("loading on {device:?}; prompt_tokens={}", tokens.len());
    let model = AutoTransformerModel::load_with_options(
        &directory,
        device,
        ModelLoadOptions {
            lanes: Some(DecoderConfig {
                lane_count: 1,
                max_seq_len: u32::try_from(context)?,
                ..Default::default()
            }),
            kv_format: Some(KvFormat::Bf16),
            ..Default::default()
        },
    )
    .await?;
    // The generator reuses these lanes and applies the checkpoint's EOS policy.
    let mut generator = model.into_generator(NonZeroUsize::new(32).unwrap())?;
    generator.submit(Submission::new(tokens, max_new_tokens))?;
    let mut generated = Vec::new();
    let mut finish = None;
    while !generator.is_idle() {
        for event in generator.step().await?.tokens {
            finish = event.finish;
            if event.finish != Some(FinishReason::Eos) {
                generated.push(event.token);
            }
        }
    }
    println!("{}", tokenizer.decode(&generated)?);
    eprintln!("generated_tokens={} finish={finish:?}", generated.len());
    Ok(())
}

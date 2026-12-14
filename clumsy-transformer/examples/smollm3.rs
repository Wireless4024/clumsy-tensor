//! Greedy, batch-one BF16 generation. CLUMSY_DEVICE selects CPU or a compiled backend.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    Device,
    U24,
};
use clumsy_transformer::{
    chat::{
        ChatTokenizer,
        Message,
        Role,
    },
    smollm::smollm3::Model,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = args
        .next()
        .context("usage: smollm3 <model-directory> <prompt> <DD Month YYYY> [max-new-tokens]")?;
    let prompt = args.next().context("missing prompt")?;
    let today = args
        .next()
        .context("missing caller-supplied date (DD Month YYYY)")?
        .parse()?;
    let max_new_tokens: usize = args.next().map(|arg| arg.parse()).transpose()?.unwrap_or(32);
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
    let device = Device::from_env()?;
    eprintln!("loading BF16 SmolLM3 on {device:?}; prompt_tokens={}", tokens.len());
    let model = Model::load(&directory, device).await?;
    let context = tokens
        .len()
        .checked_add(max_new_tokens)
        .context("context size overflow")?;
    let mut session = model.session(context)?;
    let mut logits = session.forward(&tokens).await?;
    let mut generated = Vec::new();
    for index in 0..max_new_tokens {
        let cpu = logits.to_device(&Device::Cpu).await?;
        let values = cpu.as_slice::<clumsy_nn::BF16>()?;
        ensure!(values.iter().all(|value| value.is_finite()), "non-finite output logits");
        let next = values
            .iter()
            .enumerate()
            .fold(0, |best, (id, value)| if *value > values[best] { id } else { best }) as u32;
        if next == model.config().decoder.eos_token_id {
            break;
        }
        let next = U24::checked(next).context("generated token exceeds U24 capacity")?;
        generated.push(next);
        if index + 1 < max_new_tokens {
            logits = session.forward(&[next]).await?;
        }
    }
    println!("{}", tokenizer.decode(&generated)?);
    eprintln!("generated_tokens={}", generated.len());
    Ok(())
}

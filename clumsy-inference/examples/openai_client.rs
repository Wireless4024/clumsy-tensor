//! Typed, unmodified async-openai requests against a configured local server.
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use async_openai::{
    Client,
    config::OpenAIConfig,
    traits::RequestOptionsBuilder,
    types::{
        audio as a,
        chat as c,
        images as i,
        responses as r,
    },
};
use base64::{
    Engine,
    engine::general_purpose::STANDARD,
};
use clap::{
    Parser,
    Subcommand,
    ValueEnum,
};
use futures_util::StreamExt;
use std::{
    fs,
    io::{
        self,
        Write,
    },
    path::PathBuf,
};

#[derive(Parser)]
#[command(about = "Use stock async-openai with exact local model aliases")]
struct Args {
    #[arg(long, default_value = "http://127.0.0.1:8000/v1")]
    base_url: String,
    /// Endpoint-specific X-Clumsy-Options JSON for text, images or speech.
    #[arg(long, default_value = "{}")]
    options: String,
    #[command(subcommand)]
    command: Operation,
}

#[derive(Subcommand)]
enum Operation {
    Models,
    Responses {
        #[arg(long)]
        model: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        #[arg(long)]
        stream: bool,
        /// One PNG or JPEG for a vision-capable model.
        #[arg(long)]
        image: Option<PathBuf>,
    },
    Chat {
        #[arg(long)]
        model: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        #[arg(long)]
        stream: bool,
    },
    Compact {
        #[arg(long)]
        model: String,
        #[arg(long)]
        user: String,
        #[arg(long)]
        assistant: String,
    },
    Image {
        #[arg(long)]
        model: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value = "512x512")]
        size: String,
        /// Repeat for multiple references; omitted selects generation.
        #[arg(long)]
        reference: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
    },
    Transcribe {
        #[arg(long)]
        model: String,
        #[arg(long)]
        file: PathBuf,
        /// Request the plain text response instead of JSON with duration usage.
        #[arg(long)]
        text: bool,
    },
    Speech {
        #[arg(long)]
        model: String,
        #[arg(long)]
        voice: String,
        #[arg(long)]
        input: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value_t = AudioFormat::Wav)]
        format: AudioFormat,
        /// Consume standard PCM SSE and write each decoded audio chunk immediately.
        #[arg(long)]
        stream: bool,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum AudioFormat {
    Wav,
    Pcm,
}

fn main() -> Result<()> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(run(Args::parse()))
}

async fn run(args: Args) -> Result<()> {
    let client = Client::with_config(
        OpenAIConfig::new()
            .with_api_base(args.base_url.trim_end_matches('/'))
            .with_api_key(std::env::var("CLUMSY_INFERENCE_API_KEY").unwrap_or_else(|_| "local".into())),
    );
    match args.command {
        Operation::Models => println!("{}", serde_json::to_string_pretty(&client.models().list().await?)?),
        Operation::Responses {
            model,
            prompt,
            max_tokens,
            stream,
            image,
        } => {
            let input = if let Some(path) = image {
                let bytes = fs::read(&path)?;
                let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                    "image/png"
                } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
                    "image/jpeg"
                } else {
                    bail!("--image requires PNG or JPEG");
                };
                let image = r::InputImageArgs::default()
                    .image_url(format!("data:{mime};base64,{}", STANDARD.encode(bytes)))
                    .build()?;
                let message = r::EasyInputMessageArgs::default()
                    .role(r::Role::User)
                    .content(r::EasyInputContent::ContentList(vec![prompt.into(), image.into()]))
                    .build()?;
                r::InputParam::from([message])
            } else {
                prompt.into()
            };
            let request = r::CreateResponseArgs::default()
                .model(model)
                .input(input)
                .max_output_tokens(max_tokens)
                .store(false)
                .stream(stream)
                .build()?;
            let responses = client.responses().header("x-clumsy-options", &args.options)?;
            if stream {
                let mut events = responses.create_stream(request).await?;
                let mut terminal = false;
                while let Some(event) = events.next().await {
                    match event? {
                        r::ResponseStreamEvent::ResponseOutputTextDelta(delta) => print_delta(&delta.delta)?,
                        r::ResponseStreamEvent::ResponseCompleted(done) => {
                            terminal = true;
                            eprintln!("\nusage: {:?}", done.response.usage);
                        }
                        r::ResponseStreamEvent::ResponseIncomplete(done) => {
                            terminal = true;
                            eprintln!("\nincomplete: {:?}", done.response.incomplete_details);
                        }
                        r::ResponseStreamEvent::ResponseFailed(failed) => {
                            bail!("generation failed: {:?}", failed.response.error)
                        }
                        r::ResponseStreamEvent::ResponseError(error) => bail!("stream failed: {error:?}"),
                        _ => {}
                    }
                }
                ensure!(terminal, "response ended before its terminal event");
                println!();
            } else {
                println!("{}", serde_json::to_string_pretty(&responses.create(request).await?)?);
            }
        }
        Operation::Chat {
            model,
            prompt,
            max_tokens,
            stream,
        } => {
            let mut request = c::CreateChatCompletionRequestArgs::default()
                .model(model)
                .messages([c::ChatCompletionRequestUserMessage::from(prompt).into()])
                .max_completion_tokens(max_tokens)
                .store(false)
                .stream(stream)
                .build()?;
            let chat = client.chat().header("x-clumsy-options", &args.options)?;
            if stream {
                request.stream_options = Some(c::ChatCompletionStreamOptions {
                    include_usage: Some(true),
                    ..Default::default()
                });
                let mut events = chat.create_stream(request).await?;
                let mut finished = false;
                while let Some(event) = events.next().await {
                    let event = event?;
                    for choice in event.choices {
                        if let Some(text) = choice.delta.content {
                            print_delta(&text)?;
                        }
                        if let Some(reason) = choice.finish_reason {
                            finished = true;
                            eprintln!("\nfinish: {reason:?}");
                        }
                    }
                    if let Some(usage) = event.usage {
                        eprintln!("usage: {usage:?}");
                    }
                }
                ensure!(finished, "chat ended before its finish reason");
                println!();
            } else {
                println!("{}", serde_json::to_string_pretty(&chat.create(request).await?)?);
            }
        }
        Operation::Compact { model, user, assistant } => {
            // Keep the next user turn locally. This compact request contains a
            // completed exchange, so every returned message is assistant output.
            let history = [
                r::EasyInputMessageArgs::default()
                    .role(r::Role::User)
                    .content(user)
                    .build()?,
                r::EasyInputMessageArgs::default()
                    .role(r::Role::Assistant)
                    .content(assistant)
                    .build()?,
            ];
            let request = r::CompactResponseRequestArgs::default()
                .model(model)
                .input(history)
                .build()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&client.responses().compact(request).await?)?
            );
        }
        Operation::Image {
            model,
            prompt,
            size,
            reference,
            output,
        } => {
            let images = client.images().header("x-clumsy-options", &args.options)?;
            let image = if reference.is_empty() {
                images
                    .generate(
                        i::CreateImageRequestArgs::default()
                            .model(i::ImageModel::Other(model))
                            .prompt(prompt)
                            .size(i::ImageSize::Other(size))
                            .n(1u8)
                            .response_format(i::ImageResponseFormat::B64Json)
                            .output_format(i::ImageOutputFormat::Png)
                            .build()?,
                    )
                    .await?
            } else {
                images
                    .edit(
                        i::CreateImageEditRequestArgs::default()
                            .model(i::ImageModel::Other(model))
                            .prompt(prompt)
                            .image(reference)
                            .size(i::ImageSize::Other(size))
                            .n(1u8)
                            .response_format(i::ImageResponseFormat::B64Json)
                            .output_format(i::ImageOutputFormat::Png)
                            .build()?,
                    )
                    .await?
            };
            let first = image.data.first().context("server returned no image")?;
            let i::Image::B64Json { b64_json, .. } = first.as_ref() else {
                bail!("expected a base64 PNG");
            };
            fs::write(&output, STANDARD.decode(b64_json.as_bytes())?)?;
            eprintln!("saved {}", output.display());
        }
        Operation::Transcribe { model, file, text } => {
            let request = a::CreateTranscriptionRequestArgs::default()
                .model(model)
                .file(file)
                .response_format(if text {
                    a::AudioResponseFormat::Text
                } else {
                    a::AudioResponseFormat::Json
                })
                .build()?;
            if text {
                let bytes = client.audio().transcription().create_raw(request).await?;
                println!("{}", std::str::from_utf8(&bytes)?);
            } else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&client.audio().transcription().create(request).await?)?
                );
            }
        }
        Operation::Speech {
            model,
            voice,
            input,
            output,
            format,
            stream,
        } => {
            ensure!(
                !stream || matches!(format, AudioFormat::Pcm),
                "--stream requires --format pcm"
            );
            let request = a::CreateSpeechRequestArgs::default()
                .model(a::SpeechModel::Other(model))
                .voice(a::Voice::Other(voice))
                .input(input)
                .response_format(match format {
                    AudioFormat::Wav => a::SpeechResponseFormat::Wav,
                    AudioFormat::Pcm => a::SpeechResponseFormat::Pcm,
                })
                .stream_format(if stream {
                    a::StreamFormat::SSE
                } else {
                    a::StreamFormat::Audio
                })
                .build()?;
            let audio = client.audio();
            let speech = audio.speech().header("x-clumsy-options", &args.options)?;
            if stream {
                let mut events = speech.create_stream(request).await?;
                let mut file = fs::File::create(&output)?;
                let mut done = false;
                while let Some(event) = events.next().await {
                    match event? {
                        a::CreateSpeechResponseStreamEvent::SpeechAudioDelta(delta) => {
                            ensure!(!done, "audio arrived after speech completion");
                            file.write_all(&STANDARD.decode(delta.audio.as_bytes())?)?;
                        }
                        a::CreateSpeechResponseStreamEvent::SpeechAudioDone(event) => {
                            ensure!(!done, "duplicate speech completion");
                            done = true;
                            eprintln!("usage: {:?}", event.usage);
                        }
                    }
                }
                // The SDK accepts clean EOF; the application must require done.
                ensure!(done, "speech ended before speech.audio.done; output is incomplete");
                file.flush()?;
            } else {
                fs::write(&output, speech.create(request).await?.bytes)?;
            }
            eprintln!("saved {}", output.display());
        }
    }
    Ok(())
}

fn print_delta(text: &str) -> Result<()> {
    print!("{text}");
    io::stdout().flush()?;
    Ok(())
}

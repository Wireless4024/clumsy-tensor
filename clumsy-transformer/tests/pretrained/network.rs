use super::*;
use clumsy_tensor::bytes::from_le_bytes;
use clumsy_transformer::HubRuntime;
use futures_util::future::{
    Either,
    select,
};
use std::{
    cell::Cell,
    collections::BTreeMap,
    future::Future,
    io::{
        Read,
        Write,
    },
    net::{
        SocketAddr,
        TcpListener,
        TcpStream,
    },
    rc::Rc,
    sync::{
        Arc,
        Condvar,
        Mutex,
        atomic::{
            AtomicBool,
            AtomicU8,
            Ordering,
        },
    },
    thread::JoinHandle,
    time::Duration,
};
use tokio::sync::oneshot;

const COMMIT: &str = "cccccccccccccccccccccccccccccccccccccccc";
#[path = "network/preparation.rs"]
mod preparation;
type Requests = Arc<Mutex<Vec<(String, String)>>>;

struct MockHub {
    address: SocketAddr,
    requests: Requests,
    mode: Arc<AtomicU8>,
    stop: Arc<AtomicBool>,
    release: Arc<(Mutex<bool>, Condvar)>,
    stalled: Option<oneshot::Receiver<()>>,
    thread: Option<JoinHandle<()>>,
}
impl MockHub {
    fn new() -> Result<Self> {
        let tokenizer = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"t1":1},"unk_token":"[UNK]"}});
        Self::with_files(BTreeMap::from([
            (
                "config.json".to_owned(),
                fs::read(fixture("smollm3").join("config.json"))?,
            ),
            (
                "model.safetensors".to_owned(),
                fs::read(fixture("smollm3").join("model.safetensors"))?,
            ),
            ("tokenizer.json".to_owned(), serde_json::to_vec(&tokenizer)?),
            ("chat_template.jinja".to_owned(), b"{{ messages[0].content }}".to_vec()),
        ]))
    }
    fn with_files(files: BTreeMap<String, Vec<u8>>) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let files = Arc::new(files);
        let requests = Requests::default();
        let mode = Arc::new(AtomicU8::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let (notice, stalled) = oneshot::channel();
        let notice = Arc::new(Mutex::new(Some(notice)));
        let thread = {
            let requests = requests.clone();
            let mode = mode.clone();
            let stop = stop.clone();
            let release = release.clone();
            std::thread::spawn(move || {
                let mut handlers = Vec::new();
                for connection in listener.incoming() {
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(connection) = connection else {
                        break;
                    };
                    let files = files.clone();
                    let requests = requests.clone();
                    let mode = mode.clone();
                    let release = release.clone();
                    let notice = notice.clone();
                    handlers.push(std::thread::spawn(move || {
                        let _ = serve(connection, &files, &requests, &mode, &release, &notice);
                    }));
                }
                for handler in handlers {
                    handler.join().unwrap();
                }
            })
        };
        Ok(Self {
            address,
            requests,
            mode,
            stop,
            release,
            stalled: Some(stalled),
            thread: Some(thread),
        })
    }
    fn options(&self, root: &Path) -> PretrainedOptions {
        PretrainedOptions {
            endpoint: Some(format!("http://{}", self.address)),
            cache_dir: Some(root.to_owned()),
            subfolder: Some("nested/text".into()),
            ..Default::default()
        }
    }
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn split_gguf_download_pins_siblings_then_works_offline() -> Result<()> {
    use super::split_gguf::{
        FIRST,
        SECOND,
        shard,
    };
    use clumsy_transformer::pretrained::GgufSplit;
    let hub = MockHub::with_files(BTreeMap::from([
        (FIRST.to_owned(), shard(0, "a")),
        (SECOND.to_owned(), shard(1, "b")),
    ]))?;
    let dir = Directory::new()?;
    let mut options = hub.options(&dir.0);
    options.subfolder = None;
    hub.mode.store(3, Ordering::SeqCst); // Advance main immediately after resolving the selected part.
    let id = format!("clumsy-test/gguf/nested/{SECOND}");
    let select = || GgufSplit::select(&id).unwrap();
    let set = select().acquire(options.clone()).await?;
    assert_eq!(set.resolved_revision.as_deref(), Some(COMMIT));
    assert_eq!(set.tensors, 2);
    assert_eq!(set.files.len(), 2);
    for ((path, name), bytes) in set
        .files
        .iter()
        .zip([FIRST, SECOND])
        .zip([shard(0, "a"), shard(1, "b")])
    {
        assert!(path.ends_with(format!("snapshots/{COMMIT}/nested/{name}")));
        assert_eq!(fs::read(path)?, bytes);
    }
    let requests = hub.requests.lock().unwrap().clone();
    assert!(
        requests
            .iter()
            .any(|(method, p)| method == "HEAD" && p.ends_with(&format!("main/nested/{SECOND}")))
    );
    assert_eq!(hub.mode.load(Ordering::SeqCst), 4);
    assert!(requests.iter().all(|(method, p)| {
        (method == "HEAD" && p.ends_with(&format!("main/nested/{SECOND}")))
            || [FIRST, SECOND]
                .iter()
                .any(|name| p.ends_with(&format!("{COMMIT}/nested/{name}")))
    }));
    options.local_files_only = true;
    assert_eq!(select().acquire(options.clone()).await?.files, set.files);
    fs::remove_file(&set.files[0])?;
    assert!(format!("{:#}", select().acquire(options).await.unwrap_err()).contains(FIRST));
    assert_eq!(*hub.requests.lock().unwrap(), requests);
    Ok(())
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn split_selection_keeps_local_paths_local_and_urls_remote() -> Result<()> {
    use super::split_gguf::{
        FIRST,
        SECOND,
        shard,
    };
    use clumsy_transformer::pretrained::GgufSplit;
    let hub = MockHub::with_files(BTreeMap::from([
        (FIRST.to_owned(), shard(0, "a")),
        (SECOND.to_owned(), shard(1, "b")),
    ]))?;
    let cache = Directory::new()?;
    let local = Directory(PathBuf::from("target").join(cache.0.file_name().unwrap()));
    fs::create_dir_all(local.0.join("nested"))?;
    let identifier = local.0.to_str().unwrap();
    let selected = format!("{identifier}/nested/{SECOND}");
    let mut options = hub.options(&cache.0);
    options.subfolder = None;
    for missing in [SECOND.to_owned(), format!("weights/{SECOND}")] {
        let error = PretrainedSource::resolve(&missing, options.clone())
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains(&missing), "{error:#}");
        assert!(
            GgufSplit::select(&missing)
                .unwrap()
                .acquire(options.clone())
                .await
                .is_err()
        );
    }
    assert!(hub.requests.lock().unwrap().is_empty());
    // A matching Hub set is available both online and in the offline cache.
    GgufSplit::select(&selected).unwrap().acquire(options.clone()).await?;
    let requests = hub.requests.lock().unwrap().clone();
    options.subfolder = Some(format!("nested/{SECOND}").into());
    for offline in [false, true] {
        options.local_files_only = offline;
        let error = PretrainedSource::resolve(identifier, options.clone())
            .await
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains(SECOND), "{error:#}");
        assert_eq!(
            *hub.requests.lock().unwrap(),
            requests,
            "local lookup must not contact the Hub"
        );
    }
    // A normalized URL names an existing but invalid local file. Both forms
    // of acquisition must still use the pinned Hub set, even offline.
    fs::write(&selected, b"not a GGUF")?;
    let url = format!("https://hf.co/{identifier}/resolve/main/nested/{SECOND}");
    options.subfolder = None;
    let set = GgufSplit::select(&url).unwrap().acquire(options.clone()).await?;
    assert_eq!(set.resolved_revision.as_deref(), Some(COMMIT));
    let copied = clumsy_transformer::pretrained::Source::parse(&format!("{url}?download=true"), options.clone())?;
    assert_eq!(copied.acquire_split().await?.files, set.files);
    let error = PretrainedSource::resolve(url, options).await.err().unwrap();
    assert!(
        format!("{error:#}").contains("unsupported GGUF architecture: qwen2"),
        "{error:#}"
    );
    assert_eq!(*hub.requests.lock().unwrap(), requests);
    Ok(())
}

impl Drop for MockHub {
    fn drop(&mut self) {
        *self.release.0.lock().unwrap() = true;
        self.release.1.notify_all();
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.address);
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}
/// A Hub adapter takes its configuration from the requested revision and its factors from
/// the commit that supplied it. Afterwards the cache alone resolves it.
#[clumsy_compute_macros::test]
async fn hub_adapter_pins_one_revision_then_works_offline() -> Result<()> {
    use clumsy_transformer::AdapterSource;
    const MODULE: &str = "model.layers.0.self_attn.v_proj";
    let factor = async |shape: [usize; 2]| -> Result<clumsy_nn::Tensor> {
        let bytes = (0..shape[0] * shape[1])
            .flat_map(|index| ((index % 5) as f32 / 16.).to_le_bytes())
            .collect::<Vec<_>>();
        from_le_bytes(&bytes, DType::F32, &shape, &Device::Cpu).await
    };
    let tensors = peft::factors(MODULE, &factor([4, 32]).await?, &factor([16, 4]).await?, DType::F32).await?;
    let config = serde_json::to_vec(&peft::config(4, 8., serde_json::json!({})))?;
    let hub = MockHub::with_files(BTreeMap::from([
        ("adapter_config.json".to_owned(), config.clone()),
        ("adapter_model.safetensors".to_owned(), peft::weights(&tensors).await?),
    ]))?;
    let dir = Directory::new()?;
    let options = hub.options(&dir.0);
    // A repository with a subfolder, and the same adapter named by its factor file.
    let progress = clumsy_transformer::progress::LoadProgress::default();
    for (identifier, subfolder) in [
        ("clumsy-test/adapter", options.subfolder.clone()),
        ("clumsy-test/adapter/nested/text/adapter_model.safetensors", None),
    ] {
        let adapter = AdapterSource::resolve(
            identifier,
            PretrainedOptions {
                subfolder,
                progress: Some(progress.clone()),
                ..options.clone()
            },
        )
        .await?;
        assert_eq!(adapter.resolved_revision(), Some(COMMIT));
        assert_eq!(adapter.file().modules(), [Box::<str>::from(MODULE)]);
        assert_eq!((adapter.file().rank(), adapter.file().alpha()), (4, 8.));
    }
    // A handle shared with a model load reports the adapter's files and keeps
    // the revision for the model to name.
    let status = progress.snapshot();
    assert!(
        status
            .assets
            .iter()
            .any(|asset| asset.name.ends_with("adapter_model.safetensors")),
        "{status:?}"
    );
    assert_eq!(status.revision, None);
    let requests = hub.requests.lock().unwrap().clone();
    assert!(
        requests
            .iter()
            .any(|(method, p)| method == "HEAD" && p.ends_with("main/nested/text/adapter_config.json"))
    );
    let factors: Vec<_> = requests
        .iter()
        .filter(|(_, p)| p.ends_with("adapter_model.safetensors"))
        .collect();
    assert!(!factors.is_empty());
    assert!(
        factors
            .iter()
            .all(|(_, p)| p.ends_with(&format!("{COMMIT}/nested/text/adapter_model.safetensors")))
    );
    let offline = PretrainedOptions {
        local_files_only: true,
        ..options.clone()
    };
    for (identifier, subfolder) in [
        ("clumsy-test/adapter", offline.subfolder.clone()),
        ("clumsy-test/adapter/nested/text/adapter_model.safetensors", None),
        ("https://hf.co/clumsy-test/adapter/tree/main/nested/text", None),
        (
            "https://hf.co/clumsy-test/adapter/blob/main/nested/text/adapter_model.safetensors",
            None,
        ),
    ] {
        let adapter = AdapterSource::resolve(
            identifier,
            PretrainedOptions {
                subfolder,
                ..offline.clone()
            },
        )
        .await?;
        assert_eq!(adapter.resolved_revision(), Some(COMMIT));
    }
    assert_eq!(*hub.requests.lock().unwrap(), requests);

    // A repository that holds only a pickled adapter has no factors to read.
    let pickled = MockHub::with_files(BTreeMap::from([
        ("adapter_config.json".to_owned(), config),
        ("adapter_model.bin".to_owned(), b"pickle".to_vec()),
    ]))?;
    let dir = Directory::new()?;
    let options = pickled.options(&dir.0);
    let error = AdapterSource::resolve("clumsy-test/pickled", options.clone())
        .await
        .expect_err("no safetensors factors");
    assert!(
        format!("{error:#}").contains("factors are read from safetensors, not adapter_model.bin"),
        "{error:#}"
    );
    // The configuration is cached now. Offline, the factor file is merely not
    // in the cache, which says nothing about what the repository holds.
    let error = AdapterSource::resolve(
        "clumsy-test/pickled",
        PretrainedOptions {
            local_files_only: true,
            ..options
        },
    )
    .await
    .expect_err("factors are not cached");
    let error = format!("{error:#}");
    assert!(
        error.contains("fetch nested/text/adapter_model.safetensors of adapter clumsy-test/pickled")
            && !error.contains("adapter_model.bin"),
        "{error}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn component_adapter_pins_the_weights_without_a_peft_config() -> Result<()> {
    use clumsy_transformer::qwen::image2_1::dit::LoraAdapter;
    let factor = from_le_bytes(&1f32.to_le_bytes(), DType::F32, &[1, 1], &Device::Cpu).await?;
    let bytes = peft::weights(&[
        ("transformer.proj.lora_A.weight".into(), factor.clone()),
        ("transformer.proj.lora_B.weight".into(), factor),
    ])
    .await?;
    let hub = MockHub::with_files(BTreeMap::from([(LoraAdapter::DIRECTORY_WEIGHTS.to_owned(), bytes)]))?;
    let dir = Directory::new()?;
    let mut options = hub.options(&dir.0);
    let adapter = LoraAdapter::resolve("clumsy-test/image", options.clone()).await?;
    assert_eq!(adapter.source().resolved_revision(), Some(COMMIT));
    assert_eq!(adapter.source().file().modules(), [Box::<str>::from("proj")]);
    options.local_files_only = true;
    options.subfolder = None;
    let file = format!("clumsy-test/image/nested/text/{}", LoraAdapter::DIRECTORY_WEIGHTS);
    let cached = LoraAdapter::resolve(&file, options.clone()).await?;
    assert_eq!(cached.source().resolved_revision(), Some(COMMIT));
    for invalid in [
        "https://hf.co/clumsy-test/image/tree/main/nested/text",
        "clumsy-test/image/model.bin",
    ] {
        assert!(LoraAdapter::resolve(invalid, options.clone()).await.is_err());
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn short_hub_body_is_not_published_and_retry_downloads_again() -> Result<()> {
    let bytes = b"complete model asset".to_vec();
    let hub = MockHub::with_files(BTreeMap::from([("asset.bin".to_owned(), bytes.clone())]))?;
    let dir = Directory::new()?;
    let mut options = hub.options(&dir.0);
    options.subfolder = None;
    hub.mode.store(5, Ordering::SeqCst);
    let first =
        clumsy_transformer::pretrained::HubFiles::resolve("clumsy-test/short-body", options.clone(), "asset.bin").await;
    assert!(
        first.is_err(),
        "a clean shorter GET must not publish a complete cached blob"
    );
    let error = format!("{:#}", first.err().unwrap());
    assert!(error.contains("size mismatch"), "{error}");
    let blob = dir
        .0
        .join("models--clumsy-test--short-body/blobs")
        .join(format!("{COMMIT}-asset.bin"));
    assert!(!blob.exists(), "incomplete bytes must not become a reusable blob");
    hub.mode.store(0, Ordering::SeqCst);
    let (_, path) =
        clumsy_transformer::pretrained::HubFiles::resolve("clumsy-test/short-body", options, "asset.bin").await?;
    assert_eq!(fs::read(path)?, bytes);
    assert_eq!(
        hub.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(method, _)| method == "GET")
            .count(),
        2
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn unknown_or_redirect_body_size_does_not_reject_a_complete_asset() -> Result<()> {
    for (mode, bytes) in [
        (6, b"complete asset".to_vec()),
        (7, b"complete asset".to_vec()),
        (0, Vec::new()),
    ] {
        let hub = MockHub::with_files(BTreeMap::from([("asset.bin".to_owned(), bytes.clone())]))?;
        let dir = Directory::new()?;
        let mut options = hub.options(&dir.0);
        options.subfolder = None;
        hub.mode.store(mode, Ordering::SeqCst);
        let (_, path) =
            clumsy_transformer::pretrained::HubFiles::resolve("clumsy-test/unknown-size", options, "asset.bin").await?;
        assert_eq!(fs::read(path)?, bytes);
    }
    Ok(())
}

#[test]
fn failed_hub_get_is_not_cached_even_when_the_size_matches() -> Result<()> {
    use clumsy_transformer::pretrained::HubFiles;
    let hub = MockHub::with_files(BTreeMap::from([("asset.bin".to_owned(), b"denied".to_vec())]))?;
    let dir = Directory::new()?;
    let mut options = hub.options(&dir.0);
    options.subfolder = None;
    options.hub_runtime = HubRuntime::CurrentTokio;
    hub.mode.store(8, Ordering::SeqCst);
    current_tokio(async {
        let result = HubFiles::resolve("clumsy-test/auth", options.clone(), "asset.bin").await;
        let error = result.err().expect("a successful HEAD does not authorize the GET");
        assert!(matches!(
            error.downcast_ref::<hf_hub::HFError>(),
            Some(hf_hub::HFError::AuthRequired { .. })
        ));
        options.local_files_only = true;
        options.revision = Some(COMMIT.into());
        assert!(
            HubFiles::resolve("clumsy-test/auth", options, "asset.bin")
                .await
                .is_err()
        );
        Ok(())
    })
}

#[clumsy_compute_macros::test]
async fn missing_get_after_resolution_is_not_an_absent_generation_config() -> Result<()> {
    let hub = MockHub::with_files(BTreeMap::from([
        (
            "config.json".into(),
            include_bytes!("../fixtures/smollm3/config.json").to_vec(),
        ),
        ("generation_config.json".into(), br#"{"eos_token_id":2}"#.to_vec()),
    ]))?;
    let dir = Directory::new()?;
    let source = PretrainedSource::resolve("clumsy-test/generation", hub.options(&dir.0)).await?;
    hub.mode.store(9, Ordering::SeqCst);
    let error = source.load_generation_eos().await.unwrap_err();
    assert!(matches!(
        error.downcast_ref::<hf_hub::HFError>(),
        Some(hf_hub::HFError::Http { context }) if context.status.as_u16() == 404
    ));
    // A CDN HEAD 404 on retry doesn't mean the Hub file is absent.
    hub.mode.store(11, Ordering::SeqCst);
    assert_eq!(source.load_generation_eos().await?, Some(vec![U24::new(2)]));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn forbidden_hub_lookup_does_not_retry_a_cached_branch() -> Result<()> {
    use clumsy_transformer::pretrained::HubFiles;
    let hub = MockHub::with_files(BTreeMap::from([("asset.bin".into(), b"cached".to_vec())]))?;
    let dir = Directory::new()?;
    let mut options = hub.options(&dir.0);
    options.subfolder = None;
    let resolve = || HubFiles::resolve("clumsy-test/forbidden", options.clone(), "asset.bin");
    resolve().await?;
    hub.mode.store(10, Ordering::SeqCst);
    let error = resolve().await.err().expect("the Hub denied access");
    assert!(matches!(
        error.downcast_ref::<hf_hub::HFError>(),
        Some(hf_hub::HFError::Forbidden { .. })
    ));
    Ok(())
}

fn serve(
    mut stream: TcpStream,
    files: &BTreeMap<String, Vec<u8>>,
    requests: &Requests,
    mode: &AtomicU8,
    release: &(Mutex<bool>, Condvar),
    notice: &Mutex<Option<oneshot::Sender<()>>>,
) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut header = Vec::new();
    while !header.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        stream.read_exact(&mut byte)?;
        header.push(byte[0]);
        anyhow::ensure!(header.len() <= 65536, "fixture request headers too large");
    }
    let header = clumsy_simd::utf8::from_utf8_owned(header)?;
    let mut fields = header.lines().next().unwrap().split_whitespace();
    let method = fields.next().unwrap();
    let path = fields.next().unwrap();
    requests.lock().unwrap().push((method.into(), path.into()));
    let filename = path.rsplit('/').next().unwrap();
    // Deny just the first lookup. An unintended retry would succeed.
    if method == "HEAD" && mode.compare_exchange(10, 0, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
        stream.write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
        return Ok(());
    }
    if matches!(filename, "tokenizer.json" | "model.safetensors") && method == "HEAD" {
        match mode.load(Ordering::SeqCst) {
            1 => {
                if let Some(notice) = notice.lock().unwrap().take() {
                    let _ = notice.send(());
                }
                drop(
                    release
                        .1
                        .wait_while(release.0.lock().unwrap(), |released| !*released)
                        .unwrap(),
                );
            }
            2 => {
                stream.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
                return Ok(());
            }
            _ => {}
        }
    }
    if let Some(bytes) = files.get(filename)
        && !(method == "GET" && mode.load(Ordering::SeqCst) == 9)
    {
        // Mode 3 serves the old HEAD then advances main. Both commits have valid
        // headers and tensor names; only the stored scalar differs.
        let moved = path.contains("/resolve/main/") && mode.load(Ordering::SeqCst) == 4;
        if !moved && path.contains("/resolve/main/") && method == "HEAD" {
            let _ = mode.compare_exchange(3, 4, Ordering::SeqCst, Ordering::SeqCst);
        }
        let commit = if moved {
            "dddddddddddddddddddddddddddddddddddddddd"
        } else {
            COMMIT
        };
        let short = method == "GET" && mode.load(Ordering::SeqCst) == 5;
        let sent = bytes.len() - usize::from(short);
        let mode = mode.load(Ordering::SeqCst);
        let redirect = method == "HEAD" && matches!(mode, 7 | 11);
        if redirect && path.starts_with("/cdn/") {
            // The CDN doesn't return the Hub's revision headers.
            let status = if mode == 11 { "404 Not Found" } else { "200 OK" };
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {sent}\r\nConnection: close\r\n\r\n"
            )?;
            return Ok(());
        }
        let length = if method == "HEAD" && mode == 6 {
            String::new()
        } else {
            format!("Content-Length: {}\r\n", if redirect { 1 } else { sent })
        };
        let location = if redirect {
            format!("Location: http://{}/cdn/{filename}\r\n", stream.local_addr()?)
        } else {
            String::new()
        };
        write!(
            stream,
            "HTTP/1.1 {}\r\n{length}ETag: \"{commit}-{filename}\"\r\nX-Repo-Commit: {commit}\r\n{location}Connection: close\r\n\r\n",
            if redirect {
                "302 Found"
            } else if method == "GET" && mode == 8 {
                "401 Unauthorized"
            } else {
                "200 OK"
            },
        )?;
        if method != "HEAD" {
            if moved {
                let (last, rest) = bytes.split_last().unwrap();
                stream.write_all(rest)?;
                stream.write_all(&[last ^ 1])?;
            } else {
                stream.write_all(&bytes[..sent])?;
            }
        }
    } else {
        stream.write_all(
            b"HTTP/1.1 404 Not Found\r\nX-Error-Code: EntryNotFound\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn recognition_dispatch_keeps_the_configuration_and_its_snapshot() -> Result<()> {
    use clumsy_transformer::{
        pretrained::RootCheckpoint,
        transcription::Recognizer,
    };
    let directory = Directory::new()?;
    let source = recognition::whisper()?;
    let hub = MockHub::with_files(
        [
            "config.json",
            "preprocessor_config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ]
        .into_iter()
        .map(|name| Ok((name.to_owned(), fs::read(source.0.join(name))?)))
        .collect::<Result<_>>()?,
    )?;
    hub.mode.store(3, Ordering::SeqCst); // Move main after the config lookup.
    let mut options = hub.options(&directory.0);
    let id = "clumsy-test/recognition";
    assert!(RootCheckpoint::resolve(id, options.clone()).await.is_err());
    options.subfolder = None;
    for invalid in [
        "https://hf.co/clumsy-test/recognition",
        "clumsy-test/recognition/model.safetensors",
    ] {
        assert!(RootCheckpoint::resolve(invalid, options.clone()).await.is_err());
    }
    assert!(hub.requests.lock().unwrap().is_empty());
    let checkpoint = RootCheckpoint::resolve(id, options).await?;
    assert_eq!(checkpoint.model_type(), Some("whisper"));
    let before = hub.requests.lock().unwrap().len();
    // A second reader would now have to fetch config.json again or fail.
    let cache = clumsy_transformer::pretrained::HubCache::model(&directory.0, id);
    fs::remove_file(cache.snapshots.join(COMMIT).join("config.json"))?;
    let recognizer = Recognizer::from_checkpoint(checkpoint).await?;
    assert_eq!(recognizer.capabilities().architecture, "whisper");
    let requests = hub.requests.lock().unwrap();
    let rest = &requests[before..];
    assert!(rest.iter().any(|(_, path)| path.ends_with("/model.safetensors")));
    assert!(
        rest.iter()
            .all(|(_, path)| path.contains(&format!("/resolve/{COMMIT}/")) && !path.ends_with("/config.json")),
        "{rest:?}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn owned_runtime_loads_uncached_hub_assets_without_entering_tokio() -> Result<()> {
    assert!(tokio::runtime::Handle::try_current().is_err());
    let directory = Directory::new()?;
    let hub = MockHub::new()?;
    let source = PretrainedSource::resolve("clumsy-test/smollm3", hub.options(&directory.0)).await?;
    assert_eq!(source.resolved_revision(), Some(COMMIT));
    assert_eq!(source.load_chat_tokenizer().await?.encode("t1")?, [U24::new(1)]);
    let model = source
        .load_model(
            Device::Cpu,
            ModelLoadOptions {
                lanes: Some(lanes()),
                ..Default::default()
            },
        )
        .await?;
    same(&model, "smollm3").await?;
    assert!(tokio::runtime::Handle::try_current().is_err());
    let requests = hub.requests.lock().unwrap();
    assert!(
        requests
            .iter()
            .any(|(method, path)| method == "GET" && path.ends_with("model.safetensors"))
    );
    assert!(
        requests
            .iter()
            .any(|(method, path)| method == "HEAD" && path.ends_with("model.safetensors.index.json"))
    );
    for (_, path) in requests.iter().filter(|(_, path)| !path.ends_with("config.json")) {
        assert!(
            path.contains(&format!("/resolve/{COMMIT}/nested/text/")),
            "un-pinned asset: {path}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn hub_resolution_and_tokenizer_work_without_an_application_runtime() -> Result<()> {
    assert!(tokio::runtime::Handle::try_current().is_err());
    let directory = Directory::new()?;
    let hub = MockHub::new()?;
    let source = clumsy_runtime::block_on(PretrainedSource::resolve(
        "clumsy-test/smollm3",
        hub.options(&directory.0),
    ))?;
    assert_eq!(source.resolved_revision(), Some(COMMIT));
    assert_eq!(
        clumsy_runtime::block_on(source.load_chat_tokenizer())?.encode("t1")?,
        [U24::new(1)]
    );
    assert!(tokio::runtime::Handle::try_current().is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cancelled_hub_asset_can_retry_while_its_first_response_is_stalled() -> Result<()> {
    assert!(tokio::runtime::Handle::try_current().is_err());
    let directory = Directory::new()?;
    let mut hub = MockHub::new()?;
    let source = PretrainedSource::resolve("clumsy-test/smollm3", hub.options(&directory.0)).await?;
    hub.mode.store(2, Ordering::SeqCst);
    let error = source
        .load_chat_tokenizer()
        .await
        .err()
        .expect("authorization failure must be an error");
    assert!(
        matches!(
            error.downcast_ref::<hf_hub::HFError>(),
            Some(hf_hub::HFError::AuthRequired { .. })
        ),
        "{error:#}"
    );
    hub.mode.store(1, Ordering::SeqCst);
    let progress = clumsy_runtime::spawn(async {
        clumsy_runtime::yield_now().await;
        1
    });
    match select(
        Box::pin(source.load_chat_tokenizer()),
        Box::pin(hub.stalled.take().unwrap()),
    )
    .await
    {
        Either::Left(_) => panic!("the fixture must stall the download"),
        Either::Right((observed, pending)) => {
            observed?;
            drop(pending);
        }
    }
    assert_eq!(
        progress.await?,
        1,
        "local tasks must run while Hub waits for the network"
    );
    hub.mode.store(0, Ordering::SeqCst);
    // Keep the first response blocked: retry requires the worker to observe
    // cancellation and accept another command, not finish the discarded HTTP call.
    assert_eq!(source.load_chat_tokenizer().await?.encode("t1")?, [U24::new(1)]);
    assert!(tokio::runtime::Handle::try_current().is_err());
    Ok(())
}

fn current_tokio<F: Future<Output = Result<T>>, T>(future: F) -> Result<T> {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let result = runtime.block_on(async {
        tokio::time::timeout(Duration::from_secs(10), clumsy_runtime::nested(future))
            .await
            .map_err(|error| anyhow::anyhow!("nested Hub acquisition timed out: {error}"))?
    });
    runtime.shutdown_background();
    result
}

#[test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn current_tokio_loads_uncached_hub_assets_with_local_model_owners() -> Result<()> {
    let directory = Directory::new()?;
    let hub = MockHub::new()?;
    let owner = std::thread::current().id();
    current_tokio(async {
        let mut options = hub.options(&directory.0);
        options.hub_runtime = HubRuntime::CurrentTokio;
        let source = PretrainedSource::resolve("clumsy-test/smollm3", options).await?;
        assert_eq!(source.resolved_revision(), Some(COMMIT));
        assert_eq!(source.load_chat_tokenizer().await?.encode("t1")?, [U24::new(1)]);
        let model = source
            .load_model(
                Device::Cpu,
                ModelLoadOptions {
                    lanes: Some(lanes()),
                    ..Default::default()
                },
            )
            .await?;
        same(&model, "smollm3").await?;
        assert_eq!(std::thread::current().id(), owner);
        assert!(tokio::runtime::Handle::try_current().is_ok());
        Ok(())
    })?;
    let requests = hub.requests.lock().unwrap();
    assert!(
        requests
            .iter()
            .any(|(method, path)| method == "GET" && path.ends_with("model.safetensors"))
    );
    for (_, path) in requests.iter().filter(|(_, path)| !path.ends_with("config.json")) {
        assert!(
            path.contains(&format!("/resolve/{COMMIT}/nested/text/")),
            "un-pinned asset: {path}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn current_tokio_cancellation_keeps_both_executors_live_and_allows_retry() -> Result<()> {
    let directory = Directory::new()?;
    let mut hub = MockHub::new()?;
    let owner = std::thread::current().id();
    current_tokio(async {
        let mut options = hub.options(&directory.0);
        options.hub_runtime = HubRuntime::CurrentTokio;
        let source = PretrainedSource::resolve("clumsy-test/smollm3", options).await?;
        hub.mode.store(2, Ordering::SeqCst);
        let error = source
            .load_chat_tokenizer()
            .await
            .err()
            .expect("authorization failure must be an error");
        assert!(
            matches!(
                error.downcast_ref::<hf_hub::HFError>(),
                Some(hf_hub::HFError::AuthRequired { .. })
            ),
            "{error:#}"
        );
        hub.mode.store(1, Ordering::SeqCst);
        let progressed = Rc::new(Cell::new(false));
        let local = clumsy_runtime::spawn({
            let progressed = progressed.clone();
            async move {
                clumsy_runtime::yield_now().await;
                progressed.set(true);
                std::thread::current().id()
            }
        });
        let peer = tokio::spawn(async {
            tokio::time::sleep(Duration::from_millis(1)).await;
            std::thread::current().id()
        });
        match select(
            Box::pin(source.load_chat_tokenizer()),
            Box::pin(hub.stalled.take().unwrap()),
        )
        .await
        {
            Either::Left(_) => panic!("the fixture must stall the download"),
            Either::Right((observed, pending)) => {
                observed?;
                // Keep the download pending until both schedulers have progressed.
                assert_eq!(peer.await?, owner);
                assert_eq!(local.await?, owner);
                assert!(progressed.get());
                drop(pending);
            }
        }
        hub.mode.store(0, Ordering::SeqCst);
        // The first response stays blocked throughout this second acquisition.
        assert_eq!(source.load_chat_tokenizer().await?.encode("t1")?, [U24::new(1)]);
        Ok(())
    })
}

#[test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn current_tokio_requires_a_context_and_rejects_a_different_runtime() -> Result<()> {
    let directory = Directory::new()?;
    let hub = MockHub::new()?;
    let mut options = hub.options(&directory.0);
    options.hub_runtime = HubRuntime::CurrentTokio;
    let error = clumsy_runtime::block_on(PretrainedSource::resolve("clumsy-test/smollm3", options.clone()))
        .err()
        .expect("explicit current-runtime acquisition requires a Tokio context");
    assert!(error.to_string().contains("actively driven Tokio runtime"), "{error:#}");
    assert!(hub.requests.lock().unwrap().is_empty());

    let source = current_tokio(PretrainedSource::resolve("clumsy-test/smollm3", options))?;
    let error = clumsy_runtime::block_on(source.load_chat_tokenizer())
        .err()
        .expect("later downloads require the original runtime");
    assert!(
        format!("{error:#}").contains("actively driven Tokio runtime"),
        "{error:#}"
    );
    current_tokio(async {
        let error = source
            .load_chat_tokenizer()
            .await
            .err()
            .expect("the runtime identity must match");
        assert!(format!("{error:#}").contains("same Tokio runtime"), "{error:#}");
        Ok(())
    })
}

#[test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
fn owned_hub_works_with_an_entered_but_undriven_tokio_runtime() -> Result<()> {
    let directory = Directory::new()?;
    let hub = MockHub::new()?;
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let entered = runtime.enter();
    assert!(tokio::runtime::Handle::try_current().is_ok());
    let result = clumsy_runtime::run(async {
        let acquisition = async {
            let source = PretrainedSource::resolve("clumsy-test/smollm3", hub.options(&directory.0)).await?;
            assert_eq!(source.load_chat_tokenizer().await?.encode("t1")?, [U24::new(1)]);
            Ok(())
        };
        match select(
            Box::pin(acquisition),
            Box::pin(clumsy_runtime::time::sleep(Duration::from_secs(10))),
        )
        .await
        {
            Either::Left((result, _)) => result,
            Either::Right(_) => anyhow::bail!("owned Hub must not depend on the entered Tokio driver"),
        }
    });
    drop(entered);
    runtime.shutdown_background();
    result
}

//! HTTP route declarations. Matching never owns model state or a handler future.
use super::*;

#[derive(Clone, Copy)]
enum Endpoint {
    Asset(&'static str, &'static [u8]),
    Schemas,
    Discovery,
    Hardware,
    Library,
    AddLibrarySource,
    InspectLibrarySource,
    NormalizeSource,
    RemoveLibrarySource,
    PlanLibraryRemoval,
    RestoreLibrarySource,
    LibraryEncoding,
    ListExports,
    StartExport,
    GetExport,
    CancelExport,
    SourceCompletion,
    Status,
    ResolveModel,
    PreviewModel,
    SaveDefaults,
    LoadModel,
    CancelLoad,
    UnloadModel,
    ConfigureImages,
    ResolveImages,
    SaveImageDefaults,
    LoadImages,
    DownloadPreset,
    InspectPreset,
    ClearImages,
    CancelImage,
    GenerateImage,
    EditImage,
    ConfigureAudio,
    ConfigureEmbeddings,
    EmbeddingPresets,
    ClearEmbeddings,
    CancelEmbedding,
    Embeddings,
    ClearAudio,
    CancelAudio,
    TranscribeAudio,
    ConfigureSpeech,
    ResolveSpeech,
    SaveSpeechDefaults,
    SpeechProfiles,
    SpeechVoices,
    DesignVoice,
    SaveVoice,
    ClearSpeech,
    CancelSpeech,
    SynthesizeSpeech,
    Catalog,
    HubSearch,
    InspectModel,
    ListDownloads,
    StartDownload,
    GetDownload,
    CancelDownload,
    RetryDownload,
    Health,
    ListSessions,
    ListArtifacts,
    GetArtifact,
    GetArtifactContent,
    DeleteArtifact,
    CreateSession,
    GetSession,
    DeleteSession,
    CancelSession,
    SessionResponse,
    SessionCompact,
    Models,
    ManagedModels,
    DownloadModel,
    ModelEvents,
    ExplicitLoad,
    ExplicitUnload,
    RemoveModel,
    Response,
    ChatCompletion,
    Compact,
}

pub(super) struct Routes {
    paths: matchit::Router<Vec<(Method, Endpoint)>>,
}
impl Routes {
    pub fn new() -> Self {
        use Endpoint::*;
        let mut paths = matchit::Router::new();
        // The binary owns the entire UI. Only these files are addressable.
        macro_rules! assets {
            ($directory:literal, $mime:literal, $($name:literal),+ $(,)?) => {
                $(paths.insert(concat!("/", $name), vec![(Method::GET,
                    Asset($mime, include_bytes!(concat!($directory, $name)))
                )]).expect("unique Studio asset");)+
            };
        }
        assets!(
            "",
            "text/javascript; charset=utf-8",
            "vendor/alpine-csp-3.17.5.min.js",
            "schema-form.js",
            "source-picker.js"
        );
        assets!(
            "",
            "text/plain; charset=utf-8",
            "vendor/licenses.txt",
            "vendor/Lucide-LICENSE.txt"
        );
        assets!(
            "studio/",
            "text/css; charset=utf-8",
            "style.css",
            "studio.css",
            "theme.css",
            "core.css",
            "library.css",
            "engineering.css",
            "placement.css",
            "training.css",
            "media.css"
        );
        assets!(
            "studio/",
            "text/javascript; charset=utf-8",
            "app.js",
            "studio.js",
            "mark.js",
            "theme.js",
            "media.js",
            "catalog.js",
            "placement.js",
            "training.js",
            "library.js",
            "engineering.js",
            "operations.js",
            "conversations.js",
            "diagnostics.js",
            "base-th.js",
            "core-th.js",
            "library-th.js",
            "placement-th.js",
            "engineering-th.js",
            "media-th.js",
            "training-th.js"
        );
        assets!(
            "studio/",
            "image/svg+xml",
            "assets/Clumsy-logo.svg",
            "assets/Clumsy-ready.svg",
            "assets/Clumsy-smile.svg",
            "assets/Clumsy-welcome.svg"
        );
        assets!("studio/", "image/webp", "assets/lake.webp");
        for (path, methods) in [
            (
                "/",
                vec![(
                    Method::GET,
                    Asset("text/html; charset=utf-8", include_bytes!("studio/index.html")),
                )],
            ),
            ("/api/configuration/schema", vec![(Method::GET, Schemas)]),
            ("/api/discovery", vec![(Method::GET, Discovery)]),
            ("/api/hardware", vec![(Method::GET, Hardware)]),
            (
                "/api/library",
                vec![(Method::GET, Library), (Method::POST, AddLibrarySource)],
            ),
            ("/api/library/inspect", vec![(Method::POST, InspectLibrarySource)]),
            ("/api/library/remove", vec![(Method::POST, RemoveLibrarySource)]),
            ("/api/library/removal-plan", vec![(Method::POST, PlanLibraryRemoval)]),
            ("/api/library/restore", vec![(Method::POST, RestoreLibrarySource)]),
            ("/api/library/encoding", vec![(Method::GET, LibraryEncoding)]),
            (
                "/api/library/exports",
                vec![(Method::GET, ListExports), (Method::POST, StartExport)],
            ),
            ("/api/library/exports/{id}", vec![(Method::GET, GetExport)]),
            ("/api/library/exports/{id}/cancel", vec![(Method::POST, CancelExport)]),
            ("/api/sources/normalize", vec![(Method::POST, NormalizeSource)]),
            ("/api/sources/complete", vec![(Method::GET, SourceCompletion)]),
            ("/health", vec![(Method::GET, Health)]),
            ("/api/status", vec![(Method::GET, Status)]),
            (
                "/models",
                vec![
                    (Method::GET, ManagedModels),
                    (Method::POST, DownloadModel),
                    (Method::DELETE, RemoveModel),
                ],
            ),
            ("/models/load", vec![(Method::POST, ExplicitLoad)]),
            ("/models/unload", vec![(Method::POST, ExplicitUnload)]),
            ("/models/sse", vec![(Method::GET, ModelEvents)]),
            ("/api/artifacts", vec![(Method::GET, ListArtifacts)]),
            (
                "/api/artifacts/{id}",
                vec![(Method::GET, GetArtifact), (Method::DELETE, DeleteArtifact)],
            ),
            ("/api/artifacts/{id}/content", vec![(Method::GET, GetArtifactContent)]),
            ("/api/models/resolve", vec![(Method::POST, ResolveModel)]),
            ("/api/models/preview", vec![(Method::POST, PreviewModel)]),
            ("/api/models/defaults", vec![(Method::POST, SaveDefaults)]),
            ("/api/models/load", vec![(Method::POST, LoadModel)]),
            ("/api/models/load/{id}/cancel", vec![(Method::POST, CancelLoad)]),
            ("/api/models/unload", vec![(Method::POST, UnloadModel)]),
            (
                "/api/images/configuration",
                vec![(Method::POST, ConfigureImages), (Method::DELETE, ClearImages)],
            ),
            ("/api/images/{id}/cancel", vec![(Method::POST, CancelImage)]),
            (
                "/api/audio/configuration",
                vec![(Method::POST, ConfigureAudio), (Method::DELETE, ClearAudio)],
            ),
            ("/api/audio/{id}/cancel", vec![(Method::POST, CancelAudio)]),
            (
                "/api/embeddings/configuration",
                vec![(Method::POST, ConfigureEmbeddings), (Method::DELETE, ClearEmbeddings)],
            ),
            ("/api/embeddings/presets", vec![(Method::GET, EmbeddingPresets)]),
            ("/api/embeddings/{id}/cancel", vec![(Method::POST, CancelEmbedding)]),
            (
                "/api/speech/configuration",
                vec![(Method::POST, ConfigureSpeech), (Method::DELETE, ClearSpeech)],
            ),
            ("/api/speech/resolve", vec![(Method::POST, ResolveSpeech)]),
            ("/api/speech/defaults", vec![(Method::POST, SaveSpeechDefaults)]),
            ("/api/speech/profiles", vec![(Method::GET, SpeechProfiles)]),
            (
                "/api/speech/voices",
                vec![(Method::GET, SpeechVoices), (Method::POST, SaveVoice)],
            ),
            ("/api/speech/design", vec![(Method::POST, DesignVoice)]),
            ("/api/speech/{id}/cancel", vec![(Method::POST, CancelSpeech)]),
            ("/api/images/resolve", vec![(Method::POST, ResolveImages)]),
            ("/api/images/defaults", vec![(Method::POST, SaveImageDefaults)]),
            ("/api/images/load", vec![(Method::POST, LoadImages)]),
            ("/api/presets/download", vec![(Method::POST, DownloadPreset)]),
            ("/api/presets/inspect", vec![(Method::POST, InspectPreset)]),
            ("/api/models/catalog", vec![(Method::GET, Catalog)]),
            ("/api/hub/models/search", vec![(Method::GET, HubSearch)]),
            ("/api/models/inspect", vec![(Method::POST, InspectModel)]),
            (
                "/api/downloads",
                vec![(Method::GET, ListDownloads), (Method::POST, StartDownload)],
            ),
            ("/api/downloads/{id}", vec![(Method::GET, GetDownload)]),
            ("/api/downloads/{id}/cancel", vec![(Method::POST, CancelDownload)]),
            ("/api/downloads/{id}/retry", vec![(Method::POST, RetryDownload)]),
            (
                "/api/sessions",
                vec![(Method::GET, ListSessions), (Method::POST, CreateSession)],
            ),
            (
                "/api/sessions/{id}",
                vec![(Method::GET, GetSession), (Method::DELETE, DeleteSession)],
            ),
            ("/api/sessions/{id}/cancel", vec![(Method::POST, CancelSession)]),
            ("/api/sessions/{id}/responses", vec![(Method::POST, SessionResponse)]),
            ("/api/sessions/{id}/compact", vec![(Method::POST, SessionCompact)]),
        ] {
            paths.insert(path, methods).expect("unique static routes");
        }
        // SDKs append /responses to the complete base_url; they do not add /v1.
        for prefix in ["/api/openai/v1", "/api/openai", "/v1"] {
            for (path, method, endpoint) in [
                ("models", Method::GET, Models),
                ("responses", Method::POST, Response),
                ("chat/completions", Method::POST, ChatCompletion),
                ("embeddings", Method::POST, Embeddings),
                ("responses/compact", Method::POST, Compact),
                ("images/generations", Method::POST, GenerateImage),
                ("images/edits", Method::POST, EditImage),
                ("audio/transcriptions", Method::POST, TranscribeAudio),
                ("audio/speech", Method::POST, SynthesizeSpeech),
            ] {
                paths
                    .insert(format!("{prefix}/{path}"), vec![(method, endpoint)])
                    .expect("unique OpenAI routes");
            }
        }
        Self { paths }
    }
}

// Keep routes registered even when the numerical handler isn't compiled.
macro_rules! handler {
    (speech, $call:expr) => {
        handler!("audio-io", audio_speech, $call)
    };
    (audio, $call:expr) => {
        handler!("audio-io", audio_transcription, $call)
    };
    (images, $call:expr) => {
        handler!("image-io", image_generation, $call)
    };
    ($feature:literal, $task:ident, $call:expr) => {{
        #[cfg(feature = $feature)]
        {
            $call
        }
        #[cfg(not(feature = $feature))]
        {
            Err(lane::unavailable(concat!(stringify!($task), "_unavailable"), $feature))
        }
    }};
}

pub(super) async fn handle(
    request: Request<Incoming>,
    service: Rc<Controller>,
    peer: LocalSocket,
    api_key: Option<&auth::ApiKey>,
) -> std::result::Result<Response<ResponseBody>, ApiError> {
    if let Some(key) = api_key {
        key.authorize(request.headers())?;
    }
    let matched = service.routes.paths.at(request.uri().path());
    let endpoint = matched.as_ref().ok().and_then(|path| {
        path.value
            .iter()
            .find(|(method, _)| method == request.method())
            .map(|(_, endpoint)| *endpoint)
    });
    // Unknown POSTs still require JSON: host, origin and media-type errors
    // must take precedence over both 404 and 405, even with handlers disabled.
    let expected = match endpoint {
        Some(Endpoint::EditImage | Endpoint::TranscribeAudio) => "multipart/form-data",
        _ => "application/json",
    };
    super::validate_browser_request(&request, expected)?;
    let matched = matched.map_err(|_| ApiError::new(StatusCode::NOT_FOUND, "not_found", "route not found"))?;
    let Some(endpoint) = endpoint else {
        let allow = matched
            .value
            .iter()
            .map(|(method, _)| method.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let mut response = ApiError::new(
            StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
            "method not allowed for this route",
        )
        .response();
        response
            .headers_mut()
            .insert(hyper::header::ALLOW, allow.parse().expect("registered HTTP methods"));
        return Ok(response);
    };
    let id = matched.params.get("id").map(str::to_owned);
    use Endpoint::*;
    match endpoint {
        Asset(mime, bytes) => Ok(transport::static_response(mime, bytes)),
        Status => Ok(json_response(StatusCode::OK, service.status())),
        ListArtifacts => Ok(json_response(
            StatusCode::OK,
            json!({"artifacts":service.artifacts.borrow().list(None),"revision":service.artifacts.borrow().revision}),
        )),
        GetArtifact => Ok(json_response(
            StatusCode::OK,
            service.artifacts.borrow().get(id.as_deref().unwrap())?,
        )),
        GetArtifactContent => Ok(hyper::Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "image/png")
            .header("cache-control", "no-store")
            .header("x-content-type-options", "nosniff")
            .body(ResponseBody::full(
                service.artifacts.borrow().image_content(id.as_deref().unwrap())?,
            ))
            .expect("fixed image response headers")),
        DeleteArtifact => {
            service.artifacts.borrow_mut().remove(id.as_deref().unwrap())?;
            service.changed.notify_waiters();
            Ok(json_response(StatusCode::OK, json!({"deleted":true})))
        }
        Schemas => Ok(schema::response()),
        Discovery => Ok(service.discovery.response()),
        Hardware => {
            let _permit = service.admit_transport()?;
            service.discovery.activity().await
        }
        Library => {
            let _permit = service.admit_transport()?;
            library::list(&service).await
        }
        AddLibrarySource => library::add(request, &service).await,
        InspectLibrarySource => library::inspect(request, &service).await,
        NormalizeSource => library::normalize(request, &service).await,
        RemoveLibrarySource => library::remove(request, service).await,
        PlanLibraryRemoval => library::removal_plan(request, &service).await,
        RestoreLibrarySource => library::restore(request, &service).await,
        LibraryEncoding => Ok(library_exports::encoding(&service)),
        ListExports => Ok(json_response(StatusCode::OK, service.exports.list())),
        StartExport => library_exports::start(request, &service).await,
        GetExport => Ok(json_response(
            StatusCode::OK,
            service.exports.get(id.as_deref().unwrap())?,
        )),
        CancelExport => library_exports::cancel(request, &service, id.as_deref().unwrap()).await,
        SourceCompletion => {
            let _permit = service.admit_transport()?;
            source_completion::handle(request.uri().query(), &service, peer).await
        }
        ResolveModel => local_api::resolve_model(request, &service).await,
        PreviewModel => local_api::preview_model(request, &service).await,
        SaveDefaults => local_api::save_defaults(request, &service).await,
        LoadModel => local_api::load_model(request, &service).await,
        CancelLoad => local_api::cancel_load(request, &service, id.as_deref().unwrap()).await,
        UnloadModel => local_api::unload_model(request, &service).await,
        ConfigureImages => handler!(images, image_generation::configure(request, &service).await),
        ResolveImages => image_profiles::handle(request, &service, profiles::store::Action::Resolve).await,
        SaveImageDefaults => image_profiles::handle(request, &service, profiles::store::Action::Save).await,
        LoadImages => image_profiles::handle(request, &service, profiles::store::Action::Load).await,
        DownloadPreset => presets::handle(request, &service, false).await,
        InspectPreset => presets::handle(request, &service, true).await,
        ClearImages => handler!(images, service.images.clear(&service)),
        CancelImage => handler!(images, service.images.cancel(request, id.as_deref().unwrap()).await),
        GenerateImage => handler!(images, image_generation::generate(request, &service, peer).await),
        EditImage => handler!(images, image_generation::edit_image(request, &service, peer).await),
        ConfigureAudio => handler!(audio, audio_transcription::configure(request, &service).await),
        ConfigureEmbeddings => embeddings::configure(request, &service, peer).await,
        EmbeddingPresets => Ok(embeddings::presets()),
        ClearEmbeddings => embeddings::clear(&service).await,
        CancelEmbedding => service.embeddings.cancel(request, id.as_deref().unwrap()).await,
        Embeddings => embeddings::create(request, &service, peer).await,
        ClearAudio => handler!(audio, service.audio.clear(&service)),
        CancelAudio => handler!(audio, service.audio.cancel(request, id.as_deref().unwrap()).await),
        TranscribeAudio => handler!(audio, audio_transcription::transcribe(request, &service, peer).await),
        ConfigureSpeech => handler!(
            speech,
            audio_speech::profile(request, &service, profiles::store::Action::Load).await
        ),
        ResolveSpeech => handler!(
            speech,
            audio_speech::profile(request, &service, profiles::store::Action::Resolve).await
        ),
        SaveSpeechDefaults => handler!(
            speech,
            audio_speech::profile(request, &service, profiles::store::Action::Save).await
        ),
        SpeechProfiles => handler!(speech, audio_speech::list_profiles(&service)),
        SpeechVoices => handler!(speech, audio_speech::list_voices(&service)),
        DesignVoice => handler!(speech, audio_speech::design(request, &service, peer).await),
        SaveVoice => handler!(speech, audio_speech::save_voice(request, &service, peer).await),
        ClearSpeech => handler!(speech, service.speech.clear(&service)),
        CancelSpeech => handler!(speech, service.speech.cancel(request, id.as_deref().unwrap()).await),
        SynthesizeSpeech => handler!(speech, audio_speech::synthesize(request, &service, peer).await),
        Catalog => downloads::catalog(&service),
        HubSearch => {
            let _permit = service.admit_transport()?;
            hub_search::handle(request.uri().query(), &service.hub_search, peer).await
        }
        InspectModel => downloads::inspect(request, &service).await,
        ListDownloads => Ok(json_response(StatusCode::OK, service.downloads.list())),
        StartDownload => downloads::start(request, &service).await,
        GetDownload => Ok(json_response(
            StatusCode::OK,
            service.downloads.get(id.as_deref().unwrap())?,
        )),
        CancelDownload => downloads::action(request, &service, id.as_deref().unwrap(), false).await,
        RetryDownload => downloads::action(request, &service, id.as_deref().unwrap(), true).await,
        Health => Ok(local_api::health(&service)),
        ListSessions => Ok(local_api::list_sessions(&service)),
        CreateSession => local_api::create_session(request, &service).await,
        GetSession => local_api::get_session(&service, id.as_deref().unwrap()),
        DeleteSession => local_api::delete_session(&service, id.as_deref().unwrap()).await,
        CancelSession => local_api::cancel_session(&service, id.as_deref().unwrap()),
        SessionResponse => {
            local_api::session_response(
                request,
                &service.pending_instance()?,
                peer,
                id.as_deref().unwrap(),
                false,
            )
            .await
        }
        SessionCompact => {
            local_api::session_response(
                request,
                &service.pending_instance()?,
                peer,
                id.as_deref().unwrap(),
                true,
            )
            .await
        }
        Models => Ok(openai::models(&service)),
        ManagedModels => Ok(models::list(&service)),
        DownloadModel => models::download(request, &service).await,
        ModelEvents => models::events(service, peer),
        ExplicitLoad => models::load(request, &service).await,
        ExplicitUnload => models::unload(request, &service).await,
        RemoveModel => models::remove(request, service).await,
        Response => openai::create_response(request, &service.pending_instance()?, peer, openai::Api::Responses).await,
        ChatCompletion => openai::create_response(request, &service.pending_instance()?, peer, openai::Api::Chat).await,
        Compact => openai::compact(request, &service.pending_instance()?, peer).await,
    }
}

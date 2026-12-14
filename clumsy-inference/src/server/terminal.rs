use super::*;

#[cfg(not(target_os = "linux"))]
pub(super) async fn run(_service: Rc<Controller>, _json: bool, _stdio_only: bool) -> Result<()> {
    anyhow::bail!("the terminal adapter currently requires Linux; HTTP is available on this platform")
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use clumsy_runtime::io::readiness::PollFd;
    use std::{
        fs::{
            File,
            OpenOptions,
        },
        io::{
            Read,
            Write,
        },
        os::{
            fd::FromRawFd,
            unix::fs::OpenOptionsExt,
        },
    };

    enum Descriptor {
        File(File),
        Pollable(PollFd<File>),
    }
    impl Descriptor {
        fn open(fd: i32, write: bool) -> Result<Self> {
            let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
            ensure!(
                unsafe { libc::fstat(fd, stat.as_mut_ptr()) } == 0,
                "inspect terminal descriptor: {}",
                std::io::Error::last_os_error()
            );
            let stat = unsafe { stat.assume_init() };
            if stat.st_mode & libc::S_IFMT == libc::S_IFREG
                || (stat.st_mode & libc::S_IFMT == libc::S_IFCHR && stat.st_rdev == libc::makedev(1, 3))
            {
                let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
                ensure!(
                    copy >= 0,
                    "duplicate terminal descriptor: {}",
                    std::io::Error::last_os_error()
                );
                return Ok(Self::File(unsafe { File::from_raw_fd(copy) }));
            }
            // Reopen with an independent open-file description. Setting flags on
            // dup(fd) would also make inherited stdin/stdout/stderr nonblocking.
            let file = OpenOptions::new()
                .read(!write)
                .write(write)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(format!("/proc/self/fd/{fd}"))
                .context("open pollable terminal (use a pipe, file or TTY)")?;
            Ok(Self::Pollable(PollFd::new(file)?))
        }
        async fn read(&self, buffer: &mut [u8]) -> std::io::Result<usize> {
            match self {
                Self::File(file) => (&*file).read(buffer),
                Self::Pollable(file) => std::future::poll_fn(|cx| file.poll_read(cx, buffer)).await,
            }
        }
        async fn write(&self, mut bytes: &[u8]) -> std::io::Result<()> {
            while !bytes.is_empty() {
                let result = match self {
                    Self::File(file) => (&*file).write(bytes),
                    Self::Pollable(file) => std::future::poll_fn(|cx| file.poll_write(cx, bytes)).await,
                };
                match result {
                    Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
                    Ok(count) => bytes = &bytes[count..],
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        }
    }
    struct Lines {
        input: Descriptor,
        pending: Vec<u8>,
        eof: bool,
    }
    impl Lines {
        async fn next(&mut self) -> Result<Option<String>> {
            loop {
                if let Some(end) = self.pending.iter().position(|&byte| byte == b'\n') {
                    ensure!(end <= BODY_LIMIT, "stdin line exceeds 1 MiB");
                    let mut line = self.pending.drain(..=end).collect::<Vec<_>>();
                    line.pop();
                    if line.last() == Some(&b'\r') {
                        line.pop();
                    }
                    return Ok(Some(
                        clumsy_simd::utf8::from_utf8_owned(line).context("stdin must be UTF-8")?,
                    ));
                }
                ensure!(self.pending.len() <= BODY_LIMIT, "stdin line exceeds 1 MiB");
                if self.eof {
                    return if self.pending.is_empty() {
                        Ok(None)
                    } else {
                        Ok(Some(
                            clumsy_simd::utf8::from_utf8_owned(std::mem::take(&mut self.pending))
                                .context("stdin must be UTF-8")?,
                        ))
                    };
                }
                let mut bytes = [0; 4096];
                match self.input.read(&mut bytes).await {
                    Ok(0) => self.eof = true,
                    Ok(count) => self.pending.extend_from_slice(&bytes[..count]),
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error.into()),
                }
            }
        }
    }
    struct Writer {
        output: Descriptor,
        json: bool,
    }
    impl Writer {
        async fn value(&self, kind: &str, value: Value) -> Result<()> {
            if self.json {
                let mut value = value;
                value["type"] = kind.into();
                self.output.write(format!("{value}\n").as_bytes()).await?;
            } else {
                eprintln!("{kind}: {value}");
            }
            Ok(())
        }
        async fn error(&self, error: ApiError) -> Result<()> {
            self.value("error", error.value()).await
        }
        async fn delta(&self, output: &Output, delta: &str) -> Result<()> {
            if self.json {
                self.value(
                    "response.output_text.delta",
                    json!({"request_id":output.meta.id,"session_id":output.meta.session_id,"delta":delta}),
                )
                .await
            } else {
                self.output.write(delta.as_bytes()).await?;
                Ok(())
            }
        }
        async fn reasoning(&self, output: &Output, delta: &str) -> Result<()> {
            if self.json && !delta.is_empty() {
                self.value(
                    "response.reasoning_text.delta",
                    json!({"request_id":output.meta.id,"session_id":output.meta.session_id,"delta":delta}),
                )
                .await?;
            }
            Ok(())
        }
    }
    #[derive(Deserialize)]
    #[serde(tag = "type", deny_unknown_fields)]
    enum Input {
        #[serde(rename = "message")]
        Message {
            input: String,
            session_id: Option<String>,
            max_output_tokens: Option<u32>,
            temperature: Option<f64>,
            top_p: Option<f64>,
            seed: Option<u64>,
            reasoning: Option<reasoning::Request>,
            reasoning_effort: Option<reasoning::Effort>,
            thinking_budget: Option<u32>,
            answer_reserve_tokens: Option<u32>,
        },
        #[serde(rename = "compact")]
        Compact { session_id: Option<String> },
        #[serde(rename = "cancel")]
        Cancel { session_id: Option<String> },
        #[serde(rename = "session.create")]
        Create {
            instructions: Option<String>,
            max_output_tokens: Option<u32>,
            auto_compact: Option<bool>,
        },
        #[serde(rename = "session.select")]
        Select { session_id: String },
        #[serde(rename = "session.auto")]
        Auto { enabled: bool },
        #[serde(rename = "sessions")]
        Sessions,
        #[serde(rename = "status")]
        Status,
        #[serde(rename = "help")]
        Help,
        #[serde(rename = "quit")]
        Quit,
    }
    fn parse(line: &str, json: bool) -> std::result::Result<Input, ApiError> {
        if json {
            return serde_json::from_str(line).map_err(|e| ApiError::invalid("stdin", e.to_string()));
        }
        let (command, argument) = line.split_once(' ').unwrap_or((line, ""));
        Ok(match command {
            "/help" => Input::Help,
            "/status" => Input::Status,
            "/sessions" => Input::Sessions,
            "/stop" => Input::Cancel { session_id: None },
            "/compact" => Input::Compact { session_id: None },
            "/quit" => Input::Quit,
            "/new" => Input::Create {
                instructions: Some(argument.into()),
                max_output_tokens: None,
                auto_compact: None,
            },
            "/use" => Input::Select {
                session_id: argument.trim().into(),
            },
            "/auto" => Input::Auto {
                enabled: match argument.trim() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(ApiError::invalid("stdin", "use /auto on or /auto off")),
                },
            },
            command if command.starts_with('/') => {
                return Err(ApiError::invalid("stdin", "unknown terminal command; use /help"));
            }
            _ => Input::Message {
                input: line.into(),
                session_id: None,
                max_output_tokens: None,
                temperature: None,
                top_p: None,
                seed: None,
                reasoning: None,
                reasoning_effort: None,
                thinking_budget: None,
                answer_reserve_tokens: None,
            },
        })
    }
    struct Pending {
        model: Rc<Service>,
        permit: PendingAdmission,
        id: String,
        turn: Turn,
        compact: bool,
    }
    impl Pending {
        fn new(controller: &Controller, id: String, turn: Turn, compact: bool) -> Result<Self, ApiError> {
            let model = controller.pending_instance()?;
            let permit = model.admit_pending()?;
            Ok(Self {
                model,
                permit,
                id,
                turn,
                compact,
            })
        }
        fn is_live(&self) -> bool {
            matches!(
                self.model.phase.get(),
                ModelState::Loading
                    | ModelState::Ready
                    | ModelState::Releasing
                    | ModelState::Released
                    | ModelState::Reloading
            )
        }
    }
    struct Starting {
        id: String,
        cancel: Rc<engine::Cancellation>,
        future: std::pin::Pin<Box<dyn std::future::Future<Output = Result<Output, ApiError>>>>,
    }
    impl Starting {
        fn new(next: Pending) -> Self {
            let id = next.id.clone();
            let cancel = Rc::new(engine::Cancellation::default());
            let cancellation = cancel.clone();
            let future = Box::pin(async move {
                let permit = next.permit.activate()?;
                futures_util::select_biased! {
                    error = cancellation.wait().fuse() => return Err(error),
                    ready = next.model.enter_session(&next.id, &permit, &cancellation).fuse() => ready?,
                }
                next.model.start_session(&next.id, next.turn, next.compact, permit)
            });
            Self { id, cancel, future }
        }
    }
    impl Drop for Starting {
        fn drop(&mut self) {
            self.cancel.cancel(ApiError::cancelled());
        }
    }
    fn selected(service: &Controller, current: &mut Option<String>) -> std::result::Result<String, ApiError> {
        if let Some(id) = current {
            service.sessions.borrow().get(id)?;
            return Ok(id.clone());
        }
        let id = service.create_session(SessionSettings::default())?;
        *current = Some(id.clone());
        Ok(id)
    }

    pub(crate) async fn run(service: Rc<Controller>, json: bool, stdio_only: bool) -> Result<()> {
        let input = match Descriptor::open(0, false) {
            Ok(input) => input,
            Err(error) => {
                log::info!("stdin_disabled reason={error:#}");
                return Ok(());
            }
        };
        let output = match Descriptor::open(1, true) {
            Ok(output) => output,
            Err(error) => {
                log::info!("stdin_disabled reason=stdout_unavailable error={error:#}");
                return Ok(());
            }
        };
        let mut lines = Lines {
            input,
            pending: Vec::new(),
            eof: false,
        };
        let writer = Writer { output, json };
        if !json {
            eprintln!("Terminal chat ready. /help for commands; text streams to stdout. Waiting for model readiness.");
        }
        let mut current = None;
        let mut pending = VecDeque::<Pending>::new();
        let mut active: Option<Output> = None;
        let mut reasoning_stream: Option<reasoning::Stream> = None;
        let mut starting: Option<Starting> = None;
        let mut eof = false;
        let mut reported_failure = None;
        loop {
            // File/null I/O and immediate commands may never return Pending.
            // Bound each turn, including blank/error lines.
            clumsy_runtime::yield_now().await;
            let changed = service.changed.notified();
            if active.is_none() && starting.is_none() && pending.front().is_some_and(Pending::is_live) {
                starting = Some(Starting::new(pending.pop_front().unwrap()));
            }
            // Failed preload input is never replayed against a later instance.
            pending.retain(Pending::is_live);
            if service.state() == "error" {
                let instance = service.status()["instance_id"].as_u64();
                if reported_failure != instance {
                    reported_failure = instance;
                    writer.error(service.unavailable()).await?;
                }
                if stdio_only {
                    anyhow::bail!("model failed; see the loading diagnostics");
                }
            }
            if eof && pending.is_empty() && active.is_none() && starting.is_none() {
                return Ok(());
            }
            futures_util::select! {
                line=async {if eof {std::future::pending().await} else {lines.next().await}}.fuse()=>{
                    let Some(line)=line? else {eof=true;continue;};
                    if line.trim().is_empty() {continue;}
                    let input=match parse(&line,json) {Ok(input)=>input,Err(error)=>{writer.error(error).await?;continue;}};
                    match input {
                        Input::Message {input,session_id,max_output_tokens,temperature,top_p,seed,reasoning,reasoning_effort,thinking_budget,answer_reserve_tokens}=>{
                            let id=session_id.map(Ok).unwrap_or_else(||selected(&service,&mut current));
                            match id {
                                Ok(id) if pending.len()<16=>match Pending::new(&service,id,Turn {input:input.into(),max_output_tokens,temperature,top_p,seed,reasoning,reasoning_effort,thinking_budget,answer_reserve_tokens,stream:true,..Default::default()},false) {
                                    Ok(next)=>pending.push_back(next),Err(error)=>writer.error(error).await?,
                                },
                                Ok(_)=>writer.error(ApiError::new(StatusCode::TOO_MANY_REQUESTS,"terminal_queue_full","at most 16 terminal operations may wait")).await?,
                                Err(error)=>writer.error(error).await?,
                            }
                        },
                        Input::Compact {session_id}=>{
                            let id=session_id.map(Ok).unwrap_or_else(||selected(&service,&mut current));
                            match id {
                                Ok(id) if pending.len()<16=>match Pending::new(&service,id,Turn::default(),true) {
                                    Ok(next)=>pending.push_back(next),Err(error)=>writer.error(error).await?,
                                },
                                Ok(_)=>writer.error(ApiError::new(StatusCode::TOO_MANY_REQUESTS,"terminal_queue_full","at most 16 terminal operations may wait")).await?,
                                Err(error)=>writer.error(error).await?,
                            }
                        },
                        Input::Cancel {session_id}=>{
                            let id=session_id.or_else(||active.as_ref().and_then(|o|o.meta.session_id.clone())).or_else(||starting.as_ref().map(|s|s.id.clone())).or_else(||current.clone());
                            if let Some(start) = &starting && Some(&start.id) == id.as_ref() { start.cancel.cancel(ApiError::cancelled()); }
                            if let Some(id)=id {pending.retain(|p|p.id!=id);match service.cancel_session(&id) {
                                Ok(())=>writer.value("cancelled",json!({"session_id":id})).await?,Err(error)=>writer.error(error).await?,
                            }}
                        },
                        Input::Create {instructions,max_output_tokens,auto_compact}=>{
                            let settings=SessionSettings {instructions:instructions.unwrap_or_default(),max_output_tokens:max_output_tokens.unwrap_or(128),auto_compact:auto_compact.unwrap_or(true)};
                            match service.create_session(settings) {Ok(id)=>{current=Some(id.clone());writer.value("session.selected",json!({"session_id":id})).await?;},Err(error)=>writer.error(error).await?}
                        },
                        Input::Select {session_id}=>{
                            let result=service.sessions.borrow().get(&session_id).map(|_|());
                            match result {Ok(())=>{current=Some(session_id.clone());writer.value("session.selected",json!({"session_id":session_id})).await?;},Err(error)=>writer.error(error).await?}
                        },
                        Input::Auto {enabled}=>{
                            match selected(&service,&mut current).and_then(|id|service.set_auto_compact(&id,enabled).map(|_|id)) {
                                Ok(id)=>writer.value("session.settings",json!({"session_id":id,"auto_compact":enabled})).await?,Err(error)=>writer.error(error).await?,
                            }
                        },
                        Input::Status=>writer.value("status",service.status()).await?,
                        Input::Sessions=>{
                            let value=json!({"sessions":service.sessions.borrow().list(),"selected":current});
                            writer.value("sessions",value).await?;
                        },
                        Input::Help=>writer.value("help",json!({"commands":["/new [instructions]","/use SESSION_ID","/sessions","/compact","/auto on|off","/stop","/status","/quit"],"note":"One user turn per line. EOF drains pending terminal work; /quit stops the server."})).await?,
                        Input::Quit=>{
                            if let Some(output)=&active {output.cancel.cancel(ApiError::cancelled());}
                            if let Some(stop)=service.shutdown.borrow_mut().take() {let _=stop.send(());}
                            return Ok(());
                        },
                    }
                },
                result=async {match &mut starting {Some(start)=>start.future.as_mut().await,None=>std::future::pending().await}}.fuse()=>{
                    let id = starting.as_ref().unwrap().id.clone();
                    starting = None;
                    match result {
                        Ok(output) => {
                            reasoning_stream = output.meta.reasoning.as_ref().map(|state| reasoning::Stream::new(state.tool_boundary));
                            writer.value("response.created", json!({"request_id":output.meta.id,"session_id":id})).await?;
                            active = Some(output);
                        }
                        Err(error) => { writer.error(error).await?; }
                    }
                },
                event=async {match &mut active {Some(output)=>output.next().await,None=>std::future::pending().await}}.fuse()=>{
                    let output=active.as_ref().unwrap();
                    match event {
                        Some(Ok(Event::Reasoning(plan)))=>{
                            reasoning_stream = plan.filter(|plan| plan.enabled).map(|plan| reasoning::Stream::new(plan.tool_boundary));
                        },
                        Some(Ok(Event::Delta(delta)))=>{
                            if let Some(reasoning) = &mut reasoning_stream {
                                let (thought, answer) = reasoning.push(&delta);
                                writer.reasoning(output, &thought).await?;
                                if let Some(answer) = answer { writer.delta(output, &answer).await?; }
                            } else { writer.delta(output,&delta).await?; }
                        },
                        Some(Ok(Event::Item(item)))=>{
                            if item["type"] == "reasoning" { writer.reasoning(output, item["content"][0]["text"].as_str().unwrap_or_default()).await?; }
                            else if let Some(text)=item["content"][0]["text"].as_str() { writer.delta(output,text).await?; }
                            else { writer.value("output_item",json!({"request_id":output.meta.id,"session_id":output.meta.session_id,"item":item})).await?; }
                        },
                        Some(Ok(Event::Phase(phase)))=>writer.value("phase",json!({"request_id":output.meta.id,"session_id":output.meta.session_id,"phase":phase})).await?,
                        Some(Ok(Event::Finished(result)))=>{
                            if let Some(reasoning) = &mut reasoning_stream { writer.reasoning(output, &reasoning.finish()).await?; }
                            if !json {
                                if let Some(summary)=result.response.get("summary").and_then(Value::as_str) {writer.output.write(summary.as_bytes()).await?;}
                                writer.output.write(b"\n").await?;
                            }
                            if json {writer.value("response.done",json!({"session_id":output.meta.session_id,"response":result.response,"metrics":result.metrics})).await?;}
                            else {writer.value("metrics",json!({"session_id":output.meta.session_id,"metrics":result.metrics})).await?;}
                            active=None;
                        },
                        Some(Err(error))=>{writer.error(error).await?;active=None;},
                        None=>active=None,
                    }
                },
                _=changed.fuse()=>{},
            }
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[clumsy_compute_macros::test]
        async fn failed_pending_input_releases_admission_while_stdout_is_blocked() -> Result<()> {
            let (model, _receiver) = crate::server::tests::service(
                64,
                1,
                "{% for message in messages %}{{ message.content }} {% endfor %}",
            )?;
            model.phase.set(ModelState::Loading);
            model.ready.borrow_mut().take();
            let (controller, _changes) = Controller::with_instance(model.clone());
            let id = controller.create_session(SessionSettings::default()).unwrap();
            let mut pending = VecDeque::from([Pending::new(
                &controller,
                id,
                Turn {
                    input: "old input".into(),
                    ..Default::default()
                },
                false,
            )
            .unwrap()]);

            let mut descriptors = [-1; 2];
            ensure!(
                unsafe { libc::pipe2(descriptors.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) } == 0,
                "create output pipe: {}",
                std::io::Error::last_os_error()
            );
            let _reader = unsafe { File::from_raw_fd(descriptors[0]) };
            let output = unsafe { File::from_raw_fd(descriptors[1]) };
            let mut filled = 0;
            loop {
                match (&output).write(&[0; 4096]) {
                    Ok(count) => filled += count,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(error) => return Err(error.into()),
                }
            }
            assert!(filled > 0);
            let writer = Writer {
                output: Descriptor::Pollable(PollFd::new(output)?),
                json: true,
            };
            let mut write = Box::pin(writer.value("status", controller.status()));
            assert!(futures_util::poll!(&mut write).is_pending());
            model.fail("source failed while terminal stdout was blocked");
            assert_eq!(
                model.accepted.get(),
                0,
                "failed pending work must not wait for stdout to drain"
            );
            assert_eq!(controller.transports.get(), 0);
            assert!(controller.can_change().is_ok());
            drop(controller.admit_transport().unwrap());
            let request =
                serde_json::from_value(json!({"model":"retry/model", "overrides":{"device":"cpu","lanes":1}}))?;
            let retry = controller.load(&request, false).await.unwrap();
            assert_ne!(retry, model.instance_id);
            assert!(
                futures_util::poll!(&mut write).is_pending(),
                "recovery must not rely on draining the pipe"
            );
            pending.retain(Pending::is_live);
            assert!(pending.is_empty(), "old queued turns must not transfer to the retry");
            assert_eq!(model.accepted.get(), 0);
            assert_eq!(controller.transports.get(), 0);
            Ok(())
        }

        #[test]
        fn pending_input_binds_an_attempt_and_blocks_retirement_until_drained() -> Result<()> {
            let (model, _receiver) = crate::server::tests::service(
                64,
                2,
                "{% for message in messages %}{{ message.content }} {% endfor %}",
            )?;
            model.phase.set(ModelState::Loading);
            let (controller, _changes) = Controller::with_instance(model.clone());
            let id = controller.create_session(SessionSettings::default()).unwrap();
            let next = Pending::new(
                &controller,
                id.clone(),
                Turn {
                    input: "t1".into(),
                    ..Default::default()
                },
                false,
            )
            .unwrap();
            assert_eq!(next.model.instance_id, model.instance_id);
            let mut pending = VecDeque::from([next]);
            model.phase.set(ModelState::Ready);
            assert_eq!(controller.can_change().unwrap_err().code, "model_busy");
            model.fail("preload failed");
            pending.retain(Pending::is_live);
            assert!(pending.is_empty(), "failed input must not be replayed against a retry");
            assert_eq!(model.accepted.get(), 0);
            assert!(controller.can_change().is_ok());
            assert!(Pending::new(&controller, id, Turn::default(), false).is_err());
            Ok(())
        }
    }
}
#[cfg(target_os = "linux")]
pub(super) use linux::run;

//! Whole-request timings. Validation, persistence and output release are outside t0..t2.
use super::workload::{
    self,
    Fixture,
    Kind,
};
use anyhow::ensure;
use clumsy_tensor::{
    DType,
    Device,
    Result,
};
use serde_json::{
    Value,
    json,
};
use std::{
    fs::{
        File,
        OpenOptions,
    },
    io::{
        BufWriter,
        Write,
    },
    time::{
        Duration,
        Instant,
    },
};
pub(super) struct Session {
    started: Instant,
    limit: Duration,
    writer: BufWriter<File>,
    domain: &'static str,
    ordinal: usize,
    valid: Vec<[usize; 2]>,
}
impl Session {
    pub fn new(domain: &'static str) -> Result<Self> {
        let started = Instant::now();
        let milliseconds: u64 = std::env::var("CLUMSY_TRANSFORM_COST_BUDGET_MS")?.parse()?;
        ensure!(milliseconds > 0, "remaining execution budget must be positive");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(std::env::var("CLUMSY_TRANSFORM_COST_OUTPUT")?)?;
        let mut session = Self {
            started,
            limit: Duration::from_millis(milliseconds),
            writer: BufWriter::new(file),
            domain,
            ordinal: 0,
            valid: vec![[0; 2]; workload::cases().len()],
        };
        session.record(
            json!({"event":"session","domain":domain,"candidate":std::env::var("CLUMSY_TRANSFORM_COST_CANDIDATE")?,
            "budget_ms":milliseconds,"warmups":2,"samples":5,"paired_cases":28,"instrumented_callbacks":true}),
        )?;
        Ok(session)
    }
    pub fn expired(&self) -> bool {
        self.started.elapsed() >= self.limit
    }
    pub fn record(&mut self, value: Value) -> Result<()> {
        serde_json::to_writer(&mut self.writer, &value)?;
        writeln!(self.writer)?;
        self.writer.flush()?;
        Ok(())
    }
    pub async fn qualify(&mut self, dtype: DType, device: &Device, anchors: bool) -> Result<bool> {
        let (requests, complete) = workload::qualify(dtype, device, anchors, || !self.expired()).await?;
        self.record(json!({"event":"qualification","domain":self.domain,"dtype":format!("{dtype:?}"),"anchors":anchors,"requests":requests,"complete":complete}))?;
        Ok(complete)
    }
    pub async fn profile(&mut self, dtype: DType, device: &Device) -> Result<()> {
        for (case_index, case) in workload::cases().into_iter().enumerate() {
            if self.expired() {
                break;
            }
            let fixture = Fixture::new(dtype, device, case.n, case.nested).await?;
            workload::with_arguments(&fixture,case.k,async |args| {
                for round in 0..7 {
                    // Finish both arms once a pair begins, even if the soft budget expires.
                    if self.expired() {break;}
                    let order=if round%2==0 {[0,1]}else{[1,0]};
                    for (position,variant) in order.into_iter().enumerate() {
                        device.synchronize().await?;let before=fixture.counts();
                        let t0=Instant::now();let result=workload::run(args,case,variant).await;let t1=Instant::now();
                        let (synchronized,t2)=if matches!(device,Device::Cpu) {(Ok(()),t1)}else{let done=device.synchronize().await;(done,Instant::now())};
                        let counts=fixture.delta(before);self.ordinal+=1;
                        let validation=(async ||->Result<()> {
                            synchronized?;let rows=result.as_ref().map_err(|e|anyhow::anyhow!("{e:#}"))?;
                            ensure!(counts==workload::expected(case,variant),"profile callback counts {counts:?} != {:?}: {case:?}",workload::expected(case,variant));
                            fixture.validate(case,rows).await
                        })().await;
                        self.record(json!({"event":"request","domain":self.domain,"ordinal":self.ordinal,"case":case_index,
                            "kind":case.kind.name(),"variant":case.kind.variant(variant),"variant_index":variant,
                            "n":case.n,"k":case.k,"nested":case.nested,"graph":case.graph,"round":round,"pair_position":position,
                            "phase":if round<2 {"warmup"}else{"sample"},"phase_index":if round<2 {round}else{round-2},
                            "api_ns":t1.duration_since(t0).as_nanos() as u64,"drain_ns":t2.duration_since(t1).as_nanos() as u64,
                            "completed_ns":t2.duration_since(t0).as_nanos() as u64,"counts":counts,
                            "logical_elements":if case.kind==Kind::Jacobian {6*case.n*case.n}else{case.k*case.n*if case.kind==Kind::Jvp {3}else{2}},
                            "valid":validation.is_ok(),"error":validation.as_ref().err().map(|e|format!("{e:#}")),
                            "session_elapsed_ms":self.started.elapsed().as_millis() as u64}))?;
                        validation?;self.valid[case_index][variant]+=1;drop(result);
                    }
                    device.synchronize().await?;
                }Ok(())
            }).await?;
            device.synchronize().await?;
            println!(
                "TRANSFORM_COST {} case {case_index}: {:?}",
                self.domain, self.valid[case_index]
            );
        }
        Ok(())
    }
    pub fn finish(&mut self, result: &Result<()>) -> Result<()> {
        let missing = self
            .valid
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != [7, 7])
            .map(|(i, v)| json!({"case":i,"valid_requests":v}))
            .collect::<Vec<_>>();
        self.record(json!({"event":"finish","domain":self.domain,"ok":result.is_ok(),"error":result.as_ref().err().map(|e|format!("{e:#}")),
            "elapsed_ms":self.started.elapsed().as_millis() as u64,"budget_expired":self.expired(),"valid_request_counts":self.valid,
            "missing_primary_cases":if self.domain=="native-wide-f64" {vec![]}else{missing}}))
    }
}

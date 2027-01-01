//! Device counting, not dispatch profiling: the latter serializes the work
//! whose overlap we are trying to measure.
use super::super::counters::{
    self,
    Interval,
};
use super::{
    API,
    Failure,
    Result,
    check,
    load_error,
};
use crate::profiling::record::HIP_CYCLES as METRICS;
use crate::sys::profiler::{
    device_count as sys,
    rocprofiler,
};
use std::{
    ffi::{
        CStr,
        c_void,
    },
    mem::MaybeUninit,
    ptr,
    sync::{
        OnceLock,
        atomic::{
            AtomicU32,
            AtomicU64,
            Ordering,
        },
    },
};

static SERVICE: OnceLock<Result<(sys::Api, Box<[Agent]>)>> = OnceLock::new();

struct Agent {
    pci: Box<str>,
    id: u64,
    context: Result<u64>,
    config: AtomicU64,
    selected: AtomicU32,
}

unsafe extern "C" fn collect(_: u32, agents: *const *const sys::Agent, count: usize, data: *mut c_void) -> u32 {
    // SAFETY: synchronous enumeration of version 0 records. Copy the identity
    // only; the SDK owns the agent pointers.
    let found = unsafe { &mut *data.cast::<Vec<Agent>>() };
    for i in 0..count {
        let a = unsafe { &**agents.add(i) };
        if a.kind == 2 {
            let bdf = a.location;
            found.push(Agent {
                pci: format!("{:04x}:{:02x}:{:02x}.{}", a.domain, bdf >> 8, (bdf >> 3) & 31, bdf & 7).into(),
                id: a.id,
                context: Err(Failure("unsupported", 0)),
                config: AtomicU64::new(0),
                selected: AtomicU32::new(u32::MAX),
            });
        }
    }
    0
}

unsafe extern "C" fn select(context: u64, agent: u64, set: sys::SetConfig, _: *mut c_void) {
    if let Some(Ok((_, agents))) = SERVICE.get()
        && let Some(a) = agents.iter().find(|a| a.id == agent && a.context.ok() == Some(context))
    {
        // SAFETY: set may only be called from this start callback. The
        // device worker holds the card lease across configuration and stop.
        let status = unsafe { set(context, a.config.load(Ordering::Acquire)) };
        a.selected.store(status, Ordering::Release);
    }
}

pub(super) fn configure(api: &rocprofiler::Api) {
    // SAFETY: tool registration is the only time we can configure contexts.
    // No buffer: read directly into caller storage after HIP initialization.
    SERVICE.get_or_init(|| unsafe {
        let service = sys::Api::new("librocprofiler-sdk.so.1").map_err(load_error)?;
        let mut agents = Vec::<Agent>::new();
        check(service.rocprofiler_query_available_agents(
            1,
            collect,
            size_of::<sys::Agent>(),
            (&raw mut agents).cast(),
        ))?;
        for a in &mut agents {
            let mut context = 0;
            a.context = check(api.rocprofiler_create_context(&mut context)).and_then(|()| {
                check(service.rocprofiler_configure_device_counting_service(
                    context,
                    0,
                    a.id,
                    select,
                    ptr::null_mut(),
                ))?;
                Ok(context)
            });
        }
        Ok((service, agents.into_boxed_slice()))
    });
}

unsafe extern "C" fn metrics(_: u64, counters: *mut u64, count: usize, data: *mut c_void) -> u32 {
    // SAFETY: start supplies this pair for synchronous enumeration. Query the
    // V1 metadata before interpreting the name and number of output records.
    let ids = unsafe { &mut *data.cast::<[u64; 2]>() };
    let api = &SERVICE.get().unwrap().as_ref().unwrap().0;
    for i in 0..count {
        unsafe {
            let id = *counters.add(i);
            let mut info = MaybeUninit::<sys::CounterInfo>::zeroed();
            (*info.as_mut_ptr()).size = size_of::<sys::CounterInfo>() as u64;
            let status = api.rocprofiler_query_counter_info(id, 2, info.as_mut_ptr());
            if status != 0 {
                return status;
            }
            let info = info.assume_init();
            if info.instances == 1
                && !info.name.is_null()
                && let Some(slot) = METRICS.iter().position(|name| *name == CStr::from_ptr(info.name))
            {
                ids[slot] = id;
            }
        }
    }
    0
}

pub(in crate::profiling::activity) struct Sampler {
    service: &'static sys::Api,
    agent: &'static Agent,
    context: u64,
    config: u64,
    ids: [u64; 2],
    started: bool,
    previous: (u64, [f64; 2]),
}

impl Sampler {
    pub(in crate::profiling::activity) fn new(card: &[u8; 16]) -> Result<Self> {
        let (service, agents) = SERVICE.get().unwrap().as_ref().map_err(|e| *e)?;
        // Match PCI identity rather than assuming HIP ordinals == HSA order.
        let pci = CStr::from_bytes_until_nul(card).map_err(|_| Failure("unsupported", 0))?;
        let mut matches = agents
            .iter()
            .filter(|a| a.pci.as_bytes().eq_ignore_ascii_case(pci.to_bytes()));
        let a = matches.next().ok_or(Failure("unsupported", 0))?;
        if matches.next().is_some() {
            return Err(Failure("unsupported", 0));
        }
        let context = a.context?;
        let mut ids = [0u64; 2];
        let mut config = 0;
        // SAFETY: both IDs belong to the selected device. The worker owns
        // this context exclusively until stop, including partial-start cleanup.
        unsafe {
            check(service.rocprofiler_iterate_agent_supported_counters(a.id, metrics, (&raw mut ids).cast()))?;
            if ids.contains(&0) {
                return Err(Failure("unsupported", 0));
            }
            check(service.rocprofiler_create_counter_config(a.id, ids.as_mut_ptr(), ids.len(), &mut config))?;
            Ok(Self {
                service,
                agent: a,
                context,
                config,
                ids,
                started: false,
                previous: (0, [0.; 2]),
            })
        }
    }

    fn sample(&self) -> Result<(u64, [f64; 2])> {
        let api = API.get().unwrap();
        let mut records = [sys::Record::default(); 2];
        let mut count = records.len();
        let (mut before, mut after) = (0, 0);
        let mut values = [f64::NAN; 2];
        // SAFETY: synchronous, two single-instance counters. This waits for
        // the SDK's read, not for the user's stream. No dispatch attribution.
        unsafe {
            check(api.rocprofiler_get_timestamp(&mut before))?;
            check(self.service.rocprofiler_sample_device_counting_service(
                self.context,
                0,
                0,
                records.as_mut_ptr(),
                &mut count,
            ))?;
            check(api.rocprofiler_get_timestamp(&mut after))?;
            if count != records.len() || before > after {
                return Err(Failure("error", 0));
            }
            for record in records {
                if record.agent != self.agent.id || record.dispatch != 0 {
                    return Err(Failure("error", 0));
                }
                let mut id = 0;
                check(
                    self.service
                        .rocprofiler_query_record_counter_id(record.instance, &mut id),
                )?;
                let slot = self
                    .ids
                    .iter()
                    .position(|&expected| id == expected)
                    .ok_or(Failure("error", 0))?;
                values[slot] = record.value;
            }
        }
        Ok((before.midpoint(after), values))
    }
}

impl counters::Sampler for Sampler {
    const METRICS: [&'static CStr; 2] = METRICS;

    fn start(&mut self, _: usize) -> Result<()> {
        self.agent.selected.store(u32::MAX, Ordering::Release);
        self.agent.config.store(self.config, Ordering::Release);
        // SAFETY: start synchronously selects the configuration we just
        // published for this agent's dedicated context.
        check(unsafe { API.get().unwrap().rocprofiler_start_context(self.context) })?;
        self.started = true;
        let selected = self.agent.selected.load(Ordering::Acquire);
        if selected == u32::MAX {
            return Err(Failure("error", 0)); // No selection callback.
        }
        check(selected)?;
        self.previous = self.sample()?;
        Ok(())
    }

    fn read(&mut self, out: &mut Vec<Interval>) -> Result<()> {
        let (end, values) = self.sample()?;
        // These are cumulative. A reset is a gap, but still a new baseline.
        let (start, previous) = std::mem::replace(&mut self.previous, (end, values));
        out.push(Interval {
            start,
            end,
            cycles: std::array::from_fn(|i| values[i] - previous[i]),
        });
        Ok(())
    }

    fn retire(&mut self) -> Result<()> {
        // SAFETY: stop the sole user before retiring the configuration.
        unsafe {
            if self.started {
                check(API.get().unwrap().rocprofiler_stop_context(self.context))?;
            }
            check(self.service.rocprofiler_destroy_counter_config(self.config))
        }
    }
}

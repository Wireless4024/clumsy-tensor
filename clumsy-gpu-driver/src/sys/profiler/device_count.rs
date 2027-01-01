//! ROCprofiler-SDK 1.1.0 agent and device counting ABI, Linux x86-64.
use std::{
    ffi::{
        c_char,
        c_void,
    },
    mem::MaybeUninit,
};

#[repr(C)]
pub struct Agent {
    pub size: u64,
    pub id: u64,
    pub kind: u32,
    _properties: MaybeUninit<[u8; 88]>,
    pub location: u32,
    pub domain: u32,
    _tail: MaybeUninit<[u8; 196]>,
}

#[repr(C)]
pub struct CounterInfo {
    pub size: u64,
    pub id: u64,
    pub name: *const c_char,
    pub details: MaybeUninit<[u8; 48]>,
    pub instances: u64,
    pub dimensions: MaybeUninit<*const c_void>,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Record {
    pub instance: u64,
    pub value: f64,
    pub dispatch: u64,
    pub user: u64,
    pub agent: u64,
}

pub type Agents = unsafe extern "C" fn(u32, *const *const Agent, usize, *mut c_void) -> u32;
pub type Counters = unsafe extern "C" fn(u64, *mut u64, usize, *mut c_void) -> u32;
pub type SetConfig = unsafe extern "C" fn(u64, u64) -> u32;
pub type Select = unsafe extern "C" fn(u64, u64, SetConfig, *mut c_void);

native_api! {
    fn rocprofiler_query_available_agents(version: u32, callback: Agents, size: usize, data: *mut c_void) -> u32;
    fn rocprofiler_iterate_agent_supported_counters(agent: u64, callback: Counters, data: *mut c_void) -> u32;
    fn rocprofiler_query_counter_info(counter: u64, version: u32, info: *mut CounterInfo) -> u32;
    fn rocprofiler_create_counter_config(agent: u64, ids: *mut u64, len: usize, config: *mut u64) -> u32;
    fn rocprofiler_destroy_counter_config(config: u64) -> u32;
    fn rocprofiler_configure_device_counting_service(context: u64, buffer: u64, agent: u64, select: Select, data: *mut c_void) -> u32;
    fn rocprofiler_sample_device_counting_service(context: u64, data: u64, flags: u32, records: *mut Record, count: *mut usize) -> u32;
    fn rocprofiler_query_record_counter_id(instance: u64, id: *mut u64) -> u32;
}

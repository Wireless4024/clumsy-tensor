//! Device PM sampling. No profiling ranges, replay passes or kernel fences.
use super::super::counters::Interval;
use super::{
    Failure,
    Result,
    check,
    load_error,
};
use crate::profiling::record::CUDA_CYCLES as METRICS;
use crate::sys::profiler::pm as sys;
use std::{
    ffi::c_char,
    ptr,
    sync::OnceLock,
};

// Decode one bounded backlog into one image. Splitting a single read across
// full images can yield completed GR values with no interval timestamps.
const SAMPLES: u32 = super::super::LIMIT as u32;

fn names() -> [*const c_char; 2] {
    METRICS.map(|name| name.as_ptr())
}

fn image(bytes: usize) -> Result<Box<[u8]>> {
    // Each image is for two counters and at most SAMPLES time ranges.
    if bytes == 0 || bytes > 16 * 1024 * 1024 {
        return Err(Failure("unsupported", 0));
    }
    Ok(vec![0; bytes].into_boxed_slice())
}

pub(in crate::profiling::activity) struct Sampler {
    api: &'static sys::Api,
    host: sys::Object,
    pm: sys::Object,
    started: bool,
    decoded: usize,
    availability: Box<[u8]>,
    config: Box<[u8]>,
    data: Box<[u8]>,
}

// SAFETY: these are device-wide CUPTI objects, not CUDA contexts. Decode
// may run on a different thread; the registry serializes access and teardown.
unsafe impl Send for Sampler {}

impl Sampler {
    pub(in crate::profiling::activity) fn start(device: usize) -> Result<Self> {
        static API: OnceLock<Result<sys::Api>> = OnceLock::new();
        // SAFETY: the activity collector has checked and retained this CUPTI
        // version. Initialize the global profiler once, not once per device.
        let api = API
            .get_or_init(|| unsafe {
                let api = sys::Api::new("libcupti.so.13").map_err(load_error)?;
                check(api.cuptiProfilerInitialize(&mut sys::Init::default()))?;
                Ok(api)
            })
            .as_ref()
            .map_err(|e| *e)?;
        let mut this = Self {
            api,
            host: ptr::null_mut(),
            pm: ptr::null_mut(),
            started: false,
            decoded: 0,
            availability: Box::default(),
            config: Box::default(),
            data: Box::default(),
        };
        let mut names = names();
        // SAFETY: each block advertises its checked ABI extent. Size queries
        // precede writes; all images stay live until both objects are retired.
        unsafe {
            let mut chip = sys::Chip {
                device,
                ..Default::default()
            };
            check(api.cuptiDeviceGetChipName(&mut chip))?;
            let mut avail = sys::Availability {
                device,
                ..Default::default()
            };
            check(api.cuptiPmSamplingGetCounterAvailability(&mut avail))?;
            this.availability = image(avail.len)?;
            avail.data = this.availability.as_mut_ptr();
            check(api.cuptiPmSamplingGetCounterAvailability(&mut avail))?;
            let mut host = sys::Host {
                kind: 1,
                chip: chip.name,
                available: avail.data,
                ..Default::default()
            };
            check(api.cuptiProfilerHostInitialize(&mut host))?;
            this.host = host.host;
            check(api.cuptiProfilerHostConfigAddMetrics(&mut sys::Metrics {
                host: this.host,
                names: names.as_mut_ptr(),
                count: names.len(),
                ..Default::default()
            }))?;
            let mut size = sys::ConfigSize {
                host: this.host,
                ..Default::default()
            };
            check(api.cuptiProfilerHostGetConfigImageSize(&mut size))?;
            this.config = image(size.len)?;
            let data = this.config.as_mut_ptr();
            check(api.cuptiProfilerHostGetConfigImage(&mut sys::Image {
                object: this.host,
                len: size.len,
                data,
                ..Default::default()
            }))?;
            let mut passes = sys::Passes {
                len: size.len,
                data,
                ..Default::default()
            };
            check(api.cuptiProfilerHostGetNumOfPasses(&mut passes))?;
            if passes.count != 1 {
                return Err(Failure("unsupported", 0));
            }
            let mut enable = sys::Enable {
                device,
                ..Default::default()
            };
            check(api.cuptiPmSamplingEnable(&mut enable))?;
            this.pm = enable.object;
            check(api.cuptiPmSamplingSetConfig(&mut sys::Config {
                object: this.pm,
                len: size.len,
                data,
                buffer: 4 * 1024 * 1024,
                interval: 1_000_000, // GPU time, nanoseconds; preserve oldest and signal overflow.
                trigger: 1,
                append: 0,
                ..Default::default()
            }))?;
            let mut data_size = sys::DataSize {
                object: this.pm,
                names: names.as_mut_ptr(),
                count: names.len(),
                samples: SAMPLES,
                ..Default::default()
            };
            check(api.cuptiPmSamplingGetCounterDataSize(&mut data_size))?;
            this.data = image(data_size.len)?;
            this.reset()?;
            check(api.cuptiPmSamplingStart(&mut sys::Handle {
                object: this.pm,
                ..Default::default()
            }))?;
            this.started = true;
        }
        Ok(this)
    }

    fn reset(&mut self) -> Result<()> {
        self.decoded = 0;
        // SAFETY: the enabled object sized this buffer for the same metrics.
        check(unsafe {
            self.api.cuptiPmSamplingCounterDataImageInitialize(&mut sys::Image {
                object: self.pm,
                len: self.data.len(),
                data: self.data.as_mut_ptr(),
                ..Default::default()
            })
        })
    }

    pub(in crate::profiling::activity) fn stop(&mut self) -> Result<()> {
        // SAFETY: stop before the final decode; keep the PM object enabled.
        check(unsafe {
            self.api.cuptiPmSamplingStop(&mut sys::Handle {
                object: self.pm,
                ..Default::default()
            })
        })?;
        self.started = false;
        Ok(())
    }

    pub(in crate::profiling::activity) fn read(&mut self, out: &mut Vec<Interval>) -> Result<()> {
        let len = self.data.len();
        let data = self.data.as_mut_ptr();
        let mut names = names();
        // SAFETY: decode into the initialized image, evaluate only completed
        // sample indices, then recycle the image. No pointer escapes this call.
        unsafe {
            let mut decode = sys::Decode {
                object: self.pm,
                data,
                len,
                ..Default::default()
            };
            let status = self.api.cuptiPmSamplingDecodeData(&mut decode);
            if decode.overflow != 0 || status == 8 {
                return Err(Failure("overflow", status));
            }
            check(status)?;
            let mut info = sys::Info {
                data,
                len,
                ..Default::default()
            };
            check(self.api.cuptiPmSamplingGetCounterDataInfo(&mut info))?;
            if info.completed > SAMPLES as usize || info.completed < self.decoded {
                return Err(Failure("overflow", 0));
            }
            for index in self.decoded..info.completed {
                let mut range = sys::Sample {
                    object: self.pm,
                    data,
                    len,
                    index,
                    ..Default::default()
                };
                check(self.api.cuptiPmSamplingCounterDataGetSampleInfo(&mut range))?;
                let mut values = [0.; 2];
                check(self.api.cuptiProfilerHostEvaluateToGpuValues(&mut sys::Evaluate {
                    host: self.host,
                    data,
                    len,
                    index,
                    names: names.as_mut_ptr(),
                    count: names.len(),
                    values: values.as_mut_ptr(),
                    ..Default::default()
                }))?;
                out.push(Interval {
                    start: range.start,
                    end: range.end,
                    cycles: values,
                });
            }
            if decode.reason == 1 {
                // COUNTER_DATA_FULL: work beyond this read's budget.
                return Err(Failure("overflow", 0));
            }
            // Preserve a partial live tail, but otherwise give the next read
            // the entire budget. Completed samples can outnumber populated
            // ones; only the actual timestamps can qualify each interval.
            if info.populated > info.completed {
                if !self.started {
                    return Err(Failure("incomplete", 0));
                }
                self.decoded = info.completed;
            } else if info.completed != 0 && self.started {
                self.reset()?;
            }
            Ok(())
        }
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // SAFETY: retire only successfully acquired objects in reverse order,
        // including on partial setup failure. No other owner uses them.
        unsafe {
            let mut pm = sys::Handle {
                object: self.pm,
                ..Default::default()
            };
            if self.started {
                self.api.cuptiPmSamplingStop(&mut pm);
            }
            if !self.pm.is_null() {
                self.api.cuptiPmSamplingDisable(&mut pm);
            }
            if !self.host.is_null() {
                self.api.cuptiProfilerHostDeinitialize(&mut sys::Handle {
                    object: self.host,
                    ..Default::default()
                });
            }
        }
    }
}

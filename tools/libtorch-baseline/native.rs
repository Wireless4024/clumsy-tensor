//! Only descriptors and synchronous byte callbacks cross the optional suite ABI.
//! The bridge owns operation/input selection and the complete execution loop.
use crate::{
    Binding,
    Protocol,
    Recipe,
    records::hash_file,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use serde_json::{
    Value,
    json,
};
use std::{
    collections::BTreeMap,
    ffi::{
        CStr,
        CString,
        c_char,
        c_void,
    },
    os::unix::ffi::OsStrExt,
    path::Path,
};

#[repr(C)]
struct Layout {
    shape: *const i64,
    strides: *const i64,
    rank: usize,
    offset: i64,
    dtype: *const c_char,
}
#[repr(C)]
struct Parameter {
    name: *const c_char,
    value: f64,
}
#[repr(C)]
struct Asset {
    name: *const c_char,
    bytes: usize,
}
#[repr(C)]
struct Source {
    status: *const c_char,
    recipe: *const c_char,
    dtype: *const c_char,
    contract: *const c_char,
    format: *const c_char,
    inputs: *const Layout,
    input_count: usize,
    output_shape: *const i64,
    output_rank: usize,
    assets: *const Asset,
    asset_count: usize,
    output_dtype: *const c_char,
    parameters: *const Parameter,
    parameter_count: usize,
}
#[repr(C)]
struct RawBinding {
    asset: *const c_char,
    hash: *const c_char,
}
#[repr(C)]
struct RawRecipe {
    recipe: *const c_char,
    reference_recipe: *const c_char,
    contract: *const c_char,
    inputs: *const RawBinding,
    input_count: usize,
}
#[repr(C)]
struct RawBuffer {
    asset: *const c_char,
    hash: *const c_char,
    offset: usize,
    bytes: usize,
}
#[repr(C)]
struct RawCandidate {
    recipe: *const RawRecipe,
    reason: *const c_char,
    buffers: *const RawBuffer,
    buffer_count: usize,
    workspace_bytes: usize,
    allocation_bytes: usize,
}
#[repr(C)]
struct RawResult {
    error: *const c_char,
    output: *const c_void,
    output_bytes: usize,
    checked: usize,
    mismatches: usize,
    samples: *const f64,
    sample_count: usize,
    median_us: f64,
    min_us: f64,
    max_us: f64,
}
#[repr(C)]
struct Info {
    name: [c_char; 256],
    uuid: [c_char; 48],
    torch_version: [c_char; 32],
    ordinal: i32,
    driver: i32,
    runtime: i32,
    major: i32,
    minor: i32,
    total_memory: u64,
}
type Load = unsafe extern "C" fn(*mut c_void, usize, *mut c_void, usize) -> i32;
type Save = unsafe extern "C" fn(*mut c_void, usize, *const RawResult) -> i32;
#[repr(C)]
struct Api {
    version: u32,
    error: unsafe extern "C" fn() -> *const c_char,
    configuration: unsafe extern "C" fn() -> *const c_char,
    info: unsafe extern "C" fn(i32, *mut Info) -> i32,
    suite_candidate: unsafe extern "C" fn(*const Source, usize, i32, *mut *mut c_void, *mut *const RawCandidate) -> i32,
    run_suite: unsafe extern "C" fn(
        *mut c_void,
        *const usize,
        usize,
        i32,
        *const Protocol,
        *mut c_void,
        usize,
        *mut f64,
        usize,
        Load,
        Save,
        *mut c_void,
    ) -> i32,
    destroy_suite: unsafe extern "C" fn(*mut c_void),
}
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
    fn dlerror() -> *const c_char;
}
unsafe fn text(value: *const c_char) -> String {
    if value.is_null() {
        return "unknown native error".into();
    }
    unsafe { CStr::from_ptr(value) }.to_string_lossy().into_owned()
}
unsafe fn slice<'a, T>(pointer: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(pointer, len) }
    }
}
fn dimensions(value: &Value) -> Result<Vec<i64>> {
    value
        .as_array()
        .context("expected dimension array")?
        .iter()
        .map(|v| v.as_i64().context("dimension must be an integer"))
        .collect()
}
struct SourceData {
    strings: [CString; 6],
    views: Vec<(Vec<i64>, Vec<i64>, i64, CString)>,
    shape: Vec<i64>,
    assets: Vec<(CString, usize)>,
    parameters: Vec<(CString, f64)>,
}
impl SourceData {
    fn new(row: &Value) -> Result<Self> {
        let strings = [
            &row["status"],
            &row["recipe"],
            &row["case"]["dtype"],
            &row["numerical_contract"],
            &row["assets"]["format"],
            row.get("output_dtype").unwrap_or(&row["case"]["dtype"]),
        ]
        .map(|value| CString::new(value.as_str().unwrap_or("")))
        .into_iter()
        .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut views = Vec::new();
        if let Some(inputs) = row["inputs"].as_array() {
            for layout in inputs {
                let shape = dimensions(&layout["shape"])?;
                let strides = dimensions(&layout["strides"])?;
                ensure!(shape.len() == strides.len(), "shape/stride ranks differ");
                views.push((
                    shape,
                    strides,
                    layout["offset"].as_i64().context("missing element offset")?,
                    CString::new(
                        layout
                            .get("dtype")
                            .unwrap_or(&row["case"]["dtype"])
                            .as_str()
                            .context("missing input dtype")?,
                    )?,
                ));
            }
        }
        let shape = if row["output_shape"].is_array() {
            dimensions(&row["output_shape"])?
        } else {
            Vec::new()
        };
        let mut assets = Vec::new();
        if let Some(values) = row["assets"].as_object() {
            for (name, value) in values {
                if value.is_object() {
                    assets.push((
                        CString::new(name.as_str())?,
                        usize::try_from(value["bytes"].as_u64().context("missing asset byte count")?)?,
                    ));
                }
            }
        }
        let mut parameters = Vec::new();
        if let Some(values) = row["parameters"].as_object() {
            for (name, value) in values {
                let value = value
                    .as_f64()
                    .or_else(|| value.as_bool().map(|value| u8::from(value) as f64))
                    .context("parameter must be numeric or boolean")?;
                ensure!(value.is_finite(), "nonfinite parameter");
                parameters.push((CString::new(name.as_str())?, value));
            }
        }
        // Legacy tanh runs recorded the compiled variant in the input recipe.
        if row["recipe"] == "tanh-v1" && parameters.is_empty() {
            parameters.push((
                CString::new("variant")?,
                row["input_recipe"]["variant"]
                    .as_f64()
                    .context("missing tanh variant")?,
            ));
        }
        Ok(Self {
            strings: strings.try_into().unwrap(),
            views,
            shape,
            assets,
            parameters,
        })
    }
    fn layouts(&self) -> Vec<Layout> {
        self.views
            .iter()
            .map(|(shape, strides, offset, dtype)| Layout {
                shape: shape.as_ptr(),
                strides: strides.as_ptr(),
                rank: shape.len(),
                offset: *offset,
                dtype: dtype.as_ptr(),
            })
            .collect()
    }
    fn assets(&self) -> Vec<Asset> {
        self.assets
            .iter()
            .map(|(name, bytes)| Asset {
                name: name.as_ptr(),
                bytes: *bytes,
            })
            .collect()
    }
    fn parameters(&self) -> Vec<Parameter> {
        self.parameters
            .iter()
            .map(|(name, value)| Parameter {
                name: name.as_ptr(),
                value: *value,
            })
            .collect()
    }
    fn raw(&self, layouts: &[Layout], assets: &[Asset], parameters: &[Parameter]) -> Source {
        Source {
            status: self.strings[0].as_ptr(),
            recipe: self.strings[1].as_ptr(),
            dtype: self.strings[2].as_ptr(),
            contract: self.strings[3].as_ptr(),
            format: self.strings[4].as_ptr(),
            inputs: layouts.as_ptr(),
            input_count: layouts.len(),
            output_shape: self.shape.as_ptr(),
            output_rank: self.shape.len(),
            assets: assets.as_ptr(),
            asset_count: assets.len(),
            output_dtype: self.strings[5].as_ptr(),
            parameters: parameters.as_ptr(),
            parameter_count: parameters.len(),
        }
    }
}
pub struct Buffer {
    pub asset: String,
    pub sha256: String,
    pub offset: usize,
    pub bytes: usize,
}
pub struct Candidate {
    pub recipe: Option<Recipe>,
    pub reason: Option<String>,
    pub buffers: Vec<Buffer>,
    pub workspace_bytes: usize,
    pub allocation_bytes: usize,
}
pub struct CaseResult<'a> {
    pub error: Option<String>,
    pub output: &'a [u8],
    pub checked: usize,
    pub mismatches: usize,
    pub samples: &'a [f64],
    pub median_us: f64,
    pub min_us: f64,
    pub max_us: f64,
}
pub struct Native {
    handle: *mut c_void,
    api: *const Api,
}
impl Native {
    pub fn open(path: &Path) -> Result<Self> {
        let path = CString::new(path.as_os_str().as_bytes())?;
        let handle = unsafe { dlopen(path.as_ptr(), 2) }; // RTLD_NOW, local symbols.
        ensure!(!handle.is_null(), "load LibTorch bridge: {}", unsafe {
            text(dlerror())
        });
        let symbol = unsafe { dlsym(handle, c"libtorch_baseline_api_v3".as_ptr()) };
        if symbol.is_null() {
            let error = unsafe { text(dlerror()) };
            unsafe {
                dlclose(handle);
            }
            anyhow::bail!("load suite bridge API (rebuild the tool): {error}");
        }
        let entry: unsafe extern "C" fn() -> *const Api = unsafe { std::mem::transmute(symbol) };
        let native = Self {
            handle,
            api: unsafe { entry() },
        };
        ensure!(
            !native.api.is_null() && native.api().version == 3,
            "unsupported LibTorch bridge ABI"
        );
        Ok(native)
    }
    fn api(&self) -> &Api {
        unsafe { &*self.api }
    }
    fn check(&self, status: i32) -> Result<()> {
        ensure!(status == 0, "LibTorch: {}", unsafe { text((self.api().error)()) });
        Ok(())
    }
    pub fn execution(&self, ordinal: i32) -> Result<Value> {
        let mut info: Info = unsafe { std::mem::zeroed() };
        self.check(unsafe { (self.api().info)(ordinal, &mut info) })?;
        let maps = std::fs::read_to_string("/proc/self/maps")?;
        let mut libraries = BTreeMap::new();
        let mut cupti = false;
        for line in maps.lines() {
            let Some((_, path)) = line.split_once('/') else {
                continue;
            };
            let path = std::path::PathBuf::from(format!("/{path}"));
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            ensure!(
                !name.starts_with("libpython") && !name.starts_with("libtorch_python"),
                "Python must not be loaded"
            );
            cupti |= name.starts_with("libcupti");
            if name.starts_with("libtorch") || name.starts_with("libc10") {
                libraries.entry(path).or_insert_with(String::new);
            }
        }
        for (path, hash) in &mut libraries {
            *hash = hash_file(path)?;
        }
        let hashes: BTreeMap<_, _> = libraries
            .iter()
            .map(|(p, h)| (p.file_name().unwrap().to_string_lossy().into_owned(), h))
            .collect();
        let environment: BTreeMap<_, _> = [
            "CUDA_VISIBLE_DEVICES",
            "CUDA_LAUNCH_BLOCKING",
            "PYTORCH_CUDA_ALLOC_CONF",
            "PYTORCH_ALLOC_CONF",
        ]
        .into_iter()
        .filter_map(|name| std::env::var(name).ok().map(|value| (name, value)))
        .collect();
        Ok(
            json!({"backend":"cuda","implementation":"libtorch-cpp","torch":unsafe{text(info.torch_version.as_ptr())},
            "native_library_sha256":hashes,"configuration":unsafe{text((self.api().configuration)())},
            "cuda_runtime":info.runtime,"cuda_driver":info.driver,"device":{"name":unsafe{text(info.name.as_ptr())},
                "uuid":unsafe{text(info.uuid.as_ptr())},"ordinal":info.ordinal,"total_memory":info.total_memory,"compute_capability":[info.major,info.minor]},
            "environment":environment,"grad_enabled":false,"autocast":false,"threads":1,"python_loaded":false,"cupti_loaded":cupti}),
        )
    }
    pub fn suite_candidate<'a>(&'a self, rows: &[Value], correctness: bool) -> Result<Suite<'a>> {
        let data = rows.iter().map(SourceData::new).collect::<Result<Vec<_>>>()?;
        let layouts: Vec<_> = data.iter().map(SourceData::layouts).collect();
        let assets: Vec<_> = data.iter().map(SourceData::assets).collect();
        let parameters: Vec<_> = data.iter().map(SourceData::parameters).collect();
        let sources: Vec<_> = data
            .iter()
            .enumerate()
            .map(|(i, source)| source.raw(&layouts[i], &assets[i], &parameters[i]))
            .collect();
        let mut handle = std::ptr::null_mut();
        let mut descriptors = std::ptr::null();
        self.check(unsafe {
            (self.api().suite_candidate)(
                sources.as_ptr(),
                sources.len(),
                i32::from(correctness),
                &mut handle,
                &mut descriptors,
            )
        })?;
        ensure!(!handle.is_null(), "bridge returned an empty suite");
        let mut suite = Suite {
            native: self,
            handle,
            candidates: Vec::new(),
            correctness,
        };
        for raw in unsafe { slice(descriptors, sources.len()) } {
            let recipe = if raw.recipe.is_null() {
                None
            } else {
                let value = unsafe { &*raw.recipe };
                let inputs = unsafe { slice(value.inputs, value.input_count) }
                    .iter()
                    .map(|binding| Binding {
                        asset: unsafe { text(binding.asset) },
                        sha256: unsafe { text(binding.hash) },
                    })
                    .collect();
                Some(Recipe {
                    recipe: unsafe { text(value.recipe) },
                    reference_recipe: unsafe { text(value.reference_recipe) },
                    numerical_contract: unsafe { text(value.contract) },
                    inputs,
                })
            };
            let buffers = unsafe { slice(raw.buffers, raw.buffer_count) }
                .iter()
                .map(|buffer| Buffer {
                    asset: unsafe { text(buffer.asset) },
                    sha256: unsafe { text(buffer.hash) },
                    offset: buffer.offset,
                    bytes: buffer.bytes,
                })
                .collect();
            suite.candidates.push(Candidate {
                recipe,
                reason: if raw.reason.is_null() {
                    None
                } else {
                    Some(unsafe { text(raw.reason) })
                },
                buffers,
                workspace_bytes: raw.workspace_bytes,
                allocation_bytes: raw.allocation_bytes,
            });
        }
        Ok(suite)
    }
}
impl Drop for Native {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.handle);
        }
    }
}
pub struct Suite<'a> {
    native: &'a Native,
    handle: *mut c_void,
    pub candidates: Vec<Candidate>,
    correctness: bool,
}
struct Callbacks<L, S> {
    load: L,
    save: S,
    error: Option<anyhow::Error>,
}
impl<L, S> Callbacks<L, S> {
    fn record(&mut self, result: Result<()>) -> i32 {
        match result {
            Ok(()) => 0,
            Err(error) => {
                if self.error.is_none() {
                    self.error = Some(error);
                }
                1
            }
        }
    }
}
// Callbacks do not retain slices or unwind through C++; the native call is synchronous.
unsafe extern "C" fn load<L, S>(context: *mut c_void, index: usize, bytes: *mut c_void, len: usize) -> i32
where
    L: FnMut(usize, &mut [u8]) -> Result<()>,
    S: FnMut(usize, CaseResult<'_>) -> Result<()>,
{
    let state = unsafe { &mut *context.cast::<Callbacks<L, S>>() };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (state.load)(index, unsafe { std::slice::from_raw_parts_mut(bytes.cast(), len) })
    }))
    .unwrap_or_else(|_| Err(anyhow::anyhow!("input callback panicked")));
    state.record(result)
}
unsafe extern "C" fn save<L, S>(context: *mut c_void, index: usize, raw: *const RawResult) -> i32
where
    L: FnMut(usize, &mut [u8]) -> Result<()>,
    S: FnMut(usize, CaseResult<'_>) -> Result<()>,
{
    let state = unsafe { &mut *context.cast::<Callbacks<L, S>>() };
    let raw = unsafe { &*raw };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (state.save)(
            index,
            CaseResult {
                error: if raw.error.is_null() {
                    None
                } else {
                    Some(unsafe { text(raw.error) })
                },
                output: unsafe { slice(raw.output.cast(), raw.output_bytes) },
                checked: raw.checked,
                mismatches: raw.mismatches,
                samples: unsafe { slice(raw.samples, raw.sample_count) },
                median_us: raw.median_us,
                min_us: raw.min_us,
                max_us: raw.max_us,
            },
        )
    }))
    .unwrap_or_else(|_| Err(anyhow::anyhow!("result callback panicked")));
    state.record(result)
}
impl Suite<'_> {
    pub fn run_suite<L, S>(
        &self,
        selected: &[usize],
        ordinal: i32,
        protocol: &Protocol,
        load_inputs: L,
        save_result: S,
    ) -> Result<()>
    where
        L: FnMut(usize, &mut [u8]) -> Result<()>,
        S: FnMut(usize, CaseResult<'_>) -> Result<()>,
    {
        if selected.is_empty() {
            return Ok(());
        }
        let mut size = 0;
        for &index in selected {
            size = size.max(
                self.candidates
                    .get(index)
                    .context("invalid candidate index")?
                    .workspace_bytes,
            );
        }
        let mut workspace = Vec::new();
        workspace.try_reserve_exact(size)?;
        workspace.resize(size, 0u8);
        let mut samples = vec![0.; if self.correctness { 0 } else { protocol.samples }];
        let mut callbacks = Callbacks {
            load: load_inputs,
            save: save_result,
            error: None,
        };
        let status = unsafe {
            (self.native.api().run_suite)(
                self.handle,
                selected.as_ptr(),
                selected.len(),
                ordinal,
                protocol,
                workspace.as_mut_ptr().cast(),
                workspace.len(),
                samples.as_mut_ptr(),
                samples.len(),
                load::<L, S>,
                save::<L, S>,
                (&mut callbacks as *mut Callbacks<L, S>).cast(),
            )
        };
        if let Some(error) = callbacks.error {
            return Err(error);
        }
        self.native.check(status)
    }
}
impl Drop for Suite<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.native.api().destroy_suite)(self.handle);
        }
    }
}

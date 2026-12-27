//! Common contracts for the optional stream-local vendor GEMM adapters.
//! Native ABI types and calls remain separate for each vendor.
use crate::{
    Error,
    Result,
};
use clumsy_compute::{
    DType,
    nn::{
        Gemm,
        GemmMode,
    },
};
use core::ffi::c_void;

/// Strided products \[M,K\] x \[K,N\], with element strides and fresh row-major output.
/// A/B/D share storage dtype; operation selects multiplication/accumulation.
///
/// For a nonempty `rows × cols` input with strides `[sr, sc]` and batch stride
/// `sb`, the last addressed element relative to its pointer is
/// `(batch_count - 1) * sb + (rows - 1) * sr + (cols - 1) * sc`.
/// The output covers `batch_count * M * N` consecutive output elements.
/// Descriptor checks detect arithmetic overflow, not the sizes of the allocations.
#[derive(Clone, Copy, Debug)]
pub struct Matmul {
    pub lhs: *const c_void,
    pub rhs: *const c_void,
    pub output: *mut c_void,
    pub dtype: DType,
    pub operation: Gemm,
    /// `[M, N, K]`: output rows, output columns, and inner (reduction) dimension.
    pub shape: [u64; 3],
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
    pub batch_count: u64,
    /// LHS/RHS element offsets between matrices; zero broadcasts an input.
    /// Output matrices are contiguous, with a batch stride of M*N.
    pub batch_strides: [u64; 2],
}
/// FP8 input storage with independent dense output precision and tensorwise
/// decode multipliers. Product pointers already address the FP8 payloads, not
/// an encoded header. Each scale points at one initialized device F32 value.
#[derive(Clone, Copy, Debug)]
pub struct ScaledFp8Matmul {
    /// The product dtype describes both inputs; output_dtype describes D.
    pub product: Matmul,
    pub output_dtype: DType,
    pub lhs_scale: *const f32,
    pub rhs_scale: *const f32,
}
/// Dense BF16 product with a packed BF16 bias vector of `shape[1]` elements.
/// Bias is added in the final epilogue before BF16 output conversion. The vendor
/// may reduce partial F32 products through BF16, as for ordinary BF16 matmul.
#[derive(Clone, Copy, Debug)]
pub struct BiasedMatmul {
    pub product: Matmul,
    pub bias: *const c_void,
}
/// Successful vendor enqueues, not attempted selections or custom fallbacks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Stats {
    pub executions: u64,
    /// Matrices covered by those enqueues. One strided call can cover a whole
    /// batch; a single successful unbatched call before fallback cannot.
    pub matrices: u64,
    pub cache_hits: u64,
    pub cached_plans: usize,
    pub workspace_bytes: usize,
}
pub(crate) const WORKSPACE_LIMIT: usize = 32 << 20;
pub(crate) const CACHE_LIMIT: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Matrix {
    pub rows: u64,
    pub cols: u64,
    pub ld: i64,
    pub transposed: bool,
}
fn column_matrix(rows: u64, cols: u64, strides: [u64; 2]) -> Option<Matrix> {
    let [row, col] = strides;
    if (rows <= 1 || row == 1) && (cols <= 1 || col >= rows.max(1)) {
        let ld = if cols <= 1 { rows.max(1) } else { col };
        Some(Matrix {
            rows,
            cols,
            ld: i64::try_from(ld).ok()?,
            transposed: false,
        })
    } else if (cols <= 1 || col == 1) && (rows <= 1 || row >= cols.max(1)) {
        let ld = if rows <= 1 { cols.max(1) } else { row };
        Some(Matrix {
            rows: cols,
            cols: rows,
            ld: i64::try_from(ld).ok()?,
            transposed: true,
        })
    } else {
        None
    }
}
/// A pitched row/column-major matrix can be represented without packing.
pub fn supports_layout(rows: u64, cols: u64, strides: [u64; 2]) -> bool {
    rows == 0 || cols == 0 || column_matrix(rows, cols, strides).is_some()
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Key {
    pub dtype: DType,
    pub output_dtype: DType,
    pub scaled: bool,
    /// Presence selects the bias epilogue; pointer alignment affects its heuristic.
    pub bias_alignment: Option<u32>,
    pub mode: GemmMode,
    pub shape: [u64; 3],
    pub a: Matrix,
    pub b: Matrix,
    pub d: Matrix,
    pub alignment: [u32; 3],
    pub batch_count: i32,
    pub batch_strides: [i64; 3],
}
impl Key {
    pub(crate) fn new(args: &Matmul) -> Result<Option<Self>> {
        Self::with_output(args, args.dtype, false)
    }
    pub(crate) fn with_bias(args: &Matmul, bias: *const c_void) -> Result<Option<Self>> {
        if args.dtype != DType::BF16 {
            return Ok(None);
        }
        let Some(mut key) = Self::new(args)? else {
            return Ok(None);
        };
        if bias.is_null() || !(bias as usize).is_multiple_of(2) {
            return Err(Error::Invalid("biased GEMM requires an aligned BF16 bias"));
        }
        key.bias_alignment = Some(1u32 << (bias as usize).trailing_zeros().min(8));
        Ok(Some(key))
    }
    pub(crate) fn with_output(args: &Matmul, output_dtype: DType, scaled: bool) -> Result<Option<Self>> {
        let [m, n, k] = args.shape;
        if m == 0 || n == 0 || k == 0 || args.batch_count == 0 {
            return Ok(None);
        }
        let Ok(batch_count) = i32::try_from(args.batch_count) else {
            return Ok(None);
        };
        let Some(mode) = args.operation.mode(args.dtype) else {
            return Ok(None);
        };
        let input_width = args.dtype.size_in_bytes() as u64;
        let output_width = output_dtype.size_in_bytes() as u64;
        let output_stride = m.checked_mul(n).ok_or(Error::Invalid("vendor GEMM extent overflow"))?;
        let batch_strides = if batch_count == 1 {
            [0; 3]
        } else {
            [args.batch_strides[1], args.batch_strides[0], output_stride]
        };
        for (rows, cols, strides, batch_stride, width) in [
            (m, k, args.lhs_strides, batch_strides[1], input_width),
            (k, n, args.rhs_strides, batch_strides[0], input_width),
            (m, n, [n, 1], batch_strides[2], output_width),
        ] {
            let bytes = (rows - 1)
                .checked_mul(strides[0])
                .and_then(|x| (cols - 1).checked_mul(strides[1]).and_then(|y| x.checked_add(y)))
                .and_then(|x| {
                    (args.batch_count - 1)
                        .checked_mul(batch_stride)
                        .and_then(|y| x.checked_add(y))
                })
                .and_then(|x| x.checked_add(1))
                .and_then(|x| x.checked_mul(width));
            if !bytes.is_some_and(|x| x <= isize::MAX as u64) {
                return Err(Error::Invalid("vendor GEMM extent overflow"));
            }
        }
        if args.lhs.is_null() || args.rhs.is_null() || args.output.is_null() {
            return Err(Error::Invalid("nonempty vendor GEMM requires nonnull matrices"));
        }
        // D^T = B^T * A^T: all descriptors are column-major, without a copy.
        let Some(a) = column_matrix(n, k, [args.rhs_strides[1], args.rhs_strides[0]]) else {
            return Ok(None);
        };
        let Some(b) = column_matrix(k, m, [args.lhs_strides[1], args.lhs_strides[0]]) else {
            return Ok(None);
        };
        let Some(d) = column_matrix(n, m, [1, n]) else {
            return Ok(None);
        };
        let pointers = [args.rhs as usize, args.lhs as usize, args.output as usize];
        let widths = [input_width, input_width, output_width];
        let alignment = core::array::from_fn(|i| {
            1u32 << (pointers[i] | ((batch_strides[i] * widths[i]) as usize))
                .trailing_zeros()
                .min(8)
        });
        Ok(Some(Self {
            dtype: args.dtype,
            output_dtype,
            scaled,
            bias_alignment: None,
            mode,
            shape: [m, n, k],
            a,
            b,
            d,
            alignment,
            batch_count,
            batch_strides: batch_strides.map(|x| x as i64),
        }))
    }
}
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "cublaslt"), allow(dead_code))] // HIP currently qualifies only Single.
pub(crate) enum Scale {
    Half,
    Single,
    Double,
}
pub(crate) struct Types {
    pub input: u32,
    pub output: u32,
    pub c: u32,
    pub compute: u32,
    pub scale: u32,
    pub scalar: Scale,
}

// The wrappers share ownership/cache mechanics, not ABI layouts or enum values.
// Each invocation uses its own header-generated native types and API methods.
macro_rules! implementation {
    ($backend:ty,$create:ident,$destroy:ident,$desc_create:ident,$desc_destroy:ident,
     $layout_create:ident,$layout_destroy:ident,$layout_set:ident,$batch_count:ident,$batch_stride:ident,
     $pref_create:ident,$pref_destroy:ident,
     $heuristic:ident,$matmul:ident) => {
        /// One reusable handle, descriptor cache and workspace on an existing stream.
        /// It is local to its device owner and cannot be shared across host threads.
        pub struct Handle {
            raw: RawHandle,
            api: &'static sys::Api,
            stream: alloc::rc::Rc<crate::Stream<$backend>>,
            cache: alloc::vec::Vec<(crate::blaslt::Key, Option<Operation>)>,
            workspace: Option<crate::Buffer<$backend, u8>>,
            scales: Option<crate::Buffer<$backend, f32>>,
            c_input: Option<crate::Buffer<$backend, u8>>,
            stats: crate::blaslt::Stats,
        }
        impl Handle {
            pub fn new(stream: alloc::rc::Rc<crate::Stream<$backend>>) -> crate::Result<Self> {
                stream.context().bind_to_thread()?;
                if stream.is_capturing()? {
                    return Err(crate::Error::Unsupported("vendor handle creation during capture"));
                }
                let api = sys::api()?;
                let mut raw = core::ptr::null_mut();
                unsafe {
                    check(api.$create(&mut raw))?;
                }
                Ok(Self {
                    raw,
                    api,
                    stream,
                    cache: alloc::vec::Vec::new(),
                    workspace: None,
                    scales: None,
                    c_input: None,
                    stats: crate::blaslt::Stats::default(),
                })
            }
            pub fn stats(&self) -> crate::blaslt::Stats {
                crate::blaslt::Stats {
                    cached_plans: self.cache.len(),
                    workspace_bytes: self.workspace.as_ref().map_or(0, |x| x.len()),
                    ..self.stats
                }
            }
            /// Enqueue an exact supported storage/accumulator combination.
            /// False means no work was submitted and the caller should use its
            /// custom implementation. Empty/K=0 work is also left to that path.
            /// Allocation, malformed arguments and execution errors are propagated.
            /// # Safety
            /// Supply device addresses in this stream's context, aligned for their
            /// dtype and covering the extents in [`Matmul`](crate::blaslt::Matmul).
            /// Input elements must be initialized and readable; the output must be writable
            /// and disjoint from both inputs. Keep pointer guards through enqueue.
            /// Returning `true` does not mean the GPU has finished. Order prior
            /// producers before the operation, and conflicting uses or frees after
            /// it. Captured addresses must remain valid for every replay that uses them.
            pub unsafe fn matmul(&mut self, args: &crate::blaslt::Matmul) -> crate::Result<bool> {
                unsafe { self.matmul_inner(args, args.dtype, None, None) }
            }
            /// Enqueue BF16 GEMM with bias added before the final BF16 conversion.
            /// Unsupported epilogues/layouts return false without submitting work.
            /// Cached plans rebind the bias address on every call.
            /// # Safety
            /// Matmul's matrix/stream contract applies. Bias covers N initialized,
            /// packed BF16 elements in this context, is disjoint from output, and
            /// remains alive until the stream finishes reading it. Keep its guard
            /// through enqueue; captured addresses remain valid for every replay.
            pub unsafe fn matmul_bias(&mut self, args: &crate::blaslt::BiasedMatmul) -> crate::Result<bool> {
                unsafe { self.matmul_inner(&args.product, args.product.dtype, None, Some(args.bias)) }
            }
            /// Enqueue tensorwise-scaled FP8 operands with F32 computation and
            /// F32/F16/BF16 output. Unsupported format/layout pairs return false.
            /// Reduction and scaling follow the vendor's F32 policy rather than
            /// a prescribed K32 fold or ordering of the two scale multiplies.
            /// Scale addresses are rebound on every call; cached plans do not
            /// acquire ownership of caller headers or assume stable addresses.
            /// # Safety
            /// Matmul's matrix/stream contract applies with output_dtype for D.
            /// Both aligned scale pointers belong to the same context, contain
            /// initialized finite positive decode multipliers, and remain alive
            /// with the input storage until this stream has completed its reads.
            pub unsafe fn matmul_scaled_fp8(&mut self, args: &crate::blaslt::ScaledFp8Matmul) -> crate::Result<bool> {
                if !matches!(
                    args.product.dtype,
                    clumsy_compute::DType::F8E4M3FN | clumsy_compute::DType::F8E5M2
                ) || !matches!(
                    args.output_dtype,
                    clumsy_compute::DType::F32 | clumsy_compute::DType::F16 | clumsy_compute::DType::BF16
                ) {
                    return Ok(false);
                }
                if [args.lhs_scale, args.rhs_scale]
                    .into_iter()
                    .any(|p| p.is_null() || !(p as usize).is_multiple_of(4))
                {
                    return Err(crate::Error::Invalid(
                        "scaled FP8 requires aligned device decode scales",
                    ));
                }
                unsafe {
                    self.matmul_inner(
                        &args.product,
                        args.output_dtype,
                        Some([args.lhs_scale, args.rhs_scale]),
                        None,
                    )
                }
            }
            unsafe fn matmul_inner(
                &mut self,
                args: &crate::blaslt::Matmul,
                output_dtype: clumsy_compute::DType,
                input_scales: Option<[*const f32; 2]>,
                bias: Option<*const core::ffi::c_void>,
            ) -> crate::Result<bool> {
                use crate::blaslt::{
                    Key,
                    Scale,
                };
                let key = if let Some(bias) = bias {
                    Key::with_bias(args, bias)?
                } else if input_scales.is_some() {
                    Key::with_output(args, output_dtype, true)?
                } else {
                    Key::new(args)?
                };
                let Some(key) = key else {
                    return Ok(false);
                };
                let Some(types) = types(&key) else {
                    return Ok(false);
                };
                self.stream.context().bind_to_thread()?;
                let capturing = self.stream.is_capturing()?;
                let index = if let Some(index) = self.cache.iter().position(|(saved, _)| *saved == key) {
                    self.stats.cache_hits += 1;
                    index
                } else {
                    if capturing {
                        return Err(crate::Error::Unsupported(
                            "vendor GEMM plan must be warmed before capture",
                        ));
                    }
                    if args.dtype.size_in_bytes() == 1 && input_scales.is_none() && self.scales.is_none() {
                        self.scales = Some(self.stream.clone_htod(&[1f32])?);
                    }
                    let scale = match &self.scales {
                        Some(buffer) => buffer.device_ptr(&self.stream)?.0 as *const f32,
                        None => core::ptr::null(),
                    };
                    let plan = if key.scaled && !supports_scaled_fp8(self.stream.context())? {
                        None
                    } else {
                        self.prepare(&key, &types, scale, input_scales, bias)?
                    };
                    if self.cache.len() == crate::blaslt::CACHE_LIMIT {
                        self.cache.remove(0);
                    }
                    self.cache.push((key, plan));
                    self.cache.len() - 1
                };
                let Some(plan) = self.cache[index].1.as_ref() else {
                    return Ok(false);
                };
                if let Some([lhs, rhs]) = input_scales {
                    unsafe { configure_input_scales(self.api, plan.descriptor, lhs, rhs)? };
                }
                if let Some(bias) = bias
                    && !unsafe { configure_bias(self.api, plan.descriptor, bias)? }
                {
                    return Ok(false);
                }
                if plan.workspace > self.workspace.as_ref().map_or(0, |x| x.len()) {
                    if capturing {
                        return Err(crate::Error::Unsupported(
                            "vendor GEMM workspace must be prepared before capture",
                        ));
                    }
                    self.workspace = Some(unsafe { self.stream.alloc::<u8>(plan.workspace)? });
                }
                let c_bytes = if types.c != types.output {
                    usize::try_from(
                        key.shape[0]
                            .checked_mul(key.shape[1])
                            .and_then(|x| x.checked_mul(key.batch_count as u64))
                            .and_then(|x| x.checked_mul(2))
                            .ok_or(crate::Error::Invalid("vendor C extent overflow"))?,
                    )
                    .map_err(|_| crate::Error::Invalid("vendor C extent overflow"))?
                } else {
                    0
                };
                if c_bytes > self.c_input.as_ref().map_or(0, |x| x.len()) {
                    if capturing {
                        return Err(crate::Error::Unsupported(
                            "vendor GEMM C storage must be prepared before capture",
                        ));
                    }
                    // beta=0: the library must not read C. Supply a valid separate
                    // FP16 extent for CUDA FP8, whose C/D storage types differ.
                    self.c_input = Some(unsafe { self.stream.alloc::<u8>(c_bytes)? });
                }
                // Cached descriptors can retain a device scale address.
                if let Some(scales) = &self.scales {
                    drop(scales.device_ptr(&self.stream)?);
                }
                let (workspace, _workspace_guard) = match &mut self.workspace {
                    Some(buffer) => buffer.device_ptr_mut(&self.stream)?,
                    None => (0, crate::UseGuard::empty()),
                };
                let (c, _c_guard) = if c_bytes != 0 {
                    self.c_input.as_ref().unwrap().device_ptr(&self.stream)?
                } else {
                    (args.output as u64, crate::UseGuard::empty())
                };
                let one16 = 0x3c00u16;
                let zero16 = 0u16;
                let one32 = 1f32;
                let zero32 = 0f32;
                let one64 = 1f64;
                let zero64 = 0f64;
                let (alpha, beta): (*const core::ffi::c_void, *const core::ffi::c_void) = match types.scalar {
                    Scale::Half => ((&one16 as *const u16).cast(), (&zero16 as *const u16).cast()),
                    Scale::Single => ((&one32 as *const f32).cast(), (&zero32 as *const f32).cast()),
                    Scale::Double => ((&one64 as *const f64).cast(), (&zero64 as *const f64).cast()),
                };
                let [a, b, c_layout, d] = plan.layouts;
                unsafe {
                    #[cfg(feature = "fastrace")]
                    let mut gpu = crate::profiling::gpu_span(&self.stream, "vendor", "vendor.matmul");
                    let result = check(self.api.$matmul(
                        self.raw,
                        plan.descriptor,
                        alpha,
                        args.rhs,
                        a,
                        args.lhs,
                        b,
                        beta,
                        c as *const core::ffi::c_void,
                        c_layout,
                        args.output,
                        d,
                        plan.algorithm.as_ref().unwrap(),
                        workspace as *mut core::ffi::c_void,
                        plan.workspace,
                        self.stream.raw().cast(),
                    ));
                    #[cfg(feature = "fastrace")]
                    if result.is_err() {
                        gpu.submission_failed();
                    }
                    result?;
                }
                self.stats.executions += 1;
                self.stats.matrices += args.batch_count;
                Ok(true)
            }
            fn prepare(
                &self,
                key: &crate::blaslt::Key,
                types: &crate::blaslt::Types,
                scale: *const f32,
                input_scales: Option<[*const f32; 2]>,
                bias: Option<*const core::ffi::c_void>,
            ) -> crate::Result<Option<Operation>> {
                let mut plan = Operation {
                    api: self.api,
                    stream: self.stream.clone(),
                    descriptor: core::ptr::null_mut(),
                    layouts: [core::ptr::null_mut(); 4],
                    preference: core::ptr::null_mut(),
                    algorithm: None,
                    workspace: 0,
                };
                unsafe {
                    let status = self
                        .api
                        .$desc_create(&mut plan.descriptor, types.compute as _, types.scale as _);
                    if unsupported(status) {
                        return Ok(None);
                    }
                    check(status)?;
                    for (index, matrix, dtype) in [
                        (0, key.a, types.input),
                        (1, key.b, types.input),
                        (2, key.d, types.c),
                        (3, key.d, types.output),
                    ] {
                        let status = self.api.$layout_create(
                            &mut plan.layouts[index],
                            dtype as _,
                            matrix.rows,
                            matrix.cols,
                            matrix.ld,
                        );
                        if unsupported(status) {
                            return Ok(None);
                        }
                        check(status)?;
                        if key.batch_count > 1 {
                            let stride = key.batch_strides[index.min(2)];
                            let status = self.api.$layout_set(
                                plan.layouts[index],
                                sys::$batch_count,
                                (&key.batch_count as *const i32).cast(),
                                core::mem::size_of::<i32>(),
                            );
                            if unsupported(status) {
                                return Ok(None);
                            }
                            check(status)?;
                            let status = self.api.$layout_set(
                                plan.layouts[index],
                                sys::$batch_stride,
                                (&stride as *const i64).cast(),
                                core::mem::size_of::<i64>(),
                            );
                            if unsupported(status) {
                                return Ok(None);
                            }
                            check(status)?;
                        }
                    }
                    check(self.api.$pref_create(&mut plan.preference))?;
                    configure(
                        self.api,
                        plan.descriptor,
                        plan.preference,
                        key,
                        scale,
                        input_scales,
                    )?;
                    // The heuristic reads bias alignment from this address.
                    if let Some(bias) = bias
                        && !configure_bias(self.api, plan.descriptor, bias)?
                    {
                        return Ok(None);
                    }
                    let [a, b, c, d] = plan.layouts;
                    let mut results: [core::mem::MaybeUninit<Heuristic>; 16] =
                        core::array::from_fn(|_| core::mem::MaybeUninit::uninit());
                    let mut count = 0;
                    let status = self.api.$heuristic(
                        self.raw,
                        plan.descriptor,
                        a,
                        b,
                        c,
                        d,
                        plan.preference,
                        results.len() as i32,
                        results.as_mut_ptr().cast(),
                        &mut count,
                    );
                    if unsupported(status) {
                        return Ok(None);
                    }
                    check(status)?;
                    if count < 0 || count as usize > results.len() {
                        return Err(crate::Error::Invalid("vendor heuristic count out of bounds"));
                    }
                    for result in &results[..count as usize] {
                        let result = result.assume_init_ref();
                        if result.state != SUCCESS || result.workspaceSize > crate::blaslt::WORKSPACE_LIMIT {
                            continue;
                        }
                        if !accept(self.api, &result.algo, key)? {
                            continue;
                        }
                        plan.algorithm = Some(result.algo);
                        plan.workspace = result.workspaceSize;
                        return Ok(Some(plan));
                    }
                }
                Ok(None)
            }
        }
        impl Drop for Handle {
            fn drop(&mut self) {
                self.cache.clear();
                let context = self.stream.context();
                context.record_err(
                    context
                        .bind_raw()
                        .and_then(|()| unsafe { check(self.api.$destroy(self.raw)) }),
                );
            }
        }
        // Descriptors are host metadata; queued work retains only device addresses.
        struct Operation {
            api: &'static sys::Api,
            stream: alloc::rc::Rc<crate::Stream<$backend>>,
            descriptor: RawDescriptor,
            layouts: [RawLayout; 4],
            preference: RawPreference,
            algorithm: Option<Algorithm>,
            workspace: usize,
        }
        impl Drop for Operation {
            fn drop(&mut self) {
                let context = self.stream.context();
                let api = self.api;
                context.record_err(context.bind_raw().and_then(|()| unsafe {
                    if !self.preference.is_null() {
                        context.record_err(check(api.$pref_destroy(self.preference)));
                    }
                    for layout in self.layouts.into_iter().rev() {
                        if !layout.is_null() {
                            context.record_err(check(api.$layout_destroy(layout)));
                        }
                    }
                    if !self.descriptor.is_null() {
                        context.record_err(check(api.$desc_destroy(self.descriptor)));
                    }
                    Ok(())
                }));
            }
        }
    };
}
pub(crate) use implementation;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_preserves_pitched_transposed_and_singleton_views() {
        for (rows, cols, strides) in [
            (2, 3, [5, 1]),
            (3, 2, [1, 5]),
            (1, 7, [0, 1]),
            (7, 1, [1, 0]),
            (1, 7, [0, 2]),
            (7, 1, [2, 0]),
            (1, 1, [0, 0]),
        ] {
            let matrix = column_matrix(rows, cols, strides).unwrap();
            for row in 0..rows {
                for col in 0..cols {
                    let offset = if matrix.transposed {
                        col + row * matrix.ld as u64
                    } else {
                        row + col * matrix.ld as u64
                    };
                    assert_eq!(offset, row * strides[0] + col * strides[1]);
                }
            }
        }
        for strides in [[7, 2], [0, 0], [1, 1], [2, 1]] {
            assert!(!supports_layout(2, 3, strides));
        }
        assert!(!supports_layout(2, 3, [u64::MAX, 1]));
    }
    #[test]
    fn batches_preserve_extent_alignment_and_cache_identity() {
        let mut args = Matmul {
            lhs: 256usize as *const _,
            rhs: 512usize as *const _,
            output: 768usize as *mut _,
            dtype: DType::BF16,
            operation: Gemm::default(),
            shape: [16, 16, 32],
            lhs_strides: [32, 1],
            rhs_strides: [1, 32],
            batch_count: 3,
            batch_strides: [528, 512],
        };
        let key = Key::new(&args).unwrap().unwrap();
        assert_eq!(key.batch_count, 3);
        assert_eq!(key.batch_strides, [512, 528, 256]);
        assert_eq!(key.alignment, [256, 32, 256]);
        args.batch_strides[0] = 529;
        let pitched = Key::new(&args).unwrap().unwrap();
        assert_ne!(key, pitched);
        assert_eq!(pitched.alignment[1], 2);
        args.batch_strides = [0, 512];
        assert_eq!(Key::new(&args).unwrap().unwrap().batch_strides, [512, 0, 256]);
        args.batch_count = 2;
        assert_ne!(key, Key::new(&args).unwrap().unwrap());
        args.batch_strides[0] = u64::MAX;
        assert!(Key::new(&args).is_err());
        args.batch_count = 1;
        assert_eq!(Key::new(&args).unwrap().unwrap().batch_strides, [0; 3]);
    }
    #[test]
    fn scaled_fp8_keys_use_dense_output_width_and_scale_mode() {
        let mut args = Matmul {
            lhs: 256usize as *const _,
            rhs: 512usize as *const _,
            output: 768usize as *mut _,
            dtype: DType::F8E4M3FN,
            operation: Gemm::default(),
            shape: [3, 5, 16],
            lhs_strides: [16, 1],
            rhs_strides: [1, 16],
            batch_count: 2,
            batch_strides: [48, 80],
        };
        let half = Key::with_output(&args, DType::F16, true).unwrap().unwrap();
        let float = Key::with_output(&args, DType::F32, true).unwrap().unwrap();
        assert_eq!(half.alignment, [16, 16, 2]);
        assert_eq!(float.alignment, [16, 16, 4]);
        assert_ne!(half, float);
        assert_ne!(half, Key::with_output(&args, DType::F16, false).unwrap().unwrap());
        assert_ne!(half, Key::with_output(&args, DType::BF16, true).unwrap().unwrap());

        // An extent can fit FP8 storage while overflowing its dense output.
        args.shape = [1, isize::MAX as u64 / 2 + 1, 1];
        args.lhs_strides = [1, 1];
        args.rhs_strides = [args.shape[1], 1];
        args.batch_count = 1;
        assert!(Key::new(&args).unwrap().is_some());
        assert!(Key::with_output(&args, DType::F32, true).is_err());
    }
}

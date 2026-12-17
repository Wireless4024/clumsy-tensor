use super::{
    Format,
    TypedResource,
};
use anyhow::{
    Context as _,
    Result,
    ensure,
};
use clumsy_compute::{
    DType,
    DynLayout,
    nn::Gemm,
    ops::Binary,
    shader_arg::{
        ShaderArg,
        ShaderArgSink,
        ShaderForm,
    },
};

/// A declared scalar that configures a semantic operation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
}

/// Pointer-free logical interpretation of a bound physical range. Format is the
/// allocation's physical representation. A checked dense reinterpret may use a
/// different value_dtype; its layout and logical_offset use that value's width.
/// Encoded data retains its header/base and uses logical_offset inside its codec;
/// value_dtype may differ from the format's decode-default scalar type.
#[derive(Clone, Copy)]
pub struct TensorSpec<'a> {
    pub format: Format,
    pub value_dtype: DType,
    pub layout: &'a DynLayout,
    pub logical_offset: usize,
}
impl TensorSpec<'_> {
    fn validate<B>(&self, resource: &TypedResource<B>) -> Result<()> {
        ensure!(
            self.format == resource.spec.format(),
            "physical format differs from allocation"
        );
        if matches!(self.format, Format::Dense(_)) {
            let elements = if self.layout.numel() == 0 {
                0
            } else {
                self.logical_offset
                    .checked_add(self.layout.span_elements())
                    .ok_or_else(|| anyhow::anyhow!("logical extent overflows"))?
            };
            ensure!(
                self.value_dtype
                    .storage_bytes(elements)
                    .is_some_and(|bytes| bytes <= resource.bytes),
                "logical view exceeds resource bytes"
            );
        }
        // Encoded codec/header validation is performed by the operation's caller
        // and backend. Bytes alone cannot infer a valid logical origin/shape.
        Ok(())
    }
}

/// Resources are ordered lhs, rhs, output. Parameters preserve configuration
/// beyond Binary identity (for example division's policy/rounding). A backend
/// must handle or reject them, never silently substitute its default operation.
/// Built-in Div uses `[Value::U32(policy as u32), Value::U32(rounding as u32)]`
/// from [`clumsy_compute::ops::Policy`] and [`clumsy_compute::ops::Rounding`].
/// The other built-in operations use an empty parameter slice.
pub struct BinaryOperation<'a> {
    pub operation: Binary,
    pub parameters: &'a [Value],
    pub prepared: &'a crate::binary::Prepared,
    pub tensors: [TensorSpec<'a>; 3],
}
/// Semantic matmul is offered before native kernel/vendor selection. The same
/// PreparedMatmul owns validated shapes/strides; Gemm retains precision choices.
pub struct MatmulOperation<'a> {
    pub policy: Gemm,
    pub prepared: &'a crate::nn::PreparedMatmul,
    pub tensors: [TensorSpec<'a>; 3],
}
/// One view field of a kernel packet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KernelView {
    /// Index of the backing resource in the invocation's resource list.
    pub resource: usize,
    /// Byte position of the view's field in the packet.
    pub position: u32,
}

/// A registered kernel entry launched with its own argument packet, in the
/// shader argument form of [`clumsy_compute::shader_arg`]: the packet's bytes
/// in the host `repr(C)` layout, padded to whole words. Each view field holds
/// the view's byte offset within the resource that backs it, as a
/// little-endian `u64`, and `views` lists those fields in binding order. A
/// backend derives its own bindings or addresses from the resources, for
/// example with [`Self::rebased`]; it never reads a native pointer.
///
/// `work_items` is the entry's logical work, as its admission predicate
/// counts it. A launch policy needs a native driver's device facts, so the
/// backend chooses the launch that covers the work. [`KernelPacket`] builds
/// this operation.
pub struct KernelOperation<'a> {
    /// The module whose variant holds the entry, when the caller names one.
    /// A backend whose entries live in its module variants answers `supports`
    /// from that variant; one that implements its entries itself ignores it.
    pub module: Option<&'a crate::Module>,
    pub entry: &'static str,
    pub packet: &'a [u8],
    pub views: &'a [KernelView],
    pub work_items: u64,
    /// A required future launch, with a fresh output of this many bytes.
    /// Check static device limits during `supports`, not just whether the
    /// entry is published. This is not a reservation of memory or resources.
    pub required_output_bytes: Option<usize>,
    decodes: fn(&[u8]) -> bool,
}
impl KernelOperation<'_> {
    /// The packet with each view field replaced by `origin(view, offset)`,
    /// where `offset` is the view's byte offset within its resource.
    pub fn rebased(&self, mut origin: impl FnMut(&KernelView, u64) -> Result<u64>) -> Result<Vec<u8>> {
        let mut bytes = self.packet.to_vec();
        for view in self.views {
            let field = view_field(&mut bytes, view.position)?;
            *field = origin(view, u64::from_le_bytes(*field))?.to_le_bytes();
        }
        Ok(bytes)
    }
    /// Whether a shader entry rebuilds its packet from `packet`, the rebased
    /// bytes in which each view field holds the view's byte offset in its
    /// binding. An entry that cannot returns without running its kernel, so
    /// a backend that hands the bytes to a shader refuses the launch instead.
    pub fn decodes(&self, packet: &[u8]) -> bool {
        (self.decodes)(packet)
    }
}

/// A view field is the eight bytes of a `Global` at its natural alignment.
fn view_field(packet: &mut [u8], position: u32) -> Result<&mut [u8; 8]> {
    let position = position as usize;
    packet
        .get_mut(position..)
        .and_then(|tail| tail.first_chunk_mut())
        .filter(|_| position.is_multiple_of(8))
        .context("kernel view field is outside the packet or misaligned")
}

/// An owned kernel packet in the form [`KernelOperation`] borrows.
pub struct KernelPacket {
    bytes: Vec<u8>,
    views: Vec<KernelView>,
    decodes: fn(&[u8]) -> bool,
}
impl KernelPacket {
    /// Encode `args`, whose view handles each hold the view's byte offset
    /// within its resource. `resources` names those resources in field order.
    pub fn new<A: ShaderArg>(args: &A, resources: &[usize]) -> Result<Self> {
        let mut remaining = resources.iter();
        let packet = Self::resolved(ShaderForm::of(), args, |offset| {
            let resource = remaining
                .next()
                .context("kernel packet has more views than resources")?;
            Ok((*resource, offset))
        })?;
        ensure!(
            remaining.next().is_none(),
            "kernel packet has fewer views than resources"
        );
        Ok(packet)
    }

    /// Encode `args`, whose view handles hold addresses that only `resolve`
    /// understands: it maps each one, in field order, to the view's resource
    /// and byte offset there. A launcher that builds one packet for every
    /// device binds stand-in addresses and resolves them here.
    pub fn resolved<A>(
        form: ShaderForm<A>,
        args: &A,
        resolve: impl FnMut(u64) -> Result<(usize, u64)>,
    ) -> Result<Self> {
        struct Recorder<'a, R> {
            bytes: &'a mut [u8],
            views: Vec<KernelView>,
            resolve: R,
            failure: Option<anyhow::Error>,
        }
        impl<R: FnMut(u64) -> Result<(usize, u64)>> ShaderArgSink for Recorder<'_, R> {
            fn write(&mut self, byte: u32, bytes: &[u8]) {
                ShaderArgSink::write(self.bytes, byte, bytes);
            }
            fn view(&mut self, byte: u32, address: u64) {
                match (self.resolve)(address) {
                    Ok((resource, offset)) => {
                        self.write(byte, &offset.to_le_bytes());
                        self.views.push(KernelView {
                            resource,
                            position: byte,
                        });
                    }
                    Err(error) => {
                        self.failure.get_or_insert(error);
                    }
                }
            }
        }
        let mut bytes = vec![0; size_of::<A>().next_multiple_of(4)];
        let mut recorder = Recorder {
            bytes: &mut bytes,
            views: Vec::with_capacity(form.views() as usize),
            resolve,
            failure: None,
        };
        form.encode(args, &mut recorder);
        let Recorder { views, failure, .. } = recorder;
        match failure {
            Some(error) => Err(error),
            None => Ok(Self {
                bytes,
                views,
                decodes: form.decoder(),
            }),
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn views(&self) -> &[KernelView] {
        &self.views
    }
    /// The launch of `module`'s `entry` with this packet over `work_items`
    /// logical work.
    pub fn operation<'a>(
        &'a self,
        module: Option<&'a crate::Module>,
        entry: &'static str,
        work_items: u64,
    ) -> Operation<'a> {
        self.describe(module, entry, work_items, None)
    }
    /// Ask whether this device can run a later pass before committing to it.
    /// An ordinary launch can defer capability checks until preparation.
    pub fn requirement<'a>(
        &'a self,
        module: &'a crate::Module,
        entry: &'static str,
        work_items: u64,
        output_bytes: usize,
    ) -> Operation<'a> {
        self.describe(Some(module), entry, work_items, Some(output_bytes))
    }
    fn describe<'a>(
        &'a self,
        module: Option<&'a crate::Module>,
        entry: &'static str,
        work_items: u64,
        required_output_bytes: Option<usize>,
    ) -> Operation<'a> {
        Operation::Kernel(KernelOperation {
            module,
            entry,
            packet: &self.bytes,
            views: &self.views,
            work_items,
            required_output_bytes,
            decodes: self.decodes,
        })
    }
}

pub enum Operation<'a> {
    Binary(BinaryOperation<'a>),
    Matmul(MatmulOperation<'a>),
    Kernel(KernelOperation<'a>),
}
impl Operation<'_> {
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Binary(_) => "binary",
            Self::Matmul(_) => "matmul",
            Self::Kernel(call) => call.entry,
        }
    }
    pub(super) fn validate<B>(&self, resources: &[TypedResource<B>], has_module: bool) -> Result<()> {
        let tensors = match self {
            Self::Binary(call) => Some(&call.tensors),
            Self::Matmul(call) => Some(&call.tensors),
            Self::Kernel(call) => {
                ensure!(has_module, "kernel invocation requires its loaded module");
                ensure!(call.packet.len().is_multiple_of(4), "kernel packet is not whole words");
                for view in call.views {
                    ensure!(view.resource < resources.len(), "kernel view names a missing resource");
                    let position = view.position as usize;
                    ensure!(
                        position.is_multiple_of(8)
                            && position.checked_add(8).is_some_and(|end| end <= call.packet.len()),
                        "kernel view field is outside the packet or misaligned"
                    );
                }
                None
            }
        };
        if let Some(tensors) = tensors {
            ensure!(!has_module, "semantic operation does not take a shader module");
            ensure!(
                resources.len() == 3,
                "binary/matmul needs lhs, rhs and output resources"
            );
            ensure!(
                resources[0].access.reads() && resources[1].access.reads(),
                "semantic inputs require read access"
            );
            ensure!(resources[2].access.writes(), "semantic output requires write access");
            for (tensor, resource) in tensors.iter().zip(resources) {
                tensor.validate(resource)?;
            }
        }
        Ok(())
    }
}

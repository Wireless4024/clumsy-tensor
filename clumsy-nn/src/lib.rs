#![allow(async_fn_in_trait)]
//! Named state, typed factories, and JSON-described graphs over ordinary Tensor operations.
//! Serialization is model construction, not an autograd tape or native-code loader.
//! CPU/GPU storage and training follow Tensor's explicit dtype/operator capabilities.
//!
//! ```
//! use clumsy_nn::{builtin, *};
//! # clumsy_runtime::block_on(async {
//! let registry = ModuleRegistry::with_builtins()?;
//! let spec = ModelSpec::new(builtin::upowi(3)?, DType::F32);
//! let model = Model::build(spec, VarStore::new(), Device::Cpu, &registry, clumsy_nn::Rng::new(0)).await?;
//! let bytes = model.to_safetensors().await?;
//! let loaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
//! assert_eq!(loaded.forward(&[Tensor::from_slice(&[2f32], &[]) ?]).await?[0].as_slice::<f32>()?, [8.]);
//! # Ok::<(), clumsy_nn::Error>(())
//! # })?;
//! # Ok::<(), clumsy_nn::Error>(())
//! ```

pub mod action;
mod activation;
mod adaptation;
mod batch;
pub mod builtin;
pub mod capture;
mod checkpoint;
mod conv;
mod embedding;
mod graph;
mod groups;
mod held;
mod linear;
mod lora;
pub mod mesh;
mod model;
mod module;
mod moe;
mod norm;
pub mod npy;
pub mod optim;
mod parameters;
pub mod peft;
mod placement;
pub mod resource;
mod sequential;
mod signature;
mod store;
pub mod tuning;
mod value;
mod var_builder;
mod weights;

pub use action::DiscreteAction;
pub use activation::Activation;
pub use clumsy_compute::Literal;
pub use clumsy_tensor::amp;
pub use clumsy_tensor::file_io;
pub use clumsy_tensor::file_io::{
    IoOptions,
    IoPolicy,
    IoProvider,
};
pub use clumsy_tensor::memory;
pub use clumsy_tensor::operation::{
    checkpoint as activation_checkpoint,
    normalization,
    rotary_split_half,
};
#[cfg(feature = "ggml")]
pub use clumsy_tensor::paged::Q8PagedKv;
pub use clumsy_tensor::paged::{
    Bf16PagedKv,
    EncodedCodec,
    EncodedExport,
    EncodedHistory,
    EncodedImport,
    EncodedLayout,
    EncodedParameters,
    EncodedRange,
    F32PagedKv,
    Fp8PagedKv,
    KvSequence,
    PagedBatch,
    PagedEncoding,
    PagedKv,
    ParameterExport,
    TurboQuantPagedKv,
    attention_capacity_limit,
    sdpa,
    sdpa_masked_noncausal,
    sdpa_masked_window,
    sdpa_noncausal,
    sdpa_padded_prefix,
};
pub use clumsy_tensor::profiling;
pub use clumsy_tensor::spectral;
pub use clumsy_tensor::{
    BF16,
    CompletionMode,
    DType,
    Device,
    DeviceOptions,
    DeviceRef,
    Direct,
    Error,
    Fp8Scale,
    ProjectionInput,
    QuantizedFormat,
    QuantizedType,
    Result,
    Rng,
    Tensor,
    TensorMut,
    TensorOutputs,
    U24,
};
pub use clumsy_tensor::{
    Conv1dConfig,
    Conv1dPadding,
    Conv2dConfig,
    ConvTranspose1dConfig,
};
pub use clumsy_tensor::{
    DTypeCapabilities,
    OptimizerStateFormat,
};
pub use clumsy_tensor::{
    FileBacking,
    FileChecksum,
    ReadRange,
    StoredBytes,
    StoredTensor,
    TransferCapacity,
    TransferJob,
    TransferLimits,
    TransferQueue,
    TransferStats,
    WriteRange,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
pub use clumsy_tensor::{
    NativeGraph,
    NativeGraphCapture,
};
pub use clumsy_tensor::{
    capture_scope,
    no_grad,
};
pub use conv::{
    Conv,
    ConvKernel,
    ConvOptions,
};
pub use groups::{
    ResidencyGroup,
    ResidencyGroups,
};
pub use held::{
    Held,
    HeldAxis,
};
pub use parameters::{
    ExactDecayMultiplier,
    FullRank,
    NamedVar,
    ParameterDecay,
    ParameterGeometry,
    ParameterOptions,
    ParameterPolicy,
    Parameters,
    SelectedParameter,
    WeightKinds,
};
pub use placement::{
    AdmittedResident,
    CacheEntry,
    CacheStats,
    EncodingPolicy,
    ExecutionGroup,
    ExportCancelled,
    ExportControl,
    ExportDecision,
    ExportObserver,
    ExportOptions,
    ExportPlan,
    ExportReport,
    ExportRequest,
    ExportStage,
    ExportStatus,
    ExportTensorPlan,
    MergedWeight,
    Placement,
    PlacementFormat,
    PlacementOwner,
    PlacementProfile,
    PlacementRule,
    PlacementSelector,
    PlacementStats,
    PointwiseLora,
    QatExport,
    Residency,
    ResidencyState,
    ResidentPlan,
    ResolvedBlock,
    ResolvedGroup,
    ResolvedPlacement,
    Weight,
    WeightBlocks,
    WeightLease,
};
pub use placement::{
    ExecutionCluster,
    PreparedExecution,
    ResolvedCluster,
    StreamingPlan,
    StreamingReport,
    StreamingUnit,
};
pub use placement::{
    LoadOptions,
    LoadingStats,
    PreparedGroup,
    WeightLoader,
};
pub use store::{
    Role,
    StateAliases,
    StateInfo,
    VarStore,
};
pub use value::{
    Fan,
    Init,
};
pub use var_builder::{
    Backend,
    BackendInfo,
    Initialization,
    Request,
    VarBuilder,
    WeightOptions,
};

pub use adaptation::{
    LoraBinding,
    LoraPlan,
};
pub use batch::BatchBuffer;
pub use checkpoint::{
    STATE_METADATA_KEY,
    SavedState,
    save_plain_safetensors,
};
pub use clumsy_nn_macros::{
    ModelConfiguration,
    module,
};
#[doc(hidden)]
pub mod model_configuration;
pub use embedding::{
    Embedding,
    EmbeddingConfig,
    embedding,
};
pub use graph::{
    Graph,
    GraphConfig,
    GraphNode,
    InputSpec,
    ValueRef,
};
pub use linear::{
    Linear,
    LinearBuilder,
    LinearConfig,
    linear,
    linear_b,
    with_linear_init,
};
pub use lora::{
    LoraConfig,
    LoraFactors,
    LoraState,
};
pub use model::archive::{
    ArchiveMetadata,
    ArchiveReadStats,
    BlockMetadata,
    BlockRegion,
    HfFp8Config,
    MetadataArray,
    MetadataError,
    MetadataSizes,
    MetadataSource,
    MetadataValue,
    SamplingHints,
    SourceArchive,
    SourceRange,
    SourceShard,
    SourceTensor,
    TransformerCheckpointRecord,
    is_asset_path,
};
pub use model::{
    LoadMode,
    MODEL_METADATA_KEY,
    Model,
    ModelSpec,
    PlacementInventory,
    Sidecar,
};
pub use module::{
    DynModule,
    Module,
    ModuleConfiguration,
    ModuleImpl,
    ModuleOutput,
    ModuleParameters,
    ModuleRegistry,
    ModuleSpec,
    SerializableModule,
};
pub use moe::PipelineStats;
pub use moe::{
    ExpertChoice,
    ExpertRouting,
    MoeStats,
    RoutedOutput,
};
pub use norm::{
    LayerNorm,
    NormConfig,
    RmsNorm,
    layer_norm,
    rms_norm,
};
pub use optim::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    MasterWeights,
    MomentFormat,
    MomentPolicy,
    Muon,
    MuonConfig,
    NewtonCg,
    NewtonCgConfig,
    NewtonCgReport,
    NewtonCgStatus,
    Schedule,
    SchedulePoint,
    Sgd,
    SgdConfig,
    StepControls,
    StepSchedules,
};
pub use sequential::{
    Sequential,
    SequentialConfig,
    seq,
};
pub use signature::{
    PortNames,
    Signature,
};

#[cfg(feature = "ggml")]
pub use model::archive::{
    GgufArchive,
    GgufTensor,
};

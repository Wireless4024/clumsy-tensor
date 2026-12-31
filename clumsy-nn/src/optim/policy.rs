//! Independent physical state and authoritative-weight choices.
use super::*;
/// Storage for AdamW's running gradient averages.
///
/// The first moment averages gradients; the second averages squared gradients.
/// Both survive optimizer steps and calls to `GradStore::reset`.
/// This policy chooses their retained representation;
/// learning rate, betas, epsilon and weight decay remain [`AdamWConfig`] choices.
/// Parameter dtype, gradient dtype and [`MasterWeights`] are independent.
///
/// Each parameter's format is resolved when the optimizer is constructed and
/// saved with its state. A resumed optimizer must keep the saved storage options;
/// changing this enum is not an in-place state conversion.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MomentPolicy {
    /// Use BNB8 when the parameter supports it, otherwise dense moments.
    ///
    /// This default has no size threshold. Current BNB8 support requires native
    /// F32/BF16 parameters and F32 working precision; even a supported scalar
    /// selects BNB8. This capability choice does not guarantee that a particular
    /// backend provides every kernel needed for the optimizer step.
    ///
    /// Blocks follow the whole parameter in row-major order, 256 elements at a
    /// time with a possibly shorter last block. A [cut](crate::Held) in storage
    /// that splits one between updaters is refused, not converted to dense.
    #[default]
    Auto,
    /// Keep two ordinary moment buffers in the optimizer's working dtype.
    ///
    /// For F32 working precision the retained moments cost eight bytes per
    /// parameter element, before allocator overhead. This avoids BNB8 encoding
    /// error and makes a useful reference for small examples or comparisons.
    /// It does not change the execution device or the optimizer coefficients.
    Dense,
    /// Use BNB8 at or above an explicit per-parameter size threshold.
    ///
    /// Smaller parameters keep dense working-dtype moments. Unlike [`Self::Auto`],
    /// an enabled parameter meeting the threshold must support BNB8 or optimizer
    /// construction returns an error. There is no implicit threshold default.
    /// The same block boundaries as [`Self::Auto`] apply.
    Bnb8 {
        /// Inclusive minimum size of the whole parameter, not the part held locally.
        min_elements: u64,
    },
}
/// Which copy of a parameter remains authoritative between optimizer steps.
///
/// This choice is independent of [`MomentPolicy`]: dense and BNB8 moments can
/// both be paired with a working-precision master weight.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MasterWeights {
    /// Update the model parameter directly, retaining no separate master copy.
    #[default]
    Parameter,
    /// Retain a working-dtype master and publish a rounded model parameter.
    ///
    /// The master adds one working-dtype element per parameter element and must
    /// be checkpointed with the other optimizer state for training continuation.
    Working,
}
/// AdamW state representation, independently of its numerical coefficients.
///
/// Defaults are [`MomentPolicy::Auto`] and [`MasterWeights::Parameter`]. For an
/// explicit dense baseline, use `AdamWOptions { moments: MomentPolicy::Dense,
/// ..Default::default() }`; this also keeps the default of no separate master.
///
/// [`AdamW::new_with_options`] requires these options to match saved state on
/// resume. Constructors without explicit options retain saved choices when
/// loading an existing optimizer, rather than applying fresh-state defaults.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamWOptions {
    /// Persistent representation of the first and second gradient moments.
    pub moments: MomentPolicy,
    /// Authoritative parameter storage used between updates.
    pub master_weights: MasterWeights,
}
/// Resolved physical moment representation recorded for one parameter.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MomentFormat {
    Dense,
    Bnb8 { block_size: u32, codebook_sha256: Box<str> },
}
impl MomentPolicy {
    pub(super) fn resolve(self, variable: &NamedVar, bnb8_supported: bool) -> MomentFormat {
        let encoded = match self {
            Self::Auto => bnb8_supported,
            Self::Dense => false,
            Self::Bnb8 { min_elements } => {
                let total = variable
                    .held()
                    .map_or(Some(variable.tensor().numel()), Held::elements_of_whole)
                    .expect("validated parameter dimensions");
                total as u64 >= min_elements
            }
        };
        if encoded {
            MomentFormat::Bnb8 {
                block_size: clumsy_tensor::optim::Bnb8Moments::BLOCK as u32,
                codebook_sha256: clumsy_tensor::optim::Bnb8Moments::CODEBOOK_SHA256.into(),
            }
        } else {
            MomentFormat::Dense
        }
    }
}

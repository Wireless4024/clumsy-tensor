//! Named conveniences only. Compute owns formulas, configuration and VJPs;
//! `apply` owns allocation, capture, capability checks and backend dispatch.
use super::{
    Result,
    Tensor,
    TensorElement,
};

macro_rules! plain {
    ($($name:ident=>$op:ident:$doc:literal),+ $(,)?) => {$(
        #[doc=$doc]
        #[doc=concat!("Delegates to [`Self::apply`] with `clumsy_compute::ops::",stringify!($op),"`.")]
        /// Dtype, backend and derivative support follow the operation catalogue;
        /// integer inputs do not acquire gradients.
        pub async fn $name(&self)->Result<Self> {self.apply(clumsy_compute::ops::$op::default()).await}
    )+};
}
macro_rules! bound {
    ($($name:ident=>$op:ident:$binary:ident),+) => {$(
        #[doc=concat!("Apply `",stringify!($op),"` with one bound scalar, not a scalar Tensor allocation.")]
        /// The scalar must match the input dtype; no implicit dtype conversion.
        /// Forward capture cannot encode a Decimal scalar. Use a rank-zero Tensor operand instead.
        pub async fn $name<T:TensorElement>(&self,value:T)->Result<Self>
        where clumsy_compute::ops::$binary:clumsy_compute::ops::BinaryOp<T> {
            self.apply(clumsy_compute::ops::$op(value)).await
        }
    )+};
}
impl Tensor {
    plain!(
        identity=>Identity:"Copy logical values through the unary path; unlike clone this produces a fresh result.",
        neg=>Neg:"Elementwise negation, with wrapping primitive integer semantics.",
        abs=>Abs:"Absolute value; complex inputs yield real magnitudes. Floating backward chooses zero at the origin.",
        abs_squared=>AbsSquared:"Real sum of squared complex components, without rounding a magnitude first.",
        conj=>Conj:"Complex conjugate, negating only the imaginary component.",
        sqr=>Sqr:"Elementwise square using the existing multiplication rule.",
        cube=>Cube:"Elementwise cube, retaining the existing intermediate rounding.",
        relu=>Relu:"Rectified linear activation. Backward chooses zero at the origin.",
        sign=>Sign:"Elementwise sign. Backward uses the zero-gradient convention, not an STE.",
        ceil=>Ceil:"Round toward positive infinity. Backward uses the zero-gradient convention.",
        floor=>Floor:"Round toward negative infinity. Backward uses the zero-gradient convention.",
        round=>Round:"Round to nearest, ties to even. Backward uses the zero-gradient convention.",
        sqrt=>Sqrt:"Elementwise square root with the configured default policy; use `apply(Sqrt(policy))` for an explicit choice.",
        rsqrt=>Rsqrt:"Elementwise reciprocal square root with the configured default policy; use `apply(Rsqrt(policy))` for an explicit choice.",
        recip=>Recip:"Elementwise reciprocal.",
        exp=>Exp:"Elementwise natural exponential.",
        exp2=>Exp2:"Elementwise base-two exponential.",
        cbrt=>Cbrt:"Elementwise real cube root, including negative decimal inputs; its derivative is singular at zero.",
        expm1=>Expm1:"Elementwise exponential minus one; registered decimal Tensor kernels preserve small inputs.",
        log=>Log:"Elementwise natural logarithm; negative inputs have no real derivative.",
        log1p=>Log1p:"Elementwise natural log of one plus input; registered decimal Tensor kernels preserve small inputs.",
        log2=>Log2:"Elementwise base-two logarithm for positive registered decimals.",
        log10=>Log10:"Elementwise base-ten logarithm. F32 forward uses the ordinary target-selected logarithm; registered decimals retain derivatives.",
        gamma=>Gamma:"Elementwise Gamma(x), x>0, for CPU F32/F64 and registered decimals.",
        sin=>Sin:"Elementwise sine in radians; registered decimals use certified argument reduction.",
        cos=>Cos:"Elementwise cosine in radians; registered decimals use certified argument reduction.",
    );
    /// Natural log of Gamma(x), x>0, for CPU F32/F64 and registered decimals.
    /// Floating nonpositive/NaN inputs return NaN; positive infinity returns infinity.
    pub async fn log_gamma(&self) -> Result<Self> {
        self.apply(clumsy_compute::ops::LogGammaCoefficient(0)).await
    }
    /// Digamma(x), x>0, for CPU F32/F64 and registered decimals.
    pub async fn digamma(&self) -> Result<Self> {
        self.polygamma(0).await
    }
    /// Order-th derivative of digamma(x), x>0. Forward orders are 0..=15 for
    /// CPU F32/F64 and 0..=127 for registered decimals. A later derivative needs
    /// one further order; requesting it at the ceiling returns an error.
    pub async fn polygamma(&self, order: u32) -> Result<Self> {
        anyhow::ensure!(order < 128, "polygamma order exceeds 127");
        self.apply(clumsy_compute::ops::Polygamma(order)).await
    }
    /// Normalized local log-Gamma derivative, with retained higher-order rules.
    /// Forward orders are 0..=16 for CPU F32/F64 and 0..=128 for registered
    /// decimals. A later derivative needs one further available order.
    pub async fn log_gamma_coefficient(&self, order: u32) -> Result<Self> {
        anyhow::ensure!(order <= 128, "log-gamma coefficient order exceeds 128");
        self.apply(clumsy_compute::ops::LogGammaCoefficient(order)).await
    }
    /// Real Riemann zeta for x>=0, x!=1, including 0<x<1.
    pub async fn zeta(&self) -> Result<Self> {
        self.zeta_coefficient(0, false).await
    }
    /// Zeta(x)-1/(x-1), evaluated without pole subtraction, including x=1.
    pub async fn deflated_zeta(&self) -> Result<Self> {
        self.zeta_coefficient(0, true).await
    }
    /// Normalized local derivative of zeta or its regular deflated form.
    pub async fn zeta_coefficient(&self, order: u32, deflated: bool) -> Result<Self> {
        anyhow::ensure!(order <= 128, "zeta coefficient order exceeds 128");
        self.apply(clumsy_compute::ops::ZetaCoefficient { order, deflated })
            .await
    }
    /// Select a rounding direction; the no-argument round method remains nearest-even.
    /// CPU decimals round the stored value directly to an integer in all modes.
    pub async fn round_with(&self, mode: clumsy_compute::ops::RoundMode) -> Result<Self> {
        self.apply(clumsy_compute::ops::Round(mode)).await
    }
    /// Select Full or the backend's explicit approximate reciprocal leaf.
    pub async fn recip_with(&self, policy: clumsy_compute::ops::Policy) -> Result<Self> {
        self.apply(clumsy_compute::ops::Recip(policy)).await
    }
    bound!(add_scalar=>UAdd:Add,sub_scalar=>USub:Sub,mul_scalar=>UMul:Mul,div_scalar=>UDiv:Div);

    /// Error function with gradients for F32/F64 and CPU decimals. Narrow forward works in F32.
    pub async fn erf(&self) -> Result<Self> {
        self.apply(clumsy_compute::ops::Erf).await
    }
    /// Standard normal CDF, including CPU decimals. Backward is the standard normal density.
    pub async fn normcdf(&self) -> Result<Self> {
        self.apply(clumsy_compute::ops::NormCdf).await
    }
    /// Full GELU, `x * Phi(x)`. CPU decimals round the product once.
    pub async fn gelu_erf(&self) -> Result<Self> {
        self.apply(clumsy_compute::ops::Gelu::new(clumsy_compute::ops::GeluVariant::Full))
            .await
    }
    /// Exponential linear unit. F32/narrow inputs take F32 alpha; F64 takes F64.
    /// CPU decimals take a same-width alpha, which cannot be captured.
    /// Backward selects derivative one at zero, matching the nonnegative branch.
    pub async fn elu<P: TensorElement>(&self, alpha: P) -> Result<Self> {
        self.apply(clumsy_compute::ops::Elu(alpha)).await
    }
    /// Fused multiply-add or wrapping integer affine map, in one traversal.
    /// Both constants match the input dtype. CPU decimals round the sum once,
    /// half-even, and differentiate only the input, multiplying its seed by `mul`.
    pub async fn affine<T: TensorElement>(&self, mul: T, add: T) -> Result<Self> {
        self.apply(clumsy_compute::ops::Affine { mul, add }).await
    }

    /// Power with a fixed exponent. Use F32 for narrow/F32 bases, F64 for F64,
    /// or the same Decimal width on CPU. Decimal power rounds once; negative
    /// bases require an integral exponent. Zero to power zero is one, and a
    /// negative exponent at zero fails. Decimal constants cannot be captured.
    /// Unsupported exponent types fail to compile; mismatched widths return an error.
    /// No scalar Tensor, dtype promotion, or exponent gradient is created.
    ///
    /// ```compile_fail
    /// use clumsy_tensor::Tensor;
    /// let x=Tensor::from_slice(&[4f32],&[1]).unwrap();
    /// let _=x.powf(2u32);
    /// ```
    /// ```compile_fail
    /// use clumsy_tensor::{BF16,Tensor};
    /// let x=Tensor::from_slice(&[4f32],&[1]).unwrap();
    /// let _=x.powf(BF16::from_f32(0.5));
    /// ```
    pub async fn powf<P: TensorElement>(&self, exponent: P) -> Result<Self>
    where
        clumsy_compute::ops::Powf: clumsy_compute::ops::BinaryOp<P, Output = P>,
    {
        self.apply(clumsy_compute::ops::UPowf(exponent)).await
    }
    /// Nonnegative integer power by squaring. The exponent stays U32; zero
    /// gives one even at zero. CPU decimals round each product half-even.
    ///
    /// ```
    /// use clumsy_tensor::Tensor;
    /// # clumsy_runtime::block_on(async {
    /// let x=Tensor::from_slice(&[1f32,4.,9.],&[3])?;
    /// assert_eq!(x.sqrt().await?.sqr().await?.as_slice::<f32>()?,x.as_slice::<f32>()?);
    /// assert_eq!(x.powf(0.5f32).await?.add_scalar(2f32).await?.as_slice::<f32>()?,[3.,4.,5.]);
    /// assert_eq!(x.powi(0).await?.as_slice::<f32>()?,[1.;3]);
    /// # Ok::<(),clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(),clumsy_tensor::Error>(())
    /// ```
    pub async fn powi(&self, exponent: u32) -> Result<Self> {
        self.apply(clumsy_compute::ops::UPowi(exponent)).await
    }
}

//! Bind the ordinary layer constructors to local ports. The sections used to
//! place each weight are also the ones the operation promises to the mesh.
use super::*;
use clumsy_compute::ops::{
    Operation,
    OperationConfig,
};
use clumsy_tensor::mesh::{
    LocalDeclaration,
    LocalOperation,
    LogicalTensor,
    PieceSet,
    UnitFamily,
    UnitOutput,
};
use serde::de::DeserializeOwned;

pub(super) fn axis(tensor_axis: usize, width: usize) -> UnitAxis {
    UnitAxis {
        tensor_axis,
        sections: [width].into(),
    }
}

fn sequences(count: usize, ports: usize) -> UnitFamily {
    let mut inputs = vec![None; ports];
    inputs[0] = Some(axis(0, 1));
    UnitFamily {
        count,
        inputs: inputs.into(),
        output: UnitOutput::Keep(axis(0, 1)),
    }
}

/// The complete invocation state is plain data; no resident or cached
/// tensors may sneak into the forward outside the ordered ports.
pub(super) trait Kernel: Clone + PartialEq + Serialize + DeserializeOwned + 'static {
    const KEY: &'static str;
    const INPUTS: &'static [&'static str];
    fn partition(&self) -> Option<UnitFamily>;
    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration>;
    async fn apply(self, inputs: &[Tensor], units: &[PieceSet]) -> Result<Tensor>;
}

// Check port order and the uncut dimensions too. The mesh checks that the
// units in partition() cover each sharded dimension exactly.
fn hidden<K: Kernel>(
    kernel: &K,
    inputs: &[LogicalTensor],
    width: usize,
    shapes: &[&[usize]],
) -> Result<LocalDeclaration> {
    let x = &inputs[0];
    ensure!(
        x.format == StorageFormat::Dense(DType::BF16) && x.dims.len() == 3 && x.dims[2] == width && width > 0,
        "expected BF16 [sequences, tokens, {width}]"
    );
    ensure!(inputs.len() == 1 + shapes.len(), "wrong number of weight ports");
    for ((name, weight), &shape) in K::INPUTS[1..].iter().zip(&inputs[1..]).zip(shapes) {
        let wide = matches!(*name, "A_log" | "dt_bias" | "norm.weight");
        ensure!(
            *weight.dims == *shape
                && (weight.format == StorageFormat::Dense(DType::BF16)
                    || (shape.len() == 2
                        && weight.format == StorageFormat::Encoded(clumsy_tensor::QuantizedFormat::Q8_0))
                    || (wide && weight.format == StorageFormat::Dense(DType::F32))),
            "invalid {name} port"
        );
    }
    let mut families = vec![sequences(x.dims[0], inputs.len())];
    families.extend(kernel.partition());
    Ok(LocalDeclaration {
        output: x.clone(),
        families: families.into(),
    })
}

pub(super) struct Op<K>(pub K);

impl<K: Kernel> Operation for Op<K> {
    const KEY: &'static str = K::KEY;
    const INPUTS: &'static [&'static str] = K::INPUTS;
}

impl<K: Kernel> OperationConfig for Op<K> {
    type Config = K;
    type Error = std::convert::Infallible;
    fn config(&self) -> K {
        self.0.clone()
    }
    fn from_config(config: K) -> Result<Self, Self::Error> {
        Ok(Self(config))
    }
}

impl<K: Kernel> LocalOperation for Op<K> {
    const CHECKPOINT: bool = true;

    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
        self.0.declare(inputs)
    }
    async fn forward(self, inputs: &[Tensor], units: &[PieceSet]) -> Result<Tensor> {
        // The mesh replays these ports, including any temporary decodes.
        if !inputs.iter().any(|weight| weight.quantization().is_some()) {
            return self.0.apply(inputs, units).await;
        }
        let mut dense: Box<[_]> = inputs.into();
        for weight in &mut dense {
            if weight.quantization().is_some() {
                *weight = clumsy_tensor::quantized::dequantize::<clumsy_nn::BF16>(weight).await?;
            }
        }
        self.0.apply(&dense, units).await
    }
}

fn builder<K: Kernel>(inputs: &[Tensor]) -> VarBuilder {
    let weights: BTreeMap<Rc<str>, Tensor> = K::INPUTS[1..]
        .iter()
        .zip(&inputs[1..])
        .map(|(&name, tensor)| (name.into(), tensor.clone()))
        .collect();
    VarBuilder::new(weights, DType::BF16, inputs[0].device().to_owned())
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Lookup(pub TokenConfig);

impl Kernel for Lookup {
    const KEY: &'static str = "qwen3_5.embedding";
    const INPUTS: &'static [&'static str] = &["tokens", "weight"];

    fn partition(&self) -> Option<UnitFamily> {
        Some(UnitFamily {
            count: self.0.vocab_size,
            inputs: [None, Some(axis(0, 1))].into(),
            output: UnitOutput::Sum,
        })
    }

    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
        let x = &inputs[0];
        ensure!(
            x.format == StorageFormat::Dense(DType::U24) && x.dims.len() == 2,
            "expected U24 [sequences, tokens]"
        );
        let table = &inputs[1];
        ensure!(
            table.format == StorageFormat::Dense(DType::BF16) && *table.dims == [self.0.vocab_size, self.0.hidden_size],
            "embedding table differs from token geometry"
        );
        Ok(LocalDeclaration {
            output: LogicalTensor {
                dims: [x.dims[0], x.dims[1], self.0.hidden_size].into(),
                format: table.format,
            },
            families: [sequences(x.dims[0], 2), self.partition().unwrap()].into(),
        })
    }

    async fn apply(self, inputs: &[Tensor], units: &[PieceSet]) -> Result<Tensor> {
        let tokens = inputs[0].to_device(&Device::Cpu).await?.contiguous().await?;
        let rows = &units[1];
        let mut ids = Vec::with_capacity(tokens.numel());
        for token in tokens.as_slice::<U24>()?.iter() {
            let global = token.get() as usize;
            ensure!(global < self.0.vocab_size, "token outside Qwen vocabulary");
            // The indexing operation reads zero for the sentinel and sends
            // no gradient to it. Only the slice with the row contributes.
            ids.push(U24::new(rows.to_local(global).map_or(U24::MAX, |i| i as u32)));
        }
        let device = inputs[1].device().to_owned();
        let table = TokenTable::load(rows.len(), self.0.hidden_size, false, builder::<Self>(inputs)).await?;
        table.lookup(&ids, &device).await?.reshape(&[
            tokens.layout().dim(0),
            tokens.layout().dim(1),
            self.0.hidden_size,
        ])
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Normalize(pub RmsConfig<f32>);

impl Kernel for Normalize {
    const KEY: &'static str = "qwen3_5.rms_norm";
    const INPUTS: &'static [&'static str] = &["hidden", "weight"];

    fn partition(&self) -> Option<UnitFamily> {
        None
    }

    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
        let h = self.0.hidden_size;
        hidden(self, inputs, h, &[&[h]])
    }

    async fn apply(self, inputs: &[Tensor], _: &[PieceSet]) -> Result<Tensor> {
        load_norm(self.0, builder::<Self>(inputs), WeightLayout::Hf)
            .await?
            .forward_single(&inputs[0])
            .await
    }
}

fn sum(count: usize, inputs: impl Into<Box<[Option<UnitAxis>]>>) -> UnitFamily {
    UnitFamily {
        count,
        inputs: inputs.into(),
        output: UnitOutput::Sum,
    }
}

impl Kernel for MlpConfig {
    const KEY: &'static str = "qwen3_5.mlp";
    const INPUTS: &'static [&'static str] = &["hidden", "gate_proj.weight", "up_proj.weight", "down_proj.weight"];

    fn partition(&self) -> Option<UnitFamily> {
        Some(sum(
            self.intermediate_size.get(),
            [None, Some(axis(0, 1)), Some(axis(0, 1)), Some(axis(1, 1))],
        ))
    }

    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
        let (h, m) = (self.hidden_size.get(), self.intermediate_size.get());
        hidden(self, inputs, h, &[&[m, h], &[m, h], &[h, m]])
    }

    async fn apply(mut self, inputs: &[Tensor], units: &[PieceSet]) -> Result<Tensor> {
        self.intermediate_size = units[1].len().try_into()?;
        let h = self.hidden_size.get();
        let mlp = self.load(builder::<Self>(inputs)).await?;
        let x = &inputs[0];
        let rows = x.reshape(&[x.numel() / h, h])?;
        mlp.forward_single(&rows).await?.reshape(&x.shape())
    }
}

// Sequence boundaries reset both attention history and recurrent state.
async fn each_sequence(x: &Tensor, run: impl AsyncFn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let mut outputs = Vec::new();
    for i in 0..x.layout().dim(0) {
        outputs.push(run(&x.narrow(0, i, 1)?.squeeze(0)?).await?);
    }
    shape::cat(&outputs, 0).await?.reshape(&x.shape())
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Heads<const BIAS: bool>(pub AttentionConfig, pub Rope);

impl<const BIAS: bool> Kernel for Heads<BIAS> {
    const KEY: &'static str = "qwen3_5.attention";
    const INPUTS: &'static [&'static str] = if BIAS {
        &[
            "hidden",
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
            "q_norm.weight",
            "k_norm.weight",
            "q_proj.bias",
            "k_proj.bias",
            "v_proj.bias",
        ]
    } else {
        &[
            "hidden",
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
            "q_norm.weight",
            "k_norm.weight",
        ]
    };

    fn partition(&self) -> Option<UnitFamily> {
        let c = &self.0;
        let kv = c.num_key_value_heads;
        let d = c.head_dim;
        let q = c.num_attention_heads / kv * d;
        // Each interleaved pair of query and gate travels with its KV head.
        let mut axes = vec![
            None,
            Some(axis(0, 2 * q)),
            Some(axis(0, d)),
            Some(axis(0, d)),
            Some(axis(1, q)),
            None,
            None,
        ];
        if BIAS {
            axes.extend_from_within(1..4);
        }
        Some(sum(kv, axes))
    }

    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
        let c = &self.0;
        let (h, d) = (c.hidden_size, c.head_dim);
        let (q, kv) = (c.num_attention_heads * d, c.num_key_value_heads * d);
        let shapes: [&[usize]; 9] = [
            &[2 * q, h],
            &[kv, h],
            &[kv, h],
            &[h, q],
            &[d],
            &[d],
            &[2 * q],
            &[kv],
            &[kv],
        ];
        hidden(self, inputs, h, &shapes[..if BIAS { 9 } else { 6 }])
    }

    async fn apply(self, inputs: &[Tensor], units: &[PieceSet]) -> Result<Tensor> {
        let Self(mut c, rope) = self;
        c.num_attention_heads = c.num_attention_heads / c.num_key_value_heads * units[1].len();
        c.num_key_value_heads = units[1].len();
        let x = &inputs[0];
        let frequencies = Frequencies::from_config(&ROPE, &rope, c.head_dim)?;
        let positions = (0..u32::try_from(x.layout().dim(1))?).map(|position| [position; 3]);
        let rotary = Rotary::mrope(
            &frequencies,
            rope.mrope_section.unwrap_or(DEFAULT_SECTIONS),
            positions,
            &x.device().to_owned(),
            false,
        )
        .await?;
        let attention = Attention::load(builder::<Self>(inputs), &c, WeightLayout::Hf, false).await?;
        each_sequence(x, async |row| attention.forward(row, None, &rotary, &c).await).await
    }
}

impl Kernel for DeltaConfig {
    const KEY: &'static str = "qwen3_5.gated_delta";
    const INPUTS: &'static [&'static str] = &[
        "hidden",
        "in_proj_qkv.weight",
        "in_proj_z.weight",
        "in_proj_b.weight",
        "in_proj_a.weight",
        "out_proj.weight",
        "conv1d.weight",
        "A_log",
        "dt_bias",
        "norm.weight",
    ];

    fn partition(&self) -> Option<UnitFamily> {
        let count = self.linear_num_key_heads;
        let copies = self.linear_num_value_heads / count;
        let k = self.linear_key_head_dim;
        let v = copies * self.linear_value_head_dim;
        // Both the projection and depthwise convolution store all Q, then
        // all K, then all V. HF orders V by key, then by copy within key.
        let packed = UnitAxis {
            tensor_axis: 0,
            sections: [k, k, v].into(),
        };
        let gates = Some(axis(0, copies));
        Some(sum(
            count,
            [
                None,
                Some(packed.clone()),
                Some(axis(0, v)),
                gates.clone(),
                gates.clone(),
                Some(axis(1, v)),
                Some(packed),
                gates.clone(),
                gates,
                None,
            ],
        ))
    }

    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
        let (h, n) = (self.hidden_size, self.linear_num_value_heads);
        let v = n * self.linear_value_head_dim;
        let packed = 2 * self.linear_num_key_heads * self.linear_key_head_dim + v;
        hidden(
            self,
            inputs,
            h,
            &[
                &[packed, h],
                &[v, h],
                &[n, h],
                &[n, h],
                &[h, v],
                &[packed, 1, self.linear_conv_kernel_dim],
                &[n],
                &[n],
                &[self.linear_value_head_dim],
            ],
        )
    }

    async fn apply(mut self, inputs: &[Tensor], units: &[PieceSet]) -> Result<Tensor> {
        self.linear_num_value_heads = self.linear_num_value_heads / self.linear_num_key_heads * units[1].len();
        self.linear_num_key_heads = units[1].len();
        let dtypes = [7, 8, 9].map(|i| inputs[i].dtype());
        let delta = Delta::load(builder::<Self>(inputs), &self, dtypes, WeightLayout::Hf).await?;
        let mask = Default::default();
        each_sequence(&inputs[0], async |row| {
            let (output, _) = delta
                .forward(
                    row,
                    &[row.layout().dim(0)],
                    &[None],
                    &mask,
                    &self,
                    0,
                    &mut |_, _| {},
                    None,
                )
                .await?;
            Ok(output)
        })
        .await
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Loss;

impl Kernel for Loss {
    const KEY: &'static str = "qwen3_5.causal_lm_loss";
    const INPUTS: &'static [&'static str] = &["logits", "labels"];

    fn partition(&self) -> Option<UnitFamily> {
        None
    }

    fn declare(&self, inputs: &[LogicalTensor]) -> Result<LocalDeclaration> {
        let (scores, labels) = (&inputs[0], &inputs[1]);
        ensure!(
            scores.format == StorageFormat::Dense(DType::BF16)
                && scores.dims.len() == 3
                && labels.format == StorageFormat::Dense(DType::U24)
                && scores.dims[..2] == *labels.dims,
            "labels must align with all-token logits"
        );
        let count = labels.dims[0];
        let mut samples = sequences(count, 2);
        samples.inputs[1] = Some(axis(0, 1));
        Ok(LocalDeclaration {
            output: LogicalTensor {
                dims: [count].into(),
                format: StorageFormat::Dense(DType::F32),
            },
            families: [samples].into(),
        })
    }

    async fn apply(self, inputs: &[Tensor], _: &[PieceSet]) -> Result<Tensor> {
        let labels = inputs[1].to_device(&Device::Cpu).await?.contiguous().await?;
        let mut losses = Vec::new();
        for (i, row) in labels
            .as_slice::<U24>()?
            .chunks_exact(labels.layout().dim(1))
            .enumerate()
        {
            let logits = inputs[0].narrow(0, i, 1)?.squeeze(0)?;
            losses.push(crate::causal_lm_loss(&logits, row).await?.reshape(&[1])?);
        }
        shape::cat(&losses, 0).await
    }
}

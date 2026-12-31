# Your first tensor

After [installing the Rust tools](installation.md), run
[`hello_tensor`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/hello_tensor.rs)
from the checkout root. It needs neither a model nor a GPU.

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example hello_tensor
```

Look for `HELLO_TENSOR_PASS`: the example checks a `[2, 3]` tensor, a shared
transposed view, a matrix product and a sum of `36`.

## Try it in your browser

In the [interactive book](../development/documentation.md#interactive-book),
choose **Edit** on any of these examples, change an input, then choose **Run**.
The first run asks before downloading the compiler and libraries. The code
compiles and runs on the CPU in this tab. Without the controls, you can still
read the examples and try them in a Rust project.

**Compute** describes where the numbers live. In a row of three `f32` values,
each row occupies 12 bytes. Row 1, column 2 starts at byte 20 (count from zero).

```rust,runnable
use clumsy_compute::layout::Layout;

fn main() {
    let layout = Layout::row_major::<f32>([2, 3]);
    println!("{}", layout.offset([1, 2]));
}
```

**Tensor** can reduce a whole row to one number. Here `..` selects all axes
and `false` removes them, so the sum `6` is a scalar indexed by `&[]`.

```rust,runnable
use clumsy_tensor::{Tensor, block_on};

fn main() {
    let row = Tensor::from_slice(&[-1.0f32, 2.0, 5.0], &[3]).unwrap();
    let sum = block_on(row.sum(.., false)).unwrap();
    println!("{}", sum.get::<f32>(&[]).unwrap());
}
```

**NN** applies layers to tensors. ReLU leaves the positive numbers alone
and sets negative ones to zero. Expect `[0.0, 2.0, 5.0]`.

```rust,runnable
use clumsy_nn::{Activation, Module, Tensor};
use clumsy_tensor::block_on;

fn main() {
    let row = Tensor::from_slice(&[-1.0f32, 2.0, 5.0], &[3]).unwrap();
    let output = block_on(Activation::Relu.forward_single(&row)).unwrap();
    println!("{:?}", output.as_slice::<f32>().unwrap());
}
```

## Compare a view with a copy

Now try a smaller example. Create a tensor from a vector, multiply it by its
transpose, then overwrite a copy. The view shares storage; the copy does not.

Numerical operations use one async API. Await them inside an application future;
`#[clumsy_tensor::main]` (or `clumsy_tensor::block_on`) runs that future at the
executable boundary and needs no other runtime dependency.
Metadata, views and already-local CPU access remain synchronous. Awaiting an
operation preserves its existing backend completion contract, not a new promise
that every operation is nonblocking.

```rust
use clumsy_tensor::{Result, Tensor, TensorMut};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2])?;
    assert_eq!(x.shape(), [2, 2]);
    let transposed = x.transpose(-2, -1)?;
    assert!(x.shares_storage(&transposed));
    assert_eq!(transposed.get::<f32>(&[0, 1])?, 3.0);

    let product = x.matmul(&transposed, None).await?;
    assert_eq!(product.as_slice::<f32>()?, [5.0, 11.0, 11.0, 25.0]);
    let doubled = (&product * 2.0f32).await?;
    assert_eq!(doubled.get::<f32>(&[1, 1])?, 50.0);

    let mut independent = TensorMut::copy(&x).await?;
    independent.fill(0.0f32).await?;
    assert_eq!(x.as_slice::<f32>()?, [1.0, 2.0, 3.0, 4.0]);
    Ok(())
}
```

`as_slice` borrows CPU data through a guard. Keep the guard alive while reading
its slice and release it before modifying the same storage. GPU tensors require
an explicit host transfer before ordinary CPU slice access.

`from_vec` adopts an exact-capacity vector through its boxed slice. `from_slice`
copies borrowed input. `clone`, `reshape`, `transpose` and `permute` do not imply an
independent copy of numerical values. See [ownership and views](../tensors/ownership.md).
Operators such as `&a * 2.0f32` return a future that runs the named method when
awaited; see [operator syntax](../tensors/operations.md#operator-syntax-and-scalars).
For a model-free example of reusing storage during decode, try
[paged attention](../tensors/paged-attention.md).

## Errors

`clumsy_tensor::Result` and `Error` are `anyhow`'s. Every fallible call composes
with `?`, and the error carries the context each layer added, so printing it
with `{:?}` shows that chain from the outermost context down to the root cause. Set
`RUST_LIB_BACKTRACE=1` before starting the process to capture a backtrace in
every error as well. The typed cause stays inside: match on it with
`downcast_ref::<TensorError>()` when a program recovers from a specific failure.
`TensorError` is non-exhaustive, so such a match needs a wildcard arm.

```rust
use clumsy_tensor::{Result, Tensor, TensorError};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
    let b = Tensor::from_slice(&[1.0f32, 2.0], &[2])?;
    let error = a.add(&b).await.unwrap_err();
    assert!(matches!(error.downcast_ref::<TensorError>(), Some(TensorError::Broadcast { .. })));
    eprintln!("{error:?}");
    Ok(())
}
```

## A named layer

```rust
use clumsy_nn::*;

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store, DType::F32, Device::Cpu)
        .with_rng(Rng::new(42));
    let layer = linear(2, 1, vb.pp("projection")).await?;
    let input = Tensor::from_slice(&[2.0f32, 3.0], &[1, 2])?;
    let output = layer.forward_single(&input).await?;
    assert_eq!(output.numel(), 1);
    Ok(())
}
```

`#[clumsy_tensor::main]` needs `clumsy-tensor` as a direct dependency next to
`clumsy-nn`; the NN crate does not re-export the entry-point attributes.
The constructor requests `projection.weight` and `projection.bias` from the
builder. For existing weights, replace the initializing source with a strict
[checkpoint source](../models/loading.md); the layer constructor stays the same.

//! HF geometry shared by text decoders and encoders. Checkpoint keys use ordinary
//! JSON numbers, including the family-specific precision of the RMS epsilon.
use anyhow::ensure;
use clumsy_nn::{
    Embedding,
    Linear,
    Result,
    U24,
    VarBuilder,
    embedding,
    linear_b,
};
use serde::{
    Deserialize,
    Serialize,
};

/// Token-table geometry shared by the input table and the logits head. Token
/// IDs are `U24`, and `U24::MAX` is never a table row: `index_select` returns
/// zeros for it and training uses it as the masked label. A table therefore
/// holds `1..=U24::MAX` rows, which keeps every row ID below the sentinel.
/// The table constructors refuse any other `vocab_size`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct TokenConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
}

/// Rows of a token table that `U24` IDs can address without reaching the sentinel.
pub(crate) fn checked_vocab_size(vocab_size: usize) -> Result<usize> {
    ensure!(
        (1..=U24::MAX as usize).contains(&vocab_size),
        "vocab_size {vocab_size} is outside 1..={}: U24 token IDs reserve the maximum as a sentinel",
        U24::MAX
    );
    Ok(vocab_size)
}

impl TokenConfig {
    pub(crate) async fn embedding(&self, v: VarBuilder) -> Result<Embedding> {
        embedding(checked_vocab_size(self.vocab_size)?, self.hidden_size, v).await
    }

    pub(crate) async fn table(&self, packed: bool, v: VarBuilder) -> Result<crate::weights::TokenTable> {
        crate::weights::TokenTable::load(checked_vocab_size(self.vocab_size)?, self.hidden_size, packed, v).await
    }

    pub(crate) async fn head(&self, v: VarBuilder) -> Result<Linear> {
        linear_b(self.hidden_size, checked_vocab_size(self.vocab_size)?, false, v).await
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub struct RmsConfig<E> {
    pub hidden_size: usize,
    pub rms_norm_eps: E,
}

/// Edit one checkpoint key for every consumer. Do not publish a partial edit.
pub(crate) fn edit_hf<C: Serialize>(
    config: &mut C,
    edit: impl FnOnce(&mut serde_json::Value),
    parse: impl FnOnce(serde_json::Value) -> Result<C>,
) -> Result<()> {
    let mut json = serde_json::to_value(&*config)?;
    edit(&mut json);
    *config = parse(json)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_nn::{
        DType,
        Device,
        VarStore,
    };

    #[clumsy_compute_macros::test]
    async fn token_tables_refuse_rows_u24_cannot_address() -> Result<()> {
        assert_eq!(checked_vocab_size(U24::MAX as usize)?, U24::MAX as usize);
        for vocab_size in [0, U24::MAX as usize + 1] {
            // Parsing carries the size; each table constructor refuses it before asking for a tensor.
            let tokens: TokenConfig = serde_json::from_value(serde_json::json!({
                "vocab_size": vocab_size, "hidden_size": 1
            }))?;
            let variables = || VarBuilder::from_store(VarStore::new(), DType::BF16, Device::Cpu);
            let errors = [
                tokens.embedding(variables()).await.err(),
                tokens.table(false, variables()).await.err(),
                tokens.head(variables()).await.err(),
            ];
            for error in errors {
                let error = error.map(|error| error.to_string()).unwrap_or_default();
                assert!(error.contains("U24 token IDs reserve"), "{vocab_size}: {error}");
            }
        }
        Ok(())
    }
}

//! Owned sequential access to the indexed Philox implementation.

/// A reproducible Philox4x32-10 stream with a four-word buffer.
///
/// [`Self::new`] starts at stream zero; [`Self::with_stream`] selects a logical
/// stream explicitly. Cloning copies the cursor for an independent replay. This
/// type owns no allocation, obtains no entropy and is not cryptographic.
///
/// Words follow [`super::block`] in array order. [`Self::next_u64`] joins the
/// first word as the high half, matching indexed F64 generation.
/// [`Self::fill_bytes`] instead writes each word in little-endian byte order;
/// a partial final word is consumed completely. The same method sequence is
/// portable; mixing byte and integer draws need not match another RNG's layout.
/// A fixed stream contains `2^64` blocks; drawing beyond its final buffered word
/// panics instead of silently wrapping to previously generated values.
///
/// The `rand` feature implements `rand_core` 0.10's `TryRng<Error = Infallible>`
/// and `SeedableRng`, which also provide `rand::Rng` and `rand::RngExt`.
/// The trait seed is 16 bytes: little-endian key followed by little-endian stream.
/// `seed_from_u64(seed)` is exactly `PhiloxRng::new(seed)`.
///
/// ```
/// use clumsy_compute::rng::{self, PhiloxRng};
/// let mut rng = PhiloxRng::with_stream(42, 7);
/// assert_eq!(rng.next_u32(), rng::block(42, 7, 0)[0]);
/// let mut replay = rng.clone();
/// assert_eq!(rng.uniform(), replay.uniform());
/// ```
#[derive(Clone, Debug)]
pub struct PhiloxRng {
    seed: u64,
    stream: u64,
    next_block: Option<u64>,
    words: [u32; 4],
    cursor: usize,
}

impl PhiloxRng {
    /// Start an independent stream-zero sequence at its first word.
    pub const fn new(seed: u64) -> Self {
        Self::with_stream(seed, 0)
    }

    /// Start a logical stream at its first word, independently of thread order.
    pub const fn with_stream(seed: u64, stream: u64) -> Self {
        Self {
            seed,
            stream,
            next_block: Some(0),
            words: [0; 4],
            cursor: 4,
        }
    }

    /// Consume one word from the indexed Philox sequence.
    /// Panics after all `2^64` blocks in this stream have been consumed.
    pub fn next_u32(&mut self) -> u32 {
        if self.cursor == self.words.len() {
            let index = self.next_block.expect("Philox stream exhausted");
            self.words = super::block(self.seed, self.stream, index);
            self.next_block = index.checked_add(1);
            self.cursor = 0;
        }
        let word = self.words[self.cursor];
        self.cursor += 1;
        word
    }

    /// Consume two words, using the first as the high half of the result.
    pub fn next_u64(&mut self) -> u64 {
        super::join(self.next_u32(), self.next_u32())
    }

    /// Write little-endian words; discard unused bytes of a partial final word.
    /// Empty destinations consume no state. Stream exhaustion may leave a
    /// partially filled destination, just as earlier successful draws remain.
    pub fn fill_bytes(&mut self, destination: &mut [u8]) {
        for chunk in destination.chunks_mut(4) {
            let bytes = self.next_u32().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }

    /// Uniform F32 in `[0, 1)`, consuming one word through the shared conversion.
    pub fn uniform(&mut self) -> f32 {
        super::uniform_f32(self.next_u32())
    }

    /// Uniform F64 in `[0, 1)`, consuming two words in [`Self::next_u64`] order.
    pub fn uniform_f64(&mut self) -> f64 {
        super::uniform_f64(self.next_u64())
    }

    /// The sine sample from [`Self::normal_pair_f32`]; the cosine sample is
    /// discarded, not cached. Consumes two raw words.
    pub fn normal(&mut self) -> f32 {
        self.normal_pair_f32()[0]
    }

    /// Two standard-normal F32 samples from two words, sine first and cosine second.
    /// The first word supplies the angle; the second supplies the radius.
    /// Results retain the shared [`super::normal_f32`] numerical contract.
    pub fn normal_pair_f32(&mut self) -> [f32; 2] {
        super::normal_f32(self.next_u32(), self.next_u32())
    }

    /// Two standard-normal F64 samples from four words, sine first and cosine second.
    /// The first word pair supplies the angle; the second supplies the radius.
    /// Results retain the shared [`super::normal_f64`] numerical contract.
    pub fn normal_pair_f64(&mut self) -> [f64; 2] {
        super::normal_f64(self.next_u64(), self.next_u64())
    }
}

#[cfg(feature = "rand")]
impl rand_core::TryRng for PhiloxRng {
    type Error = core::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.next_u32())
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(self.next_u64())
    }

    fn try_fill_bytes(&mut self, destination: &mut [u8]) -> Result<(), Self::Error> {
        self.fill_bytes(destination);
        Ok(())
    }
}

#[cfg(feature = "rand")]
impl rand_core::SeedableRng for PhiloxRng {
    type Seed = [u8; 16];

    fn from_seed(seed: Self::Seed) -> Self {
        let key = u64::from_le_bytes(seed[..8].try_into().expect("eight-byte key"));
        let stream = u64::from_le_bytes(seed[8..].try_into().expect("eight-byte stream"));
        Self::with_stream(key, stream)
    }

    fn seed_from_u64(seed: u64) -> Self {
        Self::new(seed)
    }
}

#[cfg(test)]
mod tests {
    use super::PhiloxRng;

    #[test]
    #[should_panic(expected = "Philox stream exhausted")]
    fn final_block_is_available_once_then_exhaustion_panics() {
        let mut rng = PhiloxRng::with_stream(17, 29);
        rng.next_block = Some(u64::MAX);
        for expected in crate::rng::block(17, 29, u64::MAX) {
            assert_eq!(rng.next_u32(), expected);
        }
        rng.next_u32();
    }
}

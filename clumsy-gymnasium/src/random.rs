//! Deterministic local streams backed by Clumsy's shared Philox implementation.
//!
//! State belongs to a logical environment or policy sampler. Scheduling and
//! worker IDs never enter seed derivation. These streams do not reproduce
//! NumPy's seeded sequences and are not cryptographic generators.

pub use clumsy_compute::rng::PhiloxRng as SeededRng;

/// Derive an episode seed from its base seed, logical environment ID and episode.
///
/// The two logical identities occupy separate Philox counter fields. Training
/// and evaluation should use different base seeds; changing worker count does
/// not change this mapping. The 128-bit block is reduced to a 64-bit seed, so
/// distinct identities are not a promise of collision-free derived seeds.
pub fn derive_seed(base: u64, env_id: u64, episode: u64) -> u64 {
    let words = clumsy_compute::rng::block(base, env_id, episode);
    clumsy_compute::rng::join(words[0], words[1])
}

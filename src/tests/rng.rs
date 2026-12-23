//! Deterministic non-cryptographic PRNG for unit tests.

/// SplitMix64 generator for spreading test inputs deterministically across
/// limb and scalar ranges.
pub(crate) struct Rng(u64);

impl Rng {
    /// Create a generator seeded with `seed` (any `u64`, including `0`, is valid).
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Return the next 64-bit pseudorandom value.
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

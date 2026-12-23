//! Specialised multiplication and squaring for the p521 base field.
//!
//! Hand-written replacements for the fiat-crypto generated `fiat_p521_carry_mul`
//! and `fiat_p521_carry_square`, exploiting the Mersenne prime
//!
//! ```text
//! p = 2^521 - 1
//! ```
//!
//! # Representation
//!
//! The fiat-crypto unsaturated Solinas representation stores a field element in
//! 9 limbs with uniform radix `R = 2^58` (limbs `0..=7` hold 58 bits and limb 8
//! holds 57 bits):
//!
//! ```text
//! eval(a) = a[0] + a[1]*R + ... + a[8]*R^8,   R = 2^58
//! ```
//!
//! Tight bounds are `a[0..=7] <= 2^58` and `a[8] <= 2^57`. Since `2^521 ≡ 1 (mod p)`,
//! `R^9 = 2^522 = 2 * 2^521 ≡ 2 (mod p)`, so any product term at degree `i + j >= 9`
//! folds back onto limb `i + j - 9` multiplied by 2.
//!
//! # Multiplication: 3-group interleaved 3-way Karatsuba
//!
//! Writing `X = R^3 = 2^174`, `X^3 ≡ 2 (mod p)`, and splitting `a` and `b`
//! into three 3-limb blocks `A = A0 + A1*X + A2*X^2` and `B = B0 + B1*X + B2*X^2`:
//!
//! ```text
//! P0  = A0 * B0,               P01 = (A0 + A1) * (B0 + B1),
//! P1  = A1 * B1,               P02 = (A0 + A2) * (B0 + B2),
//! P2  = A2 * B2,               P12 = (A1 + A2) * (B1 + B2).
//!
//! C0 = P0 + 2 * (P12 - P1 - P2)
//! C1 = (P01 - P0 - P1) + 2 * P2
//! C2 = (P02 - P0 - P2) + P1
//! ```
//!
//! Each `C_m` has 5 coefficients (`k = 0..=4`), positioned at `R^(3m)`, with
//! `C2[3]` and `C2[4]` folding onto limbs 0 and 1 with factor 2. This cuts the
//! 9×9 schoolbook's 81 word multiplications down to 6 × 9 = 54.
//!
//! Crucially, the 9 output limbs partition into three disjoint groups of three
//! by coefficient index:
//! * Group A (`k = 0, 3`): limbs `(0, 3, 6)`
//! * Group B (`k = 1, 4`): limbs `(1, 4, 7)`, receiving carries `(k0, k3, k6)`
//! * Group C (`k = 2`): limbs `(2, 5, 8)`, receiving carries `(k1, k4, k7)`
//!
//! Computing one group at a time keeps only three `u128` accumulators live
//! instead of nine, and replaces fiat's 11-step serial carry chain with three
//! parallel 3-limb chains finished by a 3-way parallel `u64` cleanup.
//!
//! # Squaring and `p521_square_n`
//!
//! For squaring, a 3-way Karatsuba schedule only drops 45 word products to 36
//! while adding subtraction and spill overhead. Instead, `p521_square` uses a
//! pre-shifted schoolbook schedule with the same 3-way parallel carry chain:
//! all 9 input limbs stay in registers with zero stack spills. `p521_square_n`
//! runs that body in a loop for `FieldElement::sqrt` (`519` squarings) and
//! `FieldElement::inverse_fermat`, keeping the limbs in registers across
//! iterations instead of reloading from memory on every squaring.
//!
//! # Bounds
//!
//! For tight inputs (`a[0..=7] <= 2^58`, `a[8] <= 2^57`):
//! * block sums `a[i] + a[j]` are at most `2^59 < 2^64`;
//! * pre-shifted squaring limbs `a[i] << 2` are at most `2^60 < 2^64`;
//! * every `combine_coeff` subtraction is non-negative (`P_ij >= P_i + P_j`),
//!   and every uncarried limb `r_i <= 18 * 2^116 < 2^121 < 2^128`;
//! * each carry out of `split58` / `split57` is at most `18 * 2^58 + 1 < 2^63`,
//!   so the final 3-way cleanup stays in `u64`:
//!   `t0 = l0 + k8 <= 19 * 2^58`, `t0 >> 58 <= 19`, `t1 = l1 + (t0 >> 58) < 2^59`,
//!   `t1 >> 58 <= 1`, leaving `r2, r5 <= 2^58` and `r8 <= 2^57` (tight bounds).

#[cfg(not(feature = "p521r1-optimised"))]
use crate::curve::fiat::p521_64::fiat_p521_tight_field_element;

#[cfg(feature = "p521r1-optimised")]
mod optimised {
    use crate::curve::fiat::p521_64::fiat_p521_tight_field_element;

    const MASK58: u64 = (1 << 58) - 1;
    const MASK57: u64 = (1 << 57) - 1;

    #[inline(always)]
    const fn wide(a: u64, b: u64) -> u128 {
        (a as u128) * (b as u128)
    }

    /// Combine the six 3-way Karatsuba block products at a single coefficient
    /// index `k` into `(C0[k], C1[k], C2[k])`.
    #[inline(always)]
    const fn combine_coeff(
        p0: u128,
        p1: u128,
        p2: u128,
        p01: u128,
        p02: u128,
        p12: u128,
    ) -> (u128, u128, u128) {
        let d01 = p01 - p0 - p1;
        let d02 = p02 - p0 - p2;
        let d12 = p12 - p1 - p2;
        let c0 = p0 + (d12 << 1);
        let c1 = d01 + (p2 << 1);
        let c2 = d02 + p1;
        (c0, c1, c2)
    }

    #[inline(always)]
    const fn split58(x: u128) -> (u64, u64) {
        ((x as u64) & MASK58, (x >> 58) as u64)
    }

    #[inline(always)]
    const fn split57(x: u128) -> (u64, u64) {
        ((x as u64) & MASK57, (x >> 57) as u64)
    }

    /// Multiply two tight 9-limb elements using 3-group interleaved 3-way
    /// Karatsuba (54 word multiplications) with 3-way parallel carry propagation.
    #[inline(always)]
    const fn mul_limbs(a: &[u64; 9], b: &[u64; 9]) -> [u64; 9] {
        let a01_0 = a[0] + a[3];
        let a01_1 = a[1] + a[4];
        let a01_2 = a[2] + a[5];
        let a02_0 = a[0] + a[6];
        let a02_1 = a[1] + a[7];
        let a02_2 = a[2] + a[8];
        let a12_0 = a[3] + a[6];
        let a12_1 = a[4] + a[7];
        let a12_2 = a[5] + a[8];

        let b01_0 = b[0] + b[3];
        let b01_1 = b[1] + b[4];
        let b01_2 = b[2] + b[5];
        let b02_0 = b[0] + b[6];
        let b02_1 = b[1] + b[7];
        let b02_2 = b[2] + b[8];
        let b12_0 = b[3] + b[6];
        let b12_1 = b[4] + b[7];
        let b12_2 = b[5] + b[8];

        // Group A: limbs 0, 3, 6 (from coefficients k=0 and k=3)
        let (c0_0, c1_0, c2_0) = combine_coeff(
            wide(a[0], b[0]),
            wide(a[3], b[3]),
            wide(a[6], b[6]),
            wide(a01_0, b01_0),
            wide(a02_0, b02_0),
            wide(a12_0, b12_0),
        );
        let (c0_3, c1_3, c2_3) = combine_coeff(
            wide(a[1], b[2]) + wide(a[2], b[1]),
            wide(a[4], b[5]) + wide(a[5], b[4]),
            wide(a[7], b[8]) + wide(a[8], b[7]),
            wide(a01_1, b01_2) + wide(a01_2, b01_1),
            wide(a02_1, b02_2) + wide(a02_2, b02_1),
            wide(a12_1, b12_2) + wide(a12_2, b12_1),
        );
        let (l0, k0) = split58(c0_0 + (c2_3 << 1));
        let (l3, k3) = split58(c0_3 + c1_0);
        let (l6, k6) = split58(c1_3 + c2_0);

        // Group B: limbs 1, 4, 7 (from coefficients k=1 and k=4, plus carries k0, k3, k6)
        let (c0_1, c1_1, c2_1) = combine_coeff(
            wide(a[0], b[1]) + wide(a[1], b[0]),
            wide(a[3], b[4]) + wide(a[4], b[3]),
            wide(a[6], b[7]) + wide(a[7], b[6]),
            wide(a01_0, b01_1) + wide(a01_1, b01_0),
            wide(a02_0, b02_1) + wide(a02_1, b02_0),
            wide(a12_0, b12_1) + wide(a12_1, b12_0),
        );
        let (c0_4, c1_4, c2_4) = combine_coeff(
            wide(a[2], b[2]),
            wide(a[5], b[5]),
            wide(a[8], b[8]),
            wide(a01_2, b01_2),
            wide(a02_2, b02_2),
            wide(a12_2, b12_2),
        );
        let (l1, k1) = split58(c0_1 + (c2_4 << 1) + (k0 as u128));
        let (l4, k4) = split58(c0_4 + c1_1 + (k3 as u128));
        let (l7, k7) = split58(c1_4 + c2_1 + (k6 as u128));

        // Group C: limbs 2, 5, 8 (from coefficient k=2, plus carries k1, k4, k7)
        let (c0_2, c1_2, c2_2) = combine_coeff(
            wide(a[0], b[2]) + wide(a[1], b[1]) + wide(a[2], b[0]),
            wide(a[3], b[5]) + wide(a[4], b[4]) + wide(a[5], b[3]),
            wide(a[6], b[8]) + wide(a[7], b[7]) + wide(a[8], b[6]),
            wide(a01_0, b01_2) + wide(a01_1, b01_1) + wide(a01_2, b01_0),
            wide(a02_0, b02_2) + wide(a02_1, b02_1) + wide(a02_2, b02_0),
            wide(a12_0, b12_2) + wide(a12_1, b12_1) + wide(a12_2, b12_0),
        );
        let (l2, k2) = split58(c0_2 + (k1 as u128));
        let (l5, k5) = split58(c1_2 + (k4 as u128));
        let (l8, k8) = split57(c2_2 + (k7 as u128));

        // Final 3-way parallel u64 carry cleanup
        let t0 = l0 + k8;
        let r0 = t0 & MASK58;
        let t1 = l1 + (t0 >> 58);
        let r1 = t1 & MASK58;
        let r2 = l2 + (t1 >> 58);

        let t3 = l3 + k2;
        let r3 = t3 & MASK58;
        let t4 = l4 + (t3 >> 58);
        let r4 = t4 & MASK58;
        let r5 = l5 + (t4 >> 58);

        let t6 = l6 + k5;
        let r6 = t6 & MASK58;
        let t7 = l7 + (t6 >> 58);
        let r7 = t7 & MASK58;
        let r8 = l8 + (t7 >> 58);

        [r0, r1, r2, r3, r4, r5, r6, r7, r8]
    }

    /// Square a tight 9-limb element using pre-shifted schoolbook squaring
    /// (45 word multiplications, zero `u128` shifts) with 3-way parallel carry
    /// propagation.
    #[inline(always)]
    const fn square_limbs(a: &[u64; 9]) -> [u64; 9] {
        let [a0, a1, a2, a3, a4, a5, a6, a7, a8] = *a;
        let a1x2 = a1 << 1;
        let a2x2 = a2 << 1;
        let a3x2 = a3 << 1;
        let a4x2 = a4 << 1;
        let a5x2 = a5 << 1;
        let a6x2 = a6 << 1;
        let a7x2 = a7 << 1;
        let a8x2 = a8 << 1;
        let a5x4 = a5 << 2;
        let a6x4 = a6 << 2;
        let a7x4 = a7 << 2;
        let a8x4 = a8 << 2;

        // Chain 0 -> 1 -> 2
        let (l0, c0) = split58(
            wide(a0, a0) + wide(a1, a8x4) + wide(a2, a7x4) + wide(a3, a6x4) + wide(a4, a5x4),
        );
        let (l1, c1) = split58(
            wide(a0, a1x2)
                + wide(a2, a8x4)
                + wide(a3, a7x4)
                + wide(a4, a6x4)
                + wide(a5, a5x2)
                + (c0 as u128),
        );
        let (l2, c2) = split58(
            wide(a0, a2x2)
                + wide(a1, a1)
                + wide(a3, a8x4)
                + wide(a4, a7x4)
                + wide(a5, a6x4)
                + (c1 as u128),
        );

        // Chain 3 -> 4 -> 5
        let (l3, c3) = split58(
            wide(a0, a3x2) + wide(a1, a2x2) + wide(a4, a8x4) + wide(a5, a7x4) + wide(a6, a6x2),
        );
        let (l4, c4) = split58(
            wide(a0, a4x2)
                + wide(a1, a3x2)
                + wide(a2, a2)
                + wide(a5, a8x4)
                + wide(a6, a7x4)
                + (c3 as u128),
        );
        let (l5, c5) = split58(
            wide(a0, a5x2)
                + wide(a1, a4x2)
                + wide(a2, a3x2)
                + wide(a6, a8x4)
                + wide(a7, a7x2)
                + (c4 as u128),
        );

        // Chain 6 -> 7 -> 8
        let (l6, c6) = split58(
            wide(a0, a6x2) + wide(a1, a5x2) + wide(a2, a4x2) + wide(a3, a3) + wide(a7, a8x4),
        );
        let (l7, c7) = split58(
            wide(a0, a7x2)
                + wide(a1, a6x2)
                + wide(a2, a5x2)
                + wide(a3, a4x2)
                + wide(a8, a8x2)
                + (c6 as u128),
        );
        let (l8, c8) = split57(
            wide(a0, a8x2)
                + wide(a1, a7x2)
                + wide(a2, a6x2)
                + wide(a3, a5x2)
                + wide(a4, a4)
                + (c7 as u128),
        );

        // Final 3-way parallel u64 carry cleanup
        let t0 = l0 + c8;
        let r0 = t0 & MASK58;
        let t1 = l1 + (t0 >> 58);
        let r1 = t1 & MASK58;
        let r2 = l2 + (t1 >> 58);

        let t3 = l3 + c2;
        let r3 = t3 & MASK58;
        let t4 = l4 + (t3 >> 58);
        let r4 = t4 & MASK58;
        let r5 = l5 + (t4 >> 58);

        let t6 = l6 + c5;
        let r6 = t6 & MASK58;
        let t7 = l7 + (t6 >> 58);
        let r7 = t7 & MASK58;
        let r8 = l8 + (t7 >> 58);

        [r0, r1, r2, r3, r4, r5, r6, r7, r8]
    }

    /// Multiplication in the p521 base field (tight operands to tight result).
    pub const fn p521_mul(
        out1: &mut fiat_p521_tight_field_element,
        arg1: &fiat_p521_tight_field_element,
        arg2: &fiat_p521_tight_field_element,
    ) {
        out1.0 = mul_limbs(&arg1.0, &arg2.0);
    }

    /// Squaring in the p521 base field (tight operand to tight result).
    #[inline]
    pub const fn p521_square(
        out1: &mut fiat_p521_tight_field_element,
        arg1: &fiat_p521_tight_field_element,
    ) {
        out1.0 = square_limbs(&arg1.0);
    }

    /// `arg1^(2^n)` in the p521 base field, keeping limbs in registers across
    /// the loop.
    pub const fn p521_square_n(
        arg1: &fiat_p521_tight_field_element,
        n: usize,
    ) -> fiat_p521_tight_field_element {
        let mut x = arg1.0;
        let mut i = 0;
        while i < n {
            x = square_limbs(&x);
            i += 1;
        }
        fiat_p521_tight_field_element(x)
    }
}

#[cfg(feature = "p521r1-optimised")]
pub use optimised::{p521_mul, p521_square, p521_square_n};

#[cfg(not(feature = "p521r1-optimised"))]
#[inline]
pub const fn p521_mul(
    out1: &mut fiat_p521_tight_field_element,
    arg1: &fiat_p521_tight_field_element,
    arg2: &fiat_p521_tight_field_element,
) {
    use super::super::fiat::p521_64::{
        fiat_p521_carry_mul, fiat_p521_loose_field_element, fiat_p521_relax,
    };
    let mut a_relaxed = fiat_p521_loose_field_element([0u64; 9]);
    let mut b_relaxed = fiat_p521_loose_field_element([0u64; 9]);
    fiat_p521_relax(&mut a_relaxed, arg1);
    fiat_p521_relax(&mut b_relaxed, arg2);
    fiat_p521_carry_mul(out1, &a_relaxed, &b_relaxed);
}

#[cfg(not(feature = "p521r1-optimised"))]
#[inline]
pub const fn p521_square(
    out1: &mut fiat_p521_tight_field_element,
    arg1: &fiat_p521_tight_field_element,
) {
    use super::super::fiat::p521_64::{
        fiat_p521_carry_square, fiat_p521_loose_field_element, fiat_p521_relax,
    };
    let mut loose = fiat_p521_loose_field_element([0u64; 9]);
    fiat_p521_relax(&mut loose, arg1);
    fiat_p521_carry_square(out1, &loose);
}

#[cfg(test)]
mod tests {
    use super::{p521_mul, p521_square};
    use crate::curve::fiat::p521_64::{
        fiat_p521_carry_mul, fiat_p521_carry_square, fiat_p521_loose_field_element as Loose,
        fiat_p521_relax, fiat_p521_tight_field_element as Tight, fiat_p521_to_bytes,
    };

    const TIGHT_MAX_LO: u64 = 1 << 58;
    const TIGHT_MAX_HI: u64 = 1 << 57;

    fn is_tight(x: &[u64; 9]) -> bool {
        x[..8].iter().all(|&l| l <= TIGHT_MAX_LO) && x[8] <= TIGHT_MAX_HI
    }

    fn to_bytes(x: &Tight) -> [u8; 66] {
        let mut out = [0u8; 66];
        fiat_p521_to_bytes(&mut out, x);
        out
    }

    /// splitmix64, enough to spread inputs over all the limbs.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        /// A tight limb in `0..=max`, biased towards the range edges.
        fn tight_limb(&mut self, max: u64) -> u64 {
            let r = self.next();
            match r & 7 {
                0 => 0,
                1 => 1,
                2 => max - 1,
                3 => max,
                _ => (r >> 3) % (max + 1),
            }
        }
        fn tight(&mut self) -> [u64; 9] {
            let mut x = [0u64; 9];
            for limb in x[..8].iter_mut() {
                *limb = self.tight_limb(TIGHT_MAX_LO);
            }
            x[8] = self.tight_limb(TIGHT_MAX_HI);
            x
        }
    }

    fn edge_cases() -> Vec<[u64; 9]> {
        let mut v = vec![
            [0; 9],
            [1, 0, 0, 0, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0, 0, 0, 0],
            // p = 2^521 - 1
            [
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_HI - 1,
            ],
            // p - 1
            [
                TIGHT_MAX_LO - 2,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_LO - 1,
                TIGHT_MAX_HI - 1,
            ],
            // maximum tight limbs everywhere
            [
                TIGHT_MAX_LO,
                TIGHT_MAX_LO,
                TIGHT_MAX_LO,
                TIGHT_MAX_LO,
                TIGHT_MAX_LO,
                TIGHT_MAX_LO,
                TIGHT_MAX_LO,
                TIGHT_MAX_LO,
                TIGHT_MAX_HI,
            ],
            // alternating 0 / max
            [
                TIGHT_MAX_LO,
                0,
                TIGHT_MAX_LO,
                0,
                TIGHT_MAX_LO,
                0,
                TIGHT_MAX_LO,
                0,
                TIGHT_MAX_HI,
            ],
            [
                0,
                TIGHT_MAX_LO,
                0,
                TIGHT_MAX_LO,
                0,
                TIGHT_MAX_LO,
                0,
                TIGHT_MAX_LO,
                0,
            ],
        ];
        // single limb at maximum everywhere: exercises each wrap path alone
        for i in 0..9 {
            let mut x = [0u64; 9];
            x[i] = if i < 8 { TIGHT_MAX_LO } else { TIGHT_MAX_HI };
            v.push(x);
        }
        v.sort();
        v.dedup();
        v
    }

    fn fiat_mul_tight(a: &Tight, b: &Tight) -> Tight {
        let mut la = Loose([0; 9]);
        let mut lb = Loose([0; 9]);
        let mut out = Tight([0; 9]);
        fiat_p521_relax(&mut la, a);
        fiat_p521_relax(&mut lb, b);
        fiat_p521_carry_mul(&mut out, &la, &lb);
        out
    }

    fn fiat_square_tight(a: &Tight) -> Tight {
        let mut la = Loose([0; 9]);
        let mut out = Tight([0; 9]);
        fiat_p521_relax(&mut la, a);
        fiat_p521_carry_square(&mut out, &la);
        out
    }

    fn check(a: &[u64; 9], b: &[u64; 9]) {
        let (ta, tb) = (Tight(*a), Tight(*b));
        let expected = fiat_mul_tight(&ta, &tb);
        let mut got = Tight([0; 9]);
        p521_mul(&mut got, &ta, &tb);
        assert!(is_tight(&got.0), "mul({:x?}, {:x?}) not tight", a, b);
        assert_eq!(
            to_bytes(&got),
            to_bytes(&expected),
            "mul({:x?}, {:x?})",
            a,
            b
        );
    }

    fn check_square(a: &[u64; 9]) {
        let ta = Tight(*a);
        let expected = fiat_square_tight(&ta);
        let mut got = Tight([0; 9]);
        p521_square(&mut got, &ta);
        assert!(is_tight(&got.0), "square({:x?}) not tight", a);
        assert_eq!(to_bytes(&got), to_bytes(&expected), "square({:x?})", a);
    }

    #[test]
    fn matches_fiat_on_edge_cases() {
        let edges = edge_cases();
        for a in edges.iter() {
            check_square(a);
            for b in edges.iter() {
                check(a, b);
            }
        }
    }

    #[test]
    fn matches_fiat_on_random_inputs() {
        let mut rng = Rng(0x0123_4567_89ab_cdef);
        for _ in 0..4096 {
            let (a, b) = (rng.tight(), rng.tight());
            check(&a, &b);
            check_square(&a);
        }
        for e in edge_cases().iter() {
            for _ in 0..256 {
                let r = rng.tight();
                check(e, &r);
                check(&r, e);
            }
        }
    }

    #[test]
    fn matches_fiat_on_long_chains() {
        // feed results back in, as the point formulas do
        let mut rng = Rng(42);
        let (mut x, mut y) = (Tight(rng.tight()), Tight(rng.tight()));
        let (mut fx, mut fy) = (Tight(x.0), Tight(y.0));
        for _ in 0..20000 {
            let mut t = Tight([0; 9]);
            p521_mul(&mut t, &x, &y);
            let ft = fiat_mul_tight(&fx, &fy);
            let mut s = Tight([0; 9]);
            p521_square(&mut s, &t);
            let fs = fiat_square_tight(&ft);
            assert!(is_tight(&t.0));
            assert!(is_tight(&s.0));
            assert_eq!(to_bytes(&t), to_bytes(&ft));
            assert_eq!(to_bytes(&s), to_bytes(&fs));
            (x, y) = (s, t);
            (fx, fy) = (fs, ft);
        }
    }

    #[cfg(feature = "p521r1-optimised")]
    #[test]
    fn square_n_is_repeated_squaring() {
        let mut rng = Rng(0x1122_3344_5566_7788);
        for n in [0, 1, 2, 3, 9, 51, 102, 519] {
            let a = Tight(rng.tight());
            let mut expected = a;
            for _ in 0..n {
                expected = fiat_square_tight(&expected);
            }
            let got = super::p521_square_n(&a, n);
            assert!(is_tight(&got.0));
            assert_eq!(to_bytes(&got), to_bytes(&expected), "n = {n}");
        }
    }
}

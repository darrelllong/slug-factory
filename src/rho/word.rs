//! Brent's rho walk in one- and two-word Montgomery arithmetic.
//!
//! [`super::walk`] over rump's fixed-width [`Montgomery64`] and
//! [`Montgomery128`] domains, a modulus of one or two words walking in
//! machine words instead of the general domain. Shared by
//! [`super::pollard_rho`] for word-sized inputs and by [`crate::cofactor`].

use rump::modular::{Montgomery128, Montgomery64, Residue128, Residue64};
use rump::number_theory::{gcd_u128, gcd_u64};

/// A fixed-width Montgomery domain the walk can run in.
pub(crate) trait Domain {
    /// The machine integer of the modulus.
    type Word: Copy + Eq + PartialOrd;
    /// An encoded residue.
    type Residue: Copy;

    fn modulus(&self) -> Self::Word;
    fn enter(&self, value: Self::Word) -> Self::Residue;
    fn one(&self) -> Self::Residue;
    fn add(&self, a: Self::Residue, b: Self::Residue) -> Self::Residue;
    fn sub(&self, a: Self::Residue, b: Self::Residue) -> Self::Residue;
    fn mul(&self, a: Self::Residue, b: Self::Residue) -> Self::Residue;
    fn square(&self, a: Self::Residue) -> Self::Residue;
    /// `gcd(v, n)` for the value `v` a residue encodes.
    fn gcd_with_modulus(&self, a: Self::Residue) -> Self::Word;
    /// The machine integer one.
    const ONE: Self::Word;
}

impl Domain for Montgomery64 {
    type Word = u64;
    type Residue = Residue64;

    fn modulus(&self) -> u64 {
        Montgomery64::modulus(self)
    }
    fn enter(&self, value: u64) -> Residue64 {
        Montgomery64::enter(self, value)
    }
    fn one(&self) -> Residue64 {
        Montgomery64::one(self)
    }
    fn add(&self, a: Residue64, b: Residue64) -> Residue64 {
        Montgomery64::add(self, a, b)
    }
    fn sub(&self, a: Residue64, b: Residue64) -> Residue64 {
        Montgomery64::sub(self, a, b)
    }
    fn mul(&self, a: Residue64, b: Residue64) -> Residue64 {
        Montgomery64::mul(self, a, b)
    }
    fn square(&self, a: Residue64) -> Residue64 {
        Montgomery64::square(self, a)
    }
    fn gcd_with_modulus(&self, a: Residue64) -> u64 {
        gcd_u64(Montgomery64::exit(self, a), self.modulus())
    }
    const ONE: u64 = 1;
}

impl Domain for Montgomery128 {
    type Word = u128;
    type Residue = Residue128;

    fn modulus(&self) -> u128 {
        Montgomery128::modulus(self)
    }
    fn enter(&self, value: u128) -> Residue128 {
        Montgomery128::enter(self, value)
    }
    fn one(&self) -> Residue128 {
        Montgomery128::one(self)
    }
    fn add(&self, a: Residue128, b: Residue128) -> Residue128 {
        Montgomery128::add(self, a, b)
    }
    fn sub(&self, a: Residue128, b: Residue128) -> Residue128 {
        Montgomery128::sub(self, a, b)
    }
    fn mul(&self, a: Residue128, b: Residue128) -> Residue128 {
        Montgomery128::mul(self, a, b)
    }
    fn square(&self, a: Residue128) -> Residue128 {
        Montgomery128::square(self, a)
    }
    fn gcd_with_modulus(&self, a: Residue128) -> u128 {
        gcd_u128(Montgomery128::exit(self, a), self.modulus())
    }
    const ONE: u128 = 1;
}

/// A reference to a fixed-width domain, which needs no scratch, as the
/// ring the walk runs over.
impl<D: Domain> super::Ring for &D {
    type Residue = D::Residue;
    type Integer = D::Word;

    fn one(&self) -> D::Residue {
        Domain::one(*self)
    }
    fn next(&mut self, y: &D::Residue, c: &D::Residue) -> D::Residue {
        self.add(self.square(*y), *c)
    }
    fn times_difference(
        &mut self,
        product: &D::Residue,
        x: &D::Residue,
        y: &D::Residue,
    ) -> D::Residue {
        self.mul(*product, self.sub(*x, *y))
    }
    fn gcd_with_modulus(&self, a: &D::Residue) -> D::Word {
        Domain::gcd_with_modulus(*self, *a)
    }
    fn modulus(&self) -> D::Word {
        Domain::modulus(*self)
    }
    fn unit(&self) -> D::Word {
        D::ONE
    }
}

/// [`super::walk`] for `x² + c` from `start`, both plain values below the
/// modulus: a divisor, a failed polynomial, or a budget stop. A stop may
/// leave unused allowance and must not start another polynomial.
pub(crate) fn attempt<D: Domain>(
    domain: &D,
    c: D::Word,
    start: D::Word,
    remaining: &mut u64,
) -> super::WalkOutcome<D::Word> {
    let mut ring = domain;
    super::walk(&mut ring, domain.enter(c), domain.enter(start), remaining)
}

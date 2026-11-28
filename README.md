# Slug Factory

![A banana slug splitting into smaller banana slugs](assets/banana-slugs.png)

Integer factorization in Rust. Slug Factory provides the `factor` command
and the `factoring` library. Version **0.3.0** requires Rust 1.89 or later
and uses [rump](https://github.com/darrelllong/rump) for multiprecision
arithmetic and [entropy](https://github.com/darrelllong/entropy) for
pseudorandom generators and probability functions.

The implementation follows the mathematical literature and forbids unsafe
Rust in the factoring crate and its selected rump/entropy configurations.

## Quick start

Clone the three repositories side by side:

```sh
git clone https://github.com/darrelllong/rump.git
git clone https://github.com/darrelllong/entropy.git
git clone https://github.com/darrelllong/slug-factory.git
cd slug-factory
cargo build --locked --release
./target/release/factor 18446744073709551617
```

```text
18446744073709551617: 274177 67280421310721
```

[HOWTO.md](HOWTO.md) covers installation, worker counts, progress, saved
runs, multiple hosts, library use and testing. `factor --help` lists the
complete command-line interface.

## Algorithms

- Trial division, Baillie–PSW probable-prime testing and perfect-power detection.
- Pollard rho with Brent's cycle detection and batched gcd.
- Self-initializing multiple-polynomial quadratic sieve (QS).
- General number field sieve (GNFS), with polynomial selection, special-q
  lattice sieving, large-prime relations, filtering, Block Lanczos or block
  Wiedemann, and a p-adic algebraic square root.
- Prime-field index calculus for discrete logarithms in a safe-prime field;
  this is separate from GNFS factorization.

Automatic selection tries bounded rho, then QS through 238 bits and GNFS
above that. Forced methods retain common preprocessing. Candidate factors
and square roots are checked exactly. [HOW-IT-WORKS.md](HOW-IT-WORKS.md)
describes the mathematics; [RUN-PROTOCOL.md](RUN-PROTOCOL.md) describes
coordination and recovery for GNFS runs across hosts.

## Implementation limits

The integer being factored uses multiprecision arithmetic. Within GNFS,
lattice coordinates use signed 128-bit integers and relation primes use
unsigned 64-bit integers. Lattice coordinate arithmetic is checked for
overflow. In the RSA-155 run, coordinates were about 2^33 and the largest
relation primes about 2^27, far below these limits.

Relation positions in filtering and matrix column numbers use 32-bit
indices, so both counts must stay below 2^32, about 4.3 billion. The solver
uses machine-sized offsets into its sparse matrix; on a 64-bit machine,
the total number of nonzero entries has no corresponding 32-bit limit.

Relation records averaged about 207 bytes in a sample from RSA-155.
Extrapolating the measured storage growth gives about 260 million relations
for RSA-160, roughly one sixteenth of the index limit. At the recent growth
of about 1.5 times as many relations per five digits, that limit would be
reached near 195 digits. Extrapolating the measured CPU growth puts such a
run at roughly 3½–4 weeks on two EPYC 7702 processors, averaging about 200
busy hardware threads.

The relation-count check happens during filtering, after the relations have
been sieved and read. Exceeding it stops the run, and restarting with the
same relations hits the same check. Before attempting runs near 200 digits,
the relation and column indices throughout filtering and the solver would
need to be widened to 64 bits, doubling the storage for those index arrays.

## References

The algorithm modules identify their mathematical sources. Rump's
`CITATIONS.md` documents the arithmetic primitives used here, including
Knuth Algorithm D, Montgomery multiplication, Cantor–Zassenhaus, Bareiss,
and Baillie–PSW.

### The methods

- J. M. Pollard, *A Monte Carlo method for factorization*, BIT 15 (1975),
  331–334.
- R. P. Brent, *An improved Monte Carlo factorization algorithm*, BIT 20
  (1980), 176–184. The doubling epochs and the batched gcd in `rho.rs` are
  both his.
- M. A. Morrison and J. Brillhart, *A method of factorization and the
  factorization of F₇*, Math. Comp. 29 (1975), 183–205. Exponent vectors
  modulo two, and a dependency among them, are from here.
- C. Pomerance, *Analysis and comparison of some integer factoring
  algorithms*, in H. W. Lenstra, Jr. and R. Tijdeman (eds.), *Computational
  Methods in Number Theory, Part I*, Mathematical Centre Tracts 154,
  Amsterdam, 1982, pp. 89–139 — the quadratic sieve. Standalone exposition:
  *The quadratic sieve factoring algorithm*, EUROCRYPT '84, LNCS 209,
  Springer, 1985, pp. 169–182.
- R. D. Silverman, *The multiple polynomial quadratic sieve*, Math. Comp. 48
  (1987), 329–339: the size balance `a ≈ √(2kn)/M`. The idea of switching
  polynomials at all is Davis's: J. A. Davis and D. B. Holdridge,
  *Factorization using the quadratic sieve algorithm*, CRYPTO '83, Plenum,
  1984, pp. 103–113.
- S. Contini, *Factoring integers with the self-initializing quadratic sieve*,
  M.Sc. thesis, University of Georgia, 1997. The families in
  `qs/polynomial_family.rs`: `A` a product of base primes, `B = Σ ±H_j`, and
  the roots of each later polynomial derived from the last by Gray code.
- The multiplier is Silverman's eq. (18), p. 335, a modified form of the
  Knuth–Schroeppel function; Schroeppel's half is unpublished correspondence
  of the late 1970s, as Pomerance records in *A Tale of Two Sieves*. The
  two-adic term here splits `kn mod 8` into three cases rather than two.
- J. M. Pollard, *Factoring with cubic integers*, in A. K. Lenstra and
  H. W. Lenstra, Jr. (eds.), *The Development of the Number Field Sieve*,
  LNM 1554, Springer, 1993, pp. 4–10 — where the number field sieve starts.
- J. P. Buhler, H. W. Lenstra, Jr. and C. Pomerance, *Factoring integers with
  the number field sieve*, LNM 1554, pp. 50–94. The general form, which is
  what this crate implements: the algebraic factor base as `(p, r)` pairs,
  and the `f'(α)²` multiplier that lands `γ` in `ℤ[α]`.
- J. M. Pollard, *The lattice sieve*, LNM 1554, pp. 43–49. Special-`q`, and
  the `q`-lattice the sieve walks.
- J. Franke and T. Kleinjung, *Continued fractions and lattice sieving*,
  SHARCS 2005. The walk over a prime's lattice by its reduced basis, in
  `lattice_sieve.rs`.
- K. Aoki and H. Ueda, *Sieving using bucket sort*, ASIACRYPT 2004, LNCS
  3329, pp. 92–102. The large primes' hits bucketed by strip.
- A. K. Lenstra and M. S. Manasse, *Factoring with two large primes*, Math.
  Comp. 63 (1994), 785–798. Two large primes a side, the split of a
  cofactor into its two (`cofactor.rs`), and the count of matched partial
  relations that `relation_need.rs` forecasts from.
- T. Kleinjung, *On polynomial selection for the general number field
  sieve*, Math. Comp. 75 (2006), 2037–2047, and *Polynomial selection*, CADO
  workshop on integer factorization, Nancy, 2008, as set out by S. Bai,
  *Polynomial selection for the number field sieve*, PhD thesis, Australian
  National University, 2011, §4.2. The search in `kleinjung.rs`: a non-monic
  linear side, and his second algorithm's control of the two coefficients
  below the leading one.
- S. Bai, C. Bouvier, A. Kruppa and P. Zimmermann, *Better polynomials for
  GNFS*, Math. Comp. 85 (2016), 861–873. Size optimization by translation
  and lattice reduction.
- S. Bai, R. P. Brent and E. Thomé, *Root optimization of polynomials in
  the number field sieve*, Math. Comp. 84 (2015), 2447–2457. The root sieve
  over the rotations `f + (u·x + v)·g`, and the lifted `α` at multiple
  roots.
- S. Cavallar, *Strategies in filtering in the number field sieve*, ANTS-IV,
  LNCS 1838, Springer, 2000, pp. 209–231; C. Bouillaguet and P. Zimmermann,
  *Parallel structured Gaussian elimination for the number field sieve*,
  Mathematical Cryptology 1 (2021), 22–39. Singleton and clique removal and
  the merge, and the parallel form.
- L. M. Adleman, *Factoring numbers using singular integers*, STOC '91, ACM,
  1991, pp. 64–71 — the quadratic characters.
- B. A. Murphy, *Polynomial selection for the number field sieve integer
  factorisation algorithm*, PhD thesis, Australian National University, 1999.
  The selector computes `α`, `E`, and an `E′` correction. The skew objective in
  `lattice_geometry::skew_for` — the mean of `log₂|N|` over a fixed-area
  half-disc, found by ternary search — is this crate's own, not his.
- N. David and P. Zimmermann, *A new ranking function for polynomial
  selection in the number field sieve*, Contemporary Mathematics 754 (2020),
  315–331. `E′`, by which the finalists are ranked.
- M. L. Weitzman, *Optimal search for the best alternative*, Econometrica
  47 (1979), 641–654. The rule that ends the polynomial search: it goes on
  while a further special prime is expected to save more of the sieve than
  it costs.
- A. A. Balkema and L. de Haan, *Residual life time at great age*, Annals
  of Probability 2 (1974), 792–804; J. Pickands III, *Statistical inference
  using extreme order statistics*, Annals of Statistics 3 (1975), 119–131.
  The exponential law of a sample's excesses over a high threshold, from
  which the search reads what a further candidate is expected to gain.
- E. Thomé, *Square root algorithms for the number field sieve*, WAIFI 2012,
  LNCS 7369, Springer, 2012, pp. 208–224. `algebraic_square_root.rs` takes
  one of the routes he classifies, at every degree: his §1 direct lifting
  approach — one inert prime and a p-adic Newton lift, which is
  `rump::polynomial::HenselSquareRoot`; Couveignes's CRT-over-many-primes method is not
  used.
- P. L. Montgomery, *A block Lanczos algorithm for finding dependencies over
  GF(2)*, EUROCRYPT '95, LNCS 921, Springer, 1995, pp. 106–120. Called through
  `rump::gf2`, whose module records its own provenance.
- D. Coppersmith, *Solving homogeneous linear equations over GF(2) via block
  Wiedemann algorithm*, Math. Comp. 62 (1994), 333–350; E. Thomé,
  *Subquadratic computation of vector generating polynomials and improvement
  of the block Wiedemann algorithm*, J. Symbolic Comput. 33 (2002), 757–775.
  Block Wiedemann in three stages, the sequences and the solutions a slice a
  host, called through `rump::gf2::wiedemann`, whose module records its
  provenance; the staging across hosts is the run protocol's.
- H. W. Lenstra, Jr., *Factoring integers with elliptic curves*, Annals of
  Mathematics 126 (1987), 649–673; D. J. Bernstein, P. Birkner, T. Lange and
  C. Peters, *ECM using Edwards curves*, Math. Comp. 82 (2013), 1139–1179;
  H. Hisil, K. K.-H. Wong, G. Carter and E. Dawson, *Twisted Edwards curves
  revisited*, ASIACRYPT 2008, LNCS 5350, pp. 326–343. The elliptic-curve
  method in `ecm.rs` uses their twisted Edwards formulas to split one-word
  sieve cofactors. Two-word cofactor splitting uses rho.
- A. E. Western and J. C. P. Miller, *Tables of Indices and Primitive
  Roots*, Royal Society Mathematical Tables 9, Cambridge, 1968. The index
  calculus of `dlog.rs`.
- E. R. Canfield, P. Erdős and C. Pomerance, *On a problem of Oppenheim
  concerning "Factorisatio Numerorum"*, J. Number Theory 17 (1983), 1–28 — the
  smooth-number density every complexity claim in this file rests on.
- K. Dickman, *On the frequency of numbers containing prime factors of a
  certain relative magnitude*, Arkiv för Matematik, Astronomi och Fysik 22A
  (1930), no. 10, 1–14 — the weight Murphy's `E` integrates against, and the
  reason `E` is more than a size comparison.
- E. Bach and R. Peralta, *Asymptotic semismoothness probabilities*, Math.
  Comp. 65 (1996), 1701–1715 — the probability of a norm smooth but for one
  or two large primes, which the relation forecast and the smooth table in
  `smoothness.rs` integrate.

### The numerics

- I. O. Kerner, *Ein Gesamtschrittverfahren zur Berechnung der Nullstellen von
  Polynomen*, Numer. Math. 8 (1966), 290–294; independently E. Durand,
  *Solutions numériques des équations algébriques*, Tome I, Masson, Paris,
  1960; originating with Weierstrass (1891). The norm model obtains real and
  complex factors through rump's polynomial API.
- Cauchy's root bound, `1 + max|cᵢ/c_d|`, from the *Exercices de
  mathématiques*, Quatrième Année, Paris, 1829. It places Durand–Kerner's
  starting circle.
- G. Marsaglia, A. Zaman and J. C. W. Marsaglia, *Numerical solution of
  some classical differential-difference equations*, Math. Comp. 53 (1989),
  191–198. Dickman's `ρ` by its series on unit intervals, in
  `smoothness.rs`.
- Lagrange–Gauss two-dimensional reduction — Lagrange, *Recherches
  d'arithmétique*, 1773; Gauss, *Disquisitiones Arithmeticae*, 1801, art. 171
  — analysed in B. Vallée, *Gauss' algorithm revisited*, J. Algorithms 12
  (1991), 556–572. Called through `rump::lattice`, under the skewed metric
  `gnfs::skew` builds.
- The best-rational-approximation property of continued-fraction convergents,
  which is what makes `Skew::approximating` lose nothing: Hardy and Wright,
  *An Introduction to the Theory of Numbers*, ch. X.

### Surveys

C. Pomerance, *A Tale of Two Sieves*, Notices of the AMS 43 (1996), no. 12,
1473–1485, is the source of several passages quoted in the module documentation
and is worth reading before any of the above. It is the AMS's to distribute,
not this repository's, and is not included here; the Notices archive has it.

## License

BSD-3-Clause.

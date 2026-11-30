# How this number field sieve works, and how it differs from CADO-NFS

This file describes the pipeline and its mathematical sources, followed by
algorithmic differences from CADO-NFS. The module documentation in `src/gnfs/`
cites the sources at their implementation sites. Usage and operational
limits are in [HOWTO.md](HOWTO.md).

## 1. The pipeline

Every stage is safe Rust in two crates: `rump` for the arithmetic
(multiprecision integers, modular arithmetic, polynomials over ℤ and
ℤ/p, lattices, GF(2) linear algebra) and `factoring` for the sieve. No C,
no foreign code, no intrinsics.

The method is the one of Buhler, Lenstra & Pomerance (*Factoring integers
with the number field sieve*, LNM 1554, Springer, 1993, 50–94): a pair of
polynomials `f` and `g` with a common root `m` modulo `n`; pairs `(a, b)`
whose two norms are smooth, the relations; a set of relations whose
product is a square on both sides, found by linear algebra over GF(2);
and the two square roots, whose images modulo `n` give a congruence of
squares.

### 1.1 Polynomial selection

Below sixty digits the pair is a base-`m` cubic. From sixty digits the
pair is searched for (`gnfs/kleinjung.rs`, `gnfs/polynomial_selection.rs`).
The degree is `(3 ln n / ln ln n)^{1/3}` less six tenths, rounded: the
asymptotic degree of Buhler, Lenstra & Pomerance moved to the one
crossover measured, four to five near 105 digits. Where a size sits
close to a crossover both degrees are searched. Finalists are ranked within
each degree and interleaved for the sieve race.

*Generation* is Kleinjung's. The linear side is `g = m₂·x − m₁`, and for
each leading coefficient `a_d` (multiples of 60, so that 2, 3 and 5 have
projective roots) the expansion of `n` in powers of `m₁` and `m₂` gives
the other coefficients, the second small by construction (*On polynomial
selection for the general number field sieve*, Math. Comp. 75, 2006).
The third is controlled by his second algorithm (*Polynomial selection*,
CADO workshop, Nancy, 2008): `m₂` is a product of two primes of a band
`[P, 2P)` and a special prime, found as collisions of roots modulo `p²`.
The band and the range of `a_d` are rows by size, set by measurement;
the count of special primes is decided by the sieve the search serves
(below).

*Size optimisation* takes every raw pair. For a translation `k` and a
skew `s`, the polynomials `ℓ·f(x + k) + r(x)·g(x + k)` with `deg r ≤ d − 3`
are a lattice, and the `L²` norm over the sieve's region is a quadratic
form on it, so a reduced basis holds the short combinations (Bai,
Bouvier, Kruppa & Zimmermann, *Better polynomials for GNFS*, Math. Comp.
85, 2016, §3.3). The translations are those at which two coefficients
can vanish together (§3.4.1 there), each reduced at every decade of
skew; the best are polished by a short descent in translation and
rotation.

*The root sieve* is Bai, Brent & Thomé's (*Root optimization of
polynomials in the number field sieve*, Math. Comp. 84, 2015): for each
small prime power a table of the expected valuation of every rotation
class, filled by lifting roots, then a scan of the rotations the size
tolerance allows. A region too large to scan whole is scanned on the
best classes modulo 2 520, chosen among the classes that have a point in
it: a pair of high skew admits few `u` and many `v`, and only the
classes of those `u` meet its region.

*The objective* at every stage is Murphy's `E` (PhD thesis, ANU, 1999,
ch. 5), the expected yield with each side corrected by its `α`. The
large-prime variation uses semismoothness probabilities after Bach &
Peralta, with Dickman's `ρ` for the smooth part. The score uses the run's
own geometry: the area
one special-`q` lattice covers, and the smoothness bounds with the large
primes the sieve admits. It is integrated over the region in angle and
radius, not on the boundary alone, and both integrals are taken by a
Gauss–Laguerre rule: inward along a ray, where the area's weight is
Laguerre's, and along the boundary on each side of every direction in
which a norm vanishes or dips, the real part of a root, where the
acceptance is smooth in the logarithm of the distance and equal steps
of the angle would not resolve it. The best pairs by `E`, as many as
the pool's tail is read from, are ranked again by `E′` (David &
Zimmermann, *A new ranking function for polynomial selection in the
number field sieve*, Contemporary Mathematics 754, 2020), which adds
the spread of the smooth part and follows a pair's relations a lattice
in proportion, with a residual of some 5 per cent.

*The decision* is a race, since the score has that residual and the
race measures. Pairs sieve bands of special `q` side by side, in
rounds, at the parameters the run is expected to take, and a pair's
rate is its relations a lattice: the pairs sieve one region to one pair
of bounds, so a lattice costs each the same to a few parts in a
hundred, and the count is the same on every host and at every number of
threads, where seconds on a host of unlike cores are not. The pairs
join in the order of `E′`, four of a degree first and then for as long
as racing one more is expected to save the run more than it costs, its
bases and its round. What the logarithm of a pair's rate stands above
that of its score by is its residual; the next pair passes the best
rate if its residual passes what it needs for that; and the chance of
that, and the mean of what it passes it by, are read from the upper
tail of the residuals of the pairs raced, as the search reads its
pool's. It is the search's rule over again, with the finalists for
draws, and with its conventions: a tail is read from four at the
least, and no more join at once than have been raced. Each degree's
residuals are its own, since two degrees' scores are not on one scale.
The residuals are of one round, whose sampling error they hold with
the score's own; the rule takes all of it for the score's, and so errs
toward racing a pair too many and not one too few. A pair
leaves once its mean rate falls below the best by more than the spread
of the rounds allows, and the race stops when one is left or when its
rounds have cost what the choice can still be worth.

*The search's depth* is decided by the sieve it serves
(`gnfs/polynomial_selection/pool.rs`). A special prime `q` enters the
third coefficient's numerator and its denominator as `q²` alike and
leaves its size as it was, so the candidates of every special prime are
fresh draws from one distribution. The search is then a search with
recall at a cost a draw, and the expected gain is greatest when it goes
on exactly while a further special prime is expected to save more of
the sieve than it costs (Weitzman, *Optimal search for the best
alternative*, Econometrica 47, 1979).

The special primes are taken in blocks over the same leading
coefficients. The first block is the fewest special primes expected to
make four candidates, the least pool whose tail can be read. At a
leading coefficient a special prime is expected to make `Σ π(p)/p²`
candidates, the sum over the band's primes `p` and `π(p)` the band's
primes below `p`: the roots of two band primes agree once in the larger
prime's square, and a prime has one root on average. The band's own
pairs, with no special prime, are expected as many again, and the first
block takes them.

After each block the `E` of the candidates root-sieved are read as a
sample. Their excesses over a high threshold are close to exponential
(Balkema & de Haan, *Residual life time at great age*, Annals of
Probability 2, 1974; Pickands, *Statistical inference using extreme
order statistics*, Annals of Statistics 3, 1975), of a scale `b` that
is their mean. A further candidate exceeds the best of the `n` in hand
with probability `1/(n + 1)`, whatever their distribution, since each
of the `n + 1` is as likely the best as another; and by `b` on average
when it does. A pair's yield is in proportion to its `E`. So a search
taken from `m` special primes to `m′` is expected to save
`S·(b/M)·ln(m′/m)` of a sieve that costs `S` under the best pair `M`,
and at a cost `c` a special prime its best length is `S·b/(M·c)`:
there the last special prime saves what it costs. A search that has
taken as many has had enough; a shorter one takes the block that brings
it there. That is for a best not looked at. A best far above the tail
is exceeded less often than one in `n + 1`, and the exponential fitted
to the best `√n` gives a chance of exceeding it that is too large for
a tail whose hazard rises, as a normal's does. So where even by that
chance a special prime's candidates would save less than it costs, the
search has had enough before its length. `S` is the sieve alone, since
the stages after it need the same relations whatever the pair. It is projected by one probe of the pool's best pair, the
instrument that projects the plan, and taken in inverse proportion to
the best `E` after that. A sieve so carried
has been measured too long by a ninth to a third, for a cause not
settled. So only the largest block is taken on it, where the error
costs about that one block, and a smaller block or the search's end on
a projection made for the pair in hand. Then the race is run once, on
the finalists of the whole pool.

Two choices in this are conventions and not derivations: the tail is
read from the best `√n` of `n` candidates, and a block is at most as
many special primes as the search has taken, so that the fit is used no
further than the sample behind it.

The search's arithmetic is in words, which holds its primes below
`2³¹`: some 10⁸ special primes past the band. A search that has taken
them has had enough, whatever the rule says, and one asked for more is
refused.

The root sieve takes the candidates in order of `E` a batch at a time,
until a batch puts none among the pool's best.

A pair can also be given (`--poly`), in CADO-NFS's polynomial file
format; it is checked for the number before anything is built on it.

### 1.2 Factor bases

Both sides are treated projectively (`gnfs/factor_bases.rs`): a base
entry is a root `(p, r)` in `P¹(𝔽_p)`, with a projective root where `p`
divides the leading coefficient. Small primes contribute their powers as
separate sieve entries, the lifts of projective roots among them. No
prime is excluded for dividing the discriminant: the whole valuation at
a root is charged to its column, the quadratic characters (Adleman,
*Factoring numbers using singular integers*, STOC 1991), thirty-two of
them at primes above the base, make a dependency a square with high
probability, and the square root verifies it exactly.

### 1.3 The plan

The smoothness bounds, large-prime caps and region come from the size
schedule (`gnfs/plan.rs`). Unless the caller supplies a region or a bound,
`Parameters::balanced` divides the total base bound between the two sides
for the chosen pair in the one-large-prime configuration. Unless `q-lower`
is supplied, `recount::least_first_q` selects the first special `q` by the
number of lattices needed. The plan is made once and told to every
host, so all hosts describe the same matrix.

Samples measure the relation rate and mix of large primes. The mix gives
the relations the run needs (`gnfs/relation_need.rs`): large primes fall on `p` as `1/p` over
the window, a relation survives the singleton filter when each of its
large primes is shared, the shared primes are columns, and the need is
the least count whose survivors cover the columns: the birthday
arithmetic of Lenstra & Manasse (*Factoring with two large primes*,
Math. Comp. 63, 1994). This forecast sets the relation target. It does
not run a timed coordinate descent over the sieve parameters.

### 1.4 Relation collection

The sieve is Pollard's lattice sieve (*The lattice sieve*, LNM 1554,
1993) over special-`q` lattices (Davis & Holdridge, CRYPTO '83, for
special `q`), each reduced under the pair's skew
(`gnfs/lattice_geometry.rs`, `gnfs/lattice_sieve.rs`). The special `q`
are prime ideals of the algebraic side; one above the base is a column
of the matrix.

The plan gives a run one region, `|i| < I` and `1 ≤ j ≤ J` on a
lattice's reduced basis `u`, `v`. A lattice is swept over a region of
that area fitted to its own basis: where `v` is long against `u` the row
is doubled and the rows halved, as often as brings `J|v|/(I|u|)` nearest
one (`Region::shaped`). The norms grow with the distance from the
origin, so a region that reaches far along a long vector yields less
than one of the same area that does not. The basis is the reduction of
`r/q + i·s/q` for the root `r` and the skew `s`, so how many lattices
have a long `v` follows from `s/q` alone: none while the skew is past
`q`, and about a quarter of them once `q` is well past the skew.

Within a lattice a prime's points on a row are an arithmetic
progression, a stride. A prime smaller than the row is stepped along
each row, the smallest laid as a repeating pattern a vector at a time.
A larger prime is walked across the whole region once by Franke &
Kleinjung's enumeration (*Continued fractions and lattice sieving*,
SHARCS 2005), and its hits are sorted into buckets, one a strip of rows,
to be added when the strip is sieved (Aoki & Ueda, *Sieving using bucket
sort*, ASIACRYPT 2004). The strides' steps need an inverse a prime; the
lattices are prepared eight at a time and the inverses of one prime over
the eight are taken together (Montgomery's simultaneous inversion). A
position with both coordinates even is a pair with `a` and `b` both
even, never a relation, and is not sieved.

Each side's logarithms are summed in a byte. A position is a candidate
when both sums reach their thresholds, which come from the exact linear
form on the rational side and from a numeric model of the norm on the
algebraic side (`gnfs/norm_model.rs`), less an allowance for the large
primes. The strides are then walked again over the candidates alone, so
each candidate knows which base primes hit it, and confirmation
(`gnfs/confirmation.rs`) divides by those primes and trial-divides the
base primes below the sieve floor. It is exact: every prime recorded divides with its true exponent. What is
left over after the base must be one prime under the cap, or two whose
product is under a bound; a composite leftover of at most 64 bits is
split by ECM with a stage two, Pollard rho behind it (`cofactor.rs`,
`ecm.rs`).

### 1.5 From relations to the matrix

The relations are text files, one a range of special `q`. How many are
needed is forecast from a sample of them by the model of §1.3, and they
are read for the matrix only when their distinct count reaches the
forecast. The reader (`gnfs/harvest.rs`) streams the files in batches
and never holds them whole: a pair found under several special `q` is
kept once, by a fingerprint of the pair.

After the forecast's full pass counting sampled pairs, the matrix gather
reads the harvest twice (`gnfs/survivors.rs`). A relation that holds a
column no other relation holds is in no dependency, and removing it can
leave another alone in a column, so most of a harvest falls away before
the matrix. The singletons are nearly all in the columns beyond the
factor bases, the leftover primes and the special `q`, of which a
relation has at most five; so the first pass keeps of each relation its
pair's fingerprint and those columns, 48 bytes, and removes singletons
over them until none is left. Leaving a column out of every relation can
only keep a relation the exact rule would remove, never remove one it
would keep, so the survivors contain every row of the matrix. They are
still more than the matrix needs, and the surplus is removed on the same
few columns, in whole cliques of relations bound through a column two of
them hold, the heaviest first (Cavallar, below). The second pass places
what is left, each relation reduced to its pair and its row, and the
exact filter runs on them.

Filtering is rump's (`rump::gf2`): singletons are removed, the excess of
rows is cut down, and columns are merged in order of fill (Cavallar,
*Strategies in filtering in the number field sieve*, ANTS-IV, 2000;
Markowitz's order) until an elimination would raise the solver's cost
`rows · nonzeros`; there is no target density. The matrix is solved by
Montgomery's block Lanczos (EUROCRYPT '95), or by block Wiedemann
(Coppersmith, Math. Comp. 62, 1994) with its sequences in slices across
hosts; a small matrix goes to dense elimination. Every dependency is
verified against the original rows.

### 1.6 Square root

The rational square root is the integer square root of the product of
the rational values. The algebraic one (`gnfs/algebraic_square_root.rs`)
is the direct method of Thomé (*Square root algorithms for the number
field sieve*, WAIFI 2012): the product `δ` of the `a − bα` is reduced
modulo `f`; a square root is taken in `𝔽_q[x]/(f)` at a prime `q` where
`f` is irreducible, by Tonelli–Shanks in the field; and it is lifted by
Newton's iteration, the precision doubling each step (rump's
`HenselSquareRoot`), until the lift squares back to `δ` over ℤ, which is
the proof. The dependencies are taken one at a time until one splits
`n`.

### 1.7 A run across hosts

`factor N`, with `--host H` for each other host, is the whole interface
([RUN-PROTOCOL.md](RUN-PROTOCOL.md), `src/run/`). One coordinator process
owns the run and starts one worker a host over ssh. A directory that
every host sees holds the journal and the outputs; a worker writes in
its own subdirectory and the coordinator alone publishes, by a rename.
The journal is the run's whole record, so a run that crashed resumes
from it. Each stage states the memory it will hold before it starts and
is admitted against the process's allowance or refused.

The sieve is given out in ranges of special `q`, at least 128 of them
and at least 32 for each host, so that every host has one in hand until
the relations kept and in hand reach what the forecast expects. The
coordinator decides what is next at every event; what that asks of the
attempts so far it keeps as the journal is read, so that a decision's
cost grows with the hosts and not with the ranges sieved.

### 1.8 Arithmetic and storage limits

The integer being factored, polynomial coefficients, norms and square-root
products use multiprecision arithmetic. Murphy's `E`, skew estimates and
sieve thresholds use floating-point magnitudes.

GNFS lattice coordinates use signed 128-bit integers; each lattice's
region corners are checked for overflow. Relation primes use unsigned
64-bit integers. The sieve stores row starts, walked moduli and packed
bucket offsets in 32 bits. Filtering relation positions and matrix column
indices also use 32 bits, with bounds checked before assigning indices.
These storage widths limit the implementation independently of the size
of `n`; there is no automatic wider representation for every stage.

## 2. Where this differs from CADO-NFS

The comparison below concerns the algorithms and architecture described in
the cited papers and CADO-NFS documentation.

- **Distribution.** CADO is a work-unit server: `cado-nfs.py` cuts the
  computation into units, hands them to client processes over HTTP, and
  records each one's state in an SQLite database. Here one coordinator
  process sends each host a job over a pipe, and the hosts read and
  write files in one directory they all see. No server and no database;
  resumption is the directory and its journal.
- **Objective.** CADO ranks raw candidates by a size norm plus an
  expected rotation gain and applies `E` at the end, on a fixed area
  and bounds. Here `E` over the run's own geometry ranks every stage,
  and a sieving race makes the final choice.
- **Generation and optimisation.** The same algorithms: Kleinjung's
  second algorithm, size optimisation by lattice reduction, the
  Bai–Brent–Thomé root sieve. CADO spends far more on the search and
  its root optimiser, and finds a better pair at 155 digits.
- **Parameters.** CADO reads them from a file by size. Here a schedule
  gives a starting row and the plan is measured on the number, with the
  relations needed forecast from the sample's own large primes.
- **Sieve engine.** The same Franke–Kleinjung enumeration and bucket
  sieving, with buckets per strip of rows where CADO has 64 KB regions
  and several bucket levels. Confirmation divides by the primes the
  sieve named on both sides. CADO runs cofactorisation chains chosen by
  a cost model (Kleinjung, *Cofactorisation strategies for the number
  field sieve*, SHARCS 2006); here a fixed ECM plan and rho.
- **Filtering.** CADO merges to a target density; here the stopping rule
  is the solver's cost. CADO's linear algebra is block Wiedemann; here
  block Lanczos by default and block Wiedemann across hosts.
- **Square root.** Thomé (WAIFI 2012) describes CADO's square root as
  the CRT approach, roots at several primes recombined; here his direct
  approach, the lift at one prime.

## 3. Mathematical references

The algorithm modules cite their primary sources. [README.md](README.md)
collects the main references, and `rump/CITATIONS.md` covers the arithmetic library.

Attribution to Buhler, Lenstra & Pomerance is to the paper as a whole.

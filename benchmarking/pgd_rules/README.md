# PGD update rules: what was compared, and why `main` keeps spg and fista

`main` offers two PGD update rules (`--pgd_rule`): `spg`, the default, and `fista`, the previous default. Before that choice, nine rules were compared on card, PLE and SHA-1. This folder keeps those rules, the scripts that compared them and the results. The rest of this README records why the other rules are not on `main`.

## Contents

- `loop_control_all_rules.py`: `solvers/loop_control.py` as it stood when the comparisons ran, with every rule, selected by the environment variable `AFSAT_PGD`. It predates `main`'s `--pgd_rule` option and other later changes, so it is a record, not a drop-in replacement. To run these rules on `main` they would have to be ported into `PGD_RULES` in `solvers/loop_control.py`.
- `pgd_rule_screen.sh`: the screen (time to first solution over a set of card, PLE and SHA-1 instances, one rule after another).
- `pgd_rule_report.py`: the card and PLE report for harvested Gadi runs (`benchmarking/harvest_runs.py` format), with PAR-2, per-instance comparisons against fista and, with `--bootstrap`, paired confidence intervals.
- `sha_rule_report.py`: the SHA-1 report for harvested Gadi runs: fewest unsatisfied clauses per instance and rule, with paired bootstrap confidence intervals.
- `check_spg.py`: a cross-check of the jaxopt-based SPG rule against an independent Optimistix-style implementation.
- `results/`: the reports of the Gadi runs, from which the tables below are taken (the raw run logs are kept outside the repository):
  - `card_ple_seeded.txt`: card and PLE with random seeds (`pgd_rule_report.py <harvest> --paper <harvest> --ref <harvest> --bootstrap 4000`);
  - `card_ple_fixed_seed.txt`: the earlier fixed-seed run of the same comparison;
  - `sha1_r20_seeded.txt`: SHA-1 r20 with random seeds (`sha_rule_report.py <harvest>`).

`pgd_rule_screen.sh` and `check_spg.py` select rules with `AFSAT_PGD`, which `main` does not read.

## The rules

All stop on the gradient mapping, and all use the carried line search (the sufficient-decrease test evaluated once per trial).

| Rule | Description |
|---|---|
| `fista` | FISTA with jaxopt's backtracking (the default before `spg`) |
| `fista_proj` | FISTA with the extrapolated point projected onto the box before it is evaluated; with `AFSAT_EXTRAP_BOUND=b`, clipped to [−b, b] instead |
| `pg` | projected gradient without momentum |
| `spg` | spectral projected gradient: SPG2 of Birgin, Martínez and Raydan (SIAM J. Optim. 10, 2000), with a Barzilai–Borwein (BB) step and a non-monotone Armijo search |
| `fista_bb` | monotone safeguarded FISTA (MFISTA-style) with a BB initial step |
| `fista_nmbb` | `fista_bb` with a Zhang–Hager non-monotone reference (eta 0.85, as in nmAPG) |
| `fista_spg` | FISTA momentum with SPG steps |
| `ag` | Ghadimi and Lan's accelerated gradient (Math. Program. 156, 2016, Algorithm 2): feasible iterates, with a guarantee for non-convex objectives on a bounded convex set |
| `at` | Auslender–Teboulle (Tseng's 2008 variant 2): feasible iterates, convex theory only |

**Why the question arose.** FISTA's extrapolated point can leave the box, where the multilinear objective has no meaning and grows like a polynomial (values reached 1e54 on PLE). One such point per batch can exhaust its line search on every iteration and hold the whole batch to the iteration limit.

## Results

### Laptop screen (60 s limit, fixed seed, so starts are paired)

| Rule | Card PAR-2 (12 instances) | PLE solved, PAR-2 (12) | SHA-1 r20 hb10, best unsatisfied in 60 s |
|---|---|---|---|
| fista | 1.31 | 9/12, 34.0 | 606 |
| fista_proj | 0.57 | 9/12, 33.6 | 597 |
| pg | 0.80 | 9/12, 36.4 | 607 |
| spg | 0.74 | 12/12, 9.3 | 548 |
| fista_bb | 0.82 | 9/12, 34.4 | 587 |
| fista_nmbb | 0.82 | 9/12, 35.9 | 579 |
| fista_spg | 2.15 | 10/12, 27.5 | 532 |

A second screen with the same design added the feasible accelerated methods:

| Rule | Card solved, PAR-2 | PLE solved, PAR-2 | PLE PAR-2 at n = 40 / 50 / 60 | SHA-1 r20 hb10: best unsatisfied, batches |
|---|---|---|---|---|
| fista | 12/12, 1.34 | 9/12, 34.1 | 0.68 / 4.86 / 96.8 | 606, 194 |
| spg | 12/12, 0.79 | 12/12, 9.7 | 0.33 / 4.45 / 24.2 | 543, 650 |
| ag | 12/12, 0.59 | 8/12, 43.2 | 0.68 / 8.83 / 120 | 594, 416 |
| at | 12/12, 0.86 | 4/12, 86.5 | 19.4 / 120 / 120 | 640, 696 |

Sudoku and random 3-SAT were unsolved by every rule in 60 s and are left out. The 12-instance screens overstated spg on PLE compared with Gadi (below), so they served only to choose rules for the Gadi runs.

### Gadi, random seeds: card and PLE (500 instances each, 5 repetitions with distinct seeds)

| Rule | Card PAR-2 | PLE PAR-2 | PLE instances with every repetition solved | Faster than fista on (card / PLE, of 500) |
|---|---|---|---|---|
| fista | 0.10 | 4.40 | 500 | — |
| fista_proj | 0.05 | 6.12 | 499 | 496 / 182 |
| spg | 0.10 | 4.88 | 500 | 367 / 399 |
| fista_nmbb | 0.06 | 13.49 | 475 | 491 / 157 |
| fista_spg | 0.16 | 5.37 | 500 | 173 / 249 |

Paired differences against fista, in seconds (mean over instances of the per-instance mean time; bootstrap 95% CI, 4,000 resamples):

| Rule | Card | PLE, all | PLE n=50 | PLE n=60 |
|---|---|---|---|---|
| fista_proj | −0.04 (−0.05, −0.04) | +1.73 (+0.98, +2.52) | +0.43 | +8.21 (+4.69, +11.76) |
| spg | −0.00 (−0.01, +0.00) | +0.48 (−0.07, +1.06) | −0.08 | +2.65 (−0.09, +5.40) |
| fista_nmbb | −0.04 (−0.04, −0.03) | +9.09 (+7.02, +11.36) | +1.12 | +44.33 (+36.60, +52.22) |
| fista_spg | +0.06 (+0.05, +0.07) | +0.98 (+0.34, +1.60) | +0.30 | +4.58 (+1.49, +7.63) |

- spg ties fista: it is faster on small PLE instances (n = 20–40, each significant) and slower on the n = 60 tail (not significant).
- fista_proj and fista_nmbb are significantly worse on PLE; fista_spg is significantly worse on both families.
- Card differences of about 0.05 s are negligible against about 4.5 s of wall time.

### Gadi, random seeds: SHA-1 preimages (all 16 r20 instances, hb10 to hb160)

`--xor_rref -b 16 -t 300`, 5 repetitions per rule; 240 runs, none solved. Lower is better: the fewest unsatisfied clauses found. Mean (minimum) over the 5 repetitions:

| Instance | fista | spg | fista_spg |
|---|---|---|---|
| hb10 | 463.2 (459) | 442.6 (438) | 435.0 (430) |
| hb20 | 466.2 (463) | 449.2 (432) | 438.0 (429) |
| hb30 | 462.2 (447) | 448.0 (440) | 441.8 (438) |
| hb40 | 465.8 (454) | 452.2 (447) | 442.4 (435) |
| hb50 | 466.8 (456) | 451.2 (442) | 448.2 (442) |
| hb60 | 472.6 (456) | 454.6 (446) | 447.8 (442) |
| hb70 | 473.8 (467) | 458.8 (453) | 450.0 (434) |
| hb80 | 483.8 (478) | 446.0 (425) | 445.0 (440) |
| hb90 | 482.4 (475) | 460.0 (449) | 450.2 (445) |
| hb100 | 482.8 (477) | 470.2 (464) | 455.2 (453) |
| hb110 | 481.4 (474) | 467.6 (466) | 458.0 (455) |
| hb120 | 487.0 (481) | 469.4 (464) | 457.4 (442) |
| hb130 | 489.8 (486) | 469.6 (459) | 459.0 (449) |
| hb140 | 478.8 (471) | 462.4 (453) | 448.4 (429) |
| hb150 | 480.8 (476) | 453.2 (443) | 444.4 (437) |
| hb160 | 449.8 (438) | 428.0 (424) | 411.6 (406) |

| Comparison | Difference in the per-instance mean | 95% CI (bootstrap, 10,000 resamples) | Better on |
|---|---|---|---|
| spg − fista | −19.0 (−4.0%) | −22.4, −16.3 | 16/16 |
| fista_spg − fista | −28.4 (−6.0%) | −31.3, −25.7 | 16/16 |
| fista_spg − spg | −9.4 (−2.1%) | −11.3, −7.5 | 16/16 |

Median batches in 300 s: fista about 2,000, spg about 5,600, fista_spg about 4,850. fista_spg runs fewer batches than spg yet reaches lower counts, so on SHA-1 its advantage is better descents, not more of them.

### Why the feasible variants lose on PLE: excursions outside the box

fista_proj with the extrapolated point clipped to [−b, b], from b = 1 (fista_proj) to ∞ (fista), on 10 PLE instances each at n = 50 and n = 60. Each arm ran 20 batches of 4,096 descents per instance from the same starting points; a success is a descent ending at or below the MaxSAT threshold.

| Arm | n=50 successes | n=50 batches with a success | per 100 s of batches | iterations per descent | n=60 successes |
|---|---|---|---|---|---|
| b = 1 | 33 | 32/200 | 18.2 | 30.7 | 4 |
| b = 1.5 | 54 | 48/200 | 26.3 | 43.2 | 2 |
| b = 2 | 58 | 54/200 | 29.5 | 46.6 | 2 |
| b = 4 | 56 | 49/200 | 26.7 | 48.9 | 3 |
| fista (∞) | 56 | 49/200 | 26.8 | 48.9 | 3 |
| spg | 43 | 40/200 | 38.8 | 13.1 | 5 |

- **n = 50:** allowing excursions raises the success rate per descent by about 70%, which is significant (fista − b1: +23, 95% CI +5 to +41). The gain levels off by b ≈ 1.5–2; b = 4 is identical to unbounded FISTA, whose extrapolated points never left [−4, 4].
- **spg:** it succeeds less often per descent, but its batches cost half as much, so it is best per unit time at n = 50.
- **n = 60:** successes (2–5 per arm) are too rare to compare.
- **A probable mechanism:** each XOR term is a product of its variables. Inside the box such products, and the gradients of long clauses, can be tiny; outside it they grow, which strengthens long clauses' signal much as a degree reweighting would. This is inferred, not measured.
- **SHA-1:** the same test on r20 hb10, hb80 and hb160 found the extent of the excursions matters little there. No bound brings FISTA close to the spectral rules: at the 10% quantile of final unsatisfied counts, spg is about 24 better than fista and fista_spg about 40 better.

### The feasible accelerated methods

- `ag` is the fastest rule on card (under half fista's time), where every rule is already fast. It loses on PLE, slightly against fista and more at n = 50, and gains little on SHA-1 (594 against fista's 606, and spg's 543).
- `at` is far worse on PLE, and fails to reach a stationary point within 100 iterations on a non-convex test problem. On a convex quadratic in the box, its gap after 100 iterations is 1.3e-3, against about 3e-14 for the other rules.
- The guarantee ag carries concerns convergence to stationary points. These benchmarks reward reaching a good stationary point quickly, which favours longer, less conservative steps (spg) or excursions (fista).

### Exactly-one encodings (spg against fista before the switch)

With `--pgd_rule`, 3 seeds per cell, 30 s cap:
- **ramsey3_16, none solved:** best unsatisfied 8, 7, 8 (spg) against 8, 9, 9 (fista).
- **The balanced Ramsey instance:** fista was faster.
- **With `--eo_simplex`:** spg solved sudoku_cnf_10 in 2 of 3 runs, where fista solved none.

No regression from spg beyond noise.

## The decision

**`spg` became the default:**
- On SHA-1, the target family, both spectral rules beat fista on every instance.
- On PLE, spg ties fista on time, and both solved all 2,500 repetitions.
- On card, the differences are negligible against start-up time.
- SPG also suits a one-evaluation-per-step solver: about 1.1 steps per iteration, and an Optimistix implementation matches the jaxopt one bitwise on the CPU.

**`fista` stays as an option:** its excursions outside the box help on PLE, and it is slightly ahead of spg on the n = 60 PLE tail (+2.65 s for spg, not significant).

**The other rules are not on `main`:**
- fista_proj, fista_nmbb, pg, fista_bb and at are worse than fista or spg wherever they differ significantly.
- ag wins only on card, where wall time is all start-up.
- The extrapolation bound is no better than plain FISTA on PLE, and irrelevant on SHA-1.

**fista_spg is the one rule worth revisiting:** it has the best SHA-1 descents (2.1% below spg on all 16 instances), but it is significantly slower on PLE (+0.98 s PAR-2) and on card.

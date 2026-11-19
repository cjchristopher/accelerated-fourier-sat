"""How much could discrete escape moves (flipping one or two variables) gain at the points where PGD descents end?

    python benchmarking/sha_flip_measure.py <instance> [--batch B] [--points P] [--pair_k K] [--chain C]

Runs one batch of production PGD descents (build_solver: objective, XOR RREF projection, unit literals pinned), takes
the P best end points as vertices (signs of the projected point), and for each:
  - counts unsatisfied clauses;
  - flips each candidate variable (unpinned and not an RREF dependent: flipping a free variable re-derives the
    dependents through the projection) and re-verifies, giving the change in the unsatisfied count of every single
    flip: how many improve, and the best;
  - for the K candidates with the best single-flip change, flips every pair and re-verifies: how many pairs improve,
    and the best;
  - greedy chain: repeatedly applies the best improving single flip, or failing that the best improving pair among
    the top K, up to C moves, and reports the count at the end.
Changes are exact (re-evaluation), so they hold under the projection, where the multilinear 2-flip identity does not.
"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())
import afsat  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from afsat import build_solver, get_mesh, make_batch_programs, prepare_problem, shard_tree
from utils import AFSATConfig

ap = argparse.ArgumentParser()
ap.add_argument("instance")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--points", type=int, default=4)
ap.add_argument("--pair_k", type=int, default=64)
ap.add_argument("--chain", type=int, default=30)
ap.add_argument("--chunk", type=int, default=256)
args = ap.parse_args()

cfg = AFSATConfig()
cfg.runtime_common.n_devices = 1
prepared, prefixes, _, _ = prepare_problem(args.instance, cfg, prefix_file="")
mesh, osh, bsh = get_mesh(jax.devices("gpu")[:1])
jax.sharding.set_mesh(mesh)
objs = shard_tree(prepared.objectives, osh)
weights = shard_tree(tuple(jnp.ones((o.clauses.lits.shape[0],)) for o in objs), osh)
solver, _ = build_solver(cfg, prepared.objectives, objs, prepared.n_var, prepared.xor_rref_meta, prefixes)
evaluator, verifier = solver._evaluator, solver._verifier
draw, _, _ = make_batch_programs(args.batch, prepared.n_var, "bias", False, False, 0.9, weights, bsh)
n = prepared.n_var

_, x0, fixed, _ = draw(jax.random.PRNGKey(0), prefixes)
fixed_row = np.asarray(fixed)[0] if np.asarray(fixed).shape[-1] == n else np.zeros(n, bool)
x_opt, _, iters, unsat_ct, _ = solver.run(x0, fixed, weights)
order = np.argsort(np.asarray(unsat_ct).ravel())[: args.points]
dep = set() if prepared.xor_rref_meta is None else set(np.asarray(prepared.xor_rref_meta.dependent_indices).tolist())
candidates = np.array([v for v in range(n) if not fixed_row[v] and v not in dep])
fixed_one = jnp.asarray(fixed_row)


@jax.jit
def count(xs):
    """Unsatisfied clauses at each vertex in xs (B, n), after the projection re-derives the dependents."""
    projected = jax.vmap(lambda x: evaluator(x, fixed_one, weights)[1][0])(xs)
    return jax.vmap(lambda x: jnp.sum(verifier(jnp.sign(x))))(projected)


def counts_of(base, flips):
    """Unsatisfied count after each flip set (rows of variable index arrays, -1 = none)."""
    out = []
    for s in range(0, len(flips), args.chunk):
        block = flips[s : s + args.chunk]
        xs = np.repeat(base[None, :], len(block), axis=0)
        for col in range(block.shape[1]):
            rows = block[:, col] >= 0
            xs[rows, block[rows, col]] *= -1
        out.append(np.asarray(count(jnp.asarray(xs))))
    return np.concatenate(out)


def analyse(base):
    u0 = int(count(jnp.asarray(base[None, :]))[0])
    single = counts_of(base, candidates[:, None]) - u0
    top = candidates[np.argsort(single, kind="stable")[: args.pair_k]]
    pairs = np.array([(a, b) for i, a in enumerate(top) for b in top[i + 1 :]])
    pair = counts_of(base, pairs) - u0
    return u0, single, pairs, pair


print(f"{os.path.basename(args.instance)}: {n} vars, {len(candidates)} flip candidates; batch {args.batch}, "
      f"iterations mean {np.asarray(iters).mean():.1f}, unsat mean {np.asarray(unsat_ct).mean():.1f} "
      f"min {int(np.asarray(unsat_ct).min())}")
for p in order:
    base = np.sign(np.asarray(evaluator(x_opt[p], fixed_one, weights)[1][0]))
    base[base == 0] = 1
    u0, single, pairs, pair = analyse(base)
    line = (f"  point {p}: unsat {u0}; 1-flips improving {(single < 0).sum()} (best {single.min():+d}), "
            f"neutral {(single == 0).sum()}; pairs among top {args.pair_k}: improving {(pair < 0).sum()} "
            f"(best {pair.min():+d})")
    # Greedy chain of improving moves.
    cur, u = base.copy(), u0
    for _ in range(args.chain):
        if single.min() < 0:
            cur[candidates[np.argmin(single)]] *= -1
        elif pair.min() < 0:
            a, b = pairs[np.argmin(pair)]
            cur[a] *= -1
            cur[b] *= -1
        else:
            break
        u, single, pairs, pair = analyse(cur)
    print(line + f"; greedy chain ({args.chain} moves max) ends at {u}")

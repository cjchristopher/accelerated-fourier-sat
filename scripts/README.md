# Scripts

Utilities and instance tools. Run them from the repository root; each script's docstring or header gives its usage. Benchmarks and performance studies are in `benchmarking/`, and the feature checks in `testing/`.

**Utilities**
- `validate_solution.py`: check which clauses a solution leaves unsatisfied.
- `show_sudoku_solution.py`, `costas_grid_visualizer.py`: display solutions.
- `hybrid_to_pbo.py`, `sat4j_enumerate.py` (with `sat4j/`, `SAT4Jenum_README.md`): conversion, and reference enumeration with SAT4J.
- `verify_env.py`: check every installed file against the SHA-256 in its package's RECORD.

**SHA-1 instance tools**
- `sha1_relax.py`: the low-k carry-aligned relaxation of a sha1-sat preimage instance, and a two-node Dagster DAG (relaxation, then the exact formula).
- `sha1_direct_adders.py`: rewrite sha1-sat's Tseitin adders (XOR form) into a direct encoding without auxiliary variables.

# Feature checks

Verification scripts for individual AFSAT features. Each compares a feature against an independent reference and exits non-zero if a required check fails. Run them from the repository root, with the problem files given as paths:

| Script | Checks | Example |
|---|---|---|
| `check_xor_rref.py` | XOR RREF projection: every projected point satisfies every XOR clause (against an oracle on the original clauses), under each prefix mode, and the grouped row layout matches the padded block it replaced | `python testing/check_xor_rref.py tests/sha1/preimage/r20/sha1sat_preimage_r20_hb10_seed123123_xor.cnf` |
| `check_eo_simplex.py` | exactly-one groups as simplices (`--eo_simplex`): the simplex projection against a sort-based reference, pinned members, decoding, and the exact OR term against brute force | `python testing/check_eo_simplex.py tests/ramsey/ramsey_3_16_vbal_only_eo.hybrid tests/sudoku_cnf_10.hybrid` |
| `check_fe_spectrum.py` | the Walsh-Fourier evaluation modes (`fe_spectrum.py`, `AFSAT_FE_EVAL`) against an oracle that shares no code with them | `python testing/check_fe_spectrum.py tests/sudoku_cnf_10.hybrid` |
| `check_loop_control.py` | the loop strategies (`solvers/loop_control.py`): the loop-aware solvers step as stock jaxopt does, and `Optimiser.run` picks the strategy by batch size | `python testing/check_loop_control.py tests/sudoku_cnf_10.hybrid` |

`check_eo_simplex.py` runs on the CPU; the others use the GPU if there is one. Each takes from a few seconds to about a minute on the instances above.

These are checks rather than unit tests: they run the real solver on real instances. A unit-test suite is still to come.

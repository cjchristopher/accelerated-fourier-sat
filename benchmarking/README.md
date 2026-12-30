# Benchmarking

Benchmark runners, reports and performance studies. Run them from the repository root; each script's docstring or header gives its usage. Experiments on Gadi are defined in TOML and run by the experiment manager, `solvers/exp_manager.py`, which generates and submits the PBS jobs and collects their output. The feature checks are in `testing/`.

**Benchmark runs**
- `timed_run.sh`: one solver invocation under the conditions shared by every solver in a comparison.
- `ab_bench.sh`, `ab_report.py`: one instance under named solver configurations, old against new, and its summary.
- `opt_quality_report.py`: per-descent solution quality, PGD against L-BFGS-B, from `ab_bench.sh` output.
- `harvest_runs.py`: collect experiment-manager runs into one summary per experiment.
- `aaai_rerun_report.py`, `aaai_rerun_plots.py`, `aaai_rerun_figs.py`, `aaai_rerun_preprint_figs.py`: the benchmark rerun against the preprint and FastFourierSAT: time to first solution, PAR-2, cactus plots.
- `report_spread_figs.py`: the final report's figures of AFSAT against FastFourierSAT: per-instance mean over random seeds, the spread across them, and the fixed-seed and preprint runs for reference.
- `report_figs.py`: the engineering report's figures, in the preprint's style: time to first solution and wall time per family, at matching reweighting settings.

**Performance studies**
- `batch_sweep.py`: throughput by batch size, with no convergence stragglers.
- `fe_kernel_bench.py`: kernel-only timing of the objective under each evaluator configuration.
- `occupancy_sweep.py`, `occupancy_job.sh`: where the batched evaluation saturates the device.
- `ncu_one_batch.py`, `ncu_sweep.sh`, `ncu_report.py`: hardware counters with Nsight Compute.
- `loop_strategy_bench.sh`, `loop_strategy_report.py`: every loop strategy (`AFSAT_LOOPS`) on one instance.
- `loop_cost_probe.py`, `loop_cost_sweep.sh`: cost model for PGD's line-search loop strategy.
- `loop_overhead.py`: how much of a PGD iteration is loop overhead, against back-to-back evaluations of the same objective.
- `cmdbuf_check.sh`: the same measurement with and without XLA's device-side loop control (command buffers over `WHILE` and `CONDITIONAL`).
- `iter_ratio_report.py`: upper bound on what continuous batching could recover, from run logs.
- `sha_flip_measure.py`: what one- and two-variable flips could gain at the points where PGD descents end.

**Studies with their own folder**
- `pgd_rules/`: the PGD update rules compared before `main` settled on `spg` (default) and `fista`, with the rules' code, the screening scripts and the results. Its README explains why the other rules are not on `main`.
- `livelock/`: a minimal reproduction of a GPU hang in `vmap` of `lax.while_loop` (the predicate is evaluated twice and the copies can round differently), with the issue text in `jax_issue.md`.

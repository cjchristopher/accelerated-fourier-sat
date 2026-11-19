"""
Experiment Manager for ffsat.

Declarative experiment definitions via TOML configs. Generates PBS job scripts,
manages submission queues, and organises results by experiment group.

Usage:
    # Submit an experiment from a TOML config
    python experiment_manager.py submit experiments/my_experiment.toml

    # Submit with a custom group tag (overrides config)
    python experiment_manager.py submit experiments/my_experiment.toml --group "ablation_v2"

    # Check status of running experiments
    python experiment_manager.py status

    # Check status of a specific experiment group
    python experiment_manager.py status --group "batch_size_sweep"

    # Start a persistent daemon that drains a queue of TOML configs
    python experiment_manager.py daemon experiments/queue.txt

    # Dry-run: generate PBS scripts without submitting
    python experiment_manager.py submit experiments/my_experiment.toml --dry-run

    # Collect results for an experiment group into a single JSON
    python experiment_manager.py collect --group "batch_size_sweep"
"""

from __future__ import annotations

import argparse
import copy
import datetime
import glob
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

# ── Compatibility: tomllib was added in 3.11 ──
if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomllib  # type: ignore[import]
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[import,no-redef]
        except ImportError:
            raise ImportError(
                "Python < 3.11 requires the 'tomli' package. Install with: pip install tomli"
            )

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

FFSAT_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_BASE = Path("/g/data/y08/cjc659/experiment_results")
DEFAULT_ENV_ACTIVATE = "/g/data/y08/cjc659/envs/ffsat/bin/activate"
DEFAULT_MODULES = "python3 python3-as-python nvidia-hpc-sdk cuda"
PBS_MAX_ARRAY_SIZE = 10  # Gadi limit
MAX_QUEUED_JOBS = 95  # Leave headroom below the 1000 PBS limit


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PBSResources:
    """PBS resource requirements."""
    queue: str = "gpuvolta"
    project: str = "y08"
    storage: str = "gdata/y08"
    walltime: str = "01:00:00"
    ngpus: int = 4
    ncpus: int = 0  # 0 = auto (12 * ngpus for gpuvolta)
    mem: str = "20GB"
    jobfs: str = "5GB"
    restartable: bool = True

    def __post_init__(self):
        if self.ncpus == 0:
            self.ncpus = 12 * self.ngpus


@dataclass
class SolverParams:
    """Parameters forwarded to ffsat.py."""
    timeout: int = 300
    batch: int = -1
    fuzz: int = 0
    restart_thresh: int = 0
    n_devices: int = 0      # 0 = use all available
    benchmark: bool = False
    counting: int = 0
    warmup: bool = True
    rand_seed: int = -1
    ffsat_seed: bool = False
    xor_rref: bool = False
    debug: str = "ERROR"
    prefix: str = ""
    iters_desc: int = 100
    unsat_thresh: float = 0
    sample_meth: str = "bias"
    solver_tol: float = 1e-3
    stdout_log: bool = True

    def to_cli_args(self) -> list[str]:
        """Convert to ffsat.py CLI arguments."""
        args = []
        args.extend(["-t", str(self.timeout)])
        args.extend(["-b", str(self.batch)])
        if self.fuzz:
            args.extend(["-f", str(self.fuzz)])
        if self.restart_thresh:
            args.extend(["-r", str(self.restart_thresh)])
        if self.n_devices:
            args.extend(["-n", str(self.n_devices)])
        if self.benchmark:
            args.append("-e")
        if self.counting:
            args.extend(["-c", str(self.counting)])
        if self.warmup:
            args.append("-w")
        if self.rand_seed != -1:
            args.extend(["-s", str(self.rand_seed)])
        if self.debug != "ERROR":
            args.extend(["-d", self.debug])
        if self.prefix:
            args.extend(["-p", self.prefix])
        if self.iters_desc != 100:
            args.extend(["-i", str(self.iters_desc)])
        if self.unsat_thresh:
            args.extend(["-u", str(self.unsat_thresh)])
        if self.sample_meth != "bias":
            args.extend(["-m", self.sample_meth])
        if self.solver_tol != 1e-3:
            args.extend(["-q", str(self.solver_tol)])
        if self.stdout_log:
            args.append("--stdout_log")
        if self.ffsat_seed:
            args.append("--ffseed")
        if self.xor_rref:
            args.append("--xor_rref")
        print(args)
        return args


@dataclass
class Experiment:
    """A complete experiment specification."""
    name: str
    group: str
    description: str = ""
    pbs: PBSResources = field(default_factory=PBSResources)
    solver: SolverParams = field(default_factory=SolverParams)
    input_files: list[str] = field(default_factory=list)
    input_dir: str = ""
    input_glob: str = "*.cnf"
    input_prefix: str = ""  # Prefix prepended to each input path
    repetitions: int = 1
    results_dir: str = ""
    env_activate: str = DEFAULT_ENV_ACTIVATE
    modules: str = DEFAULT_MODULES
    script: str = "ffsat.py"  # Which script to run (always the real one)
    extra_args: list[str] = field(default_factory=list)
    files_per_job: int = 0  # 0 = one file per array element; >0 = batch N files per element
    command: str = ""  # Custom command template (overrides script+solver args). Use {file} placeholder.
    workdir: str = ""  # Working directory for command execution (default: FFSAT_ROOT)
    env_setup: str = ""  # Extra shell commands run after env activation (e.g. cd, export)


# ─────────────────────────────────────────────────────────────────────────────
# Config parsing
# ─────────────────────────────────────────────────────────────────────────────

def load_experiment(toml_path: str | Path) -> Experiment:
    """Load an experiment definition from a TOML file."""
    toml_path = Path(toml_path)
    with open(toml_path, "rb") as f:
        raw = tomllib.load(f)

    exp = raw.get("experiment", {})
    pbs_raw = raw.get("pbs", {})
    solver_raw = raw.get("solver", {})
    inputs_raw = raw.get("inputs", {})

    pbs = PBSResources(**{k: v for k, v in pbs_raw.items() if k in PBSResources.__dataclass_fields__})
    solver = SolverParams(**{k: v for k, v in solver_raw.items() if k in SolverParams.__dataclass_fields__})

    experiment = Experiment(
        name=exp.get("name", toml_path.stem),
        group=exp.get("group", "default"),
        description=exp.get("description", ""),
        pbs=pbs,
        solver=solver,
        input_dir=inputs_raw.get("dir", ""),
        input_glob=inputs_raw.get("glob", "*.cnf"),
        input_prefix=inputs_raw.get("prefix", ""),
        input_files=inputs_raw.get("files", []),
        repetitions=exp.get("repetitions", 1),
        results_dir=exp.get("results_dir", ""),
        env_activate=exp.get("env_activate", DEFAULT_ENV_ACTIVATE),
        modules=exp.get("modules", DEFAULT_MODULES),
        script=exp.get("script", "ffsat.py"),
        extra_args=exp.get("extra_args", []),
        files_per_job=exp.get("files_per_job", 0),
        command=exp.get("command", ""),
        workdir=exp.get("workdir", ""),
        env_setup=exp.get("env_setup", ""),
    )

    return experiment


def resolve_input_files(exp: Experiment) -> list[str]:
    """Resolve the full list of input files from an experiment config."""
    files = []

    # Explicit file list
    for f in exp.input_files:
        full = os.path.join(exp.input_prefix, f) if exp.input_prefix else f
        files.append(os.path.expanduser(full))

    # Directory + glob
    if exp.input_dir:
        dir_path = os.path.expanduser(
            os.path.join(exp.input_prefix, exp.input_dir) if exp.input_prefix else exp.input_dir
        )
        pattern = os.path.join(dir_path, exp.input_glob)
        found = sorted(glob.glob(pattern, recursive=True))
        files.extend(found)

    if not files:
        raise ValueError(
            f"Experiment '{exp.name}' resolved to 0 input files. "
            f"Check [inputs] dir='{exp.input_dir}', glob='{exp.input_glob}', files={exp.input_files}"
        )

    return files


# ─────────────────────────────────────────────────────────────────────────────
# Result directory management
# ─────────────────────────────────────────────────────────────────────────────

def make_results_dir(exp: Experiment, base: Path | None = None) -> Path:
    """
    Create a timestamped results directory for an experiment run.

    Structure:
        <base>/<group>/<name>_<timestamp>/
            metadata.json     ← full experiment config snapshot
            jobs/              ← generated PBS scripts
            stdout/            ← captured stdout per file
            stderr/            ← captured stderr per file
    """
    base = Path(base) if base else (Path(exp.results_dir) if exp.results_dir else DEFAULT_RESULTS_BASE)
    ts = datetime.datetime.now().strftime("%y%m%d_%H%M%S")
    run_dir = base / exp.group / f"{exp.name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "jobs").mkdir(exist_ok=True)
    (run_dir / "stdout").mkdir(exist_ok=True)
    (run_dir / "stderr").mkdir(exist_ok=True)

    # Save experiment metadata
    metadata = {
        "experiment": asdict(exp),
        "created": datetime.datetime.now().isoformat(),
        "ffsat_root": str(FFSAT_ROOT),
        "git_hash": _get_git_hash(),
    }
    with open(run_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    return run_dir


def _get_git_hash() -> str:
    """Get current git commit hash for reproducibility."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=FFSAT_ROOT, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# PBS script generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_pbs_script(
    exp: Experiment,
    input_files: list[str],
    run_dir: Path,
    array_chunk: int = 0,
    chunk_id: int = 0,
) -> str:
    """
    Generate a PBS job script for a set of input files.

    Supports two modes:
      - files_per_job=0: one PBS array element per input file (original behaviour)
      - files_per_job>0: each array element processes N files sequentially,
        amortising the environment/JAX startup cost across the batch.

    If there are more *array elements* than PBS_MAX_ARRAY_SIZE, the caller
    should split into chunks via generate_pbs_scripts().
    """
    pbs = exp.pbs
    fpj = exp.files_per_job

    # ── Compute array size ──
    if fpj > 0:
        n_array_elements = math.ceil(len(input_files) / fpj)
    else:
        n_array_elements = len(input_files)

    # Build job name
    job_name = f"{exp.group}_{exp.name}"
    if array_chunk > 0:
        job_name += f"_c{chunk_id}"

    # Write the file list for this chunk
    filelist_name = f"filelist_{chunk_id}.txt" if array_chunk > 0 else "filelist.txt"
    filelist_path = run_dir / "jobs" / filelist_name
    with open(filelist_path, "w") as f:
        for fp in input_files:
            f.write(fp + "\n")

    # Storage directives: combine base + any extras
    storage_parts = set(pbs.storage.split(","))
    storage_parts.add("gdata/y08")
    storage_line = ",".join(sorted(storage_parts))

    # Solver CLI args (without the input file — that comes from the loop)
    solver_args = exp.solver.to_cli_args()
    if exp.extra_args:
        solver_args.extend(exp.extra_args)
    solver_args_str = " ".join(solver_args)

    # Working directory
    workdir = exp.workdir if exp.workdir else str(FFSAT_ROOT)

    # Determine array range
    array_range = f"1-10" #{n_array_elements}"

    script = f"""#!/bin/bash
#PBS -N {job_name}
#PBS -l storage={storage_line}
#PBS -q {pbs.queue}
#PBS -P {pbs.project}
#PBS -l walltime={pbs.walltime}
#PBS -l ncpus={pbs.ncpus}
#PBS -l ngpus={pbs.ngpus}
#PBS -l mem={pbs.mem}
#PBS -l jobfs={pbs.jobfs}
#PBS -J {array_range}
#PBS -o {run_dir}/stdout/
#PBS -e {run_dir}/stderr/
"""
    if pbs.restartable:
        script += "#PBS -r y\n"

    script += f"""
# ── Environment ──
module load {exp.modules}
source {exp.env_activate}
"""

    # Optional extra setup (custom cd, exports, pip installs, etc.)
    if exp.env_setup:
        script += f"""
# ── Extra environment setup ──
{exp.env_setup}
"""

    script += f"""
# ── Experiment metadata ──
export FFSAT_EXPERIMENT_GROUP="{exp.group}"
export FFSAT_EXPERIMENT_NAME="{exp.name}"
export FFSAT_RUN_DIR="{run_dir}"

cd {workdir}

echo "EXPERIMENT_GROUP={exp.group}"
echo "EXPERIMENT_NAME={exp.name}"
echo "GIT_HASH=$( git -C {FFSAT_ROOT} rev-parse --short HEAD 2>/dev/null || echo unknown )"
echo "START_TIME=$(date -Iseconds)"
echo "---"
"""

    # ── File loop: batched or single ──
    if fpj > 0:
        # Each array element processes files_per_job files from the list.
        # Array index 1 → lines 1..fpj, index 2 → lines fpj+1..2*fpj, etc.
        script += f"""
# ── Resolve file range for this array element ──
TOTAL_FILES=$(wc -l < "{filelist_path}")
START_LINE=$(( ($PBS_ARRAY_INDEX - 1) * {fpj} + 1 ))
END_LINE=$(( $START_LINE + {fpj} - 1 ))
if [ $END_LINE -gt $TOTAL_FILES ]; then
    END_LINE=$TOTAL_FILES
fi

for LINE_NUM in $(seq $START_LINE $END_LINE); do
    INPUT_FILE=$(sed -n "${{LINE_NUM}}p" "{filelist_path}")
    if [ -z "$INPUT_FILE" ]; then
        continue
    fi
    echo "INPUT_FILE=$INPUT_FILE"
    echo "REPETITION_COUNT={exp.repetitions}"
"""
    else:
        # One file per array element (original mode)
        script += f"""
# ── Resolve input file from array index ──
INPUT_FILE=$(sed -n "${{PBS_ARRAY_INDEX}}p" "{filelist_path}")

if [ -z "$INPUT_FILE" ]; then
    echo "ERROR: No input file for array index $PBS_ARRAY_INDEX" >&2
    exit 1
fi
echo "INPUT_FILE=$INPUT_FILE"
echo "REPETITION_COUNT={exp.repetitions}"
"""

    # ── Build the run command ──
    if exp.command:
        # Custom command template: {file} is replaced with $INPUT_FILE
        run_cmd = exp.command.replace("{file}", '"$INPUT_FILE"')
    else:
        run_cmd = f'python3 {exp.script} {solver_args_str} "$INPUT_FILE"'

    # Repetition loop (indented inside file loop if batched)
    indent = "    " if fpj > 0 else ""
    script += f"""
{indent}for rep in $(seq 1 {exp.repetitions}); do
{indent}    echo "REP=$rep/{exp.repetitions}"
{indent}    echo "CMD={run_cmd}"
{indent}    {run_cmd}
{indent}    echo "REP_EXIT_CODE=$?"
{indent}    echo "---"
{indent}done
"""

    # Close the file loop if batched
    if fpj > 0:
        script += """done
"""

    script += f"""
echo "END_TIME=$(date -Iseconds)"
"""
    return script


def generate_pbs_scripts(exp: Experiment, input_files: list[str], run_dir: Path) -> list[Path]:
    """
    Generate all PBS scripts needed for an experiment.
    Splits into multiple array jobs if the resulting array size exceeds PBS limit.
    """
    scripts = []
    fpj = exp.files_per_job

    # How many array elements will this produce?
    if fpj > 0:
        n_array_elements = math.ceil(len(input_files) / fpj)
    else:
        n_array_elements = len(input_files)

    if n_array_elements <= PBS_MAX_ARRAY_SIZE:
        content = generate_pbs_script(exp, input_files, run_dir)
        script_path = run_dir / "jobs" / "run.pbs"
        with open(script_path, "w") as f:
            f.write(content)
        scripts.append(script_path)
    else:
        # Split files such that each chunk produces <= PBS_MAX_ARRAY_SIZE array elements.
        files_per_chunk = PBS_MAX_ARRAY_SIZE * max(fpj, 1)
        n_chunks = math.ceil(len(input_files) / files_per_chunk)
        for i in range(n_chunks):
            start = i * files_per_chunk
            end = min(start + files_per_chunk, len(input_files))
            chunk_files = input_files[start:end]
            content = generate_pbs_script(
                exp, chunk_files, run_dir,
                array_chunk=n_chunks, chunk_id=i,
            )
            script_path = run_dir / "jobs" / f"run_chunk{i}.pbs"
            with open(script_path, "w") as f:
                f.write(content)
            scripts.append(script_path)

    return scripts


# ─────────────────────────────────────────────────────────────────────────────
# Job submission
# ─────────────────────────────────────────────────────────────────────────────

def get_queued_job_count() -> int:
    """Query PBS for current number of queued/running jobs."""
    try:
        result = subprocess.run(
            ["qstat", "-u", os.environ.get("USER", "")],
            capture_output=True, text=True, timeout=30,
        )
        lines = result.stdout.strip().split("\n")
        # Subtract header lines (usually 2)
        return max(0, len(lines) - 2)
    except Exception:
        return 0


def submit_pbs_script(script_path: Path, dry_run: bool = False) -> Optional[str]:
    """Submit a PBS script and return the job ID."""
    if dry_run:
        print(f"  [DRY-RUN] Would submit: {script_path}")
        return None

    result = subprocess.run(
        ["qsub", str(script_path)],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        print(f"  ERROR submitting {script_path}: {result.stderr.strip()}", file=sys.stderr)
        return None

    job_id = result.stdout.strip()
    return job_id


def submit_experiment(
    toml_path: str,
    group_override: str = "",
    results_base: str = "",
    dry_run: bool = False,
) -> tuple[Path, list[str]]:
    """
    Full pipeline: load config → resolve files → generate scripts → submit.

    Returns (run_dir, list_of_job_ids).
    """
    exp = load_experiment(toml_path)
    if group_override:
        exp.group = group_override
    if results_base:
        exp.results_dir = results_base

    input_files = resolve_input_files(exp)
    fpj = exp.files_per_job or 1
    n_array = math.ceil(len(input_files) / fpj)
    print(f"Experiment: {exp.group}/{exp.name}")
    print(f"  Description: {exp.description}")
    print(f"  Input files: {len(input_files)} ({fpj} per job → {n_array} array elements)")
    print(f"  Repetitions: {exp.repetitions}")
    print(f"  GPUs: {exp.pbs.ngpus}, Walltime: {exp.pbs.walltime}")
    if exp.command:
        print(f"  Command: {exp.command}")
    else:
        print(f"  Solver args: {' '.join(exp.solver.to_cli_args())}")

    run_dir = make_results_dir(exp, Path(results_base) if results_base else None)
    print(f"  Results dir: {run_dir}")

    scripts = generate_pbs_scripts(exp, input_files, run_dir)
    print(f"  Generated {len(scripts)} PBS script(s)")

    job_ids = []
    for script_path in scripts:
        job_id = submit_pbs_script(script_path, dry_run=dry_run)
        if job_id:
            job_ids.append(job_id)
            print(f"  Submitted: {job_id}")

    # Record submitted job IDs
    with open(run_dir / "job_ids.txt", "w") as f:
        for jid in job_ids:
            f.write(jid + "\n")

    return run_dir, job_ids


# ─────────────────────────────────────────────────────────────────────────────
# Parameter sweeps (expand a single TOML into multiple experiments)
# ─────────────────────────────────────────────────────────────────────────────

def expand_sweep(toml_path: str | Path) -> list[Experiment]:
    """
    If the TOML contains a [sweep] section, expand it into multiple experiments.

    Example TOML:
        [sweep]
        "solver.batch" = [256, 512, 1024, -1]
        "solver.timeout" = [60, 120]

    This creates len(batch) * len(timeout) = 8 experiment variants.
    """
    toml_path = Path(toml_path)
    with open(toml_path, "rb") as f:
        raw = tomllib.load(f)

    sweep = raw.get("sweep", {})
    if not sweep:
        return [load_experiment(toml_path)]

    # Build parameter grid
    keys = list(sweep.keys())
    values = list(sweep.values())

    # Cartesian product
    from itertools import product
    combinations = list(product(*values))

    experiments = []
    for combo in combinations:
        exp = load_experiment(toml_path)
        suffix_parts = []
        for key, val in zip(keys, combo):
            _set_nested_attr(exp, key, val)
            # Build a short suffix for the name
            short_key = key.split(".")[-1]
            suffix_parts.append(f"{short_key}{val}")

        exp.name = f"{exp.name}_{'_'.join(suffix_parts)}"
        experiments.append(exp)

    return experiments


def _set_nested_attr(obj: Any, dotted_key: str, value: Any) -> None:
    """Set a nested attribute like 'solver.batch' on a dataclass."""
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


# ─────────────────────────────────────────────────────────────────────────────
# Daemon mode — persistent job queue for screen sessions
# ─────────────────────────────────────────────────────────────────────────────

def run_daemon(
    queue_file: str,
    results_base: str = "",
    poll_interval: int = 300,
    max_concurrent: int = MAX_QUEUED_JOBS,
):
    """
    Daemon that reads a queue file (one TOML path per line) and submits
    experiments, respecting PBS queue limits. Intended for long-running
    screen/tmux sessions on a login node.

    The queue file is consumed line-by-line. Completed entries are moved to
    a '.done' companion file. New entries can be appended while running.
    """
    queue_path = Path(queue_file)
    done_path = queue_path.with_suffix(".done")
    failed_path = queue_path.with_suffix(".failed")

    print(f"FFSat Experiment Daemon started")
    print(f"  Queue file: {queue_path}")
    print(f"  Poll interval: {poll_interval}s")
    print(f"  Max concurrent jobs: {max_concurrent}")
    print(f"  Results base: {results_base or '(default)'}")
    print()

    # Graceful shutdown
    shutdown = False
    def _signal_handler(sig, frame):
        nonlocal shutdown
        print("\nShutdown requested. Finishing current submission...")
        shutdown = True
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    while not shutdown:
        # Read remaining entries
        if not queue_path.exists():
            print(f"Queue file not found: {queue_path}. Waiting...")
            time.sleep(poll_interval)
            continue

        with open(queue_path) as f:
            entries = [line.strip() for line in f if line.strip() and not line.startswith("#")]

        if not entries:
            print(f"[{_ts()}] Queue empty. Waiting {poll_interval}s for new entries...")
            time.sleep(poll_interval)
            continue

        # Process next entry
        toml_entry = entries[0]

        # Check queue capacity
        current_jobs = get_queued_job_count()
        if current_jobs >= max_concurrent:
            print(f"[{_ts()}] Queue full ({current_jobs}/{max_concurrent}). Waiting {poll_interval}s...")
            time.sleep(poll_interval)
            continue

        print(f"[{_ts()}] Processing: {toml_entry}")
        try:
            # Handle sweep configs
            toml_path = Path(toml_entry)
            if not toml_path.is_absolute():
                toml_path = queue_path.parent / toml_path

            experiments = expand_sweep(toml_path)
            for exp_cfg in experiments:
                if shutdown:
                    break
                # Write a temp TOML isn't needed — we already have the Experiment object.
                # But submit_experiment takes a path, so we use the resolved files directly.
                input_files = resolve_input_files(exp_cfg)
                run_dir = make_results_dir(exp_cfg, Path(results_base) if results_base else None)
                scripts = generate_pbs_scripts(exp_cfg, input_files, run_dir)
                for script in scripts:
                    # Rate-limit
                    while get_queued_job_count() >= max_concurrent:
                        if shutdown:
                            break
                        print(f"[{_ts()}] Queue full. Sleeping {poll_interval}s...")
                        time.sleep(poll_interval)
                    job_id = submit_pbs_script(script)
                    if job_id:
                        print(f"  Submitted: {job_id}")
                        with open(run_dir / "job_ids.txt", "a") as jf:
                            jf.write(job_id + "\n")

            # Mark as done
            with open(done_path, "a") as df:
                df.write(f"{toml_entry}  # completed {_ts()}\n")

        except Exception as e:
            print(f"  ERROR processing {toml_entry}: {e}", file=sys.stderr)
            with open(failed_path, "a") as ff:
                ff.write(f"{toml_entry}  # failed {_ts()} — {e}\n")

        # Remove processed entry from queue
        with open(queue_path) as f:
            remaining = f.readlines()
        with open(queue_path, "w") as f:
            for line in remaining:
                if line.strip() != toml_entry:
                    f.write(line)

    print("Daemon stopped.")


# ─────────────────────────────────────────────────────────────────────────────
# Result collection
# ─────────────────────────────────────────────────────────────────────────────

def collect_results(
    group: str,
    results_base: str = "",
    output_file: str = "",
) -> Path:
    """
    Collect all stdout files from an experiment group into a structured JSON.

    Parses the X- prefixed log lines from ffsat.py's output to extract
    structured experiment metrics.
    """
    base = Path(results_base) if results_base else DEFAULT_RESULTS_BASE
    group_dir = base / group

    if not group_dir.exists():
        raise FileNotFoundError(f"No results directory for group: {group_dir}")

    all_results = []

    for run_dir in sorted(group_dir.iterdir()):
        if not run_dir.is_dir():
            continue

        # Load metadata
        meta_path = run_dir / "metadata.json"
        metadata = {}
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = json.load(f)

        # Parse stdout files
        stdout_dir = run_dir / "stdout"
        if not stdout_dir.exists():
            continue

        for stdout_file in sorted(stdout_dir.iterdir()):
            parsed_entries = _parse_stdout(stdout_file)
            for result in parsed_entries:
                result["run_dir"] = str(run_dir.name)
                result["metadata"] = metadata
                all_results.append(result)

    # Write collected results
    if not output_file:
        output_file = str(group_dir / f"collected_{_ts_filename()}.json")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"Collected {len(all_results)} results → {output_path}")
    return output_path


def _parse_stdout(filepath: Path) -> list[dict]:
    """
    Parse an ffsat stdout file, extracting structured X- log lines.

    A single stdout file may contain output from multiple input files
    (when files_per_job > 0). Returns one result dict per input file.
    """
    # Job-level metadata (shared across all input files in this stdout)
    job_meta: dict[str, Any] = {
        "file": str(filepath.name),
        "experiment_group": "",
        "experiment_name": "",
        "git_hash": "",
        "start_time": "",
        "end_time": "",
    }

    all_inputs: list[dict[str, Any]] = []
    current_input: dict[str, Any] | None = None
    current_rep: dict[str, Any] = {}

    def _flush_rep():
        nonlocal current_rep
        if current_rep and current_input is not None:
            current_input.setdefault("repetitions", []).append(current_rep)
        current_rep = {}

    def _flush_input():
        nonlocal current_input
        _flush_rep()
        if current_input is not None:
            all_inputs.append(current_input)
        current_input = None

    try:
        with open(filepath) as f:
            for line in f:
                line = line.strip()

                # Job-level header metadata
                if line.startswith("EXPERIMENT_GROUP="):
                    job_meta["experiment_group"] = line.split("=", 1)[1]
                elif line.startswith("EXPERIMENT_NAME="):
                    job_meta["experiment_name"] = line.split("=", 1)[1]
                elif line.startswith("GIT_HASH="):
                    job_meta["git_hash"] = line.split("=", 1)[1]
                elif line.startswith("START_TIME="):
                    job_meta["start_time"] = line.split("=", 1)[1]
                elif line.startswith("END_TIME="):
                    job_meta["end_time"] = line.split("=", 1)[1]

                # New input file block — flush previous
                elif line.startswith("INPUT_FILE="):
                    _flush_rep()
                    _flush_input()
                    current_input = {
                        "input_file": line.split("=", 1)[1],
                        "repetitions": [],
                    }

                # Repetition markers
                elif line.startswith("REP="):
                    _flush_rep()
                    current_rep = {"rep": line.split("=", 1)[1], "metrics": {}}
                elif line.startswith("REP_EXIT_CODE="):
                    if current_rep:
                        current_rep["exit_code"] = int(line.split("=", 1)[1])

                # X- prefixed metrics from ffsat.py logger
                elif "X-" in line:
                    # Lines look like: "... - INFO - X-LOOP 12.345"
                    # or: "X-LOOP 12.345"
                    idx = line.index("X-")
                    metric_part = line[idx:]
                    parts = metric_part.split(None, 1)
                    if len(parts) == 2:
                        current_rep.setdefault("metrics", {})[parts[0]] = parts[1]
                    elif len(parts) == 1:
                        current_rep.setdefault("metrics", {})[parts[0]] = True

                # Solution lines
                elif line.startswith("v ") or line.startswith("v\t"):
                    current_rep.setdefault("solutions", []).append(line)

                # Timing lines from profiler.py style output
                elif line.startswith("XT"):
                    current_rep.setdefault("timings", []).append(line.split()[-1])
                elif line.startswith("XX"):
                    current_rep.setdefault("batch_totals", []).append(line.split()[-1])

        # Flush whatever remains
        _flush_rep()
        _flush_input()

    except Exception as e:
        # If parsing fails, return a single error entry
        return [{**job_meta, "input_file": "", "repetitions": [], "parse_error": str(e)}]

    # If no INPUT_FILE= lines were found (single-file mode), return one entry
    # with any reps that were collected at the top level.
    if not all_inputs:
        return [{**job_meta, "input_file": "", "repetitions": []}]

    # Attach job-level metadata to each input-file result
    results = []
    for inp in all_inputs:
        entry = {**job_meta, **inp}
        results.append(entry)

    return results


def list_experiments(
    group: str = "",
    results_base: str = "",
):
    """List experiment groups and their runs."""
    base = Path(results_base) if results_base else DEFAULT_RESULTS_BASE

    if not base.exists():
        print(f"Results directory not found: {base}")
        return

    if group:
        group_dir = base / group
        if not group_dir.exists():
            print(f"No results for group: {group}")
            return
        _print_group(group_dir)
    else:
        for group_dir in sorted(base.iterdir()):
            if group_dir.is_dir() and not group_dir.name.startswith("."):
                _print_group(group_dir)
                print()


def _print_group(group_dir: Path):
    """Print summary of an experiment group."""
    print(f"Group: {group_dir.name}")
    for run_dir in sorted(group_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        meta_path = run_dir / "metadata.json"
        job_ids_path = run_dir / "job_ids.txt"
        n_stdout = len(list((run_dir / "stdout").glob("*"))) if (run_dir / "stdout").exists() else 0
        n_stderr = len(list((run_dir / "stderr").glob("*"))) if (run_dir / "stderr").exists() else 0

        meta_info = ""
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            created = meta.get("created", "?")
            git = meta.get("git_hash", "?")[:8]
            meta_info = f"  created={created}  git={git}"

        n_jobs = 0
        if job_ids_path.exists():
            with open(job_ids_path) as f:
                n_jobs = len([l for l in f if l.strip()])

        print(f"  {run_dir.name}: {n_jobs} jobs, {n_stdout} stdout, {n_stderr} stderr{meta_info}")


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _ts() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def _ts_filename() -> str:
    return datetime.datetime.now().strftime("%y%m%d_%H%M%S")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FFSat Experiment Manager — declarative experiment staging and submission",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Submit a single experiment
  python experiment_manager.py submit experiments/sat_sweep.toml

  # Submit with custom group name
  python experiment_manager.py submit experiments/sat_sweep.toml --group ablation_v3

  # Dry-run: see what would be generated without submitting
  python experiment_manager.py submit experiments/sat_sweep.toml --dry-run

  # Submit a sweep (parameter grid defined in TOML)
  python experiment_manager.py sweep experiments/batch_sweep.toml

  # Start persistent daemon to drain a queue file
  python experiment_manager.py daemon experiments/queue.txt

  # List all experiment results
  python experiment_manager.py status

  # Collect results for a specific group
  python experiment_manager.py collect --group batch_size_sweep
        """,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── submit ──
    sub = subparsers.add_parser("submit", help="Submit an experiment from a TOML config")
    sub.add_argument("config", help="Path to experiment TOML config")
    sub.add_argument("--group", default="", help="Override experiment group name")
    sub.add_argument("--results-base", default="", help="Override base results directory")
    sub.add_argument("--dry-run", action="store_true", help="Generate scripts without submitting")

    # ── sweep ──
    sub = subparsers.add_parser("sweep", help="Submit a parameter sweep from a TOML config")
    sub.add_argument("config", help="Path to sweep TOML config (must have [sweep] section)")
    sub.add_argument("--group", default="", help="Override experiment group name")
    sub.add_argument("--results-base", default="", help="Override base results directory")
    sub.add_argument("--dry-run", action="store_true", help="Generate scripts without submitting")

    # ── daemon ──
    sub = subparsers.add_parser("daemon", help="Run persistent queue daemon (for screen/tmux)")
    sub.add_argument("queue_file", help="Text file with one TOML config path per line")
    sub.add_argument("--results-base", default="", help="Override base results directory")
    sub.add_argument("--poll-interval", type=int, default=300, help="Seconds between queue checks (default: 300)")
    sub.add_argument("--max-concurrent", type=int, default=MAX_QUEUED_JOBS, help="Max concurrent PBS jobs")

    # ── status ──
    sub = subparsers.add_parser("status", help="List experiment results")
    sub.add_argument("--group", default="", help="Filter by group name")
    sub.add_argument("--results-base", default="", help="Override base results directory")

    # ── collect ──
    sub = subparsers.add_parser("collect", help="Collect results into a single JSON")
    sub.add_argument("--group", required=True, help="Experiment group to collect")
    sub.add_argument("--results-base", default="", help="Override base results directory")
    sub.add_argument("--output", default="", help="Output JSON file path")

    args = parser.parse_args()

    if args.command == "submit":
        run_dir, job_ids = submit_experiment(
            args.config,
            group_override=args.group,
            results_base=args.results_base,
            dry_run=args.dry_run,
        )
        if not args.dry_run:
            print(f"\nSubmitted {len(job_ids)} job(s). Results → {run_dir}")

    elif args.command == "sweep":
        toml_path = Path(args.config)
        experiments = expand_sweep(toml_path)
        print(f"Sweep: {len(experiments)} experiment variants\n")

        all_job_ids = []
        for exp in experiments:
            if args.group:
                exp.group = args.group
            if args.results_base:
                exp.results_dir = args.results_base

            input_files = resolve_input_files(exp)
            run_dir = make_results_dir(exp, Path(args.results_base) if args.results_base else None)
            scripts = generate_pbs_scripts(exp, input_files, run_dir)

            print(f"  {exp.name}: {len(input_files)} files, {len(scripts)} script(s)")
            for script in scripts:
                job_id = submit_pbs_script(script, dry_run=args.dry_run)
                if job_id:
                    all_job_ids.append(job_id)
                    print(f"    → {job_id}")
                    with open(run_dir / "job_ids.txt", "a") as jf:
                        jf.write(job_id + "\n")

        if not args.dry_run:
            print(f"\nSubmitted {len(all_job_ids)} total job(s)")

    elif args.command == "daemon":
        run_daemon(
            args.queue_file,
            results_base=args.results_base,
            poll_interval=args.poll_interval,
            max_concurrent=args.max_concurrent,
        )

    elif args.command == "status":
        list_experiments(group=args.group, results_base=args.results_base)

    elif args.command == "collect":
        collect_results(
            group=args.group,
            results_base=args.results_base,
            output_file=args.output,
        )


if __name__ == "__main__":
    main()

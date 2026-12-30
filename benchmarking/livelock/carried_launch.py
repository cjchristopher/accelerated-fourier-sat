"""Run a script with JAXopt's FISTA line search replaced by the carried-flag version (carried_ls.py).

    python carried_launch.py <script.py> [args ...]

The script runs unchanged as __main__. jaxopt's ProximalGradient binds fista_line_search from its module global
when a solver is constructed, so patching the global first is enough. Prints CARRIED-LS lines: one at start-up,
confirming the patch and that no JAX backend exists yet (so XLA_FLAGS set by the script still apply), and one at
exit with the number of times the replacement was traced.
"""
import atexit
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carried_ls  # noqa: E402
import jaxopt._src.proximal_gradient as jpg  # noqa: E402
from jax._src import xla_bridge  # noqa: E402

jpg.fista_line_search = carried_ls.fista_line_search
print(f"CARRIED-LS installed; backend initialised before the script: {xla_bridge.backends_are_initialized()}",
      flush=True)
atexit.register(lambda: print(f"CARRIED-LS traced {carried_ls.TRACES} time(s)", flush=True))

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")

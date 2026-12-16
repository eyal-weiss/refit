"""AdvEvolve: LLM-designed large-agent MAPF algorithms against a quality-diversity adversary."""
import os as _os

# Evaluation workers are single-threaded by design. Numerical libraries otherwise start one thread per
# core when imported (64 on the lab servers), reserving about 2.7 GB of address space per process before
# any work: that exhausts the per-worker memory cap and oversubscribes shared machines. This must run
# before numpy is imported; explicit settings in the environment win.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")

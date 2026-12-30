import argparse
from pathlib import Path

from evo_opt.pipeline_core.sweep import Sweep_Config, run_sweep

_arg_parser = argparse.ArgumentParser(description="CMA-ES 2D tempering convergence, all shells in parallel, over N with a configurable step")
_arg_parser.add_argument("--submit-dir", type=Path, default=Path.cwd())
_arg_parser.add_argument("--work-dir",   type=Path, required=True,
                         help="scratch dir for all job I/O — keep this OFF shared/home storage on HPC")
_args = _arg_parser.parse_args()

# ═══ USER CONFIGURATION ═══════════════════════════════════════════════════════

EXPO_FILE      = "Si.expo"
TEMPLATE_CONT  = "temp_cont.inp"
TEMPLATE_FULL  = "temp_full.inp"
RUN_SCRIPT     = "run.sh"
EXTRACT_SCRIPT = "extract.sh"

SHELLS          = [0, 1, 2, 3, 4]   # all swept independently, in parallel
N_INCREASES     = 5        # per shell: this many points beyond N_start
N_STEP          = 1        # gap between successive N points (1 -> 17,18,19..; 2 -> 17,19,21..)
USE_CONTRACTION = True

GENERATOR       = "polynomial"  # tempering generator (recorded in the CSV #META header)
SIGMA           = 0.1      # CMA step-size; 0.01 stalls at the start on large N (see Sweep_Config.sigma)
GENERATION_SIZE = 6        # CMA population per generation
MAX_GENERATIONS = 100      # hard cap; the early-stop should end well before this
USE_STOPPING    = True     # early stop once the last 5 generation bests agree to STOP_TOL
STOP_TOL        = 1e-6     # that threshold (Eh); floored by the QC code's printed precision

# core budget: run TOTAL_THREADS // THREADS_PER_SHELL shells concurrently, each CMA
# run using THREADS_PER_SHELL cores. On HPC bump TOTAL_THREADS and set per-shell = 6.
TOTAL_THREADS     = 6
THREADS_PER_SHELL = 3

USE_EXTRAPOLATION   = True
N_FIT_POINTS        = 4       # optima nearest the query used for the local extrapolation
START_EXTRAPOLATION = "sr"    # warm starts, both directions: "geom" or "sr" (Schmidt–Ruedenberg). See Sweep_Config

# CMA-ES seed handed to every CMA run unchanged. int -> all runs use it; None -> random.
SEED = None

# more than this many 1e6-sentinel failures in a row ends that shell's sweep
MAX_CONSECUTIVE_FAILS = 3

# a shell starting at N=1 is optimized as usual, but one exponent has no span, so the
# next N starts from this guessed log-span ln(alpha_max / alpha_min), centred on that exponent
N1_GUESS_SPAN = 3.0

# optional safety for multi-ravine shells: on the first N (second if the shell starts at N=1),
# step the most diffuse exponent tighter (spacing fixed) until the wall: the energy rising
# strictly for WALL_CONFIRM exponent spacings. Then run a fresh CMA from the foot of the wall
# and keep the lower of the two optima
WALL_SEARCH  = False
WALL_CONFIRM = 1.0

# a point whose swept shell has an overlap min eigenvalue below this skips MOLCAS and is
# recorded as 2e6 (linearly dependent). 0 disables. See Sweep_Config.lin_dep_tol
LIN_DEP_TOL = 1e-6

# automatic mode: per shell, probe N_start-2, N_start, N_start+2, then the fitted E(N) decides each next N
# (up while the last drop is above AUTO_NOISE_FLOOR, else down, else stop). N_INCREASES, N_STEP and
# USE_EXTRAPOLATION are ignored. See Sweep_Config.auto
AUTO             = False
AUTO_MAX_POINTS  = 6        # per shell, probe included
AUTO_NOISE_FLOOR = 1e-6     # Eh; a drop at or below this counts as converged
AUTO_MAX_JUMP    = 3        # largest step in N

# ProjectOrb start orbitals: folder in the submit dir with the reference job (j.inp, j.RasOrb); "" = off. The
# templates must read FileOrb $CurrDir/start.InpOrb and hold no &GUESSORB
PROJECTORB_REFERENCE = ""

# ═══ END USER CONFIGURATION ═══════════════════════════════════════════════════

cfg = Sweep_Config(
    submit_dir            = _args.submit_dir,
    work_dir              = _args.work_dir,
    expo_file             = EXPO_FILE,
    template_cont         = TEMPLATE_CONT,
    template_full         = TEMPLATE_FULL,
    run_script            = RUN_SCRIPT,
    extract_script        = EXTRACT_SCRIPT,
    shells                = SHELLS,
    n_increases           = N_INCREASES,
    n_step                = N_STEP,
    use_contraction       = USE_CONTRACTION,
    generator             = GENERATOR,
    sigma                 = SIGMA,
    generation_size       = GENERATION_SIZE,
    max_generations       = MAX_GENERATIONS,
    use_stopping          = USE_STOPPING,
    stop_tol              = STOP_TOL,
    total_threads         = TOTAL_THREADS,
    threads_per_shell     = THREADS_PER_SHELL,
    use_extrapolation     = USE_EXTRAPOLATION,
    n_fit_points          = N_FIT_POINTS,
    start_extrapolation   = START_EXTRAPOLATION,
    seed                  = SEED,
    max_consecutive_fails = MAX_CONSECUTIVE_FAILS,
    n1_guess_span         = N1_GUESS_SPAN,
    wall_search           = WALL_SEARCH,
    wall_confirm          = WALL_CONFIRM,
    lin_dep_tol           = LIN_DEP_TOL,
    auto                  = AUTO,
    auto_max_points       = AUTO_MAX_POINTS,
    auto_noise_floor      = AUTO_NOISE_FLOOR,
    auto_max_jump         = AUTO_MAX_JUMP,
    projectorb_reference  = PROJECTORB_REFERENCE,
)
run_sweep(cfg)

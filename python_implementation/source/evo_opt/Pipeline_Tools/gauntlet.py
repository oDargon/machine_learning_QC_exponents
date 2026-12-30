import argparse
from pathlib import Path

from evo_opt.pipeline_core.gauntlet import Gauntlet_Config, run_gauntlet

_arg_parser = argparse.ArgumentParser(description="Gauntlet: cross-matrix of ground energies for every basis (.expo) x every input template")
_arg_parser.add_argument("--submit-dir", type=Path, default=Path.cwd())
_arg_parser.add_argument("--work-dir",   type=Path, required=True,
                         help="scratch dir for all job I/O — keep this OFF shared/home storage on HPC")
_args = _arg_parser.parse_args()

# ═══ USER CONFIGURATION ═══════════════════════════════════════════════════════

# the two source dirs (absolute paths, or relative to the submit dir). All matching
# files are staged into the work dir and run from there.
EXPO_DIR   = "expos"     # directory of .expo basis files  (matrix rows)
INPUT_DIR  = "inputs"    # directory of input templates    (matrix cols)
EXPO_GLOB  = "*.expo"    # which files in EXPO_DIR count as bases
INPUT_GLOB = "*.inp"     # which files in INPUT_DIR count as templates

RUN_SCRIPT     = "run.sh"
EXTRACT_SCRIPT = "extract.sh"

TOTAL_CORES = 6          # max MOLCAS jobs run concurrently (1 core per job assumed)

# also emit a second matrix (gauntlet_vs_start.csv) = each cell minus the reference
# basis on the SAME input. Needs <START_NAME>.expo present among the bases.
SUBTRACT_START = False
START_NAME     = "start"

# True : each basis runs with <CONTRACTION> if its .expo has a non-trivial one, else
#        <RES_CONTRACTION> (what the optimizer's best.expo carries), else uncontracted.
# False: every basis runs fully uncontracted.
USE_CONTRACTION = False

# ProjectOrb start orbitals: folder in the submit dir with one subfolder per input, named as the input file without .inp and
# holding the reference job of that input (j.inp, j.RasOrb); an input without one runs unchanged. "" = off. The
# templates with a reference must read FileOrb $CurrDir/start.InpOrb and hold no &GUESSORB
PROJECTORB_REFERENCES = ""

# ═══ END USER CONFIGURATION ═══════════════════════════════════════════════════

cfg = Gauntlet_Config(
    submit_dir      = _args.submit_dir,
    work_dir        = _args.work_dir,
    expo_dir        = EXPO_DIR,
    input_dir       = INPUT_DIR,
    run_script      = RUN_SCRIPT,
    extract_script  = EXTRACT_SCRIPT,
    total_cores     = TOTAL_CORES,
    expo_glob       = EXPO_GLOB,
    input_glob      = INPUT_GLOB,
    subtract_start  = SUBTRACT_START,
    start_name      = START_NAME,
    use_contraction = USE_CONTRACTION,
    projectorb_references = PROJECTORB_REFERENCES,
)
run_gauntlet(cfg)

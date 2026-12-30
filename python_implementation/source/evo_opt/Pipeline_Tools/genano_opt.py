import argparse
from pathlib import Path

from evo_opt.pipeline_core.genano_opt import GenANO_Config, run_genano_opt
from evo_opt.genano_objectives import contraction_loss

_arg_parser = argparse.ArgumentParser(description="GENANO optimisation: state weights of a multi-state ANO contraction, per occupation cutoff")
_arg_parser.add_argument("--submit-dir", type=Path, default=Path.cwd())
_arg_parser.add_argument("--work-dir",   type=Path, required=True,
                         help="scratch dir for all job I/O — keep this OFF shared/home storage on HPC")
_args = _arg_parser.parse_args()

# ═══ USER CONFIGURATION ═══════════════════════════════════════════════════════

EXPO_FILE      = "Li.expo"     # primitive basis; every input runs on it uncontracted
RUN_SCRIPT     = "run.sh"
EXTRACT_SCRIPT = "extract.sh"
CENTER         = None          # GENANO Center: the atom's label in the inputs' SEWARD block (e.g. "P1").
                               # None -> the atom name in EXPO_FILE

# one entry per MOLCAS calculation (state). Each file is a template with {BASIS} that copies its
# RUN001, ONE001, NAT001 (NAT002.. for more roots) to $CurrDir, see pipeline_core/GENANO_OPT_SPEC.txt
INPUTS = [
    {"file": "neutral.inp", "label": "neutral"},
    {"file": "cation.inp",  "label": "cation"},
    {"file": "anion.inp",   "label": "anion"},
]


# minimized. E_contr / E_prim: {label: energy} on the contracted / primitive basis.
# Prebuilt ones in evo_opt/genano_objectives.py; contraction_loss = the energy all states lose to the contraction
OBJECTIVE = contraction_loss

# or with IP/EA kept in check: loss + 10 * (|dIP| + |dEA|), labels as in INPUTS
# from evo_opt.genano_objectives import loss_plus_ip_ea
# OBJECTIVE = loss_plus_ip_ea("neutral", cation="cation", anion="anion", lam=10.0)

# or your own, e.g. the error the contraction introduces in the ionization energy:
# def OBJECTIVE(E_contr, E_prim):
#     return abs((E_contr["cation"] - E_contr["neutral"]) - (E_prim["cation"] - E_prim["neutral"]))


TARGET           = 1e-3    # keep the smallest basis whose equal-weight objective is <= this (objective's units,
                           # Eh for contraction_loss). None: only the size scan
SCAN_ALL_SIZES   = True    # False: parallel bisection for the kept size (assumes the objective falls with size)
OPTIMIZE_WEIGHTS = True    # weight search at the kept size. False: equal weights only
SIGMA            = 0.5     # CMA step-size on the weight logits
GENERATION_SIZE  = 6
MAX_GENERATIONS  = 30
STOP_TOL         = 1e-5    # stop the weight search once the last 5 generation bests agree to this

PROJECTORB = False         # True: every contracted job starts from its state's own primitive-basis orbitals; each input
                           # must then also ">>COPY $Project.RasOrb $CurrDir/ORB001"

TOTAL_CORES = 6            # max MOLCAS jobs run concurrently
SEED        = None         # int -> reproducible CMA; None -> random

# ═══ END USER CONFIGURATION ═══════════════════════════════════════════════════

cfg = GenANO_Config(
    submit_dir       = _args.submit_dir,
    work_dir         = _args.work_dir,
    expo_file        = EXPO_FILE,
    inputs           = INPUTS,
    objective        = OBJECTIVE,
    run_script       = RUN_SCRIPT,
    extract_script   = EXTRACT_SCRIPT,
    center           = CENTER,
    target           = TARGET,
    scan_all_sizes   = SCAN_ALL_SIZES,
    optimize_weights = OPTIMIZE_WEIGHTS,
    sigma            = SIGMA,
    generation_size  = GENERATION_SIZE,
    max_generations  = MAX_GENERATIONS,
    stop_tol         = STOP_TOL,
    projectorb       = PROJECTORB,
    total_cores      = TOTAL_CORES,
    seed             = SEED,
)
run_genano_opt(cfg)

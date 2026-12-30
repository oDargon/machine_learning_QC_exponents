import csv
import shutil
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock, Thread

from numpy import append, arange, array, exp, interp, linspace, log

from ..exponent_handler import Exponent_Set
from ..objectives import Ground_Energy_Objective
from ..job_manager import Job_Manager_Config
from ..common import Executor_Type, L_LABELS
from ..cma_opt_2 import evaluate_initial
from ..cma_shell_opt import FAILED, MANY_FAILED, Shell_Optimization, shell_refused
from ..molcas_handler import check_projectorb, stage_projectorb_reference
from .newton import run_newton


@dataclass
class Optimize_Config:
    submit_dir: Path
    work_dir:   Path
    expo_file:  str            # basis to optimize — a name in the submit dir, or an absolute path (e.g. target's handoff)

    # scheduling strategy. Everything else — staging, contraction bootstrap, the objectives,
    # Shell_Optimization, the global evals, the reporting — is shared, so a joint/cyclic
    # comparison isolates the scheduler and nothing else.
    #   "joint"  : every optimized shell runs concurrently against the backdrop built ONCE
    #              before the run; shells never see each other mid-run (unless
    #              enable_cross_shell) and only meet in the periodic global evals.
    #   "cyclic" : block Gauss-Seidel. One shell at a time, its best committed into the
    #              shared basis before the next shell starts, so each shell optimizes
    #              against every earlier commit. No parallelism across shells.
    #   "newton" : no CMA. All shells move together along quasi-Newton steps built from finite
    #              differences (newton.py). Needs tempering_generator "log_gaps" or "scaled_modes".
    mode: str = "joint"

    template_cont:  str = "temp_cont.inp"    # contracted frozen shells
    template_full:  str = "temp_full.inp"    # fully uncontracted
    run_script:     str = "run.sh"
    extract_script: str = "extract.sh"

    # per-shell optimization
    optimize_flags:    list = field(default_factory=lambda: [1, 1, 1, 1, 1, 1])  # 1 = optimize, 0 = freeze; may be shorter than n_shells
    generation_size:   list | int = field(default_factory=lambda: [6, 6, 6, 6, 6, 6])  # int, or one entry per optimize_flags entry
    threads_per_shell: list | int = field(default_factory=lambda: [6, 6, 6, 6, 6, 6])  # int, or one entry per optimize_flags entry
    sigma:                  float = 0.01
    max_generations:        int   = 300  # target: run until every shell has reached this many gens
    gen_ceiling_multiplier: int   = 5    # hard per-shell ceiling = max_generations * this; a fast shell
                                         #   may run ahead up to the ceiling while slower shells catch up
    use_contraction: bool = True   # True : freeze + contract the other shells while optimizing one (uses template_cont)
                                   # False: optimize with everything fully uncontracted (uses template_full)
    use_tempering:      bool = True
    n_tempering_params: int  = 6
    # what the tempering parameters are (tempering.py). Each has its own sensible sigma:
    #   "polynomial"   : monomial coefficients of ln alpha in the exponent index, sigma 0.01
    #   "scaled_modes" : the same exponents in well-conditioned coordinates, sigma 0.3
    #   "log_gaps"     : mean ln alpha + smooth modes of the log gaps, sigma 0.6
    tempering_generator: str = "polynomial"

    # Joint and cyclic mode: every generation of a shell draws preselect * generation_size candidates and runs only
    # generation_size of them: the lowest ones by a quadratic model of all of that shell's jobs so far, and the model's
    # minimum. No extra jobs. Needs well-scaled parameters ("log_gaps" or "scaled_modes"). 0 = off, 4 is a good value.
    preselect: int = 0

    # Joint mode with preselect: a shell whose fit expects less than this (Eh) from more jobs, twice in a row, rests for up to three
    # generations while the others go on. 1e-6 saves about 20 % of the jobs. 0 = off
    settled_tol: float = 0.0

    # Before the run: all exponents of the optimized shells times exp(s), for every s given here, in one batch; the lowest
    # basis is the start. The ANO-RCC exponents are too diffuse for a correlated atom, a factor of 1.4 to 2.9 gains most
    # of what there is to gain in three jobs. () = off.
    start_shifts: tuple = ()

    # Shells with one, two or three exponents can have two minima (the functions serve the valence or the core), and an
    # optimizer started in the wrong one stays there: 2.9 mEh for the g shell of Mg, frozen-core MP2. True: before the run
    # every such shell is moved over a coarse grid (5, 20 or 15 jobs, fully uncontracted), one shell after the other, and
    # the run starts from the lowest point. In very small bases it can pick the wrong minimum, so end_check is the safer choice.
    scan_small_shells: bool = False

    # After the run: is there a lower minimum nearby? Shells with one to three exponents are moved over that grid; every larger
    # shell is tried with one exponent dropped at either end (the others spread over the rest) and with its pattern moved one
    # place up or down (4 jobs per shell): in a wrong ravine one function usually sits useless at an end. Fully uncontracted
    # jobs, 30 to 60 in all, not in the trace.
    #   "warn"  : a point lower than the result by more than early_stop_tol is reported and saved as lower_point.expo
    #   "repair": then mode "newton" runs from that point (results in second_run/, 100 to 150 jobs in the tests), its basis
    #             replaces best.expo if it is lower, and the check is repeated, at most three times. Needs use_contraction = False.
    #   False   : no check
    end_check: bool | str = False

    # global (fully-uncontracted) evaluations
    threads_global:           int = 2   # max concurrent fully-uncontracted eval jobs in flight
    global_eval_warmup_gens:  int = 10  # all shells must reach this many gens before the first global eval
    global_eval_spacing_gens: int = 2   # all shells must advance this many gens between global evals

    # early stopping (on the global evals)
    early_stop:        bool  = True   # stop the whole run once the global energy has plateaued
    early_stop_window: int   = 5      # number of most-recent global evals that must agree
    early_stop_tol:    float = 1e-5   # max spread (Eh) across that window to count as converged
    # "spread": as above. "best" (joint mode only): stop when the lowest energy so far fell by less than early_stop_tol during the last
    # early_stop_window global evals. Use it for energies with noise, where the last energies never agree; with global_eval_spacing_gens = 1
    # take a window of 8
    early_stop_rule:   str   = "spread"

    # cross-shell coupling: feed the converged global contraction back to every shell optimizer as its new root
    enable_cross_shell:      bool = False
    cross_shell_warmup_gens: int  = 20   # all shells must reach this many gens before coupling starts

    # ── cyclic mode only (ignored when mode == "joint") ──
    cyclic_cycles:         int   = 10     # full passes over the optimized shells
    cyclic_gens_per_visit: int   = 100     # generation ceiling for one shell visit
    cyclic_use_stopping:   bool  = True   # commit early if that shell's last 5 gen bests agree to cyclic_stop_tol
    cyclic_stop_tol:       float = 1e-6
    cyclic_warm_restart:   bool  = True   # continue the shell's CMA from its previous visit (mean, sigma, C and
                                          # both evolution paths); False restarts at `sigma` every visit, which
                                          # re-pays step-size adaptation each time and handicaps cyclic
    cyclic_shell_order:    list | None = None   # visit order, e.g. [4, 3, 2, 1, 0]; None -> ascending l.
                                                # Coordinate-descent results depend on it, so it is a knob.

    # ── newton mode only ──
    newton_step: float = 0.15   # finite-difference step in units of the tempering parameters

    # CMA-ES seed handed to every per-shell optimizer unchanged. int -> reproducible per-shell
    # trajectories; None -> random. In joint mode global-eval timing stays wall-clock dependent,
    # so the sequence of global evals is NOT reproducible even with a seed set; cyclic mode is
    # fully deterministic under a seed (one shell at a time, fixed order).
    seed: int | None = None

    # a candidate whose optimized shell has an overlap-matrix min eigenvalue below this is not run in
    # MOLCAS but scored 2e6 (CASPT2 there is noise that can come out spuriously low, and it can hang
    # MOLCAS). Same default and reasoning as Sweep_Config.lin_dep_tol. 0 disables.
    lin_dep_tol: float = 1e-6

    # ProjectOrb start orbitals: a folder (a name in the submit dir, or an absolute path) holding the
    # reference job, j.inp and j.RasOrb. Every job then starts RASSCF from the reference orbitals projected
    # onto its own basis, contracted shells included, so both templates must read FileOrb $CurrDir/start.InpOrb
    # and hold no &GUESSORB. A candidate the projection refuses is not run and scores like a failed job.
    # Empty -> jobs start as the templates say.
    projectorb_reference: str = ""

    # Subdirectory of submit_dir/results to write this run's outputs into. Empty means
    # results/ itself, which is the historical behaviour. Set it when several runs share a
    # submit dir — otherwise each run overwrites the previous one's trace, log and best.expo.
    results_subdir: str = ""


MODES = ("joint", "cyclic", "newton")


def per_shell(value, n: int, name: str) -> list:
    """Broadcast an int, or validate a list, to one value per shell."""
    if isinstance(value, int):
        return [value] * n
    if len(value) != n:
        raise ValueError(f"{name} length {len(value)} must match OPTIMIZE_FLAGS length {n}")
    return list(value)


def job_counts(n_gen_jobs: int, n_init_jobs: int, n_full_jobs: int, use_contraction: bool, n_start_jobs: int = 1) -> dict:
    """MOLCAS job counts, split by which template the job ran. A contracted job
    (template_cont, only the active shell free) and a fully uncontracted one
    (template_full) are very different amounts of compute, so a bare job total
    understates whichever mode leans on the expensive kind.

      n_gen_jobs  - per-shell CMA generation jobs   (template_cont)
      n_init_jobs - per-shell starting-point evals  (template_cont)
      n_full_jobs - global / commit evals           (template_full)

    n_start_jobs: the bootstrap eval every run pays plus the jobs that chose the start basis
    (start_shifts, scan_small_shells). Always uncontracted.
    With contraction off every job is uncontracted and 'contracted' is 0.

    Both schedulers report through this, so the two modes' numbers mean the same thing."""
    shell_jobs   = n_gen_jobs + n_init_jobs
    uncontracted = n_full_jobs + n_start_jobs
    contracted   = shell_jobs if use_contraction else 0
    if not use_contraction:
        uncontracted += shell_jobs
    return {
        "total":        shell_jobs + n_full_jobs + n_start_jobs,
        "contracted":   contracted,
        "uncontracted": uncontracted,
        "gens":         n_gen_jobs,
        "init":         n_init_jobs,
        "full":         n_full_jobs,
        "start":        n_start_jobs,
    }


def scan_small_shells(start: Exponent_Set, objective, shells: list, threads: int, lin_dep_tol: float, work_dir: Path, origin: Exponent_Set) -> tuple[Exponent_Set, int, int]:
    """Coarse grid over the shells with one, two or three exponents (5, 20, 15 jobs; twice as many if the shell drifted apart), one shell after the other. `start` must carry its
    energy; returns the lowest basis seen, evaluated (so with its energy and contraction), the number of jobs and how many of
    them failed. `origin`: the basis whose range limits the exponents (see shell_refused)."""
    SHIFTS = (-0.8, 0.0, 0.8, 1.6, 2.4)    # of the mean ln alpha; optimized shells sit mostly above ANO-RCC
    GAPS   = {1: [()],                     # ln(alpha_i / alpha_i+1)
              2: [(0.7,), (1.2,), (2.0,), (3.2,)],
              3: [(0.8, 0.8), (1.0, 2.8), (2.8, 1.0)]}
    best   = start
    jobs   = 0
    failed = 0
    for s in shells:
        old = log(array(best.exponents[s]))
        if len(old) not in GAPS:
            continue
        # a shell that drifted apart (one exponent stranded far out) or far away has no useful middle: grids around its largest
        # exponent and around the original exponents instead
        home    = float(log(array(origin.exponents[s])).mean())
        drifted = float(old.max() - old.min()) > 4.0 * (len(old) - 1) or abs(float(old.mean()) - home) > 3.2
        centres = [float(old.max()), home] if drifted else [float(old.mean())]
        cands   = []
        for centre in centres:
            for shift in SHIFTS:
                for gaps in GAPS[len(old)]:
                    x      = -array([sum(gaps[:i]) for i in range(len(old))])
                    values = exp(x - x.mean() + centre + shift)
                    if shell_refused(values, s, origin.exponents[s], lin_dep_tol):
                        continue
                    cand = best.copy(no_energy=True)
                    cand.set_shell_exponents(s, values)
                    cand.uncontract_all()
                    cands.append(cand)
        if not cands:
            continue
        res   = objective.evaluate_batch(cands, work_dir=work_dir / f"scan_shell_{s}", threads=threads)
        top   = min(res, key=lambda r: float(r.energy))
        jobs += len(cands)
        failed += sum(float(r.energy) > FAILED for r in res)
        if float(top.energy) < float(best.energy):
            print(f"[Scan] shell {s} ({L_LABELS[s]}): {len(cands)} jobs, start moved from "
                  f"{', '.join(f'{v:.4g}' for v in best.exponents[s])} to {', '.join(f'{v:.4g}' for v in top.exponents[s])} "
                  f"(ΔE {float(top.energy) - float(best.energy):+.8f})")
            best = top
        elif float(top.energy) > FAILED:
            print(f"[Scan] WARNING: shell {s} ({L_LABELS[s]}): all {len(cands)} jobs failed, nothing is known about this shell")
        else:
            print(f"[Scan] shell {s} ({L_LABELS[s]}): {len(cands)} jobs, the start is the lowest point")
    return best, jobs, failed


def move_large_shells(start: Exponent_Set, objective, shells: list, threads: int, lin_dep_tol: float, work_dir: Path, origin: Exponent_Set) -> tuple[Exponent_Set, int, int]:
    """Shells with four or more exponents: one exponent dropped at either end and the others spread over the rest of the range,
    and the pattern moved one place up or down. All shells at once, 4 jobs each. `start` must carry its energy; returns the lowest
    basis, evaluated, the number of jobs and how many of them failed."""
    cands = []
    names = []
    for s in shells:
        x = log(array(sorted(start.exponents[s], reverse=True)))
        n = len(x)
        if n < 4:
            continue
        k     = linspace(0, n - 2, n)
        moved = {"smallest dropped": interp(k, arange(n - 1), x[:-1]), "largest dropped": interp(k, arange(n - 1), x[1:]),
                 "one place up": append(2 * x[0] - x[1], x[:-1]), "one place down": append(x[1:], 2 * x[-1] - x[-2])}
        for name in moved:
            if shell_refused(exp(moved[name]), s, origin.exponents[s], lin_dep_tol):
                continue
            cand = start.copy(no_energy=True)
            cand.set_shell_exponents(s, exp(moved[name]))
            cand.uncontract_all()
            cands.append(cand)
            names.append(f"shell {s} ({L_LABELS[s]}), {name}")
    if not cands:
        return start, 0, 0
    res = objective.evaluate_batch(cands, work_dir=work_dir / "large_shells", threads=threads)
    q   = min(range(len(res)), key=lambda i: float(res[i].energy))
    if float(res[q].energy) > FAILED:
        print(f"[Large shells] WARNING: all {len(cands)} jobs failed, nothing is known about these shells")
        return start, len(cands), len(cands)
    print(f"[Large shells] {len(cands)} jobs, lowest: {names[q]} (ΔE {float(res[q].energy) - float(start.energy):+.8f})")
    return (res[q] if float(res[q].energy) < float(start.energy) else start), len(cands), sum(float(r.energy) > FAILED for r in res)


TRACE_HEADER = ["eval_idx", "t_launch", "t_done", "jobs_total", "jobs_contracted",
                "jobs_uncontracted", "global_energy", "delta_e", "best_energy"]


def run_optimize(cfg: Optimize_Config) -> tuple[Exponent_Set, float, float]:
    SUBMIT_DIR  = Path(cfg.submit_dir).resolve()
    WORK_DIR    = (Path(cfg.work_dir) / "optimize").resolve()
    RESULTS_DIR = SUBMIT_DIR / "results" / cfg.results_subdir if cfg.results_subdir else SUBMIT_DIR / "results"

    START_DIR = WORK_DIR / "Start"
    START_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    def stage(name: str) -> Path:
        """Copy an input (start) file from the submit dir into the run's Start dir."""
        dst = START_DIR / name
        shutil.copy(SUBMIT_DIR / name, dst)
        return dst

    # basis: a name in the submit dir, or an absolute/relative path handed in from a prior stage
    expo_src = Path(cfg.expo_file)
    if not expo_src.is_absolute() and not expo_src.exists():
        expo_src = SUBMIT_DIR / cfg.expo_file
    exp_path = START_DIR / expo_src.name
    shutil.copy(expo_src, exp_path)

    template      = stage(cfg.template_cont)
    template_full = stage(cfg.template_full)
    run_scr       = stage(cfg.run_script)
    extract_scr   = stage(cfg.extract_script)

    projectorb = stage_projectorb_reference(cfg.projectorb_reference, SUBMIT_DIR, START_DIR)

    _n_flags       = len(cfg.optimize_flags)
    _gen_sizes     = per_shell(cfg.generation_size,   _n_flags, "GENERATION_SIZE")
    _threads_shell = per_shell(cfg.threads_per_shell, _n_flags, "THREADS_PER_SHELL")

    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {cfg.mode!r}")
    if cfg.early_stop_rule not in ("spread", "best"):
        raise ValueError(f'early_stop_rule must be "spread" or "best", got {cfg.early_stop_rule!r}')
    if cfg.settled_tol and cfg.preselect < 2:
        raise ValueError("settled_tol needs the fits of preselect (preselect = 4)")
    if cfg.end_check not in (False, "warn", "repair"):
        raise ValueError(f'end_check must be False, "warn" or "repair", got {cfg.end_check!r}')
    if cfg.end_check == "repair" and (cfg.use_contraction or not cfg.use_tempering or cfg.tempering_generator == "polynomial"):
        raise ValueError('end_check = "repair" ends with newton steps: it needs use_contraction = False and tempering_generator = "log_gaps" or "scaled_modes"')

    if cfg.preselect and cfg.mode != "newton" and (cfg.tempering_generator == "polynomial" or not cfg.use_tempering):
        raise ValueError('preselect needs tempering_generator = "log_gaps" or "scaled_modes"')

    if cfg.mode == "newton" and cfg.use_contraction:
        raise ValueError('mode "newton" runs the fully uncontracted basis only: set use_contraction = False')

    # results_subdir adds exactly ONE level under results/ and nothing else. Without this,
    # pathlib would let an absolute value replace the whole path and a ".." escape it.
    if cfg.results_subdir:
        _sub = Path(cfg.results_subdir)
        if _sub.is_absolute() or len(_sub.parts) != 1 or cfg.results_subdir in (".", ".."):
            raise ValueError(f"results_subdir must be a single plain directory name, got "
                             f"{cfg.results_subdir!r}")

    # Cross-shell coupling is a joint-mode device: it exists to un-stale the backdrop that
    # joint shells share. Cyclic refreshes the backdrop at every commit by construction, so
    # the flag would be silently ignored — say so instead.
    if cfg.mode == "cyclic" and cfg.enable_cross_shell:
        raise ValueError("enable_cross_shell has no meaning in cyclic mode: each commit already "
                         "refreshes the backdrop for the next shell. Leave it off.")

    # Cross-shell coupling only ever runs inside a global eval, which cannot start
    # before its own warmup. A coupling warmup below the global-eval warmup would be
    # silently clamped up to it, so reject that combination rather than mislead.
    if cfg.enable_cross_shell and cfg.cross_shell_warmup_gens < cfg.global_eval_warmup_gens:
        raise ValueError(
            f"cross_shell_warmup_gens ({cfg.cross_shell_warmup_gens}) must be >= global_eval_warmup_gens "
            f"({cfg.global_eval_warmup_gens}); coupling happens during a global eval and cannot "
            f"fire before global evals begin."
        )

    # ─── load basis and validate flags ────────────────────────────────────────

    basis    = Exponent_Set.from_file(exp_path)
    n_shells = len(basis.exponents)

    if _n_flags > n_shells:
        raise ValueError(f"OPTIMIZE_FLAGS has {_n_flags} entries but basis only has {n_shells} shells")

    flags = list(cfg.optimize_flags) + [0] * (n_shells - _n_flags)

    job_cfg = Job_Manager_Config(
        executor_type      = Executor_Type.LOCAL_BASH,
        execution_script   = run_scr,
        extraction_script  = extract_scr,
        overwrite_existing = True,
        projectorb         = projectorb,
    )
    objective      = Ground_Energy_Objective(template,      job_cfg)
    full_objective = Ground_Energy_Objective(template_full, job_cfg)

    # ─── initial uncontracted run ─────────────────────────────────────────────

    init_source = basis.copy(no_energy=True)
    init_source.uncontract_all()   # guarantee a fully uncontracted starting point regardless of input .expo
    init_source.resulting_contraction = None   # one saved in the .expo would pass for this run's if the first job makes none

    # a reference, template or start basis that ProjectOrb refuses stops the run here with the module's own
    # message, before any MOLCAS job; later refusals are single failed candidates
    if projectorb is not None:
        for t in (template, template_full):
            check_projectorb(projectorb, t, init_source, WORK_DIR / "projectorb_check")
        print(f"ProjectOrb          : on, reference {cfg.projectorb_reference}")

    init_uncontracted = evaluate_initial(init_source, full_objective, WORK_DIR / "initial_uncontracted", threads=1)

    print(f"Uncontracted energy : {init_uncontracted.energy:.10f} Eh")

    if (cfg.start_shifts or cfg.scan_small_shells or cfg.mode == "newton") and float(init_uncontracted.energy) > FAILED:
        raise RuntimeError("The first MOLCAS job failed, so there is no energy to compare a new start with.")
    start   = init_uncontracted
    n_start = 1
    if cfg.start_shifts:
        cands = []
        for s in cfg.start_shifts:
            cand = init_uncontracted.copy(no_energy=True)
            for i in range(n_shells):
                if flags[i] == 1 and len(cand.exponents[i]):
                    cand.set_shell_exponents(i, exp(s) * array(cand.exponents[i]))
            cand.uncontract_all()
            cands.append(cand)
        res      = full_objective.evaluate_batch(cands, work_dir=WORK_DIR / "start_shifts", threads=max(sum(_threads_shell), 1))
        n_start += len(cands)
        for i in range(len(res)):
            print(f"[Start] all exponents times {exp(cfg.start_shifts[i]):.2f}: ΔE {float(res[i].energy) - float(start.energy):+.8f}")
        top   = min(res, key=lambda r: float(r.energy))
        start = top if float(top.energy) < float(start.energy) else start
    if cfg.scan_small_shells:
        start, n, _ = scan_small_shells(start, full_objective, [i for i in range(n_shells) if flags[i] == 1],
                                        max(sum(_threads_shell), 1), cfg.lin_dep_tol, WORK_DIR, init_uncontracted)
        n_start += n

    # `base` is the frozen backdrop each shell optimizes against, and the source for
    # the global evals. With contraction it carries the GENANO contraction on the
    # frozen shells; without, it stays fully uncontracted. Either way the per-shell
    # optimizers use the same template_cont objective — only contract_frozen_shells
    # (and whether base is contracted) differs.
    if cfg.use_contraction:
        if start.resulting_contraction is None:
            raise RuntimeError("Initial uncontracted run produced no contraction.")
        print("Contraction sizes   :")
        rc = start.resulting_contraction
        for i in range(len(rc)):
            print(f"  shell {i} ({L_LABELS[i]}): {rc[i].shape[0]} <- {rc[i].shape[1]}")
        base = start.copy(no_energy=True)
        base.change_contraction(start.resulting_contraction)
        contract_frozen = True
        for i in range(_n_flags):
            if projectorb is None or flags[i] == 0 or len(base.exponents[i]) == 0:
                continue
            active = base.copy(no_energy=True)
            active.uncontract_shell(i)
            quality = check_projectorb(projectorb, template, active, WORK_DIR / "projectorb_check")
            lost    = quality.electrons_lost()
            print(f"ProjectOrb          : shell {i} ({L_LABELS[i]}) free, the others contracted: worst held {quality.worst_held():.6f}"
                  + (f", {lost:.6f} electrons of the reference outside the basis" if lost is not None else ""))
    else:
        print("Contraction         : off (shells optimized fully uncontracted)")
        base = start.copy(no_energy=True)
        base.uncontract_all()
        contract_frozen = False

    # ─── dispatch ─────────────────────────────────────────────────────────────
    # Both schedulers are peers: same signature, same setup above, differing only in
    # how they schedule the per-shell searches. Keep it that way — a joint/cyclic
    # comparison is only meaningful while everything else is shared.
    setup = (cfg, basis, base, contract_frozen, objective, full_objective,
             init_uncontracted, flags, _gen_sizes, _threads_shell, _n_flags,
             WORK_DIR, RESULTS_DIR, start, n_start)
    if cfg.mode == "cyclic":
        best, best_energy, E0 = run_cyclic(*setup)
    elif cfg.mode == "newton":
        best, best_energy, E0 = run_newton(*setup)
    else:
        best, best_energy, E0 = run_joint(*setup)

    # a point clearly below the result: most likely the run sits in the higher of two minima
    (RESULTS_DIR / "lower_point.expo").unlink(missing_ok=True)
    clear = min(cfg.early_stop_tol, 1e-5)    # not the stop tolerance alone: a loose stop must not hide a lower valley
    for attempt in range(1, 4 if cfg.end_check == "repair" else 2 if cfg.end_check else 1):
        last        = best.copy(no_energy=True)
        last.energy = best_energy
        chosen      = [i for i in range(n_shells) if flags[i] == 1]
        check_dir   = WORK_DIR / f"end_check_{attempt}"
        lower, n, a = scan_small_shells(last, full_objective, chosen, max(sum(_threads_shell), 1), cfg.lin_dep_tol, check_dir, init_uncontracted)
        lower, k, b = move_large_shells(lower, full_objective, chosen, max(sum(_threads_shell), 1), cfg.lin_dep_tol, check_dir, init_uncontracted)
        fails       = f", {a + b} of them failed" if a + b else ""
        gain        = best_energy - float(lower.energy)
        if gain > clear:
            lower.save(RESULTS_DIR, "lower_point", overwrite=True)
            text = (f"[End check] WARNING: a point lies {1e6 * gain:.0f} uEh below the result ({n + k} more jobs); the run probably ended in the higher "
                    f"of two minima. The point, not optimized, is in {RESULTS_DIR / 'lower_point.expo'}." + (" Start a second run from it." if cfg.end_check == "warn" else ""))
        elif gain > 0:
            text = f"[End check] {n + k} more jobs, best point {1e6 * gain:.2f} uEh below the result, less than {1e6 * clear:.0f} uEh: ignored"
        else:
            text = f"[End check] {n + k} more jobs{fails}, no lower point"
        if cfg.end_check == "repair" and gain > clear:
            base2 = lower.copy(no_energy=True)
            base2.uncontract_all()
            second_dir = RESULTS_DIR / f"second_run_{attempt}"
            second_dir.mkdir(exist_ok=True)
            second, energy2, _ = run_newton(cfg, lower, base2, False, objective, full_objective, init_uncontracted, flags, _gen_sizes, _threads_shell,
                                            _n_flags, WORK_DIR / f"second_run_{attempt}", second_dir, lower, 0)
            text += f"\n[Second run] newton from the lower point: {1e6 * (best_energy - energy2):.0f} uEh below the result before"
            best, best_energy = second, energy2
            second.energy     = energy2
            second.save(RESULTS_DIR, "best", overwrite=True)
        print(text)
        with open(RESULTS_DIR / "global.log", "a") as f:
            f.write(text + "\n")
        if gain <= clear:
            break
    return best, best_energy, E0


def run_joint(cfg, basis, base, contract_frozen, objective, full_objective,
              init_uncontracted, flags, gen_sizes, threads_shell, n_flags,
              work_dir, results_dir, start, n_start) -> tuple[Exponent_Set, float, float]:
    """Parallel scheduler: every optimized shell runs concurrently against the backdrop
    built once before the run, and the shells meet only in the periodic global evals.
    Called by run_optimize for mode == "joint"; peer of run_cyclic. `start` is the evaluated basis the
    backdrop was built from (init_uncontracted unless a start option found a lower one), `n_start` the jobs so far."""

    GEN_CEILING = cfg.max_generations * cfg.gen_ceiling_multiplier   # hard per-shell generation cap

    # ─── initialise per-shell optimizers ──────────────────────────────────────

    # one start job per shell, all at once
    init_results = {}
    with ThreadPoolExecutor(max_workers=max(sum(threads_shell), 1)) as pool:
        for shell_idx in range(n_flags):
            if flags[shell_idx] == 0 or len(basis.exponents[shell_idx]) < 1:
                continue
            shell_start = base.copy(no_energy=True)
            if cfg.use_contraction:
                shell_start.uncontract_shell(shell_idx)   # active shell free, frozen shells stay contracted
            # else: base is already fully uncontracted
            init_results[shell_idx] = pool.submit(evaluate_initial, shell_start, objective, work_dir / f"initial_shell_{shell_idx}",
                                                  threads=1, contract_frozen_shells=contract_frozen)

    optimizers: dict[int, Shell_Optimization] = {}

    for shell_idx in range(n_flags):
        if flags[shell_idx] == 0:
            continue

        lbl   = L_LABELS[shell_idx]
        n_exp = len(basis.exponents[shell_idx])

        if n_exp < 1:
            print(f"  shell {shell_idx} ({lbl}): no exponents, skipping")
            continue

        # Tempering describes a shell with an m-term polynomial; a single exponent has
        # nothing to temper, so drop it and optimize the log-exponent directly (which
        # also routes the shell into the fast scalar line search).
        use_tempering_shell = cfg.use_tempering and n_exp > 1
        shell_n_tempering   = min(cfg.n_tempering_params, n_exp) if use_tempering_shell else cfg.n_tempering_params

        init_result = init_results[shell_idx].result()
        print(f"  shell {shell_idx} ({lbl}) initial energy : {init_result.energy:.10f} Eh")

        optimizers[shell_idx] = Shell_Optimization(
            init_result,
            float(init_result.energy),
            objective,
            work_dir               = work_dir / f"cma_shell_{shell_idx}",
            generation_size        = gen_sizes[shell_idx],
            sigma                  = cfg.sigma,
            max_generations        = GEN_CEILING,
            active_shell           = shell_idx,
            overwrite              = True,
            logging                = True,
            contract_frozen_shells = contract_frozen,
            use_tempering          = use_tempering_shell,
            n_tempering_params     = shell_n_tempering,
            tempering_generator    = cfg.tempering_generator,
            seed                   = cfg.seed,
            lin_dep_tol            = cfg.lin_dep_tol,
            preselect              = cfg.preselect,
            settled_tol            = cfg.settled_tol,
        )

    if not optimizers:
        raise RuntimeError("No shells to optimize after filtering.")

    # preselect carries energies from the global evaluations over to the shells: only if both templates give the same energy
    same_energy = not contract_frozen and all(abs(float(init_results[i].result().energy) - float(start.energy)) < 1e-6 for i in optimizers)
    if cfg.preselect and not same_energy:
        print("Preselect           : the two templates (or the contraction) give different energies, so every new root clears the model")

    print(f"\nOptimizing shells : {sorted(optimizers)}")
    print(f"Contraction       : {'on (frozen shells contracted)' if cfg.use_contraction else 'off (fully uncontracted)'}")
    print(f"Target gens       : {cfg.max_generations} (stop once all shells reach this)")
    print(f"Per-shell ceiling : {GEN_CEILING} gens")
    print(f"Warmup            : {cfg.global_eval_warmup_gens} gens before first global eval")
    print(f"Spacing           : {cfg.global_eval_spacing_gens} gens between triggers")
    print(f"Max concurrent    : {cfg.threads_global} global evals")
    print(f"Early stop        : {'on' if cfg.early_stop else 'off'}"
          + (f" ({cfg.early_stop_rule}: last {cfg.early_stop_window} globals within {cfg.early_stop_tol:.1e} Eh)" if cfg.early_stop else ""))
    print(f"Seed              : {cfg.seed if cfg.seed is not None else 'random (per-shell runs NOT reproducible)'}\n")

    # ─── start all optimizers ─────────────────────────────────────────────────

    t0 = time.time()

    for shell_idx in sorted(optimizers):
        optimizers[shell_idx].start(threads=threads_shell[shell_idx])

    # ─── global eval infrastructure ───────────────────────────────────────────

    GLOBAL_EVAL_DIR = work_dir / "global_evals"
    GLOBAL_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    E0         = float(init_uncontracted.energy)
    best_lock  = Lock()
    best_state = {
        "best_energy": float(start.energy),
        "best_exp":    start.copy(no_energy=True),
    }
    best_state["best_exp"].energy = float(start.energy)
    best_state["best_exp"].save(results_dir, "best", overwrite=True)

    # early-stop tracking: every completed global-eval energy (completion order), and a
    # flag the poll loop watches once the recent window has plateaued (guarded by best_lock).
    global_energies: list[float] = []
    best_energies:   list[float] = []
    seen             = {"jobs": 0}
    crashed: list    = []
    early_stop_flag = {"stop": False}

    # newest eval_idx whose snapshot was pushed as the shells' root (guarded by push_lock)
    push_lock  = Lock()
    push_state = {"last": -1}

    csv_f = open(results_dir / "global_trace.csv", "w", newline="")
    log_f = open(results_dir / "global.log", "w")
    csv_w = csv.writer(csv_f)

    # t_launch is when the snapshot was taken, t_done when its energy came back. The energy
    # and the job counts describe the basis at t_launch, so t_launch is the timestamp to plot
    # energy against; t_done is one full MOLCAS job later. best_energy is logged so the
    # stopping behaviour can be re-judged offline from the trace alone.
    csv_w.writerow(TRACE_HEADER + [f"shell_{idx}_gen_at_trigger" for idx in sorted(optimizers)])
    csv_f.flush()

    def collect_combined() -> Exponent_Set:
        """Fully-uncontracted basis with each optimized shell's current best exponents."""
        combined = base.copy(no_energy=True)
        combined.uncontract_all()
        for idx in sorted(optimizers):
            state = optimizers[idx].get_state()
            if state["best_exp"] is not None:
                combined.set_shell_exponents(idx, state["best_exp"].exponents[idx])
        return combined

    def total_molcas_jobs(ran: dict, n_full_evals: int) -> dict:
        """Freeze-frame job counts. `ran`: jobs of each shell's finished generations (candidates refused before MOLCAS do
        not count); the per-shell init evals (one per optimized shell, at startup) are counted too."""
        gen_jobs = sum(ran.values())
        return job_counts(gen_jobs, len(optimizers), n_full_evals, cfg.use_contraction, n_start)

    def global_eval_worker(eval_idx, snapshot, trigger_gens, ran, t_launch):
        eval_dir = GLOBAL_EVAL_DIR / f"eval_{eval_idx:04d}"
        results  = full_objective.evaluate_batch([snapshot], work_dir=eval_dir, threads=1)
        energy   = float(results[0].energy)
        t_done   = time.time() - t0
        delta_e  = energy - E0
        jobs     = total_molcas_jobs(ran, eval_idx + 1)   # +1: this full eval just finished

        with best_lock:
            if energy < best_state["best_energy"]:
                best_state["best_energy"]     = energy
                best_state["best_exp"]        = results[0].copy(no_energy=True)
                best_state["best_exp"].energy = energy
                best_state["best_exp"].save(results_dir, "best", overwrite=True)
            best_so_far = best_state["best_energy"]

            line = (
                f"[GlobalEval {eval_idx:4d}] T {t_launch:.1f}->{t_done:.1f}s | "
                f"Jobs {jobs['total']} (c {jobs['contracted']} / u {jobs['uncontracted']}) | "
                f"E {energy:.10f} | ΔE {delta_e:+.8f} | BestE {best_so_far:.10f}"
            )
            print(line)
            log_f.write(line + "\n")
            log_f.flush()

            csv_w.writerow(
                [eval_idx, f"{t_launch:.3f}", f"{t_done:.3f}", jobs["total"],
                 jobs["contracted"], jobs["uncontracted"], energy, delta_e, best_so_far]
                + [trigger_gens.get(idx, -1) for idx in sorted(optimizers)]
            )
            csv_f.flush()

            # early stop: once the most-recent early_stop_window global energies all sit
            # within early_stop_tol of each other, the global energy has plateaued.
            # early_stop_rule "spread": the last early_stop_window energies agree within early_stop_tol; "best": the lowest energy
            # so far fell by less than early_stop_tol during the last early_stop_window evaluations.
            global_energies.append(energy)
            # an energy without a new job behind it (all shells resting, or an older snapshot) is no evidence of convergence
            fresh = energy < FAILED and sum(ran.values()) > seen["jobs"]
            if fresh:
                seen["jobs"] = sum(ran.values())
                best_energies.append(best_so_far)
            if cfg.early_stop and cfg.early_stop_rule == "spread" and len(global_energies) >= cfg.early_stop_window:
                window = global_energies[-cfg.early_stop_window:]
                change = max(window) - min(window)
                done   = change < cfg.early_stop_tol and max(window) < 1e6
            elif cfg.early_stop and cfg.early_stop_rule == "best" and len(best_energies) > cfg.early_stop_window:
                change = best_energies[-cfg.early_stop_window - 1] - best_energies[-1]
                done   = change < cfg.early_stop_tol
            else:
                done   = False
            # nothing found yet that is better than the start is no convergence: give it three windows, then say so
            idle = best_so_far > float(start.energy) - cfg.early_stop_tol
            if done and idle and len(best_energies) < 3 * cfg.early_stop_window:
                done = False
            if done and idle and not early_stop_flag["stop"]:
                msg = "[EarlyStop] WARNING: nothing better than the start was found. A smaller SIGMA or MODE = \"newton\" may help."
                print(msg)
                log_f.write(msg + "\n")
            if done and not early_stop_flag["stop"]:
                early_stop_flag["stop"] = True
                msg = (f"[EarlyStop] last {cfg.early_stop_window} global evals: {cfg.early_stop_rule} {change:.2e} Eh, "
                       f"below {cfg.early_stop_tol:.1e}; requesting stop.")
                print(msg)
                log_f.write(msg + "\n")
                log_f.flush()

        # cross-shell coupling: feed the combined basis back to every shell optimizer as a
        # new root. With contraction off only the exponents propagate, so the coupling must
        # not hinge on a GENANO contraction (a template without GENANO would silently never
        # couple). A failed eval (1e6 sentinel) is not pushed, or every shell would fail with it.
        if (
            cfg.enable_cross_shell
            and energy < 1e6
            and all(optimizers[idx].generation >= cfg.cross_shell_warmup_gens - 1 for idx in optimizers)
        ):
            skip_msg   = None
            shared_exp = results[0].copy(no_energy=True)
            if not contract_frozen:
                shared_exp.uncontract_all()
            elif results[0].resulting_contraction is not None:
                shared_exp.change_contraction(results[0].resulting_contraction)
            else:
                shared_exp = None
                skip_msg   = f"[CrossShell] global eval {eval_idx} returned no contraction; coupling skipped."

            # overlapping evals can finish out of order; an older snapshot landing after a
            # newer one would roll the shells' backdrop back, so it is discarded. The push sits
            # inside the lock with the check, otherwise an older push could still land last.
            if shared_exp is not None:
                with push_lock:
                    newest = push_state["last"]
                    if eval_idx > newest:
                        push_state["last"] = eval_idx
                        for idx in optimizers:
                            optimizers[idx].update_root_exponent(shared_exp, energy if same_energy else None)
                    else:
                        skip_msg = (f"[CrossShell] global eval {eval_idx} finished after newer eval "
                                    f"{newest}; its root is discarded.")

            if skip_msg is not None:
                print(skip_msg)
                with best_lock:
                    log_f.write(skip_msg + "\n")
                    log_f.flush()

    def guarded_eval(*args) -> None:
        try:
            global_eval_worker(*args)
        except Exception as exc:
            crashed.append(exc)
        finally:
            for idx in optimizers:
                optimizers[idx].global_eval_done()

    # ─── poll and trigger loop ────────────────────────────────────────────────

    def all_reached_target() -> bool:
        return all(optimizers[idx].generation >= cfg.max_generations - 1 for idx in optimizers)

    def any_hit_ceiling() -> bool:
        return any(optimizers[idx].generation >= GEN_CEILING - 1 for idx in optimizers)

    def abort_if_crashed() -> None:
        """A shell optimizer crashing should be rare; if one does, stop everything and
        re-raise so the whole run fails loudly rather than limping to the ceiling."""
        for idx in optimizers:
            exc = optimizers[idx].exception
            if exc is not None:
                for other in optimizers:
                    optimizers[other].stop(wait=False)
                raise RuntimeError(f"Shell {idx} ({L_LABELS[idx]}) optimizer crashed; aborting run.") from exc
        if crashed:
            for other in optimizers:
                optimizers[other].stop(wait=False)
            raise RuntimeError("A global evaluation crashed; aborting run.") from crashed[0]

    active_evals      = []
    trigger_idx       = 0
    first_triggered   = False
    last_trigger_gens = {idx: -1 for idx in optimizers}

    # Run until every shell has reached the target. Shells that get there first keep
    # optimizing (up to the ceiling) so global evals keep firing for the whole run;
    # they are stopped once the slowest shell catches up. If any shell runs all the way
    # to the ceiling, the ">5x slower" assumption has broken — bail out immediately.
    while (any(optimizers[idx].is_running for idx in optimizers)
           and not all_reached_target() and not any_hit_ceiling() and not early_stop_flag["stop"]):
        abort_if_crashed()
        active_evals[:] = [t for t in active_evals if t.is_alive()]

        current_gens = {idx: optimizers[idx].generation for idx in optimizers}

        slots_free  = len(active_evals) < cfg.threads_global
        all_started = all(current_gens[idx] >= 0 for idx in optimizers)

        resting     = {idx: optimizers[idx].is_resting for idx in optimizers}

        if all(resting.values()) and not active_evals:
            # nobody has anything new to combine: go on without an evaluation
            for idx in optimizers:
                optimizers[idx].global_eval_done()

        elif slots_free and all_started:
            # a resting shell does not hold up the others
            if not first_triggered:
                ready = all(resting[idx] or current_gens[idx] >= cfg.global_eval_warmup_gens - 1 for idx in optimizers)
            else:
                ready = all(
                    resting[idx] or current_gens[idx] >= last_trigger_gens[idx] + cfg.global_eval_spacing_gens
                    for idx in optimizers
                )

            if ready:
                t = Thread(
                    target=guarded_eval,
                    args=(trigger_idx, collect_combined(), dict(current_gens), {idx: optimizers[idx].jobs_run for idx in optimizers}, time.time() - t0),
                    daemon=True,
                )
                t.start()
                active_evals.append(t)

                last_trigger_gens = dict(current_gens)
                first_triggered   = True
                trigger_idx      += 1

        time.sleep(1)

    # ─── stop stragglers and drain remaining global evals ─────────────────────

    abort_if_crashed()   # catch a crash that ended the loop (or one where it never ran)

    if any_hit_ceiling() and not all_reached_target():
        stalled = [idx for idx in optimizers if optimizers[idx].generation >= GEN_CEILING - 1]
        print(f"\n[WARNING] shell(s) {stalled} hit the {GEN_CEILING}-gen ceiling before all shells "
              f"reached the target ({cfg.max_generations}); exiting early.")

    if early_stop_flag["stop"]:
        print(f"\n[EarlyStop] global energy plateaued (last {cfg.early_stop_window} evals within "
              f"{cfg.early_stop_tol:.1e} Eh); stopping all shells.")

    for idx in optimizers:
        optimizers[idx].stop(wait=False)   # target reached (or ceiling hit); halt any shell still running
    for idx in optimizers:
        optimizers[idx].wait()
    for t in active_evals:
        t.join()

    # ─── final global eval ────────────────────────────────────────────────────

    final_gens = {idx: optimizers[idx].get_state()["generation"] for idx in sorted(optimizers)}
    final_ran  = {idx: optimizers[idx].jobs_run for idx in optimizers}
    global_eval_worker(trigger_idx, collect_combined(), final_gens, final_ran, time.time() - t0)

    shares = {idx: optimizers[idx].recent_failures for idx in optimizers}
    if max(shares.values()) > MANY_FAILED:
        msg = (f"[Failed jobs] WARNING: in the last three generations "
               f"{', '.join(f'{100 * shares[idx]:.0f} % of the jobs of shell {idx} ({L_LABELS[idx]})' for idx in shares if shares[idx] > MANY_FAILED)} "
               f"failed or were refused. The result probably lies at the edge of the failing region and is no minimum.")
        print(msg)
        log_f.write(msg + "\n")

    jobs = total_molcas_jobs(final_ran, trigger_idx + 1)
    summary = (
        f"[Summary] mode joint | total walltime {time.time() - t0:.1f}s\n"
        f"          MOLCAS jobs {jobs['total']}: "
        f"{jobs['contracted']} contracted (template_cont) + {jobs['uncontracted']} uncontracted (template_full)\n"
        f"          by stage: {jobs['gens']} generation + {jobs['init']} shell init + {jobs['full']} global + {jobs['start']} start\n"
        f"          best E {best_state['best_energy']:.10f} (ΔE {best_state['best_energy'] - E0:+.10f})"
    )
    print(summary)
    log_f.write(summary + "\n")

    csv_f.close()
    log_f.close()

    # E0 = uncontracted energy of the target basis before optimization (for the pipeline report)
    return best_state["best_exp"], best_state["best_energy"], E0


def run_cyclic(cfg, basis, base, contract_frozen, objective, full_objective,
               init_uncontracted, flags, gen_sizes, threads_shell, n_flags,
               work_dir, results_dir, start, n_start) -> tuple[Exponent_Set, float, float]:
    """Block Gauss-Seidel scheduler: optimize one shell, commit it, refresh the backdrop,
    move to the next. Called by run_optimize for mode == "cyclic"; the setup it receives is
    byte-identical to what joint mode uses, so the only difference is the schedule.

    The post-commit fully-uncontracted eval does double duty — it regenerates the
    contraction for the next shell AND is the global-energy trace point, so cyclic's trace
    lands on the same axes as joint's at no extra cost."""

    shells = [i for i in range(n_flags) if flags[i] == 1 and len(basis.exponents[i]) >= 1]
    if not shells:
        raise RuntimeError("No shells to optimize after filtering.")

    if cfg.cyclic_shell_order is None:
        order = list(shells)
    else:
        order = list(cfg.cyclic_shell_order)
        if sorted(order) != sorted(shells):
            raise ValueError(f"cyclic_shell_order {order} must be a permutation of the "
                             f"optimized shells {shells}")

    E0          = float(init_uncontracted.energy)
    best_energy = float(start.energy)
    best_exp    = start.copy(no_energy=True)
    best_exp.energy = best_energy
    best_exp.save(results_dir, "best", overwrite=True)

    current = base.copy(no_energy=True)   # the committed basis; carries the contraction when on

    resume          = {}                      # shell -> resume state from its last visit
    cum_gens        = {s: 0 for s in shells}   # generations that shell has run in total
    jobs            = {"gens": 0, "init": 0, "full": 0}
    global_energies = []

    print(f"\nMode              : cyclic (Gauss-Seidel, one shell at a time)")
    print(f"Visit order       : {order}  ({', '.join(L_LABELS[s] for s in order)})")
    print(f"Cycles            : {cfg.cyclic_cycles}")
    print(f"Gens per visit    : {cfg.cyclic_gens_per_visit}"
          + (f" (early commit if last 5 agree to {cfg.cyclic_stop_tol:.1e})" if cfg.cyclic_use_stopping else ""))
    print(f"Budget per shell  : {cfg.cyclic_cycles * cfg.cyclic_gens_per_visit} gens "
          f"(match this to joint's max_generations for an equal-budget run)")
    print(f"Warm restart      : {'on (CMA continued across visits: mean, sigma, C, paths)' if cfg.cyclic_warm_restart else 'off (fresh CMA each visit)'}")
    print(f"Contraction       : {'on (refreshed after every commit)' if contract_frozen else 'off (fully uncontracted)'}")
    print(f"Early stop        : {'on' if cfg.early_stop else 'off'}"
          + (f" (last {cfg.early_stop_window} commits within {cfg.early_stop_tol:.1e} Eh)" if cfg.early_stop else ""))
    print(f"Seed              : {cfg.seed if cfg.seed is not None else 'random'}\n")

    csv_f = open(results_dir / "global_trace.csv", "w", newline="")
    log_f = open(results_dir / "cyclic.log", "w")
    cyc_f = open(results_dir / "cyclic_trace.csv", "w", newline="")
    csv_w = csv.writer(csv_f)
    cyc_w = csv.writer(cyc_f)

    # same schema joint writes, so the two modes' traces plot on one axis
    csv_w.writerow(TRACE_HEADER + [f"shell_{s}_gen_at_trigger" for s in shells])
    csv_f.flush()

    # per-visit detail: the job cost split both by stage and by template, so the
    # comparison against joint can be made on whichever accounting the paper argues for
    cyc_w.writerow(["cycle", "shell", "l", "gens_run", "committed_early", "E_before", "E_after",
                    "dE_shell", "E_global", "dE_global", "best_energy", "sigma_end",
                    "jobs_gens", "jobs_init", "jobs_full", "jobs_contracted",
                    "jobs_uncontracted", "jobs_total", "t_launch", "t_done"])
    cyc_f.flush()

    def emit(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    t0        = time.time()
    eval_idx  = 0
    stop_now  = False
    e_prev    = best_energy

    for cycle in range(cfg.cyclic_cycles):
        emit(f"\n───── cycle {cycle + 1}/{cfg.cyclic_cycles} ─────")

        for k in range(len(order)):
            shell = order[k]
            lbl   = L_LABELS[shell]
            n_exp = len(current.exponents[shell])

            use_tempering_shell = cfg.use_tempering and n_exp > 1
            shell_n_tempering   = min(cfg.n_tempering_params, n_exp) if use_tempering_shell else cfg.n_tempering_params

            visit_dir   = work_dir / f"cycle_{cycle:03d}" / f"shell_{shell}"
            shell_start = current.copy(no_energy=True)
            if contract_frozen:
                shell_start.uncontract_shell(shell)   # active shell free, every other shell stays contracted

            init = evaluate_initial(shell_start, objective, visit_dir, threads=1,
                                    subdir_name="init", contract_frozen_shells=contract_frozen)
            jobs["init"] += 1
            e_before      = float(init.energy)

            opt = Shell_Optimization(
                init, e_before, objective,
                work_dir               = visit_dir / "cma",
                generation_size        = gen_sizes[shell],
                sigma                  = cfg.sigma,
                max_generations        = cfg.cyclic_gens_per_visit,
                active_shell           = shell,
                overwrite              = True,
                logging                = False,
                contract_frozen_shells = contract_frozen,
                use_tempering          = use_tempering_shell,
                n_tempering_params     = shell_n_tempering,
                tempering_generator    = cfg.tempering_generator,
                use_stopping           = cfg.cyclic_use_stopping,
                stop_tol               = cfg.cyclic_stop_tol,
                seed                   = cfg.seed,
                resume_state           = resume.get(shell) if cfg.cyclic_warm_restart else None,
                lin_dep_tol            = cfg.lin_dep_tol,
                preselect              = cfg.preselect,
            )
            opt.start(threads=threads_shell[shell])
            opt.wait()
            if opt.exception is not None:
                emit(f"  [ABORT] shell {shell} ({lbl}) crashed in cycle {cycle}")
                csv_f.close()
                cyc_f.close()
                log_f.close()
                raise RuntimeError(f"Shell {shell} ({lbl}) optimizer crashed in cycle {cycle}; "
                                   f"aborting run.") from opt.exception

            state    = opt.get_state()
            gens_run = max(state["generation"] + 1, 0)
            e_after  = float(state["best_energy"]) if state["best_energy"] is not None else e_before
            early    = gens_run < cfg.cyclic_gens_per_visit
            jobs["gens"]    += gens_run * gen_sizes[shell]
            cum_gens[shell] += gens_run

            if cfg.cyclic_warm_restart:
                rs = opt.get_resume_state()
                if rs is not None:
                    resume[shell] = rs

            if state["best_exp"] is not None:
                current.set_shell_exponents(shell, state["best_exp"].exponents[shell])

            # propagate forward: one fully-uncontracted eval of the committed basis. Its
            # energy is the trace point; its contraction becomes the next shell's backdrop.
            combined = current.copy(no_energy=True)
            combined.uncontract_all()
            t_launch = time.time() - t0      # the instant this energy describes
            full = full_objective.evaluate_batch([combined], work_dir=visit_dir / "global", threads=1)
            jobs["full"] += 1
            e_global      = float(full[0].energy)

            if contract_frozen:
                if full[0].resulting_contraction is None:
                    raise RuntimeError(f"commit eval for shell {shell} produced no contraction; "
                                       f"cannot refresh the backdrop.")
                current = full[0].copy(no_energy=True)
                current.change_contraction(full[0].resulting_contraction)
            else:
                current = full[0].copy(no_energy=True)
                current.uncontract_all()

            if e_global < best_energy:
                best_energy     = e_global
                best_exp        = full[0].copy(no_energy=True)
                best_exp.energy = e_global
                best_exp.save(results_dir, "best", overwrite=True)

            counts    = job_counts(jobs["gens"], jobs["init"], jobs["full"], cfg.use_contraction, n_start)
            t_done    = time.time() - t0
            sigma_end = state["sigma"] if state["sigma"] is not None else float("nan")

            emit(f"  [cycle {cycle + 1} | shell {shell} ({lbl})] {gens_run:3d} gens"
                 f"{' (early)' if early else '        '} | "
                 f"E_shell {e_before:.10f} -> {e_after:.10f} ({e_after - e_before:+.2e}) | "
                 f"E_global {e_global:.10f} ({e_global - e_prev:+.2e}) | "
                 f"Best {best_energy:.10f} | sigma {sigma_end:.3e} | "
                 f"Jobs {counts['total']} (c {counts['contracted']} / u {counts['uncontracted']})")

            csv_w.writerow([eval_idx, f"{t_launch:.3f}", f"{t_done:.3f}", counts["total"],
                            counts["contracted"], counts["uncontracted"],
                            e_global, e_global - E0, best_energy]
                           + [cum_gens[s] for s in shells])
            csv_f.flush()
            cyc_w.writerow([cycle, shell, lbl, gens_run, int(early),
                            f"{e_before:.10f}", f"{e_after:.10f}", f"{e_after - e_before:+.10f}",
                            f"{e_global:.10f}", f"{e_global - E0:+.10f}", f"{best_energy:.10f}",
                            f"{sigma_end:.6e}", counts["gens"], counts["init"], counts["full"],
                            counts["contracted"], counts["uncontracted"], counts["total"],
                            f"{t_launch:.3f}", f"{t_done:.3f}"])
            cyc_f.flush()

            eval_idx += 1
            e_prev    = e_global

            global_energies.append(e_global)
            if cfg.early_stop and len(global_energies) >= cfg.early_stop_window:
                window = global_energies[-cfg.early_stop_window:]
                spread = max(window) - min(window)
                if spread < cfg.early_stop_tol and max(window) < 1e6:
                    emit(f"  [EarlyStop] last {cfg.early_stop_window} commits within "
                         f"{cfg.early_stop_tol:.1e} Eh (spread {spread:.2e}); stopping.")
                    stop_now = True
                    break

        if stop_now:
            break

    counts = job_counts(jobs["gens"], jobs["init"], jobs["full"], cfg.use_contraction, n_start)
    emit(f"\n[Summary] mode cyclic | total walltime {time.time() - t0:.1f}s\n"
         f"          MOLCAS jobs {counts['total']}: "
         f"{counts['contracted']} contracted (template_cont) + {counts['uncontracted']} uncontracted (template_full)\n"
         f"          by stage: {counts['gens']} generation + {counts['init']} visit init + "
         f"{counts['full']} commit + {counts['start']} start\n"
         f"          best E {best_energy:.10f} (dE {best_energy - E0:+.10f})")

    csv_f.close()
    cyc_f.close()
    log_f.close()

    return best_exp, best_energy, E0

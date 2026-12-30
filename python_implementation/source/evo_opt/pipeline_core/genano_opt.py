import re
import csv
import shutil
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import Callable

import cma
from numpy import array, exp, zeros, float64, nan, sqrt

from ..exponent_handler import Exponent_Set
from ..job_manager import Job_Manager, Job_Manager_Config
from ..common import Executor_Type, L_LABELS
from ..molcas_handler import PROJECTORB_START, check_projectorb
from ..cma_shell_opt import _Randn, _last5_converged
from ..genano_objectives import contraction_loss

FAIL_ENERGY   = 1e6
THR_STEP      = 10.0    # Thr search: factor per step down while some l is short
THR_BRACKET   = 1.05    # Thr search: stop bisecting once the superset/short bracket is this narrow
MAX_THR_CALLS = 12      # Thr search: GENANO calls per candidate at most


@dataclass
class GenANO_Config:
    submit_dir: Path
    work_dir:   Path
    expo_file:  str           # primitive basis; every input runs on it uncontracted
    # one dict per MOLCAS calculation (state), e.g. {"file": "neutral.inp", "label": "neutral"}.
    # See GENANO_OPT_SPEC.txt for what each input must copy to $CurrDir (RUN001, ONE001, NAT001..).
    # A state's weight is split equally over its sets (its NAT files).
    inputs:     list = field(default_factory=list)

    # f(E_contr, E_prim) -> float, both {label: energy}; minimized. None -> contraction_loss
    objective: Callable | None = None

    run_script:     str = "run.sh"
    extract_script: str = "extract.sh"
    center:         str | None = None   # GENANO Center; None -> the atom name of expo_file

    # size scan at equal weights: the smallest basis whose objective is <= target is kept, in the
    # objective's units (Eh for contraction_loss). None: only the scan, no size kept, no weight search
    target:   float | None = None
    tiny_thr: float        = 1e-12   # Thr of the map run that lists every natural orbital occupation
    # True: score every size. False: parallel k-section for the kept size (total_cores // states sizes per
    # round); assumes the objective falls with size, scores only the sizes it needs
    scan_all_sizes: bool   = True

    optimize_weights: bool  = True    # weight search at the kept size (needs >= 2 states)
    sigma:            float = 0.5     # CMA step-size on the weight logits (weights = softmax of logits)
    generation_size:  int   = 6
    max_generations:  int   = 30
    stop_tol:         float = 1e-5    # stop once the last 5 generation bests agree to this

    # True: every scoring job starts from its own state's orbitals on the primitive basis, projected onto the
    # contraction (ProjectOrb). Every input must then also copy its $Project.RasOrb to $CurrDir/ORB001
    projectorb:  bool       = False

    total_cores: int        = 1       # max MOLCAS jobs run concurrently
    seed:        int | None = None


def _modules(text):
    return [m.upper() for m in re.findall(r"^\s*&(\w+)", text, flags=re.MULTILINE)]


def _seward_block(text):
    lines = text.splitlines()
    out   = []
    on    = False
    for i in range(len(lines)):
        s = lines[i].strip().upper()
        if not on:
            on = s.startswith("&SEWARD")
        elif s.startswith("&") or s.startswith(">>"):
            break
        if on:
            out.append(lines[i])
            if s.startswith("END OF INPUT"):
                break
    return "\n".join(out)


def _projected_input(text, label):
    # the same input started from the projected orbitals: &GUESSORB and LumOrb go, FileOrb comes (or replaces the
    # one that reads GUESSORB's own file). Everything else must stay: E_contr is compared with E_prim of this input
    lines  = text.splitlines()
    out    = []
    module = ""
    skip   = -1
    for i in range(len(lines)):
        if i <= skip:
            continue
        s = lines[i].strip().upper()
        if s.startswith("&"):
            module = s[1:].split()[0]
        elif s.startswith(">"):
            module = ""
        if module in ("GUESSORB", "RASSCF") and s.startswith(("&", "LUMO", "FILE")) and ";" in s:
            raise SystemExit(f"genano_opt: projectorb rewrites '{lines[i].strip()}' in the input of '{label}'; put each keyword on its own line")
        if module == "GUESSORB" or (module == "RASSCF" and s.startswith("LUMO")):
            continue
        if module == "RASSCF" and s.startswith("FILE"):
            skip = i if "=" in s else i + 1
            name  = r"(\$\{?WorkDir\}?/)?\$\{?Project\}?\.GssOrb"
            whole = (rf"\s*FILE\w*\s*=\s*{name}\s*" if "=" in s else rf"\s*{name}\s*")
            if "GUESSORB" not in _modules(text) or skip >= len(lines) or not re.fullmatch(whole, lines[skip], re.IGNORECASE):
                raise SystemExit(f"genano_opt: the input of '{label}' reads another FileOrb than GUESSORB's, or has more on that line; projectorb needs one that starts from &GUESSORB")
            continue
        out.append(lines[i])
        if s.startswith("&RASSCF"):
            out += ["FileOrb", f" $CurrDir/{PROJECTORB_START}"]
    if _modules(text).count("RASSCF") != 1:
        raise SystemExit(f"genano_opt: projectorb needs exactly one &RASSCF in the input of '{label}'")
    return "\n".join(out) + "\n"


def _parse_occupations(log_path, counts):
    # GENANO prints, per l, the kept occupations as 'lg(occ)' (log10), 10 per line; continuation lines follow
    lg  = []
    cur = None
    for line in open(log_path):
        if line.startswith("lg(occ)"):
            cur = [float(x) for x in line.split()[1:]]
            lg.append(cur)
        elif cur is not None and len(cur) % 10 == 0 and len(cur) < counts[len(lg) - 1] and line.strip():
            cur += [float(x) for x in line.split()]
        else:
            cur = None
    if [len(o) for o in lg] != list(counts):
        raise RuntimeError(f"GENANO occupation parse: {[len(o) for o in lg]} values vs {list(counts)} functions in {log_path}")
    return [[10 ** lg[l][i] for i in range(len(lg[l]))] for l in range(len(lg))]


def run_genano_opt(cfg: GenANO_Config) -> Path:
    SUBMIT_DIR  = Path(cfg.submit_dir).resolve()
    WORK_DIR    = (Path(cfg.work_dir) / "genano").resolve()
    START_DIR   = WORK_DIR / "Start"
    WF_DIR      = WORK_DIR / "wavefunctions"
    RESULTS_DIR = SUBMIT_DIR / "results" / "genano"
    for d in (START_DIR, WF_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    objective = cfg.objective if cfg.objective is not None else contraction_loss
    n_states  = len(cfg.inputs)
    if n_states < 1:
        raise SystemExit("genano_opt: no inputs given")

    # ─── inputs: validate and stage; each is used unchanged for both the wavefunction run and scoring ───

    labels  = []
    templ   = []
    score   = []   # the input of the scoring jobs: templ, or templ started from the projected orbitals
    sewards = []
    for k in range(n_states):
        spec  = cfg.inputs[k]
        label = spec["label"]
        text  = (SUBMIT_DIR / spec["file"]).read_text()
        mods  = _modules(text)
        if label in labels:
            raise SystemExit(f"genano_opt: duplicate input label '{label}'")
        if "{BASIS}" not in text or "SEWARD" not in mods:
            raise SystemExit(f"genano_opt: {spec['file']} needs a &SEWARD block with the {{BASIS}} placeholder")

        path = START_DIR / f"{label}.inp"
        path.write_text(text)
        labels.append(label)
        templ.append(path)
        score.append(path)
        if cfg.projectorb:
            (START_DIR / "projected").mkdir(exist_ok=True)
            score[k] = START_DIR / "projected" / f"{label}.inp"
            score[k].write_text(_projected_input(text, label))
        sewards.append(_seward_block(text))

    for k in range(1, n_states):
        a = [ln.split() for ln in sewards[k].splitlines() if ln.strip().upper() != "END OF INPUT"]
        b = [ln.split() for ln in sewards[0].splitlines() if ln.strip().upper() != "END OF INPUT"]
        if a != b:
            print(f"[WARNING] the &SEWARD block of '{labels[k]}' differs from '{labels[0]}'; GENANO needs the "
                  f"same basis and geometry in every set", flush=True)

    run_scr     = START_DIR / cfg.run_script
    extract_scr = START_DIR / cfg.extract_script
    shutil.copy(SUBMIT_DIR / cfg.run_script, run_scr)
    shutil.copy(SUBMIT_DIR / cfg.extract_script, extract_scr)
    # GENANO prints no energy; this marks the job done once GENANO has written its occupations
    genano_scr = START_DIR / "extract_genano.sh"
    genano_scr.write_text('#!/usr/bin/env bash\ngrep -q "lg(occ)" "$1" && echo 0\n')
    genano_scr.chmod(0o755)

    prim = Exponent_Set.from_file(SUBMIT_DIR / cfg.expo_file)
    prim.uncontract_all()
    # a <RES_CONTRACTION> block from the expo file would survive copy() and make a failed GENANO run look done
    prim.resulting_contraction = None
    center = cfg.center if cfg.center is not None else prim.atom_name

    energy_cfg = Job_Manager_Config(executor_type=Executor_Type.LOCAL_BASH, execution_script=run_scr,
                                    extraction_script=extract_scr, overwrite_existing=True)
    genano_cfg = replace(energy_cfg, extraction_script=genano_scr)

    def run_jobs(job_cfg, jobs, group_dir):
        # jobs: (Exponent_Set, template, name[, ProjectOrb reference]); returns the Molcas_Jobs, energy FAIL_ENERGY on failure
        manager = Job_Manager.from_config(replace(job_cfg, group_dir_path=group_dir))
        for i in range(len(jobs)):
            manager.add_job(jobs[i][0], jobs[i][1], name=jobs[i][2], projectorb=jobs[i][3] if len(jobs[i]) > 3 else None)
        manager.run_all_jobs(cfg.total_cores)
        manager.collect_successful_results()
        for i in range(len(manager.jobs)):
            if manager.jobs[i].exponent_set.energy is None:
                manager.jobs[i].exponent_set.energy = FAIL_ENERGY
        return manager.jobs

    # ─── (1) wavefunctions on the primitive basis, once; collect each state's RUN/ONE/NAT files ───

    print("=== wavefunctions on the primitive basis ===", flush=True)
    wf_jobs = run_jobs(energy_cfg, [(prim.copy(no_energy=True), templ[k], labels[k]) for k in range(n_states)], WORK_DIR / "wf_jobs")
    E_prim  = {}
    n_nat   = []   # sets (NAT files) per state
    refs    = [None] * n_states   # ProjectOrb reference folder per state
    for k in range(n_states):
        E_prim[labels[k]] = float(wf_jobs[k].exponent_set.energy)
        job_dir = wf_jobs[k].job_dir
        if E_prim[labels[k]] >= FAIL_ENERGY:
            raise SystemExit(f"genano_opt: the primitive-basis run of '{labels[k]}' failed, see {job_dir}")
        missing = [f for f in ("RUN001", "ONE001", "NAT001") + (("ORB001",) if cfg.projectorb else ()) if not (job_dir / f).exists()]
        if missing:
            raise SystemExit(f"genano_opt: '{labels[k]}' wrote no {', '.join(missing)} to {job_dir}; "
                             f"its input must >>COPY them to $CurrDir (see GENANO_OPT_SPEC.txt)")
        n = 1
        while (job_dir / f"NAT{n + 1:03d}").exists():
            n += 1
        n_all = len([f for f in job_dir.iterdir() if re.fullmatch(r"NAT\d{3}", f.name)])
        if n_all != n:
            raise SystemExit(f"genano_opt: '{labels[k]}' NAT files in {job_dir} are not numbered NAT001..NAT{n_all:03d} without gaps")
        dst = WF_DIR / labels[k]
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(job_dir.iterdir()):
            if re.fullmatch(r"(RUN|ONE|NAT)\d{3}", f.name):
                shutil.copy(f, dst / f.name)
        if cfg.projectorb:
            refs[k] = START_DIR / "projected" / f"{labels[k]}_reference"
            refs[k].mkdir(exist_ok=True)
            shutil.copy(wf_jobs[k].input_file, refs[k] / "j.inp")
            shutil.copy(job_dir / "ORB001", refs[k] / "j.RasOrb")
            check_projectorb(refs[k], score[k], prim, WORK_DIR / "projectorb_check")
        n_nat.append(n)
        print(f"  {labels[k]:>12}: E = {E_prim[labels[k]]:.10f}   ({n} set{'s' if n > 1 else ''})", flush=True)

    n_sets = sum(n_nat)

    # set r of a state reads its RUN00r/ONE00r if the input copied one, else RUN001/ONE001
    copies    = ""
    set_state = []   # GENANO set -> the state (input) it belongs to
    for k in range(n_states):
        src = WF_DIR / labels[k]
        for r in range(1, n_nat[k] + 1):
            n   = f"{len(set_state) + 1:03d}"
            run = src / f"RUN{r:03d}" if (src / f"RUN{r:03d}").exists() else src / "RUN001"
            one = src / f"ONE{r:03d}" if (src / f"ONE{r:03d}").exists() else src / "ONE001"
            copies += f">>COPY {run} RUN{n}\n>>COPY {one} ONE{n}\n>>COPY {src / f'NAT{r:03d}'} NAT{n}\n"
            set_state.append(k)

    # ─── building blocks: GENANO batch, scoring batch, Thr search ──────────────

    def genano_batch(cands, tag):
        # cands: (state weights, Thr); returns per candidate (counts, contraction, log path) or None on failure
        batch_dir = WORK_DIR / "batches" / tag
        jobs      = []
        for i in range(len(cands)):
            w, thr = cands[i]
            s      = sum(w)
            path   = batch_dir / f"genano_{i}.inp"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(copies + " &GENANO &END\nTitle\n " + center + " ANO\nSets\n "
                            + str(n_sets) + "\nCenter\n " + center + "\nWeights\n "
                            + " ".join(f"{w[set_state[j]] / s / n_nat[set_state[j]]:.12f}" for j in range(n_sets))
                            + f"\nNoThreshold\n {thr:.6e}\nEnd of input\n")
            jobs.append((prim.copy(no_energy=True), path, f"g{i}"))
        done = run_jobs(genano_cfg, jobs, batch_dir / "jobs")
        out  = []
        for i in range(len(done)):
            log = done[i].output_file
            if log is not None and Path(log).exists() and "Too many sets specified" in Path(log).read_text(errors="replace"):
                raise SystemExit(f"genano_opt: GENANO was given {n_sets} sets, more than this Molcas build's MxSets "
                                 f"(genano/parm.fh); it would silently drop the rest, see {log}")
            rc = done[i].exponent_set.resulting_contraction
            out.append(None if rc is None else ([int(m.shape[0]) for m in rc], rc, done[i].output_file))
        return out

    def score_batch(contractions, tag):
        # contractions: per candidate a list of per-l matrices, or None; returns (E dict, objective) per candidate
        batch_dir = WORK_DIR / "batches" / tag
        jobs      = []
        owner     = []
        for i in range(len(contractions)):
            if contractions[i] is None:
                continue
            c = prim.copy(no_energy=True)
            c.change_contraction(contractions[i])
            for k in range(n_states):
                jobs.append((c.copy(no_energy=True), score[k], f"c{i}_{labels[k]}", refs[k]))
                owner.append((i, k))
        done = run_jobs(energy_cfg, jobs, batch_dir / "score") if jobs else []
        E    = [{} for i in range(len(contractions))]
        for j in range(len(done)):
            E[owner[j][0]][labels[owner[j][1]]] = float(done[j].exponent_set.energy)
        out = []
        for i in range(len(contractions)):
            ok = len(E[i]) == n_states and max(E[i].values()) < FAIL_ENERGY
            out.append((E[i], float(objective(E[i], E_prim)) if ok else FAIL_ENERGY))
        return out

    def clean(tag):
        shutil.rmtree(WORK_DIR / "batches" / tag, ignore_errors=True)

    def thr_search(weight_list, target_counts, T0, tag):
        # per candidate: GENANO at T0; if every l keeps >= target_counts[l], that is the Thr. Otherwise step
        # down by THR_STEP until it does, then bisect (log Thr) between that superset and the last short Thr
        # until the bracket is THR_BRACKET wide: the largest Thr giving a superset. Extras are then cut.
        st = [{"T": T0, "lo": None, "hi": None, "best": None, "calls": 0, "done": False} for i in range(len(weight_list))]
        rnd = 0
        while True:
            act = [i for i in range(len(weight_list)) if not st[i]["done"]]
            if not act:
                break
            res = genano_batch([(weight_list[i], st[i]["T"]) for i in act], f"{tag}_thr{rnd}")
            clean(f"{tag}_thr{rnd}")
            rnd += 1
            for j in range(len(act)):
                s = st[act[j]]
                T = s["T"]
                s["calls"] += 1
                if res[j] is None:
                    s["done"] = True
                    continue
                cnt, rc, log = res[j]
                if all(cnt[l] >= target_counts[l] for l in range(len(target_counts))):
                    if s["lo"] is None or T > s["lo"]:
                        s["lo"]   = T
                        s["best"] = (T, cnt, rc)
                    if T == T0:
                        s["done"] = True
                        continue
                    Tn = sqrt(s["lo"] * s["hi"])
                else:
                    s["hi"] = T if s["hi"] is None else min(s["hi"], T)
                    if s["lo"] is None:
                        Tn = max(T / THR_STEP, cfg.tiny_thr)
                        if T <= cfg.tiny_thr:
                            s["done"] = True
                            continue
                    else:
                        Tn = sqrt(s["lo"] * s["hi"])
                if s["calls"] >= MAX_THR_CALLS or (s["lo"] is not None and s["hi"] is not None and s["hi"] / s["lo"] < THR_BRACKET):
                    s["done"] = True
                    continue
                s["T"] = Tn
        out = []
        for i in range(len(weight_list)):
            b = st[i]["best"]
            if b is None:
                out.append(None)
                continue
            T, cnt, rc = b
            out.append({"thr": T, "calls": st[i]["calls"], "cut": sum(cnt[l] - target_counts[l] for l in range(len(cnt))),
                        "contraction": [rc[l][:target_counts[l]] for l in range(len(rc))]})
        return out

    def softmax(x):
        w = exp(array(x, dtype=float64) - max(x))
        return w / w.sum()

    def n_functions(counts):
        return sum(counts[l] * (2 * l + 1) for l in range(len(counts)))

    def size_str(counts):
        return "fail" if counts is None else " ".join(f"{L_LABELS[l]}{counts[l]}" for l in range(len(counts)))

    def save_basis(contraction, name):
        c = prim.copy(no_energy=True)
        c.change_contraction(contraction)
        c.save(RESULTS_DIR, f"{prim.atom_name}_{name}", overwrite=True)

    equal = [1.0 / n_states] * n_states

    # ─── (2) size scan at equal weights ───────────────────────────────────────
    # a map run at tiny Thr lists every natural orbital occupation; each one is a step where the basis
    # grows by one function. One Thr per step (geometric midpoint to the next occupation), all scored.

    print("\n=== size scan at equal weights ===", flush=True)
    mp = genano_batch([(equal, cfg.tiny_thr)], "map")[0]
    if mp is None:
        raise SystemExit("genano_opt: the GENANO map run at tiny Thr failed")
    occ  = _parse_occupations(mp[2], mp[0])
    clean("map")
    pool = sorted([occ[l][i] for l in range(len(occ)) for i in range(len(occ[l]))], reverse=True)
    thrs = []
    for i in range(len(pool) - 1):
        t = sqrt(pool[i] * pool[i + 1])
        if t > 10 * cfg.tiny_thr and (not thrs or t < thrs[-1] / 1.0001):
            thrs.append(t)
    print(f"  {len(pool)} natural orbitals at Thr {cfg.tiny_thr:.0e}: {size_str(mp[0])}; {len(thrs)} sizes", flush=True)

    scored = {}   # step index (0 = smallest basis) -> result

    def score_steps(idx, tag):
        gen = genano_batch([(equal, thrs[idx[j]]) for j in range(len(idx))], tag)
        clean(tag)
        scr = score_batch([None if gen[j] is None else gen[j][1] for j in range(len(idx))], f"{tag}_score")
        clean(f"{tag}_score")
        for j in range(len(idx)):
            cnt = None if gen[j] is None else gen[j][0]
            scored[idx[j]] = {"thr": thrs[idx[j]], "counts": cnt, "contraction": None if gen[j] is None else gen[j][1],
                              "E": scr[j][0], "f": scr[j][1]}
            print(f"  Thr {thrs[idx[j]]:.3e}  [{size_str(cnt)}] {'' if cnt is None else n_functions(cnt):>4}  objective "
                  f"{'failed' if scr[j][1] >= FAIL_ENERGY else f'{scr[j][1]:.6e}'}", flush=True)

    def passes(i):
        return scored[i]["counts"] is not None and scored[i]["f"] < FAIL_ENERGY and scored[i]["f"] <= cfg.target

    chosen_step = None
    if cfg.scan_all_sizes or cfg.target is None:
        score_steps(list(range(len(thrs))), "scan")
        if cfg.target is not None:
            for i in range(len(thrs)):
                if passes(i):
                    chosen_step = i
                    break
    else:
        # parallel k-section over the step index: lo is above the target (or -1), hi meets it (or N = none yet)
        P   = max(1, cfg.total_cores // n_states)
        lo  = -1
        hi  = len(thrs)
        rnd = 0
        print(f"  k-section: {P} size(s) per round", flush=True)
        while hi - lo > 1:
            idx = sorted(set(lo + round((j + 1) * (hi - lo) / (P + 1)) for j in range(P)))
            idx = [i for i in idx if lo < i < hi and i not in scored]
            if not idx:
                idx = [lo + 1]
            score_steps(idx, f"scan{rnd}")
            rnd += 1
            ok = [i for i in scored if passes(i)]
            hi = min(ok) if ok else hi
            lo = max([i for i in scored if i < hi and not passes(i)], default=lo)
        chosen_step = hi if hi < len(thrs) else None
        print(f"  k-section done in {rnd} round(s), {len(scored)} of {len(thrs)} sizes scored", flush=True)
        if chosen_step is not None:
            worse = [i for i in scored if i > chosen_step and not passes(i)]
            if worse:
                print(f"[WARNING] the objective is not monotone in size here: larger size(s) "
                      f"{', '.join(str(n_functions(scored[i]['counts'])) for i in worse if scored[i]['counts'])} miss the target; "
                      f"a full scan (scan_all_sizes=True) may keep a different size", flush=True)

    order  = sorted(scored)
    scan   = [scored[order[j]] for j in range(len(order))]
    chosen = None if chosen_step is None else order.index(chosen_step)
    if cfg.target is not None:
        if chosen is None:
            print(f"[WARNING] no size reaches the target {cfg.target:.3e}; no size kept, no weight search", flush=True)
        else:
            c = scan[chosen]
            print(f"  kept: [{size_str(c['counts'])}] {n_functions(c['counts'])} functions, Thr {c['thr']:.3e}, "
                  f"objective {c['f']:.6e} <= target {cfg.target:.3e}", flush=True)
            save_basis(c["contraction"], "genano_equal")

    # ─── (3) weight search at the kept size ───────────────────────────────────

    w_rows = []
    best   = None
    if chosen is not None and cfg.optimize_weights and n_states >= 2:
        print("\n=== weight search at the kept size ===", flush=True)
        c      = scan[chosen]
        target = c["counts"]
        T0     = c["thr"]
        best   = {"weights": equal, "thr": T0, "cut": 0, "f": c["f"], "E": c["E"], "contraction": c["contraction"]}
        w_rows.append([-1] + [f"{w:.6f}" for w in equal] + [f"{T0:.4e}", 1, 0, f"{c['f']:.10e}"]
                      + [f"{c['E'].get(labels[k], nan):.10f}" for k in range(n_states)])
        es     = cma.CMAEvolutionStrategy(list(zeros(n_states)), cfg.sigma, {'popsize': cfg.generation_size, 'randn': _Randn(cfg.seed),
                                                                              'seed': nan, 'verbose': -9})
        recent = []
        for g in range(cfg.max_generations):
            X   = es.ask()
            W   = [list(softmax(X[i])) for i in range(len(X))]
            srh = thr_search(W, target, T0, f"g{g}")
            scr = score_batch([None if srh[i] is None else srh[i]["contraction"] for i in range(len(W))], f"g{g}_score")
            clean(f"g{g}_score")
            f   = [scr[i][1] for i in range(len(W))]
            es.tell(X, f)
            i_b = int(array(f).argmin())
            for i in range(len(W)):
                s = srh[i]
                w_rows.append([g] + [f"{w:.6f}" for w in W[i]]
                              + ["" if s is None else f"{s['thr']:.4e}", "" if s is None else s["calls"], "" if s is None else s["cut"],
                                 f"{f[i]:.10e}"] + [f"{scr[i][0].get(labels[k], nan):.10f}" for k in range(n_states)])
            if f[i_b] < best["f"]:
                s    = srh[i_b]
                best = {"weights": W[i_b], "thr": s["thr"], "cut": s["cut"], "f": f[i_b], "E": scr[i_b][0], "contraction": s["contraction"]}
            calls = [srh[i]["calls"] for i in range(len(W)) if srh[i] is not None]
            print(f"  gen {g:3d}: best {f[i_b]:.6e}  weights {' '.join(f'{w:.3f}' for w in W[i_b])}  "
                  f"| overall {best['f']:.6e}  (GENANO calls/candidate {min(calls) if calls else 0}-{max(calls) if calls else 0})", flush=True)
            recent.append(f[i_b])
            if len(recent) > 5:
                recent.pop(0)
            if _last5_converged(recent, cfg.stop_tol):
                break
        save_basis(best["contraction"], "genano_best")
        print(f"  best: objective {best['f']:.6e} (equal weights {c['f']:.6e}), weights "
              f"{' '.join(f'{labels[k]}={best['weights'][k]:.4f}' for k in range(n_states))}, Thr {best['thr']:.3e}, "
              f"functions cut {best['cut']}", flush=True)

    # ─── (4) output ────────────────────────────────────────────────────────────

    META = (f"#META atom={prim.atom_name} states={n_states} sets={n_sets} labels={';'.join(labels)} "
            f"sets_per_state={';'.join(str(n) for n in n_nat)} "
            f"objective={getattr(objective, '__name__', 'objective')} primitives={'/'.join(str(x) for x in prim.lengths)} "
            f"E_prim={';'.join(f'{E_prim[labels[k]]:.10f}' for k in range(n_states))} "
            f"target={'' if cfg.target is None else f'{cfg.target:.6e}'} "
            f"kept={'' if chosen is None else '/'.join(str(x) for x in scan[chosen]['counts'])}")
    scan_path = RESULTS_DIR / "genano_size_scan.csv"
    with open(scan_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([META])
        w.writerow(["thr", "sizes", "n_functions", "n_radial", "objective"] + [f"E_{lb}" for lb in labels])
        for i in range(len(scan)):
            cnt = scan[i]["counts"]
            w.writerow([f"{scan[i]['thr']:.4e}", size_str(cnt), "" if cnt is None else n_functions(cnt), "" if cnt is None else sum(cnt),
                        f"{scan[i]['f']:.10e}"] + [f"{scan[i]['E'].get(labels[k], nan):.10f}" for k in range(n_states)])
    if w_rows:
        with open(RESULTS_DIR / "genano_weights.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([META])
            w.writerow(["gen"] + [f"w_{lb}" for lb in labels] + ["thr", "genano_calls", "functions_cut", "objective"]
                       + [f"E_{lb}" for lb in labels])
            for r in range(len(w_rows)):
                w.writerow(w_rows[r])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = [i for i in range(len(scan)) if scan[i]["counts"] is not None and scan[i]["f"] < FAIL_ENERGY]
    if ok:
        COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
        x   = [scan[i]["thr"] for i in ok]
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot(x, [scan[i]["f"] for i in ok], "o-", color="#2b2b2b", lw=2, ms=5,
                label=f"objective ({getattr(objective, '__name__', 'objective')})")
        log_y = min(scan[i]["f"] for i in ok) > 0
        for k in range(n_states):
            y = [scan[i]["E"][labels[k]] - E_prim[labels[k]] for i in ok]
            if log_y:
                y = [y[j] if y[j] > 0 else nan for j in range(len(y))]   # CASPT2 can dip just below E_prim
            ax.plot(x, y, "o-", color=COLORS[k % len(COLORS)], lw=1.3, ms=3.5, label=f"{labels[k]}: E_contr − E_prim")
        if cfg.target is not None:
            ax.axhline(cfg.target, color="#6b6b6b", lw=1, ls="--", label=f"target {cfg.target:.1e}")
        if chosen is not None:
            ax.plot([scan[chosen]["thr"]], [scan[chosen]["f"]], marker="*", ms=15, mfc="#eda100", mec="#2b2b2b", ls="none",
                    label=f"kept [{size_str(scan[chosen]['counts'])}]")
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("GENANO occupation cutoff Thr  (NoThreshold), equal weights")
        ax.set_ylabel("Eh")
        ax.grid(alpha=0.25)
        top   = ax.secondary_xaxis("top")
        ticks = []
        tlabs = []
        for j in range(len(ok)):
            nf = n_functions(scan[ok[j]]["counts"])
            if (j == 0 or nf != n_functions(scan[ok[j - 1]]["counts"])) and (not ticks or ticks[-1] / x[j] > 1.8):
                ticks.append(x[j])
                tlabs.append(str(nf))
        top.set_xticks(ticks)
        top.set_xticklabels(tlabs, fontsize=7, color="#6b6b6b")
        top.minorticks_off()
        top.set_xlabel("basis functions  Σ n_l (2l+1)", color="#6b6b6b")
        ax.legend(frameon=True, framealpha=0.9, loc="upper right", fontsize=8)
        ax.set_title(f"{prim.atom_name}: GENANO size scan (primitives {'/'.join(str(v) for v in prim.lengths)})", fontsize=11)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "genano_size_scan.png", dpi=140, facecolor="white")
        plt.close(fig)

    print(f"\nsaved {scan_path}" + (f"\nsaved {RESULTS_DIR / 'genano_weights.csv'}" if w_rows else "")
          + f"\nsaved {RESULTS_DIR / 'genano_size_scan.png'}", flush=True)
    return scan_path

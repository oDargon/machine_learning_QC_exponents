import csv
import time

from numpy import array, concatenate, diag, maximum, ndarray, outer, sqrt, zeros
from numpy.linalg import eigh, norm

from ..cma_shell_opt import FAILED, MANY_FAILED, shell_refused
from ..common import L_LABELS
from ..tempering import from_registry

STEP_LENGTHS = (0.15, 0.3, 0.5, 0.8, 1.2, 2.0)   # the energy rises faster than a parabola, so most steps end below 1
CURV_FLOOR   = 0.01    # smallest curvature relative to the largest one: along flatter directions the steps stay short
SHORT_STEPS  = (0.002, 0.007, 0.02, 0.05, 0.1, 0.2)    # tried when none of STEP_LENGTHS lowers the energy
TRUST        = 2.0    # longest move of one shell per unit step length, in parameter units
MIN_CURV     = 1e-5   # Eh; floor for the curvature of a parameter (a typical one is 1e-3)


def shell_codecs(basis, shells: list, generator: str, m: int) -> tuple[dict, dict]:
    """One codec per shell, and the slice of the joint parameter vector that belongs to it."""
    codecs, slices = {}, {}
    k = 0
    for s in shells:
        n         = len(basis.exponents[s])
        codecs[s] = from_registry(generator, m=min(m, n), n=n)
        slices[s] = slice(k, k + codecs[s].m)
        k        += codecs[s].m
    return codecs, slices


def quasi_newton(evaluate, z: ndarray, groups: list, *, step: float, tol: float, max_iterations: int,
                 stop: bool = True, hess: ndarray | None = None, report=None) -> tuple[ndarray, float]:
    """Minimize over the parameter vector z. `evaluate(points, name)` returns the energies of a list of vectors (all
    independent, so they can run at once). Every iteration takes the slopes from finite differences (one or two points
    per parameter) and then tries STEP_LENGTHS, and SHORT_STEPS if none of them helps, along the quasi-Newton direction. `groups`: slices of z whose move is
    limited to TRUST. `hess`: curvature to start from; None -> from both-sided differences in the first iteration."""

    n = len(z)
    e = evaluate([z], "start")[0]
    if e > FAILED:
        raise RuntimeError("The start basis, described with the tempering parameters, failed.")
    if report:
        report(0, e)

    trust   = TRUST
    slope   = zeros(n)
    z_old   = None
    gains   = []
    restart = False

    for it in range(1, max_iterations + 1):
        # both sides (which also gives the curvature of every parameter) without a known curvature, every sixth
        # iteration, after a step that failed and when the last gain was below tol; otherwise one side, corrected with the known curvature
        two    = hess is None or restart or it % 6 == 0 or (gains and gains[-1] < 0.5 * tol)
        steps  = array([-step if slope[i] > 0 else step for i in range(n)])
        points = []
        for sign in ((1.0, -1.0) if two else (1.0,)):
            for i in range(n):
                v     = z.copy()
                v[i] += sign * steps[i]
                points.append(v)
        es  = evaluate(points, f"slopes_{it:03d}")
        bad = [q for q in range(len(es)) if es[q] > FAILED]
        rel = [1.0] * len(es)
        if bad:
            # a failed probe is repeated once with a third of the step
            for q in bad:
                rel[q] = 1.0 / 3.0
            res = evaluate([z + (points[q] - z) * rel[q] for q in bad], f"slopes_{it:03d}_again")
            for k in range(len(bad)):
                es[bad[k]] = res[k]
        if min(es) > FAILED and not two:
            # nothing works on this side: look at the other one
            other   = [2.0 * z - p for p in points]
            es      = list(es) + list(evaluate(other, f"slopes_{it:03d}_other"))
            points += other
            rel    += [1.0] * n
            two     = True
        blind = []
        g = slope.copy()
        d = array([hess[i, i] for i in range(n)]) if hess is not None else zeros(n)
        for i in range(n):
            f1, s1 = es[i], steps[i] * rel[i]
            f2, s2 = (es[n + i], -steps[i] * rel[n + i]) if two else (2e6, 0.0)
            if f1 < FAILED and f2 < FAILED:
                d[i] = 2.0 * ((f1 - e) / s1 - (f2 - e) / s2) / (s1 - s2)
                g[i] = (f1 - e) / s1 - 0.5 * s1 * d[i]
            elif f1 < FAILED:
                g[i] = (f1 - e) / s1 - 0.5 * s1 * d[i]
            elif f2 < FAILED:
                g[i] = (f2 - e) / s2 - 0.5 * s2 * d[i]
            else:
                g[i]   = 0.0    # no energy on either side: this parameter waits for the next iteration
                blind.append(i)
        if min(es) > FAILED:
            print(f"[Newton] WARNING: every slope job of iteration {it} failed; the run ends at the best basis so far.")
            break
        curv = maximum(abs(d), max(0.02 * abs(d).max(), MIN_CURV))
        if hess is None or restart:
            hess = diag(curv)
        elif z_old is not None:
            if two:
                c    = sqrt(curv / diag(hess))
                hess = hess * outer(c, c)
            s, y = z - z_old, g - slope
            if s @ y > 1e-3 * norm(s) * norm(y):
                hs   = hess @ s
                hess = hess - outer(hs, hs) / (s @ hs) + outer(y, y) / (s @ y)
        w, u  = eigh(0.5 * (hess + hess.T))
        w     = maximum(w, CURV_FLOOR * w.max())
        p     = -u @ ((u.T @ g) / w)
        for i in blind:
            p[i] = 0.0
        p     = p * min(1.0, trust / max(max(norm(p[i]) for i in groups), 1e-12))
        z_old = z.copy()
        slope = g.copy()
        gain  = 0.0
        for lengths in (STEP_LENGTHS, SHORT_STEPS):
            es   = evaluate([z + t * p for t in lengths], f"steps_{it:03d}{'_short' if lengths is SHORT_STEPS else ''}")
            q    = min(range(len(es)), key=lambda i: es[i])
            gain = e - es[q]
            if gain > 0:
                break
        # no normal step helps: forget the curvature between parameters and take both-sided slopes next time. The probe
        # step stays as it is: a shorter one would only bring the slopes closer to the roughness of the energies
        restart = lengths is SHORT_STEPS
        if gain <= 0:
            trust = trust / 4 if es[q] > FAILED else trust
        else:
            z, e  = z + lengths[q] * p, es[q]
            trust = min(TRUST, 2 * trust)
        if report:
            report(it, e)
        if es[q] < FAILED:
            gains.append(max(gain, 0.0))
        # with a parameter that could not be probed a small gain says less, so wait longer
        wait = 4 if blind else 2
        if stop and es[q] < FAILED and len(gains) >= wait and sum(gains[-wait:]) < tol and two:
            break
    return z, e


def run_newton(cfg, basis, base, contract_frozen, objective, full_objective,
               init_uncontracted, flags, gen_sizes, threads_shell, n_flags,
               work_dir, results_dir, start, n_start) -> tuple:
    """Quasi-Newton scheduler: all optimized shells move together, in the coordinates of cfg.tempering_generator.
    Every job is a fully uncontracted one (template_full), sum(threads_per_shell) run at once. Deterministic. Needs
    well-scaled parameters: "log_gaps" (or "scaled_modes"), not "polynomial". Stops when two
    iterations in a row gain less than early_stop_tol together (early_stop_window is not used). Called by run_optimize for mode == "newton"; peer of run_joint and run_cyclic."""

    from .optimize import TRACE_HEADER, job_counts

    if cfg.tempering_generator == "polynomial" or not cfg.use_tempering:
        raise ValueError('mode "newton" needs tempering_generator = "log_gaps" or "scaled_modes"')
    shells = [i for i in range(n_flags) if flags[i] == 1 and len(basis.exponents[i]) >= 1]
    if not shells:
        raise RuntimeError("No shells to optimize after filtering.")
    threads        = sum(threads_shell[s] for s in shells)
    codecs, slices = shell_codecs(base, shells, cfg.tempering_generator, cfg.n_tempering_params)
    z              = concatenate([codecs[s].encode(base.exponents[s]) for s in shells])

    E0          = float(init_uncontracted.energy)
    first       = start.copy(no_energy=True)
    first.energy = float(start.energy)
    first.save(results_dir, "best", overwrite=True)
    count       = {"jobs": 0, "failed": 0, "best": first.energy, "t": 0.0}
    failures    = []    # of every point, failed or not; marks: how many there were after each iteration
    marks       = []

    print(f"\nMode              : newton ({len(z)} parameters in shells {', '.join(L_LABELS[s] for s in shells)})")
    print(f"Jobs at once      : up to {threads}")
    print(f"Slope step        : {cfg.newton_step}")
    print(f"Stop              : two iterations in a row that together gain less than {cfg.early_stop_tol:.1e} Eh, or {cfg.max_generations} iterations\n")

    csv_f = open(results_dir / "global_trace.csv", "w", newline="")
    log_f = open(results_dir / "global.log", "w")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(TRACE_HEADER)
    t0    = time.time()

    def evaluate(points: list, name: str) -> list:
        exps = []
        for v in points:
            exp = base.copy(no_energy=True)
            exp.uncontract_all()
            for s in shells:
                exp.set_shell_exponents(s, codecs[s].decode(v[slices[s]]))
            exps.append(exp)
        good = [i for i in range(len(exps))
                if not any(shell_refused(exps[i].exponents[s], s, start.exponents[s], cfg.lin_dep_tol) for s in shells)]
        out  = [2e6] * len(exps)
        if good:
            res = full_objective.evaluate_batch([exps[i] for i in good], work_dir=work_dir / "newton" / name, threads=threads)
            for q in range(len(good)):
                out[good[q]] = float(res[q].energy)
                if out[good[q]] < count["best"]:
                    count["best"] = out[good[q]]
                    top           = res[q].copy(no_energy=True)
                    top.energy    = count["best"]
                    top.save(results_dir, "best", overwrite=True)
        count["jobs"]   += len(good)
        count["failed"] += sum(1 for e in out if e > FAILED)
        failures.extend(e > FAILED for e in out)
        return out

    def report(it: int, energy: float) -> None:
        t    = time.time() - t0
        line = (f"[Newton {it:3d}] T {t:.1f}s | Jobs {count['jobs'] + n_start} | E {energy:.10f} | "
                f"ΔE {energy - E0:+.8f} | failed {count['failed']}")
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()
        csv_w.writerow([it, f"{count['t']:.3f}", f"{t:.3f}", count["jobs"] + n_start, 0, count["jobs"] + n_start, energy, energy - E0, count["best"]])
        csv_f.flush()
        count["t"] = t
        marks.append(len(failures))

    quasi_newton(evaluate, z, [slices[s] for s in shells], step=cfg.newton_step, tol=cfg.early_stop_tol,
                 max_iterations=cfg.max_generations, stop=cfg.early_stop, report=report)

    counts  = job_counts(0, 0, count["jobs"], cfg.use_contraction, n_start)
    summary = (f"[Summary] mode newton | total walltime {time.time() - t0:.1f}s\n"
               f"          MOLCAS jobs {counts['total']}, all uncontracted (template_full), {count['failed']} failed or refused\n"
               f"          best E {count['best']:.10f} (ΔE {count['best'] - E0:+.10f})")
    print(summary)
    log_f.write(summary + "\n")
    last    = failures[marks[max(len(marks) - 3, 0)]:]
    if last and sum(last) / len(last) > MANY_FAILED:
        msg = (f"[Failed jobs] WARNING: {100 * sum(last) / len(last):.0f} % of the jobs of the last two iterations failed or were refused. The result "
               f"probably lies at the edge of the failing region and is no minimum.")
        print(msg)
        log_f.write(msg + "\n")
    csv_f.close()
    log_f.close()
    return type(first).from_file(results_dir / "best.expo"), count["best"], E0

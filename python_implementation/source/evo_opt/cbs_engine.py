import csv
import time
import shutil
from pathlib import Path
from threading import Thread, Semaphore, Lock
from numpy import (abs, array, float64, polyfit, polyval, linspace, logspace,
                   ones, column_stack, argsort, sort, exp, sqrt, log, ceil)
from numpy.linalg import lstsq

from .exponent_handler import Exponent_Set
from .objectives import Objective
from .cma_opt_2 import evaluate_initial
from .tempering import from_registry
from .cma_shell_opt import Shell_Optimization
from .common import L_LABELS


# ══════════════════════════════════════════════════════════════════════════════
# Parameter extrapolation — warm-start the next N's CMA from the trend of the
# converged optima. Fit y(N) = y_inf + A·r^N (geometric approach to an asymptote).
# ══════════════════════════════════════════════════════════════════════════════

def _geom_predict(ns, ys, n_new, k=4):
    # fit y(N) = y_inf + A·r^N through the k points NEAREST n_new (low end when
    # extrapolating down, high end when up, surrounding when interpolating) so the
    # local fit straddles the query. r is the only nonlinearity — grid-profile it
    # and solve (y_inf, A) closed-form per r, keeping the best. N shifted to n_min
    # for conditioning. Linear fallback below 3 points.
    ns = array(ns, dtype=float64)
    ys = array(ys, dtype=float64)
    if k is not None and len(ns) > k:
        idx    = sort(argsort(abs(ns - float(n_new)))[:k])
        ns, ys = ns[idx], ys[idx]
    if len(ns) < 3:
        return float(polyval(polyfit(ns, ys, 1), n_new))

    t     = ns - ns.min()
    t_new = float(n_new) - float(ns.min())
    best  = None
    for r in linspace(0.02, 0.99, 256):
        design   = column_stack([ones(len(t)), r ** t])
        coef, *_ = lstsq(design, ys, rcond=None)
        sse      = float(((ys - design @ coef) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, float(coef[0]), float(coef[1]), float(r))
    _, y_inf, A, r = best
    return float(y_inf + A * r ** t_new)


def _sr_predict(ns, amin, lnb, n_new, k=3):
    # Schmidt & Ruedenberg (J. Chem. Phys. 71, 3951, 1979): optimal even-tempered parameters follow
    # ln(lnβ) = b·ln N + b' and ln alpha_min = a·ln(β-1) + a'. Both are fitted through the k points
    # nearest n_new. Unlike _geom_predict's r^N term, neither law can blow up below the data (Cr p/d
    # optimistic start, 2026-11-25). k=3 scored best against the Li/B/P scan minima.
    ns   = array(ns,   dtype=float64)
    amin = array(amin, dtype=float64)
    lnb  = array(lnb,  dtype=float64)
    idx  = sort(argsort(abs(ns - float(n_new)))[:k])
    ns, amin, lnb = ns[idx], amin[idx], lnb[idx]
    lnb_pred = float(exp(polyval(polyfit(log(ns), log(lnb), 1), log(float(n_new)))))
    x        = log(exp(lnb) - 1.0)
    if x.max() == x.min():
        amin_pred = float(amin.mean())
    else:
        amin_pred = float(polyval(polyfit(x, amin, 1), log(exp(lnb_pred) - 1.0)))
    return amin_pred, lnb_pred


def _extrapolate_start(opt_hist, n_new, n_fit_points=4, method="geom"):
    # predict [a0, a1] for n_new in (ln alpha_min, lnβ) space: the most diffuse exponent and the
    # log neighbour ratio lnβ = |a1|/(N-1), both N-stable, so the extra functions extend the tight
    # end. min(a0, a0+a1) handles the mirrored (a1 > 0) branch. N=1 optima are dropped (lnβ is
    # undefined for one function). Fewer than 3 usable points: hold the last alpha_min and ratio
    # — a 2-point line would turn a stalled CMA's artefact into a trend. Returns the a1 < 0 branch.
    # method "geom": _geom_predict per parameter (can blow up below the data); "sr": _sr_predict.
    if method not in ("geom", "sr"):
        raise ValueError(f"method={method!r}: use 'geom' or 'sr'")
    usable = [p for p in opt_hist if p[0] >= 2]
    if not usable:
        last = opt_hist[-1]
        return array([last[1], last[2]], dtype=float64)
    ns   = array([p[0]                        for p in usable], dtype=float64)
    amin = array([min(p[1], p[1] + p[2])      for p in usable], dtype=float64)
    lnb  = array([abs(p[2]) / (p[0] - 1.0)    for p in usable], dtype=float64)
    if len(usable) < 3:
        amin_pred = float(amin[-1])
        lnb_pred  = float(lnb[-1])
    elif method == "sr":
        amin_pred, lnb_pred = _sr_predict(ns, amin, lnb, n_new)
    else:
        amin_pred = _geom_predict(ns, amin, n_new, k=n_fit_points)
        lnb_pred  = _geom_predict(ns, lnb,  n_new, k=n_fit_points)
    a1 = -lnb_pred * (n_new - 1.0)
    return array([amin_pred - a1, a1], dtype=float64)


# ══════════════════════════════════════════════════════════════════════════════
# One CMA-ES run at fixed N (warm-started). Scratch dirs are removed after.
# ══════════════════════════════════════════════════════════════════════════════

def _cma_one_n(shell, codec, n, base, start_params, objective, work_dir, sigma,
               generation_size, max_generations, threads, contract_frozen_shells,
               use_stopping, seed):
    init_dir = work_dir / f"s{shell}_N{n:02d}_init"
    cma_dir  = work_dir / f"cma_s{shell}_N{n:02d}"

    work = base.copy(no_energy=True)
    work.apply_params(shell, codec, start_params, n=n)
    if not contract_frozen_shells:
        work.uncontract_all()

    init    = evaluate_initial(work, objective, init_dir, threads=threads,
                               subdir_name="init", contract_frozen_shells=contract_frozen_shells)
    e_start = float(init.energy)

    opt = Shell_Optimization(
        init, float(init.energy), objective,
        work_dir               = cma_dir,
        generation_size        = generation_size,
        sigma                  = sigma,
        max_generations        = max_generations,
        active_shell           = shell,
        overwrite              = True,
        logging                = False,
        contract_frozen_shells = contract_frozen_shells,
        use_tempering          = True,
        n_tempering_params     = codec.m,
        use_stopping           = use_stopping,
        seed                   = seed,
    )
    opt.start(threads=threads)
    opt.wait()

    crash = opt.exception   # None unless the CMA worker died; caller logs it

    state  = opt.get_state()
    e_best = float(state["best_energy"]) if state["best_energy"] is not None else e_start
    if state["best_exp"] is not None:
        best_params = array(codec.encode(state["best_exp"].exponents[shell]), dtype=float64)
    else:
        best_params = array(start_params, dtype=float64)
    gens = max(state["generation"] + 1, 0)

    shutil.rmtree(init_dir, ignore_errors=True)
    shutil.rmtree(cma_dir,  ignore_errors=True)
    return e_best, best_params, gens, e_start, crash


# ══════════════════════════════════════════════════════════════════════════════
# CBS energy extrapolation: fit E(N) = E_inf + A·exp(-b·sqrt(N)), predict the
# target N*, and verify. Pure functions on (N, E) data — no CMA, no objective.
# ══════════════════════════════════════════════════════════════════════════════

def _cbs_fit(ns, es, noise_floor=None):
    # fit E(N) = E_inf + A·exp(-b·sqrt(N)). b is the only nonlinearity: grid-profile
    # it and solve (E_inf, A) closed-form per b, keep the best. Returns (E_inf,A,b,r2).
    # noise_floor (Eh) given: each miss is divided by (E - E_min + noise_floor), so points further than
    # the floor from converged count by relative miss and closer ones by absolute miss. Plain least
    # squares (None) lets far-off low-N points swamp the rest (on the Li/B/P/Cr sweeps: misses up to
    # 413% in the mEh region, E_inf up to 68 mEh off). The floor sets the energy scale the curve must
    # get right: target passes each shell's tolerance (at chemical accuracy: N as plain in 126/129
    # shells, without the blowups); a 1 uEh floor gives the best E_inf but fits the mEh region poorly.
    ns = array(ns, dtype=float64)
    es = array(es, dtype=float64)
    if len(ns) < 3:
        raise ValueError(f"_cbs_fit needs >= 3 points, got {len(ns)}")
    if noise_floor is not None and noise_floor <= 0.0:
        raise ValueError(f"_cbs_fit noise_floor must be > 0, got {noise_floor}")

    root = sqrt(ns)
    w    = ones(len(ns)) if noise_floor is None else 1.0 / (es - es.min() + noise_floor)
    best = None
    for b in logspace(-1.0, 1.3, 400):        # b in ~[0.1, 20]
        design   = column_stack([ones(len(ns)), exp(-b * root)])
        coef, *_ = lstsq(design * w[:, None], es * w, rcond=None)
        cost     = float((((es - design @ coef) * w) ** 2).sum())
        if best is None or cost < best[0]:
            best = (cost, float(coef[0]), float(coef[1]), float(b))
    _, e_inf, A, b = best
    sse    = float(((es - e_inf - A * exp(-b * root)) ** 2).sum())
    ss_tot = float(((es - es.mean()) ** 2).sum())
    r2     = 1.0 - sse / ss_tot if ss_tot > 0.0 else 0.0
    return e_inf, A, b, r2


def _cbs_predict(e_inf, A, b, n):
    return float(e_inf + A * exp(-b * sqrt(float(n))))


def _cbs_target_n(A, b, tol):
    # smallest N whose modeled remaining error A·exp(-b·sqrt(N)) < tol.
    # sqrt(N) > ln(A/tol)/b  ->  N = ceil((ln(A/tol)/b)^2). None if unreachable.
    if not (A > 0.0 and b > 0.0 and tol > 0.0 and A > tol):
        return None
    return int(ceil((log(A / tol) / b) ** 2))


def _cbs_uncertainty(ns, es, min_points=3):
    # refit over tail windows (drop the lowest-N point progressively, keep the
    # asymptotic end); the spread of E_inf across windows is the error bar.
    ns = list(ns)
    es = list(es)
    e_infs = []
    for start in range(0, len(ns) - min_points + 1):
        e_inf, _, _, _ = _cbs_fit(ns[start:], es[start:])
        e_infs.append(e_inf)
    lo, hi = min(e_infs), max(e_infs)
    return lo, hi, hi - lo, e_infs


def cbs_estimate(ns, es, tol, min_points=3):
    # full CBS estimate: fit -> E_inf/A/b, tail-window error bar, and N* for tol.
    e_inf, A, b, r2        = _cbs_fit(ns, es)
    lo, hi, spread, e_infs = _cbs_uncertainty(ns, es, min_points=min_points)
    n_star                 = _cbs_target_n(A, b, tol)
    return {
        "e_inf": e_inf, "A": A, "b": b, "r2": r2,
        "e_inf_lo": lo, "e_inf_hi": hi, "e_inf_spread": spread, "e_inf_window": e_infs,
        "n_star": n_star, "tol": tol,
    }


def _tail_estimate(tail_ns, tail_es):
    # fit E_inf + A·exp(-b·sqrt(N)) to the consecutive tail points, and read off the
    # remaining gap = E(deepest) - E_inf: the modeled distance still to go to CBS.
    e_inf, A, b, r2 = _cbs_fit(tail_ns, tail_es)
    gap = float(tail_es[-1] - e_inf)
    return e_inf, A, b, gap, r2


# ══════════════════════════════════════════════════════════════════════════════
# Component 1: per-shell converge-to-CBS engine.
#   1. sweep N_start .. +initial_steps (geom-warm-started CMA); if the increments
#      aren't shrinking yet (ratio >= ratio_floor) keep adding unit-N points until
#      they do, or stop the shell if they never do within max_sweep_extend.
#   2. fit E(N) -> N* (aimed at tol/2 for margin); jump there to reach the
#      asymptotic exp(-b*sqrt N) tail (N* beyond n_star_cap => stop, never leap).
#   3. step up in sqrt(N) building a consecutive tail; accept when the tail fit's
#      remaining gap (E_deepest - E_inf) < tol.  An optional cheap early-stop can
#      end any step early via a worst-case decay bound.
# The jump is a probe to reach the tail; the extrapolation is made from tail points
# only, so the (possibly off-asymptote) early sweep points never bias E_inf.
# Writes a live CSV (every point, crash-safe) and a final compiled CSV (sorted per
# shell, plus a per-shell CBS summary line for Component 2).
# ══════════════════════════════════════════════════════════════════════════════

def run_cbs(
    base:             Exponent_Set,
    objective:        Objective,
    work_dir:         Path,
    shells:           list,
    *,
    csv_dir:                Path | None = None,   # defaults to work_dir; override to redirect
    m:                      int        = 2,
    initial_steps:          int        = 2,   # sweep N .. N+this (>=2 -> >=3 fit points)
    ratio_floor:            float      = 0.9, # extend the sweep while |Δ_last/Δ_prev| >= this
    max_sweep_extend:       int        = 6,   # max extra unit-N steps before giving up on a flat shell
    tol:                    float      = 1e-5,
    sqrt_step:              float      = 0.5,  # tail step size in sqrt(N)
    max_tail_steps:         int        = 8,    # cap on tail points after the jump
    n_star_cap:             int | None = None,
    early_stop:             bool       = False,  # cheap worst-case early stop after a step
    bad_ratio:              float      = 0.9,    # pessimistic per-unit-sqrt(N) decay ratio
    generator:              str        = "polynomial",
    sigma:                  float      = 0.01,
    generation_size:        int        = 6,
    max_generations:        int        = 100,
    total_threads:          int        = 1,
    threads_per_shell:      int        = 1,
    contract_frozen_shells: bool       = True,
    use_stopping:           bool       = True,
    n_fit_points:           int        = 4,
    seed:                   int | None = None,
) -> None:
    for s in shells:
        if s >= len(L_LABELS):
            raise ValueError(f"Shell index {s} exceeds MOLCAS max ({len(L_LABELS) - 1})")
    if initial_steps < 2:
        raise ValueError("initial_steps must be >= 2 (the CBS fit needs >= 3 points)")

    # `base` arrives ready: contraction (if any) already baked in, dirs already
    # created — staging/bootstrapping is the caller's job (see cbs_sweep_old.py).
    csv_dir = csv_dir if csv_dir is not None else work_dir   # CSVs default to the work dir
    n_slots = max(1, total_threads // threads_per_shell)
    _sem    = Semaphore(n_slots)
    _lock   = Lock()   # protects the live writer and the results dict
    t_start = time.time()

    # ── live CSV: flushed per point, crash-safe, sweep order ──
    live_path = csv_dir / "cbs_live.csv"
    live_f    = open(live_path, "w", newline="")
    live_w    = csv.writer(live_f)
    live_w.writerow(["kind", "shell", "l", "N", "E_final", "E_start", "gens", "src", "a0", "a1"])
    live_f.flush()

    def _write_live(kind, shell, lbl, pt):
        with _lock:
            live_w.writerow([kind, shell, lbl, pt["N"], f'{pt["E"]:.10f}', f'{pt["E_start"]:.10f}',
                             pt["gens"], pt["src"], f'{pt["a0"]:.10e}', f'{pt["a1"]:.10e}'])
            live_f.flush()

    # ── run log: mirror the sweep/jump progress to a file in csv_dir ──
    log_path = csv_dir / "cbs.log"
    log_f    = open(log_path, "w")

    def _log(msg):
        with _lock:
            print(msg, flush=True)
            log_f.write(msg + "\n")
            log_f.flush()

    results = {}

    def _converge_shell(shell):
        n0  = len(base.exponents[shell])
        lbl = L_LABELS[shell]
        opt_hist = []   # (N, a0, a1) of converged optima, for the extrapolator
        points   = []   # dicts {N, E, a0, a1, gens, E_start, src}
        _log(f"=== shell {shell} ({lbl}): N_start={n0}, {initial_steps + 1} sweeps, tol={tol:.1e} ===")

        def _do_point(n, kind):
            codec = from_registry(generator, m=m, n=n)
            if len(opt_hist) >= 2:
                center, src = _extrapolate_start(opt_hist, n, n_fit_points), "geom"
            elif opt_hist:
                center, src = array([opt_hist[-1][1], opt_hist[-1][2]], dtype=float64), "prev"
            else:
                center, src = array(codec.encode(base.exponents[shell]), dtype=float64), "encode"
            with _sem:
                e_best, best, gens, e_start, crash = _cma_one_n(
                    shell, codec, n, base, center, objective, work_dir / kind, sigma,
                    generation_size, max_generations, threads_per_shell,
                    contract_frozen_shells, use_stopping, seed,
                )
            if crash is not None:
                _log(f"  [WARNING] shell {shell} N={n}: CMA crashed ({crash!r}); recording the initial energy.")
            pt = {"N": n, "E": e_best, "a0": float(best[0]), "a1": float(best[1]),
                  "gens": gens, "E_start": e_start, "src": src}
            opt_hist.append((n, pt["a0"], pt["a1"]))
            points.append(pt)
            _write_live(kind, shell, lbl, pt)
            return pt

        def _early_stop_rem(prev, cur):
            # worst-case remaining distance to the limit from `cur`, given the
            # consecutive step prev->cur and a pessimistic per-unit-sqrt(N) ratio:
            # remaining <= Δ·ρ/(1-ρ),  ρ = bad_ratio ** Δ(sqrt N).  None if not usable.
            du = sqrt(cur["N"]) - sqrt(prev["N"])
            d  = abs(cur["E"] - prev["E"])
            if du <= 0.0:
                return None
            rho = bad_ratio ** du
            if rho >= 1.0:
                return None
            return d * rho / (1.0 - rho)

        converged = False
        n_final   = None
        e_inf_out = None

        # ── Phase A: sweep N .. N+initial_steps ──
        sweeps = initial_steps + 1
        for i in range(sweeps):
            n  = n0 + i
            pt = _do_point(n, "sweep")
            _log(f"  [Sweep {i + 1}/{sweeps}] shell {shell} ({lbl}) N={n:3d} [{pt['src']:>6}]: "
                 f"E={pt['E']:.10f} ({pt['gens']} gens)")
            if early_stop and i >= 1:
                rem = _early_stop_rem(points[-2], pt)
                if rem is not None and rem < tol:
                    converged, n_final, e_inf_out = True, n, pt["E"] - rem
                    _log(f"  [Early] shell {shell} ({lbl}) N={n}: worst-case remaining {rem:.2e} < tol -> converged")
                    break

        # ── Phase A.5: extend the sweep while the increments aren't shrinking.
        #    ratio = |Δ_last / Δ_prev|; >= ratio_floor means "not decaying yet", so the
        #    exp(-b√N) fit can't be trusted (a tiny/high-L shell in a near-linear regime,
        #    e.g. g). Walk up one N at a time until it decays, drops below tol, or the
        #    budget runs out — then refuse to extrapolate and stop (best-effort deepest). ──
        stopped = False
        if not converged:
            extended = 0
            while extended < max_sweep_extend:
                es = [p["E"] for p in points]
                d_prev, d_last = es[-2] - es[-3], es[-1] - es[-2]
                ratio = abs(d_last / d_prev) if abs(d_prev) > 1e-15 else float("inf")
                if ratio < ratio_floor or abs(d_last) <= tol:
                    break                                    # decaying / already below tol
                n_next = points[-1]["N"] + 1
                pt = _do_point(n_next, "sweep")
                extended += 1
                _log(f"  [Extend {extended}] shell {shell} ({lbl}) N={n_next:3d} [{pt['src']:>6}]: "
                     f"E={pt['E']:.10f} (ratio {ratio:.2f} >= {ratio_floor}) ({pt['gens']} gens)")

            es = [p["E"] for p in points]                    # re-check after extending
            d_prev, d_last = es[-2] - es[-3], es[-1] - es[-2]
            ratio = abs(d_last / d_prev) if abs(d_prev) > 1e-15 else float("inf")
            if ratio >= ratio_floor and abs(d_last) > tol:
                stopped, n_final, e_inf_out = True, points[-1]["N"], min(es)
                _log(f"  [Stop ] shell {shell} ({lbl}): increments not shrinking (ratio={ratio:.2f}) "
                     f"after {extended} extra step(s); flat/underdetermined -> NOT converged, "
                     f"reporting deepest E={e_inf_out:.10f}")

        # ── Phase B: fit sweep -> N* (aim tol/2 for margin), pick the tail anchor.
        #    We never step below the deepest swept point, so if the fit already puts
        #    N* within the swept range (or off the chart), we don't trust that fit —
        #    we anchor at the deepest point and still CONFIRM upward in the tail.
        #    An N* beyond the cap is refused (stop), never leapt to. ──
        anchor = None
        if not converged and not stopped:
            ns = [p["N"] for p in points]
            es = [p["E"] for p in points]
            _, A0, b0, _ = _cbs_fit(ns, es)
            n_star = _cbs_target_n(A0, b0, tol / 2.0)

            if n_star is None or n_star <= max(ns):
                anchor = points[-1]                          # deepest swept point; no jump
                _log(f"  [InTail] shell {shell} ({lbl}): sweep fit puts "
                     f"N*={'inf' if n_star is None else n_star} within range; confirming from N={anchor['N']}")
            elif n_star_cap is not None and n_star > n_star_cap:
                stopped, n_final, e_inf_out = True, max(ns), min(es)
                _log(f"  [Stop ] shell {shell} ({lbl}): predicted N*={n_star} exceeds cap {n_star_cap}; "
                     f"NOT converged, reporting deepest E={e_inf_out:.10f}")
            else:
                anchor = _do_point(n_star, "jump")
                _log(f"  [Jump ] shell {shell} ({lbl}) N*={n_star:3d} [{anchor['src']:>6}]: "
                     f"E={anchor['E']:.10f} ({anchor['gens']} gens)")

        # ── Phase C: step up in sqrt(N) from the anchor, building the tail ──
        if anchor is not None:
            tail = [anchor]
            u0   = sqrt(float(anchor["N"]))
            for k in range(1, max_tail_steps + 1):
                n_next = max(int(round((u0 + k * sqrt_step) ** 2)), tail[-1]["N"] + 1)
                pt     = _do_point(n_next, "tail")
                _log(f"  [Tail {k}] shell {shell} ({lbl}) N={n_next:3d} [{pt['src']:>6}]: "
                     f"E={pt['E']:.10f} ({pt['gens']} gens)")

                if early_stop:                           # cheap worst-case check on this step
                    rem = _early_stop_rem(tail[-1], pt)
                    if rem is not None and rem < tol:
                        converged, n_final, e_inf_out = True, n_next, pt["E"] - rem
                        _log(f"  [Early] shell {shell} ({lbl}) N={n_next}: worst-case remaining {rem:.2e} < tol -> converged")
                        break

                tail.append(pt)
                if len(tail) >= 3:                       # tail triplet -> exp(-b√N) fit + gap
                    tns = [p["N"] for p in tail]
                    tes = [p["E"] for p in tail]
                    ei, _, bi, gap, r2 = _tail_estimate(tns, tes)
                    ok = (bi > 0.0 and ei < min(tes) and 0.0 <= gap < tol)
                    _log(f"  [TailFit] shell {shell} ({lbl}) {len(tail)}pts: E_inf={ei:.10f} "
                         f"gap={gap:.2e} b={bi:.3f} r2={r2:.4f}" + ("  -> accept" if ok else ""))
                    if ok:
                        converged, n_final, e_inf_out = True, tns[-1], ei
                        break

        # ── finalize: if we never accepted, report a best-effort E_inf ──
        if e_inf_out is None:
            ns = [p["N"] for p in points]
            es = [p["E"] for p in points]
            e_inf_out = _cbs_fit(ns, es)[0] if len(ns) >= 3 else min(es)
            if n_final is None:
                n_final = max(ns)

        with _lock:
            results[shell] = {
                "lbl": lbl,
                "points": sorted(points, key=lambda p: p["N"]),
                "converged": converged, "n_final": n_final, "e_inf": e_inf_out,
            }

    threads = [Thread(target=_converge_shell, args=(s,), daemon=True) for s in shells]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    live_f.close()

    # ── final compiled CSV: per shell in order, N-sorted points + a CBS summary
    #    line (E_inf/A/b/spread/N*) that Component 2 consumes ──
    final_path = csv_dir / "cbs_results.csv"
    with open(final_path, "w", newline="") as f:
        w       = csv.writer(f)
        elapsed = time.time() - t_start
        w.writerow([f"# CBS Component-1  total_time={elapsed:.1f}s  generator={generator}  M={m}  "
                    f"tol={tol:.1e}  initial_steps={initial_steps}  sqrt_step={sqrt_step}  "
                    f"early_stop={early_stop}  use_stopping={use_stopping}"])
        w.writerow(["kind", "shell", "l", "N", "E_final", "E_start", "gens", "src",
                    "cbs_E_inf", "cbs_converged", "cbs_N_star"])
        for s in shells:
            if s not in results:
                continue
            r = results[s]
            for p in r["points"]:
                w.writerow(["pt", s, r["lbl"], p["N"], f'{p["E"]:.10f}', f'{p["E_start"]:.10f}',
                            p["gens"], p["src"], "", "", ""])
            w.writerow(["cbs", s, r["lbl"], r["n_final"], "", "", "", "",
                        f'{r["e_inf"]:.10f}', int(bool(r["converged"])), r["n_final"]])

    # ── summary (to console + log) ──
    _log(f"\nCSV (live)  : {live_path}")
    _log(f"CSV (final) : {final_path}")
    _log(f"LOG         : {log_path}")
    for s in shells:
        if s in results:
            r = results[s]
            _log(f"  shell {s} ({r['lbl']}): {'CONVERGED' if r['converged'] else 'NOT converged'}  "
                 f"N*={r['n_final']}  E_inf={r['e_inf']:.10f}")
    _log("Component 1 done.")
    log_f.close()

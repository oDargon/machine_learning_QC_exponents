import csv
from pathlib import Path
from dataclasses import dataclass, field

from numpy import array, float64, isfinite, log

from ..common import L_LABELS, CHEMICAL_ACCURACY
from ..exponent_handler import Exponent_Set
from ..tempering import from_registry
from ..cma_shell_opt import shell_overlap_min_eig
from ..cbs_engine import _cbs_fit, _cbs_target_n, _cbs_predict, _extrapolate_start


@dataclass
class Target_Config:
    results: Path              # cma_minima CSV (ordered or unordered/partial — rows re-sorted by N per shell)

    # one energy tolerance (Hartree) PER SHELL — how close to that shell's CBS limit it
    # must get. Shells present in the data but not listed here use default_tolerance.
    shell_tolerances: dict = field(default_factory=lambda: {
        0: CHEMICAL_ACCURACY,   # s
        1: CHEMICAL_ACCURACY,   # p
        2: CHEMICAL_ACCURACY,   # d
        3: CHEMICAL_ACCURACY,   # f
        4: CHEMICAL_ACCURACY,   # g
    })
    default_tolerance: float = CHEMICAL_ACCURACY
    cbs_min_points:    int   = 3        # smallest tail window used when gauging the E_inf band
    # floor (Eh) that weights the CBS fit (see cbs_engine._cbs_fit). None: each shell's own tolerance, so the
    # curve is judged on the scale N is chosen at (a 1 uEh floor fits the mEh region poorly and picked
    # one function too few in 11/129 shells at chemical accuracy). A number overrides it for every shell
    noise_floor: float | None = None

    # also report an OPTIMISTIC basis size: relax every shell's tolerance by this factor
    # (e.g. 1e-4 -> 1.5e-4) and report the (smaller) N it implies.
    optimistic:        bool  = True
    optimistic_factor: float = 1.5

    # generate starting .expo files (extrapolated exponents at each shell's minimal N) for
    # the downstream thorough optimizer — always the standard one, plus the optimistic one
    # if optimistic above is on. The atom / generator / M are read from the CSV #META header.
    generate_expo: bool = True
    n_fit_points:  int  = 4       # optima nearest the target N used for the param extrapolation
    # exponents at an unsampled N: "geom" (can blow up below the sampled range) or "sr" (Schmidt–Ruedenberg)
    start_extrapolation: str = "sr"

    # warn ([UNPHYSICAL] in the log) when a start shell leaves what the sweep explored by more than
    # start_check_margin exponent spacings (the shell's mean swept ln beta), or is linearly dependent
    start_check_margin: float = 2.5
    lin_dep_tol:        float = 1e-8


def check_start_shell(l, exps, pts, margin, lin_dep_tol):
    # the sweep's optima define where this shell's functions live; the unit is one exponent spacing,
    # roughly one function added or removed at an end. The tight end may grow by one spacing per
    # function beyond the largest swept N. The diffuse end barely moves with N, but a lone function
    # (N <= 2) has no diffuse end to speak of, so that check is skipped there.
    problems = []
    for x in exps:
        if not (isfinite(x) and x > 0):
            return [f"non-finite or non-positive exponent {x}"]
    N = len(exps)
    if N >= 2:
        eig = shell_overlap_min_eig(list(exps), l)
        if eig < lin_dep_tol:
            problems.append(f"linearly dependent (overlap min eigenvalue {eig:.1e} < {lin_dep_tol:g})")

    amin = [min(p[2], p[2] + p[3]) for p in pts]
    amax = [max(p[2], p[2] + p[3]) for p in pts]
    lnb  = [abs(p[3]) / (p[0] - 1) for p in pts if p[0] >= 2]
    if not lnb:
        return problems
    unit  = sum(lnb) / len(lnb)
    x_min = float(log(min(exps)))
    x_max = float(log(max(exps)))
    extra = max(0, N - max(p[0] for p in pts))

    tight = (x_max - max(amax)) / unit
    if tight > margin + extra:
        problems.append(f"tightest exponent {tight:.1f} spacings beyond the sweep's tightest "
                        f"(allowed {margin:g} + {extra} for N above the swept range)")
    diffuse = (min(amin) - x_min) / unit
    if diffuse > margin:
        problems.append(f"most diffuse exponent {diffuse:.1f} spacings beyond the sweep's most diffuse (allowed {margin:g})")
    if N > 2:
        off = max(0.0, x_min - max(amin), min(amin) - x_min) / unit
        if off > margin:
            problems.append(f"diffuse end {off:.1f} spacings away from the sweep's diffuse ends "
                            f"(ln alpha_min {x_min:.2f} vs {min(amin):.2f}..{max(amin):.2f}; allowed {margin:g})")
    return problems


def read_results(path):
    """Group (N, E_cma) by shell, and parse the #META provenance line the sweep
    writes (atom / generator / M / ...). Rows are re-sorted by N per shell, so
    ordered and unordered (partial) files both work. Returns (shells, meta)."""
    shells = {}
    meta   = {}
    with open(path) as f:
        for r in csv.reader(f):
            if not r:
                continue
            c0 = r[0].strip()
            if c0.startswith("#META"):                       # key=value provenance tokens
                for tok in c0.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        meta[k] = v
                continue
            if not c0.lstrip("-").isdigit():
                continue                                     # header / blank / other comment
            s = int(r[0]); n = int(r[2]); e = float(r[3]); a0 = float(r[4]); a1 = float(r[5])
            entry = shells.setdefault(s, {"l": r[1], "pts": [], "failed": []})
            if e >= 1e6:                                     # failure sentinel: no energy, keep it out of the fit
                entry["failed"].append(n)
                continue
            entry["pts"].append((n, e, a0, a1))
    for s in shells:
        shells[s]["pts"].sort()
        shells[s]["failed"].sort()
    return shells, meta


def minimal_n(pts, e_inf, A, b, dE):
    """Smallest N with E(N) - E_inf <= dE, read off the fitted curve so it interpolates
    between strided sample points. If that N happens to be one we actually evaluated,
    report its measured energy (known for certain); otherwise take it from the fit.
    Source label:
       data-verified     - N is a sampled point (exact measured energy)
       interpolated       - N is between sampled points (inside the range)
       extrapolated down  - N is below the smallest sampled (loose dE)
       extrapolated up    - N is above the largest sampled  (tight dE)
    Returns (n, source, e_at)."""
    sampled = {p[0]: p[1] for p in pts}
    ns      = sorted(sampled)
    n_fit   = _cbs_target_n(A, b, dE)
    if n_fit is None:
        if A > 0.0 and b > 0.0 and A <= dE:
            n_fit = 1                          # tolerance looser than the whole curve
        else:
            return None, "unreachable (bad fit)", None

    if n_fit in sampled:
        return n_fit, "data-verified", sampled[n_fit]           # we evaluated it -> exact
    if   n_fit < ns[0]:  src = "extrapolated down"
    elif n_fit > ns[-1]: src = "extrapolated up"
    else:                src = "interpolated"
    return n_fit, src, _cbs_predict(e_inf, A, b, n_fit)


def run_target(cfg: Target_Config) -> Path | None:
    RESULTS_CSV = Path(cfg.results).resolve()

    shells, meta = read_results(RESULTS_CSV)
    if "atom" not in meta or "M" not in meta:
        raise SystemExit(f"{RESULTS_CSV} has no #META header (atom/M). Regenerate it with the current sweep script.")
    ATOM      = meta["atom"]
    M_PARAMS  = int(meta["M"])
    GENERATOR = meta.get("generator", "polynomial")
    if M_PARAMS != 2:
        raise SystemExit(f"{RESULTS_CSV} has M={M_PARAMS}; target supports only M=2 (the sweep CSV stores a0, a1 only)")
    if cfg.noise_floor is not None and cfg.noise_floor <= 0.0:
        raise SystemExit(f"noise_floor must be > 0, got {cfg.noise_floor}")

    lines = []
    def out(s=""):
        lines.append(s)
        print(s)

    out("=" * 72)
    out("CBS minimal-N report")
    out(f"source: {RESULTS_CSV}")
    out(f"meta:   atom={ATOM}  generator={GENERATOR}  M={M_PARAMS}")
    if cfg.noise_floor is None:
        out("fit:    weighted, floor = each shell's tolerance")
    else:
        out(f"fit:    weighted, floor = {cfg.noise_floor:.1e} Eh (set by hand)")
    if cfg.optimistic:
        out(f"optimistic column: tolerance relaxed x{cfg.optimistic_factor}")
    out("=" * 72)

    total_n         = 0   # sum of N (radial functions)
    total_n_opt     = 0
    total_funcs     = 0   # sum of N*(2l+1) (basis functions, counting the 2l+1 orientations)
    total_funcs_opt = 0
    specs           = []  # (label, N) per shell -> the sNpN... spec string
    specs_opt       = []
    target_ns       = {}  # shell -> minimal N (standard), for the .expo
    target_ns_opt   = {}  # shell -> minimal N (optimistic)
    incomplete      = False

    for s in sorted(shells):
        lbl = shells[s]["l"] or (L_LABELS[s] if s < len(L_LABELS) else str(s))
        pts = shells[s]["pts"]
        ns  = [p[0] for p in pts]
        es  = [p[1] for p in pts]
        dE  = cfg.shell_tolerances.get(s, cfg.default_tolerance)

        out("")
        if shells[s]["failed"]:
            out(f"shell {s} ({lbl}): dropped failed point(s) N={shells[s]['failed']} (1e6 sentinel)")
        if len(ns) < cfg.cbs_min_points:
            out(f"shell {s} ({lbl}): only {len(ns)} point(s) — need >= {cfg.cbs_min_points} to fit, skipping")
            incomplete = True
            continue

        floor   = dE if cfg.noise_floor is None else cfg.noise_floor
        e_inf, A, b, r2 = _cbs_fit(ns, es, floor)
        e_infs  = [_cbs_fit(ns[start:], es[start:], floor)[0] for start in range(0, len(ns) - cfg.cbs_min_points + 1)]
        band_lo = (min(e_infs) - e_inf) * 1e6   # how far below the estimate the tail windows reach
        band_hi = (max(e_infs) - e_inf) * 1e6   # ...and above

        out(f"shell {s} ({lbl}):  E_inf = {e_inf:.8f} Eh   [tail-window band {band_lo:+.1f}..{band_hi:+.1f} uEh]"
            f"   b = {b:.3f}   r2 = {r2:.5f}")
        out(f"   sampled N: {ns[0]}..{ns[-1]} ({len(ns)} pts)   target: within {dE:.1e} Eh of the limit")
        for i in range(len(ns) - 1):
            if es[i + 1] - es[i] > floor:
                out(f"   [WARNING] energy rises by {(es[i + 1] - es[i]) * 1e6:.2f} uEh from N={ns[i]} to N={ns[i + 1]} "
                    f"(more than the fit floor): suspect sweep point, the fit can't follow it")
        if e_inf - min(es) > floor:
            out(f"   [WARNING] E_inf lies {(e_inf - min(es)) * 1e6:.2f} uEh above the lowest measured energy "
                f"(N={ns[es.index(min(es))]}, more than the fit floor): the fit is not trustworthy for this shell")

        n_needed, source, e_at = minimal_n(pts, e_inf, A, b, dE)
        if n_needed is None:
            out(f"   --> tolerance not reachable from this fit (A <= dE or b <= 0)")
            incomplete = True
            continue

        total_n     += n_needed
        total_funcs += n_needed * (2 * s + 1)
        specs.append((lbl, n_needed))
        target_ns[s] = n_needed
        out(f"   --> minimal N = {n_needed}   [{source}]   (remaining error {(e_at - e_inf) * 1e6:+.1f} uEh)")

        # marginal value of +/- one function, from the fitted curve
        if n_needed - 1 >= 1:
            drop = (_cbs_predict(e_inf, A, b, n_needed - 1) - _cbs_predict(e_inf, A, b, n_needed)) * 1e6
            out(f"       drop  to N={n_needed - 1}:  energy {drop:+.1f} uEh  (higher / worse)")
        raise_ = (_cbs_predict(e_inf, A, b, n_needed) - _cbs_predict(e_inf, A, b, n_needed + 1)) * 1e6
        out(f"       raise to N={n_needed + 1}:  energy {-raise_:+.1f} uEh  (lower / better)")

        if cfg.optimistic:
            n_opt, src_opt, _ = minimal_n(pts, e_inf, A, b, dE * cfg.optimistic_factor)
            if n_opt is not None:
                total_n_opt     += n_opt
                total_funcs_opt += n_opt * (2 * s + 1)
                specs_opt.append((lbl, n_opt))
                target_ns_opt[s] = n_opt
                out(f"   --> optimistic N = {n_opt}   [{src_opt}, tol {dE * cfg.optimistic_factor:.1e}]")
            else:
                out(f"   --> optimistic N: not reachable")
                incomplete = True

    out("")
    out("=" * 72)
    tag  = "  (INCOMPLETE — some shells unresolved)" if incomplete else ""
    spec = "".join(f"{lbl}{n}" for lbl, n in specs)
    out(f"TARGET      {spec}{tag}")
    out(f"            radial (sum N) = {total_n}    basis functions (sum N*(2l+1)) = {total_funcs}")
    if cfg.optimistic:
        spec_opt = "".join(f"{lbl}{n}" for lbl, n in specs_opt)
        out(f"OPT x{cfg.optimistic_factor}    {spec_opt}{tag}")
        out(f"            radial (sum N) = {total_n_opt}    basis functions (sum N*(2l+1)) = {total_funcs_opt}")
    out("=" * 72)

    def write_expo(targets, filename):
        """Assemble a starting basis: each shell's exponents at its target N, taken from the
        measured params if that N was sampled, else extrapolated. Saved uncontracted."""
        present = sorted(targets)
        if not present or present != list(range(present[-1] + 1)):
            out(f"  [skip {filename}: shells {present} are not contiguous from 0]")
            return None
        exp_list = []
        for l in present:
            pts     = shells[l]["pts"]
            N       = targets[l]
            sampled = {p[0]: (p[2], p[3]) for p in pts}
            if N in sampled:
                params = array(sampled[N], dtype=float64)                     # exact optimized params
            else:
                params = _extrapolate_start([(p[0], p[2], p[3]) for p in pts], N, cfg.n_fit_points,
                                            method=cfg.start_extrapolation)
            exp_list.append(from_registry(GENERATOR, m=M_PARAMS, n=N).decode(params, N))
        es   = Exponent_Set(atom_name=ATOM, exponents=exp_list)
        path = es.save(RESULTS_CSV.parent, filename, overwrite=True)
        out(f"  saved {path}")
        n_flagged = 0
        for i in range(len(present)):
            l        = present[i]
            problems = check_start_shell(l, exp_list[i], shells[l]["pts"], cfg.start_check_margin, cfg.lin_dep_tol)
            for p in problems:
                out(f"    [UNPHYSICAL] {filename} shell {l} ({L_LABELS[l]}, N={len(exp_list[i])}): {p}")
            n_flagged += 1 if problems else 0
        if n_flagged:
            out(f"  [UNPHYSICAL] {filename}: {n_flagged} shell(s) flagged above; check this start before optimising")
        else:
            out(f"  start check: every shell of {filename} lies within what the sweep explored")
        return path

    start_expo     = None
    start_expo_opt = None
    if cfg.generate_expo:
        out("")
        out(f"starting .expo (extrapolated exponents at each shell's minimal N, method {cfg.start_extrapolation}):")
        start_expo = write_expo(target_ns, f"{ATOM}_cbs_start.expo")
        if cfg.optimistic:
            start_expo_opt = write_expo(target_ns_opt, f"{ATOM}_cbs_start_opt.expo")

    log_path = RESULTS_CSV.parent / "cbs_n_report.log"
    log_path.write_text("\n".join(lines) + "\n")
    print(f"\nsaved {log_path}")

    # hand back the optimistic basis when optimistic is on, else the standard one
    return start_expo_opt if cfg.optimistic else start_expo

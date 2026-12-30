from copy import deepcopy
from pathlib import Path
from threading import Thread, Lock, Event
from numpy import argsort, exp, log, sqrt, outer, float64, ndarray, array, array_equal, inf, nan
from numpy.linalg import eigvalsh
from numpy.random import default_rng, RandomState
from .exponent_handler import Exponent_Set
from .objectives import Objective
from .cma_logging import FixedCountLogger
from .shell_model import Shell_Model
from .tempering import from_registry, Tempering_Codec
import shutil
import time
import cma


LIN_DEP_ENERGY = 2e6   # recorded instead of running MOLCAS on a linearly dependent shell (1e6 = MOLCAS failure)
FAILED         = 1e5   # energies above this are failed or refused jobs
MANY_FAILED    = 1 / 3 # more failed jobs than this at the end of a run: it probably ended beside a failing region, not in a minimum
MAX_SHIFT      = 6.0   # an exponent may leave the range of its shell's start by a factor exp(MAX_SHIFT) = 400


def shell_overlap_min_eig(exponents, l: int) -> float:
    # smallest eigenvalue of the overlap matrix of the shell's normalized primitives. On one atom
    # different l are orthogonal, so the per-shell value is the whole basis' linear dependence
    a = array(exponents, dtype=float64)
    if len(a) < 2:
        return 1.0
    S = (2.0 * sqrt(outer(a, a)) / (a[:, None] + a[None, :])) ** (l + 1.5)
    return float(eigvalsh(S)[0])


def shell_refused(exponents, l: int, start, lin_dep_tol: float) -> bool:
    """True if a shell should not be sent to MOLCAS: linearly dependent, or with exponents far outside the range it started from.
    The energy hardly changes once a function is useless, so without a limit the search can drift there and never come back."""
    a = array(exponents, dtype=float64)
    s = array(start, dtype=float64)
    if not (a.min() > s.min() * exp(-MAX_SHIFT) and a.max() < s.max() * exp(MAX_SHIFT)):    # also true for nan
        return True
    return shell_overlap_min_eig(a, l) < lin_dep_tol


class _Randn:
    # cma by default samples from numpy's global generator and re-seeds it every time a CMA is
    # built, so CMAs in parallel threads reset and interleave each other's draws. A private legacy
    # RandomState gives each CMA exactly the numbers it would get running alone. A class, not a
    # lambda, so deepcopy (cyclic warm restart) copies the stream instead of sharing it.
    def __init__(self, seed: int | None):
        self._rs = RandomState(seed)

    def __call__(self, *shape):
        return self._rs.randn(*shape)


def _last5_converged(recent_best_energies: list, tol: float = 1e-6) -> bool:
    """Simple early-stop test: the last 5 generation-best energies all agree to
    within `tol`. Only fires once 5 have accumulated. Generations in which every
    job failed carry the same sentinel energy, so they must never count as agreement."""
    return (len(recent_best_energies) == 5 and max(recent_best_energies) < 1e6
            and (max(recent_best_energies) - min(recent_best_energies)) <= tol)


class _ScalarES:
    """Minimal stand-in exposing the CMA attributes FixedCountLogger reads, so the
    1-D scalar ES logs through the same path as the N-D one. `sigma` is the step
    size, `mean` the log-exponent centre, `sm.C` the unit 1x1 covariance (the
    scalar path carries no learned covariance)."""
    def __init__(self, center: float, sigma: float) -> None:
        self.sigma = sigma
        self.mean  = array([center])
        self.sm    = _ScalarSM()


class _ScalarSM:
    def __init__(self) -> None:
        self.C = array([[1.0]])


class Shell_Optimization:

    def __init__(
        self,
        start_exp: Exponent_Set,
        start_energy: float64,
        objective: Objective,
        work_dir: Path | str,
        generation_size: int = 30,
        sigma: float         = 0.01,
        max_generations: int = 50,
        active_shell: int    = 0,
        *,
        overwrite: bool               = False,
        cma_state: list | None        = None,
        logging: bool                 = False,
        use_stopping: bool            = False,
        stop_tol: float               = 1e-6,
        contract_frozen_shells: bool  = False,
        use_tempering: bool           = False,
        n_tempering_params: int       = 6,
        tempering_generator: str      = "polynomial",
        seed: int | None              = None,
        resume_state: dict | None     = None,
        lin_dep_tol: float            = 0.0,
        preselect: int                = 0,
        settled_tol: float            = 0.0,
    ) -> None:
        self._start_exp              = start_exp
        self._start_energy           = start_energy
        self._objective              = objective
        self._work_dir               = Path(work_dir)
        self._generation_size        = generation_size
        self._sigma                  = sigma
        self._max_generations        = max_generations
        self._active_shell           = active_shell
        self._overwrite              = overwrite
        self._cma_state              = cma_state
        self._logging                = logging
        self._use_stopping           = use_stopping
        self._stop_tol               = stop_tol
        self._contract_frozen_shells = contract_frozen_shells
        self._use_tempering          = use_tempering
        self._n_tempering_params     = n_tempering_params
        self._tempering_generator    = tempering_generator
        self._seed                   = seed
        self._resume_state           = resume_state
        self._lin_dep_tol            = lin_dep_tol
        self._preselect              = preselect
        self._settled_tol            = settled_tol

        self._lock        = Lock()
        self._stop_event  = Event()
        self._pause_event = Event()
        self._pause_event.set()
        self._eval_event  = Event()

        self._best_exp       = None
        self._best_energy    = None
        self._generation     = -1
        self._resting        = False  # waiting for the other shells, see settled_tol
        self._jobs           = 0      # jobs really run, refused candidates not counted
        self._jobs_snapshot  = 0      # the same after the last finished generation
        self._fail_shares    = []     # share of failed or refused candidates in each generation
        self._gains          = []     # what the model expected to be left (Eh) after each generation; None = too few points
        self._sigma_snapshot = None
        self._mean_snapshot  = None
        self._history        = []   # per-generation trajectory records (see history property)
        self._resume_snapshot = None

        self._pending_root_exp    = None
        self._pending_root_energy = None

        self._thread    = None
        self._exception = None

    @property
    def best_exp(self) -> Exponent_Set | None:
        with self._lock:
            return self._best_exp

    @property
    def best_energy(self) -> float64 | None:
        with self._lock:
            return self._best_energy

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def jobs_run(self) -> int:
        """Jobs of the finished generations."""
        with self._lock:
            return self._jobs_snapshot

    @property
    def is_resting(self) -> bool:
        """True while a settled shell waits for global_eval_done()."""
        with self._lock:
            return self._resting

    @property
    def recent_failures(self) -> float:
        """Share of failed or refused candidates in the last three generations."""
        with self._lock:
            last = self._fail_shares[-3:]
            return sum(last) / len(last) if last else 0.0

    def global_eval_done(self) -> None:
        """Wakes a resting shell. Whoever runs shells with settled_tol has to call this, or they rest forever."""
        self._eval_event.set()

    @property
    def sigma(self) -> float | None:
        with self._lock:
            return self._sigma_snapshot

    @property
    def mean(self) -> ndarray | None:
        with self._lock:
            return self._mean_snapshot

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set() and self.is_running

    @property
    def exception(self) -> Exception | None:
        """The exception that killed the worker thread, or None. Only ever set on
        a genuine crash — a clean stop() or normal completion leaves it None."""
        return self._exception

    @property
    def history(self) -> list:
        """Per-generation trajectory, one dict per generation:
        {gen, mean, sigma, cov, best_energy, best_energy_overall}. `mean` is the
        distribution centre (param space when tempering, else log-exponents), `cov`
        is the search covariance sigma**2 * C (None in the 1-D path)."""
        with self._lock:
            return list(self._history)

    def start(self, threads: int = 1) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Shell_Optimization is already running")
        self._thread = Thread(target=self._worker, args=(threads,), daemon=True)
        self._thread.start()

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    def stop(self, wait: bool = True) -> None:
        self._stop_event.set()
        self._pause_event.set()
        self._eval_event.set()
        if wait and self._thread is not None:
            self._thread.join()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def get_state(self) -> dict:
        with self._lock:
            mean = self._mean_snapshot.copy() if self._mean_snapshot is not None else None
            return {
                "generation":  self._generation,
                "best_energy": self._best_energy,
                "sigma":       self._sigma_snapshot,
                "mean":        mean,
                "best_exp":    self._best_exp,
            }

    def get_resume_state(self) -> dict | None:
        """Everything needed to continue this search where it left off, for a later
        Shell_Optimization constructed with resume_state=<this>. None until the first
        generation completes.

        The N-D path carries the whole CMAEvolutionStrategy. Reconstructing a fresh one
        and assigning mean/sigma/sm.C instead (what the legacy cma_state hook does) leaves
        the sampler's cached decomposition inconsistent with C, and `cma` raises
        "a sampler variance has become negative" a visit or two later. Carrying the object
        also keeps sigma, C, and both evolution paths (ps, pc) — sigma especially, since it
        took the entire visit to adapt and restarting at the configured sigma discards it."""
        with self._lock:
            snap = self._resume_snapshot
            if snap is None:
                return None
            if snap["kind"] == "nd":
                return {"kind": "nd", "dim": snap["dim"], "es": deepcopy(snap["es"])}
            return dict(snap)

    def _resume_es(self, dim: int):
        """The carried CMA to continue, or None to build a fresh one. A state from a
        different dimension (the shell's N changed between visits) is dropped, not reshaped."""
        state = self._resume_state
        if state.get("kind") != "nd":
            print(f"  [resume] shell {self._active_shell}: ignoring {state.get('kind')!r} state in the N-D path")
            return None
        if int(state["dim"]) != dim:
            print(f"  [resume] shell {self._active_shell}: dim {state['dim']} != {dim}, starting fresh")
            return None
        return state["es"]

    def _evaluate(self, exp_objects: list, batch_dir: Path, threads: int) -> list:
        # a linearly dependent (or runaway) active shell is not sent to MOLCAS: CASPT2 on it is noise that can
        # come out far too low (it is not an upper bound) and it can hang MOLCAS' Gram-Schmidt
        results = list(exp_objects)
        run_idx = []
        for i in range(len(exp_objects)):
            if shell_refused(exp_objects[i].exponents[self._active_shell], self._active_shell, self._start_exp.exponents[self._active_shell], self._lin_dep_tol):
                exp_objects[i].assign_results(energy=LIN_DEP_ENERGY)
            else:
                run_idx.append(i)
        if run_idx:
            ran = self._objective.evaluate_batch([exp_objects[i] for i in run_idx], work_dir=batch_dir, threads=threads)
            self._jobs += len(run_idx)
            for k in range(len(run_idx)):
                results[run_idx[k]] = ran[k]
        return results

    def update_root_exponent(self, new_exp: Exponent_Set, energy: float | None = None) -> None:
        """`energy`: the energy of new_exp in this shell's own objective, if known (only used by preselect)."""
        with self._lock:
            self._pending_root_exp    = new_exp
            self._pending_root_energy = energy

    @staticmethod
    def _choose(es, size: int, preselect: int, model: Shell_Model, points: list, energies: list, failed: list) -> list:
        """One generation: `size` of preselect * size draws, the lowest according to the model, and the model's minimum.
        While there are fewer points than coefficients half of the generation is taken as drawn."""
        if len(points) < model.dim + 3:
            return es.ask()
        draws = es.ask(preselect * size)
        model.fit(points, energies, es.stds)

        def near_failure(p) -> bool:
            # the nearest earlier job of this shell, in units of the present spread, was a failed one
            if not failed:
                return False
            d = lambda q: (((array(q) - p) / model.spread) ** 2).sum(axis=1).min()
            return d(failed) < d(points)

        value = model.value(draws)
        order = argsort([value[i] + (1e12 if near_failure(draws[i]) else 0.0) for i in range(len(draws))])
        n     = size - 1 if len(points) >= model.coefficients else size // 2
        taken = [int(i) for i in order[:n]]
        rest  = [i for i in range(len(draws)) if i not in taken]
        low   = model.minimum(3.0)
        for _ in range(4):
            if near_failure(low):
                low = 0.5 * (low + model.center)
        return [draws[i] for i in taken + rest[:size - 1 - n]] + [low]

    def _same_backdrop(self, a: Exponent_Set, b: Exponent_Set) -> bool:
        if len(a.exponents) != len(b.exponents):
            return False
        for l in range(len(a.exponents)):
            if l == self._active_shell:
                continue
            if not array_equal(a.exponents[l], b.exponents[l]):
                return False
            if self._contract_frozen_shells and not array_equal(a.contractions[l], b.contractions[l]):
                return False
        return True

    def _worker(self, threads: int) -> None:
        logger = None
        try:
            work_dir = self._work_dir.resolve()
            if work_dir.exists() and self._overwrite:
                shutil.rmtree(work_dir)
                work_dir.mkdir(parents=True)
            elif not work_dir.exists():
                work_dir.mkdir(parents=True)
            elif work_dir.exists() and not self._overwrite:
                raise FileExistsError(f"{work_dir} exists, set overwrite=True to replace it")

            best_dir = work_dir / "best_per_generation"
            best_dir.mkdir(exist_ok=True)

            n_shells = len(self._start_exp.exponents)
            if self._active_shell < 0:
                raise ValueError(f"Active shell cant be negative, active shell chosen: {self._active_shell}")
            elif self._active_shell > n_shells - 1:
                raise ValueError(f"Active shell out of bounds, active shell chosen {self._active_shell} out of max {n_shells - 1}")

            n_active = len(self._start_exp.exponents[self._active_shell])
            codec: Tempering_Codec | None = (
                from_registry(self._tempering_generator, m=self._n_tempering_params, n=n_active)
                if self._use_tempering else None
            )

            x0 = codec.encode(self._start_exp.exponents[self._active_shell]) if codec else log(self._start_exp.exponents[self._active_shell])

            if len(x0) == 1:
                # ── 1-D: (μ/μ_w, λ)-ES with CSA step-size control ─────────────────
                # cma.CMAEvolutionStrategy needs dim >= 2, so scalar shells use a plain
                # ES. Step size is controlled by CSA (cumulative step-size adaptation) —
                # the sigma rule from CMA-ES, which in 1-D reduces to path-length control
                # on a scalar (the covariance is a trivial 1): a long, correlated path of
                # steps grows sigma (crossing slopes), a short zig-zag path shrinks it
                # (converging in the basin). Constants are the standard CMA formulas of λ/μ.
                n_mu    = max(1, self._generation_size // 2)
                rng     = default_rng(self._seed)
                w       = array([log(n_mu + 0.5) - log(i + 1) for i in range(n_mu)])
                w       = w / w.sum()                                    # recombination weights
                mu_eff  = 1.0 / float((w ** 2).sum())
                c_sigma = (mu_eff + 2.0) / (1.0 + mu_eff + 5.0)          # path cumulation rate (n=1)
                d_sigma = 1.0 + 2.0 * max(0.0, ((mu_eff - 1.0) / 2.0) ** 0.5 - 1.0) + c_sigma
                chi1    = (2.0 / 3.141592653589793) ** 0.5              # E|N(0,1)|
                p_sigma = 0.0                                           # scalar evolution path
                best_x  = float(x0[0])

                mean_1d              = float(x0[0])
                sigma_1d             = max(1.0, float(self._sigma))
                if self._resume_state is not None:
                    if self._resume_state.get("kind") == "1d":
                        mean_1d  = float(self._resume_state["mean"])
                        sigma_1d = float(self._resume_state["sigma"])
                        p_sigma  = float(self._resume_state["p_sigma"])
                    else:
                        print(f"  [resume] shell {self._active_shell}: ignoring "
                              f"{self._resume_state.get('kind')!r} state in the 1-D path")
                best_energy_overall  = self._start_energy
                best_exp_overall     = self._start_exp.copy(no_energy=True)
                root_exp             = self._start_exp.copy(no_energy=True)
                recent_best_energies = []

                logger = FixedCountLogger(work_dir, n_shells, self._active_shell, self._start_exp, self._start_energy, print_to_stdout=self._logging, codec=codec)
                t0     = time.time()

                for gen in range(self._max_generations):
                    batch_dir = work_dir / f"batch_{gen}"

                    if self._stop_event.is_set():
                        break
                    self._pause_event.wait()
                    if self._stop_event.is_set():
                        break

                    with self._lock:
                        pending_root           = self._pending_root_exp
                        self._pending_root_exp = None
                    if pending_root is not None:
                        # a best scored on the old backdrop is not comparable to energies on the
                        # new one, so the next generation's best becomes the new baseline
                        if not self._same_backdrop(root_exp, pending_root):
                            best_energy_overall = inf
                        root_exp = pending_root.copy(no_energy=True)

                    z           = rng.standard_normal(self._generation_size)
                    offspring   = mean_1d + sigma_1d * z
                    exp_objects = []
                    for i in range(self._generation_size):
                        new_exp = root_exp.copy(no_energy=True)
                        if codec:
                            new_exp.apply_params(self._active_shell, codec, array([offspring[i]]), n=n_active)
                        else:
                            new_exp.set_shell_exponents(self._active_shell, exp(array([offspring[i]])))
                        if not self._contract_frozen_shells:
                            new_exp.uncontract_all()
                        exp_objects.append(new_exp)

                    results  = self._evaluate(exp_objects, batch_dir, threads)
                    energies = array([r.energy for r in results], dtype=float64)
                    order    = energies.argsort()
                    best_idx = int(order[0])
                    best_e   = energies[best_idx]

                    if best_e < FAILED:
                        # CSA: recombine the mu best steps (in z-space), accumulate the
                        # evolution path, then scale sigma by how the path length compares to a
                        # random walk's — long correlated path grows it, short zig-zag shrinks it.
                        z_w      = float((w * z[order[:n_mu]]).sum())
                        mean_1d  = mean_1d + sigma_1d * z_w
                        p_sigma  = (1.0 - c_sigma) * p_sigma + (c_sigma * (2.0 - c_sigma) * mu_eff) ** 0.5 * z_w
                        sigma_1d = max(1e-10, sigma_1d * float(exp((c_sigma / d_sigma) * (abs(p_sigma) / chi1 - 1.0))))
                    else:
                        # nothing to learn from: back to the best point with a smaller step
                        mean_1d, sigma_1d, p_sigma = best_x, max(0.5 * sigma_1d, 0.1), 0.0

                    if best_e < best_energy_overall and best_e < FAILED:
                        best_energy_overall = best_e
                        best_exp_overall    = results[best_idx].copy(no_energy=True)
                        best_x              = float(offspring[best_idx])

                    best_exp_gen = results[best_idx].copy(no_energy=True)
                    best_exp_gen.save(best_dir, f"gen_{gen:03d}")

                    recent_best_energies.append(float(best_e))
                    if len(recent_best_energies) > 5:
                        recent_best_energies.pop(0)

                    with self._lock:
                        self._best_exp       = best_exp_overall
                        self._best_energy    = best_energy_overall
                        self._generation     = gen
                        self._jobs_snapshot  = self._jobs
                        self._fail_shares.append(sum(r.energy > FAILED for r in results) / len(results))
                        self._sigma_snapshot  = sigma_1d
                        self._mean_snapshot   = array([mean_1d])
                        self._resume_snapshot = {"kind": "1d", "mean": mean_1d,
                                                 "sigma": sigma_1d, "p_sigma": p_sigma}
                        self._history.append({
                            "gen":                 gen,
                            "mean":                array([mean_1d]),
                            "sigma":               float(sigma_1d),
                            "cov":                 None,
                            "best_energy":         float(best_e),
                            "best_energy_overall": float(best_energy_overall),
                        })

                    logger.log_generation(
                        gen, (gen + 1) * self._generation_size, time.time() - t0,
                        float(best_e), float(best_energy_overall),
                        _ScalarES(mean_1d, sigma_1d), best_exp_gen,
                    )

                    if self._use_stopping and _last5_converged(recent_best_energies, self._stop_tol):
                        logger.log_stop(f"last 5 best energies within {self._stop_tol:.1e}", gen, float(best_e), _ScalarES(mean_1d, sigma_1d))
                        break

                return

            # ── N-D: CMA-ES ──────────────────────────────────────────────────────
            es = self._resume_es(len(x0)) if self._resume_state is not None else None
            resumed = es is not None
            randn   = _Randn(self._seed)

            if es is None:
                # seed=nan: cma leaves the global generator alone and doesn't warn that seed is unused
                cma_opts = {'popsize': self._generation_size, 'randn': randn, 'seed': nan}
                es       = cma.CMAEvolutionStrategy(x0, self._sigma, cma_opts)

            if not resumed and self._cma_state is not None:
                es.mean  = self._cma_state[0]
                Cnew     = self._cma_state[2]
                Cnew     = 0.5 * (Cnew + Cnew.T)
                evals    = eigvalsh(Cnew)
                print("min eig before inject:", evals.min(), "max eig:", evals.max())
                es.sm.C  = Cnew
                es.sm.update_now()

            t0 = time.time()

            logger               = FixedCountLogger(work_dir, n_shells, self._active_shell, self._start_exp, self._start_energy, print_to_stdout=self._logging, codec=codec)
            best_energy_overall  = self._start_energy
            best_exp_overall     = self._start_exp.copy(no_energy=True)
            recent_best_energies = []
            root_exp             = self._start_exp.copy(no_energy=True)

            # preselect: every job of this shell so far, with the energies referred to the first backdrop
            model         = Shell_Model(len(x0)) if self._preselect > 1 else None
            start_shell   = array(self._start_exp.exponents[self._active_shell], dtype=float64)
            fitted        = codec.decode(array(x0, dtype=float64)) if codec else start_shell
            # the start only counts as a point of the model if the parameters describe it exactly
            exact         = self._start_energy < FAILED and len(fitted) == len(start_shell) and abs(log(array(fitted)) - log(start_shell)).max() < 1e-6
            past_points   = [array(x0, dtype=float64)] if exact else []
            past_shells   = [start_shell] if exact else []
            past_energies = [float(self._start_energy)] if exact else []
            offset        = 0.0
            past_failed   = []
            rests         = 0
            best_x        = array(x0, dtype=float64)

            for gen in range(self._max_generations):
                batch_dir = work_dir / f"batch_{gen}"

                if self._stop_event.is_set():
                    break
                self._pause_event.wait()
                if self._stop_event.is_set():
                    break

                with self._lock:
                    pending_root              = self._pending_root_exp
                    pending_energy            = self._pending_root_energy
                    self._pending_root_exp    = None
                    self._pending_root_energy = None
                if pending_root is not None:
                    # a best scored on the old backdrop is not comparable to energies on the
                    # new one, so the next generation's best becomes the new baseline
                    if not self._same_backdrop(root_exp, pending_root):
                        shell = pending_root.exponents[self._active_shell]
                        known = [past_energies[k] for k in range(len(past_shells)) if array_equal(past_shells[k], shell)]
                        if array_equal(start_shell, shell) and self._start_energy < FAILED:
                            known.append(float(self._start_energy))
                        if model is not None and pending_energy is not None and known:
                            # this shell's part of the new root was a candidate before: its two energies give the shift
                            # of all energies by the new backdrop (to first order), so nothing has to be forgotten
                            shift                = float(pending_energy) - known[0] - offset
                            offset              += shift
                            best_energy_overall += shift
                        else:
                            best_energy_overall = inf
                            if model is not None:
                                past_points, past_shells, past_energies, past_failed = [], [], [], []
                                offset = 0.0
                                with self._lock:
                                    self._gains.append(None)
                    root_exp = pending_root.copy(no_energy=True)

                last = self._gains[-2:]
                if self._settled_tol and rests < 3 and len(last) == 2 and None not in last and max(last) < self._settled_tol:
                    # the model expects nothing more from this shell: no jobs until the others have moved
                    rests += 1
                    self._eval_event.clear()
                    with self._lock:
                        self._generation = gen
                        self._resting    = True
                    while not self._eval_event.wait(0.5) and not self._stop_event.is_set():
                        pass
                    with self._lock:
                        self._resting    = False
                    continue
                rests = 0

                population  = es.ask() if model is None else self._choose(es, self._generation_size, self._preselect, model, past_points, past_energies, past_failed)
                exp_objects = []
                for i in range(len(population)):
                    vec     = population[i]
                    new_exp = root_exp.copy(no_energy=True)
                    if codec:
                        new_exp.apply_params(self._active_shell, codec, vec, n=n_active)
                    else:
                        new_exp.set_shell_exponents(self._active_shell, exp(vec))
                    # apply_params / set_shell_exponents already uncontract the active
                    # shell; when frozen shells stay contracted that's all we want,
                    # otherwise uncontract everything.
                    if not self._contract_frozen_shells:
                        new_exp.uncontract_all()
                    exp_objects.append(new_exp)

                results     = self._evaluate(exp_objects, batch_dir, threads)
                energies    = array([r.energy for r in results], dtype=float64)
                best_idx    = int(energies.argmin())
                best_energy = energies[best_idx]
                recent_best_energies.append(float(best_energy))
                if len(recent_best_energies) > 5:
                    recent_best_energies.pop(0)

                if best_energy < best_energy_overall and best_energy < FAILED:
                    best_energy_overall = best_energy
                    best_exp_overall    = results[best_idx].copy(no_energy=True)
                    best_x              = array(population[best_idx], dtype=float64)

                best_exp_gen = results[best_idx].copy(no_energy=True)
                best_exp_gen.save(best_dir, f"gen_{gen:03d}")

                # failed jobs all carry the same energy: rank them by their distance to the best point, so that CMA moves away from
                # the failing region and not into it
                ranks = array(energies)
                for i in range(len(population)):
                    if energies[i] > FAILED:
                        ranks[i] = 1e6 * (1.0 + float((((array(population[i]) - best_x) / array(es.stds)) ** 2).sum()) ** 0.5)
                if best_energy < FAILED:
                    es.tell(population, ranks)
                else:
                    # steps too long: again from the best point with half the step
                    step = max(0.5 * float(es.sigma), 0.1 * self._sigma)
                    print(f"  shell {self._active_shell}: every job failed, back to the best point with sigma {step:.2g}")
                    es   = cma.CMAEvolutionStrategy(best_x, step, {'popsize': self._generation_size, 'randn': randn, 'seed': nan})
                if model is not None:
                    for i in range(len(population)):
                        if energies[i] < FAILED:
                            past_points.append(array(population[i], dtype=float64))
                            past_shells.append(array(results[i].exponents[self._active_shell], dtype=float64))
                            past_energies.append(float(energies[i]) - offset)
                        else:
                            past_failed.append(array(population[i], dtype=float64))

                if model is not None:
                    gain = None
                    if len(past_points) >= 2 * model.coefficients:
                        model.fit(past_points, past_energies, es.stds)
                        gain = 1e-6 * model.gain(3.0)
                    with self._lock:
                        self._gains.append(gain)

                logger.log_generation(gen, es.countevals, time.time() - t0, float(best_energy), float(best_energy_overall), es, best_exp_gen)

                try:
                    cov = (float(es.sigma) ** 2) * array(es.sm.C, dtype=float64)   # search covariance
                except Exception:
                    cov = None

                with self._lock:
                    self._best_exp       = best_exp_overall
                    self._best_energy    = best_energy_overall
                    self._generation     = gen
                    self._jobs_snapshot  = self._jobs
                    self._fail_shares.append(sum(e > FAILED for e in energies) / len(energies))
                    self._sigma_snapshot  = es.sigma
                    self._mean_snapshot   = es.mean.copy()
                    self._resume_snapshot = {"kind": "nd", "dim": len(x0), "es": es}
                    self._history.append({
                        "gen":                 gen,
                        "mean":                es.mean.copy(),
                        "sigma":               float(es.sigma),
                        "cov":                 cov,
                        "best_energy":         float(best_energy),
                        "best_energy_overall": float(best_energy_overall),
                    })

                if self._use_stopping and _last5_converged(recent_best_energies, self._stop_tol):
                    logger.log_stop(f"last 5 best energies within {self._stop_tol:.1e}", gen, float(best_energy), es)
                    break

        except Exception as exc:
            self._exception = exc
            raise
        finally:
            if logger is not None:
                logger.close()

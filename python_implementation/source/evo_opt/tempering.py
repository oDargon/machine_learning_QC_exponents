from typing import Callable
from numpy import ndarray, log, exp, array, float64, arange, clip, column_stack, concatenate, cumsum, diff, linspace, sqrt
from numpy.linalg import lstsq, qr
from numpy.polynomial.legendre import legvander


REGISTRY: dict[str, Callable] = {}


def register(name: str, fn: Callable[[int, int], ndarray]) -> None:
    """Register a tempering generator under a name.
    Generator signature: (n: int, m: int) -> ndarray of shape (n, m)
    where G[k, i] = g_i(k).
    """
    REGISTRY[name] = fn


class Tempering_Codec:
    """
    Codec mapping M parameters directly to N exponents via:
        ln α_k = Σ_i a_i * g_i(k)
    i.e.  α = exp(G @ a),  G[k, i] = g_i(k).

    All M parameters are free. encode() fits them from real exponents via lstsq.
    decode() with an optional n argument allows generating a different number of
    exponents from the same params (extension).
    """

    def __init__(self, generator: Callable[[int, int], ndarray], name: str, m: int, n: int):
        self.generator = generator
        self.name      = name
        self.m         = m
        self.n         = n

    def decode(self, params: ndarray, n: int | None = None) -> ndarray:
        n = n if n is not None else self.n
        G = self.generator(n, self.m)
        return exp(G @ array(params, dtype=float64))

    def encode(self, exponents: ndarray) -> ndarray:
        n          = len(exponents)
        G          = self.generator(n, self.m)
        a, _, _, _ = lstsq(G, log(array(exponents, dtype=float64)), rcond=None)
        return a


def from_registry(name: str, m: int, n: int) -> "Tempering_Codec | Gap_Codec":
    if name == Gap_Codec.NAME:
        return Gap_Codec(m, n)
    if name not in REGISTRY:
        raise KeyError(f"No tempering generator '{name}' registered")
    return Tempering_Codec(REGISTRY[name], name, m, n)


# --- built-in generators ---

def _polynomial(n: int, m: int) -> ndarray:
    k = arange(n, dtype=float64) / max(n - 1, 1)   # [0,1] keeps Vandermonde well-conditioned
    return column_stack([k**i for i in range(m)])

register("polynomial", _polynomial)


def smooth_modes(n: int, m: int) -> ndarray:
    # orthonormal polynomials on the exponent index, scaled so that a unit parameter moves the exponents by an RMS of 1
    m    = min(m, n)
    q, r = qr(legvander(linspace(-1.0, 1.0, n) if n > 1 else array([0.0]), m - 1))
    return q * array([1.0 if r[i, i] >= 0 else -1.0 for i in range(m)]) * sqrt(n)


def _pad(scales: tuple, m: int) -> ndarray:
    return array([scales[min(i, len(scales) - 1)] for i in range(m)])


# Typical size of the move from ANO-RCC to the optimized basis in each mode (Be to Cr, HF to CASPT2). With the
# parameters in these units one sigma of about 0.3 fits every mode. The last value is used for all higher modes.
MODE_SCALES = (0.6, 0.2, 0.12, 0.08, 0.03, 0.015, 0.01)


def _scaled_modes(n: int, m: int) -> ndarray:
    # same family as "polynomial" (the exponents it can reach are identical), other coordinates
    return smooth_modes(n, m) * _pad(MODE_SCALES, min(m, n))

register("scaled_modes", _scaled_modes)


# Size of a unit step of the log-gap parameters, as a displacement of ln α: the mean, then the gap modes (a gap mode of
# amplitude c shifts the exponents by about c times the number of gaps, so its steps are divided by that number). These
# are the usual moves from ANO-RCC to the optimized basis, Be to Cr. The last value is used for all higher modes.
GAP_STEPS = (0.7, 1.0, 1.0, 0.9, 0.6, 0.4, 0.3, 0.2)


class Gap_Codec:
    """
    Codec for M parameters that describe the mean of ln α and M - 1 smooth modes of the logarithm of the gaps
    ln(α_k / α_k+1). Same interface as Tempering_Codec. The exponents stay ordered for any parameters. M = N is the
    free basis.
    """

    NAME = "log_gaps"

    def __init__(self, m: int, n: int):
        self.name = self.NAME
        self.m    = max(1, min(m, n))
        self.n    = n

    def _modes(self, n: int) -> ndarray:
        return smooth_modes(n - 1, self.m - 1) * _pad(GAP_STEPS, self.m)[1:] / (n - 1)

    def decode(self, params: ndarray, n: int | None = None) -> ndarray:
        n = n if n is not None else self.n
        p = array(params, dtype=float64)
        if n > 1 and (self.m == 1 or n < self.m):
            raise ValueError(f"log_gaps: {self.m} parameters cannot describe {n} exponents")
        # the bounds only catch wild steps (neighbours closer than 0.2 % or further apart than a factor 1e8)
        fall = concatenate([[0.0], cumsum(exp(clip(self._modes(n) @ p[1:], -6.0, 2.9)))]) if n > 1 else array([0.0])
        return exp(GAP_STEPS[0] * p[0] + fall.mean() - fall)

    def encode(self, exponents: ndarray) -> ndarray:
        x = log(array(sorted(exponents, reverse=True), dtype=float64))
        p = array([x.mean() / GAP_STEPS[0]])
        if self.m > 1:
            a, _, _, _ = lstsq(self._modes(len(x)), log(-diff(x)), rcond=None)
            p          = concatenate([p, a])
        return p

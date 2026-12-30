from numpy import argsort, array, concatenate, diag, maximum, ndarray, ones, sqrt, triu_indices, zeros
from numpy.linalg import eigh, lstsq, norm


class Shell_Model:
    """Quadratic model of one shell's energies so far, used to choose which CMA candidates are worth a job. Weighted least
    squares around the lowest point, in units of the CMA's present spread; energies in uEh above the lowest one."""

    def __init__(self, dim: int) -> None:
        self.dim          = dim
        self.pairs        = triu_indices(dim)
        self.coefficients = 1 + dim + len(self.pairs[0])

    def _features(self, s: ndarray) -> ndarray:
        return concatenate([ones((len(s), 1)), s, s[:, self.pairs[0]] * s[:, self.pairs[1]]], axis=1)

    def fit(self, points: list, energies: list, spread: ndarray) -> None:
        points       = array(points)
        energies     = array(energies)
        self.center  = points[int(energies.argmin())].copy()
        self.spread  = maximum(array(spread), 1e-6)
        s            = (points - self.center) / self.spread
        r            = sqrt((s * s).sum(axis=1))
        keep         = argsort(r)[:max(3 * self.coefficients, 40)]
        s, r         = s[keep], r[keep]
        v            = 1e6 * (energies[keep] - energies.min())
        reach        = max(sorted(r)[min(len(r) - 1, self.coefficients)], 1e-9)
        # far away and far up the walls the energy is no parabola
        w            = 1.0 / ((1.0 + (r / reach) ** 3) * (1.0 + v / 300.0))
        ridge        = diag([0.0] + [1e-3] * (self.coefficients - 1)) * w.mean()
        self.t       = lstsq(concatenate([self._features(s) * w[:, None], ridge]),
                             concatenate([v * w, zeros(self.coefficients)]), rcond=None)[0]

    def value(self, points: list) -> ndarray:
        return self._features((array(points) - self.center) / self.spread) @ self.t

    def minimum(self, radius: float) -> ndarray:
        """The model's lowest point, at most `radius` spreads away from the best point so far."""
        h             = zeros((self.dim, self.dim))
        h[self.pairs] = self.t[1 + self.dim:]
        w, u          = eigh(h + h.T)
        w             = maximum(w, max(1e-3 * abs(w).max(), 1e-9))
        p             = -u @ ((u.T @ self.t[1:1 + self.dim]) / w)
        return self.center + p * min(1.0, radius / max(norm(p), 1e-12)) * self.spread

    def gain(self, radius: float) -> float:
        """uEh the model expects between the best point so far and its lowest point within `radius` spreads. Unlike minimum(), which
        damps flat directions to give a sensible candidate, this follows them, so it does not call a shell finished too early."""
        h             = zeros((self.dim, self.dim))
        h[self.pairs] = self.t[1 + self.dim:]
        w, u          = eigh(h + h.T)
        b             = u.T @ self.t[1:1 + self.dim]
        low           = max(0.0, -w[0]) + 1e-9 * max(abs(w).max(), 1e-9)
        high          = low + norm(b) / radius + abs(w).max()
        if norm(b / (w + low)) > radius:
            for _ in range(60):
                mid = 0.5 * (low + high)
                if norm(b / (w + mid)) > radius:
                    low = mid
                else:
                    high = mid
        y = -b / (w + low)
        if w[0] < 0:
            y[0] += (1.0 if y[0] >= 0 else -1.0) * max(radius ** 2 - (y * y).sum(), 0.0) ** 0.5
        return max(-float((0.5 * w * y * y + b * y).sum()), 0.0)

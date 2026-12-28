import os
import re
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from numpy import abs as np_abs
from numpy import array, asarray, diag, eye, finfo, float64, hstack, isfinite, ix_, kron, ndarray, outer, sqrt, zeros
from numpy.linalg import LinAlgError, eigh, norm, qr, svd

from .exponent_handler import Exponent_Set


# Molcas' own type-index letters (property_util/wrvec_.f, Crypt = 'fi123sd'); the first five are occupied
OCCUPIED_TYPES = "fi123"
TYPE_LETTERS   = "fi123sd"

# &RASSCF keywords (first four letters) that make RASSCF take the start orbitals by position (rasscf/proc_inp.f,
# lines 1342-1343); DELEted only removes orbitals from the end of each irrep, so its count is not compared
SPACE_KEYWORDS = {"FROZ": "f", "INAC": "i", "RAS1": "1", "RAS2": "2", "RAS3": "3", "DELE": "d"}

# the symmetries handled, keyed by the generators written under 'Symmetry' in &SEWARD/&GATEWAY, one string per
# generator (gateway_util/rdctl_seward.f, label 900): none, or the single generator xyz (Ci)
SYMMETRY_IRREPS = {
    ():       ["a"],
    ("XYZ",): ["ag", "au"],
}

# the &RASSCF fields that must agree between the reference input and the job input
STATE_FIELDS = ["nuclear charge", "spin", "active electrons", "state symmetry", "roots", "charge"]

# parsing.format_basis_block writes exponents and contraction coefficients with "{:.10f}", so Molcas sees what the
# package hands over rounded to 10 decimals; a Molcas input is read as written
WRITTEN_DECIMALS = 10

# an orbital counts as l-pure when its largest l-weight is within PURE_TOL of 1; radial directions whose
# singular value is below RANK_TOL times the largest count as absent (converged Molcas orbitals carry noise of
# about 1e-6 here); kinetic energies are compared at KEY_DIGITS significant digits when the virtuals are put
# in order; two kinetic eigenvalues closer than GAP_TOL (relative) count as degenerate, and their
# eigenvectors as not unique
PURE_TOL   = 1.0e-6
RANK_TOL   = 1.0e-4
KEY_DIGITS = 12
GAP_TOL    = 1.0e-10
EPS        = float(finfo(float64).eps)

# every &RASSCF keyword (rasscf/input_ras.fh, DATA CMD): rasscf/scan_inp.f sets a keyword's flag for any line
# whose first four characters are one of these, so a FileOrb value starting like one of them raises
RASSCF_KEYWORDS = {
    "ALTE", "ATOM", "AVER", "CHAR", "CHOI", "CHOL", "CIMX", "CION", "CIRE", "CIRO", "CISE", "CLEA", "CORE", "DELE",
    "END ", "FILE", "FROZ", "HOME", "INAC", "INPO", "IPHN", "ITER", "JOBI", "KSDF", "LEVS", "LINE", "LOWD", "LOWM",
    "LUMO", "MAXO", "NACT", "NEWI", "NONE", "NOQU", "OPTO", "ORBA", "ORBL", "ORBO", "ORDE", "OUTO", "OUTP", "PRIN",
    "PROR", "PRSP", "PRWF", "QUNE", "RAS1", "RAS2", "RAS3", "GASS", "RFPE", "CIRF", "RFRO", "RLXR", "RASS", "SDAV",
    "SPIN", "SUPS", "SXDA", "SYMM", "THRS", "TIGH", "TITL", "TYPE", "VB  ", "EXPE", "SPLI", "NUSP", "ENSP", "PESP",
    "FOSP", "MDRL", "OFEM", "FTHA", "DFMD", "BKAP", "ALPH", "FARO", "DMRG", "3RDM", "NECI", "TOTA", "TIME", "NMCY",
    "CALC", "RDMS", "REAL", "DEFI", "DIAG", "EMBD", "BLOK", "SOCC", "RGIN", "PRSD", "FCID", "NOCA", "SAVE", "EXPA",
    "H5OR", "H5CI", "HEXS", "HEUR", "DMPO", "NEVP", "HFOC", "DAVT", "CHRE", "CHBL", "MXSW", "NOIS", "DMRE", "MXCA",
    "DEXS", "HROO", "TDM ", "DFCF", "NKEE", "REOR", "TRIA", "POPS", "SEMI", "MEMO", "IVO ", "CRPR", "RDML", "ORTH",
    "CCCI", "ROST",
}

# version 6 reads only the pipeline's template family (SPEC.md section 2, the reference packages, the 654
# regression inputs; THEORY.md, "Supported inputs"). The &RASSCF keywords it accepts, by first four letters, with
# the form of their value; any other keyword raises, so CI-only and other calculation modes are refused
ACCEPTED_RASSCF = {
    "FILE": "path",
    "SPIN": "int",
    "NACT": "ints",
    "INAC": "ints",
    "RAS2": "ints",
    "SYMM": "int",
    "CIRO": "ciroot",
    "THRS": "reals3",
    "LEVS": "real",
    "SDAV": "int",
    "OUTO": "line",
}

RASSCF_NAMES = "FileOrb, Spin, Nactel, Inactive, Ras2, Symmetry, CIRoot, THRS, LEVShift, SDAVidson, OutOrbitals"

# the &SEWARD records accepted: Title and Symmetry take one value line, Basis set an inline basis block to
# 'End of basis', the rest are flags that do not change the basis or the symmetry
ACCEPTED_SEWARD = {
    "TITL": "line",
    "SYMM": "line",
    "BASI": "basis",
    "EXPE": "flag",
    "FINI": "flag",
    "NOPA": "flag",
    "RX2C": "flag",
}

# the modules a template-family input holds; any other module, or an EMIL command line, raises
# MOTRA, CCSDT, GUGA and MRCI run after RASSCF and read its orbitals, so they do not change the start (as CASPT2);
# OutOrbitals changes only the orbitals RASSCF writes at its end
TEMPLATE_MODULES = ("SEWARD", "GUESSORB", "RASSCF", "CASPT2", "MOTRA", "CCSDT", "GUGA", "MRCI")
FAMILY           = "the module supports only the pipeline's template family (THEORY.md, Supported inputs)"

# Fortran list-directed integers as the templates write them; more values than this raise before a repeat
# count is expanded
MAX_INTS = 64
_INT     = re.compile(r"^[+-]?\d+$")
_REPEAT  = re.compile(r"^(\d+)\*([+-]?\d+)$")


class Start_Orbital_Error(Exception):
    pass


class Orbital_File:

    def __init__(
        self,
        n_bas: Sequence[int],
        coefficients: List[ndarray],
        occupations: Optional[List[ndarray]] = None,
        type_index: Optional[List[str]]      = None,
        title: str                           = "* orbitals",
    ):
        for g in range(len(n_bas)):
            try:
                whole = not isinstance(n_bas[g], (bool, str)) and float(n_bas[g]).is_integer()
            except (TypeError, ValueError):
                whole = False
            if not whole:
                raise Start_Orbital_Error(f"irrep {g + 1}: nBas {n_bas[g]!r} is not a whole number")
        self.n_bas        = [int(n) for n in n_bas]
        self.coefficients = [asarray(c, dtype=float64) for c in coefficients]
        self.occupations  = None if occupations is None else [asarray(o, dtype=float64) for o in occupations]
        self.type_index   = None if type_index is None else list(type_index)
        self.title        = title if title.startswith("*") else "* " + title
        # RdVec reads the title as one line
        if "\n" in self.title or "\r" in self.title:
            raise Start_Orbital_Error(f"orbital file title {title!r} holds a line break; the file has one title line")
        if not self.n_bas:
            raise Start_Orbital_Error("an orbital file has at least one irrep")
        if len(self.coefficients) != len(self.n_bas):
            raise Start_Orbital_Error(f"{len(self.coefficients)} coefficient blocks for {len(self.n_bas)} irreps")
        if (self.occupations is not None and len(self.occupations) != len(self.n_bas)) or \
                (self.type_index is not None and len(self.type_index) != len(self.n_bas)):
            raise Start_Orbital_Error(f"occupations or type letters not given for each of the {len(self.n_bas)} irreps")
        for g in range(len(self.n_bas)):
            if self.n_bas[g] < 0:
                raise Start_Orbital_Error(f"irrep {g + 1}: nBas {self.n_bas[g]}")
            if self.coefficients[g].ndim != 2 or self.coefficients[g].shape[0] != self.n_bas[g]:
                raise Start_Orbital_Error(f"irrep {g + 1}: coefficient block {self.coefficients[g].shape}, nBas {self.n_bas[g]}")
            if self.coefficients[g].shape[1] > self.n_bas[g]:
                raise Start_Orbital_Error(f"irrep {g + 1}: {self.coefficients[g].shape[1]} orbitals in {self.n_bas[g]} basis functions")
            if not isfinite(self.coefficients[g]).all():
                raise Start_Orbital_Error(f"irrep {g + 1}: a coefficient is not a finite number")
            if self.occupations is not None:
                o = self.occupations[g]
                if o.ndim != 1 or len(o) != self.n_orb[g]:
                    raise Start_Orbital_Error(f"irrep {g + 1}: occupations of shape {o.shape} for {self.n_orb[g]} orbitals")
                if not isfinite(o).all():
                    raise Start_Orbital_Error(f"irrep {g + 1}: an occupation number is not a finite number")
            if self.type_index is not None:
                t = self.type_index[g]
                if not isinstance(t, str) or len(t) != self.n_orb[g]:
                    raise Start_Orbital_Error(f"irrep {g + 1}: type letters {t!r} for {self.n_orb[g]} orbitals")
                for c in t:
                    if c not in TYPE_LETTERS:
                        raise Start_Orbital_Error(f"irrep {g + 1}: unknown type letter '{c}' (Molcas uses '{TYPE_LETTERS}')")

    @property
    def n_sym(self) -> int:
        return len(self.n_bas)

    @property
    def n_orb(self) -> List[int]:
        return [c.shape[1] for c in self.coefficients]


class Projection_Quality:

    def __init__(self, irrep_labels: List[str]):
        self.irrep_labels   = irrep_labels
        n                   = len(irrep_labels)
        self.types          = [""] * n
        self.ref_index      = [array([], dtype=int) for _ in range(n)]
        self.held           = [zeros(0) for _ in range(n)]
        self.block_held     = [{} for _ in range(n)]
        self.l_weights      = [zeros((0, 0)) for _ in range(n)]
        self.l_values       = [[] for _ in range(n)]
        self.lambda_min     = [1.0] * n
        self.rank_noise     = [{} for _ in range(n)]
        self.ref_ortho      = [0.0] * n
        self.ortho_error    = [0.0] * n
        self.virtual_rule   = [""] * n
        self.virtual_unique = [True] * n
        self.route          = [""] * n
        self.offl_removed   = [0.0] * n
        self.makeup_change  = [0.0] * n
        self.spaces_source  = ""
        self.state          = []

    def worst_held(self) -> float:
        worst = 1.0
        for g in range(len(self.held)):
            if len(self.held[g]) > 0:
                worst = min(worst, float(self.held[g].min()))
        return worst

    def worst_block(self) -> float:
        worst = 1.0
        for g in range(len(self.block_held)):
            for code in self.block_held[g]:
                worst = min(worst, self.block_held[g][code])
        return worst

    def unique(self) -> bool:
        return all(self.virtual_unique)

    def lines(self) -> List[str]:
        out = [f"job orbital spaces: {self.spaces_source}"]
        for k in range(len(self.state)):
            out.append(f"state: {self.state[k]}")
        for g in range(len(self.irrep_labels)):
            noise = ", ".join(f"l={l} {self.rank_noise[g][l]:.1e}" for l in self.rank_noise[g])
            out.append(
                f"irrep {self.irrep_labels[g]}: lambda_min {self.lambda_min[g]:.3e}, reference orthonormality "
                f"{self.ref_ortho[g]:.1e}, new orthonormality (as written) {self.ortho_error[g]:.1e}, rank tolerance "
                f"{noise or 'none'}, virtuals: {self.virtual_rule[g]} "
                f"({'unique' if self.virtual_unique[g] else 'not unique'})"
            )
            if self.route[g]:
                removed = (f", largest reference off-l weight removed {self.offl_removed[g]:.1e} (fraction of the "
                           f"orbital's norm)" if self.route[g] == "per l" else "")
                out.append(f"  projection {self.route[g]}{removed}, largest change of an orbital's l-weights "
                           f"{self.makeup_change[g]:.1e}")
            blocks = ", ".join(f"{code} {self.block_held[g][code]:.6f}" if self.block_held[g][code] >= 1.0e-3 else
                               f"{code} {self.block_held[g][code]:.3e}" for code in self.block_held[g])
            if blocks:
                out.append(f"  block_held (smallest eigenvalue per space): {blocks}")
            for i in range(len(self.held[g])):
                lw   = self.l_weights[g][i]
                best = int(lw.argmax())
                out.append(
                    f"  {self.types[g][i]}  ref orbital {self.ref_index[g][i]:3d}  held {self.held[g][i]:.8f}  "
                    f"l={self.l_values[g][best]} weight {lw[best]:.6f}"
                )
        return out


def _generators(symmetry: str):
    out = []
    for tok in str(symmetry).upper().split():
        out.append("XYZ" if sorted(tok) == ["X", "Y", "Z"] else tok)
    return tuple(out)


def irrep_labels(symmetry: str) -> List[str]:
    key = _generators(symmetry)
    if key not in SYMMETRY_IRREPS:
        raise Start_Orbital_Error(
            f"symmetry '{symmetry}' ({len(key)} generator(s) {list(key)}) is not supported; supported: no symmetry "
            f"('') and the single generator 'xyz' (Ci)"
        )
    return SYMMETRY_IRREPS[key]


def _is_text(source) -> bool:
    # a string is input text if it has a line break, or if it is not an existing file and starts with '&' (a whole
    # input written on one line with ';' between its records); otherwise it is a file name
    if not isinstance(source, str):
        return False
    if "\n" in source:
        return True
    if not source.lstrip().startswith("&"):
        return False
    try:
        return not Path(source).is_file()
    except (OSError, ValueError):
        return True


def _name(source) -> str:
    return "input text" if _is_text(source) else str(source)


def _exponents(values, l: int, rounded: bool) -> ndarray:
    try:
        raw = array([float(v) for v in values], dtype=float64)
    except (TypeError, ValueError) as e:
        raise Start_Orbital_Error(f"shell l={l}: exponents are not numbers: {e}") from e
    if not isfinite(raw).all():
        raise Start_Orbital_Error(f"shell l={l}: exponent is not a finite number: {list(values)}")
    a = array([float(f"{v:.{WRITTEN_DECIMALS}f}") for v in raw], dtype=float64) if rounded else raw
    if (a <= 0.0).any():
        where = f" at {WRITTEN_DECIMALS} decimals" if rounded else ""
        raise Start_Orbital_Error(f"shell l={l}: exponent <= 0{where}: {list(values)}")
    return a


def _is_input(basis) -> bool:
    return isinstance(basis, (str, Path))


def shell_exponents(basis) -> List[ndarray]:
    # the order of the primitives must be the one Molcas reads. A Molcas input is read as written, and an
    # Exponent_Set is the array parsing.format_basis_block writes. A plain list carries no order of its own,
    # so it must follow the package convention (strictly descending), or the caller passes the input instead
    if _is_input(basis):
        shells = read_inline_basis(basis)
    elif isinstance(basis, Exponent_Set):
        if len(basis.contractions) != len(basis.exponents):
            raise Start_Orbital_Error(
                f"Exponent_Set: {len(basis.contractions)} contraction matrices for {len(basis.exponents)} shells"
            )
        for l in range(len(basis.exponents)):
            c = asarray(basis.contractions[l], dtype=float64)
            if c.ndim != 2 or c.shape[0] != c.shape[1]:
                raise Start_Orbital_Error(f"shell l={l} is contracted; only uncontracted primitive shells are supported")
            if c.shape[0] != len(basis.exponents[l]):
                raise Start_Orbital_Error(
                    f"shell l={l}: contraction matrix {c.shape} for {len(basis.exponents[l])} exponents"
                )
            written = array([[float(f"{c[i, j]:.{WRITTEN_DECIMALS}f}") for j in range(c.shape[1])] for i in range(c.shape[0])])
            if c.size and not (written == eye(c.shape[0])).all():
                raise Start_Orbital_Error(f"shell l={l} is contracted; only uncontracted primitive shells are supported")
        shells = basis.exponents
    else:
        shells = basis
    out = []
    for l in range(len(shells)):
        a = _exponents(shells[l], l, not _is_input(basis)) if len(shells[l]) > 0 else zeros(0)
        if not _is_input(basis) and not isinstance(basis, Exponent_Set):
            for k in range(1, len(a)):
                if not a[k] < a[k - 1]:
                    raise Start_Orbital_Error(
                        f"shell l={l}: exponents given as a plain list must be strictly descending, the order the "
                        f"package writes them in; for any other order pass the Molcas input itself (got {list(a)})"
                    )
        out.append(a)
    return out


def radial_overlap(exp_a, exp_b, l: int) -> ndarray:
    a = asarray(exp_a, dtype=float64)
    b = asarray(exp_b, dtype=float64)
    return (2.0 * sqrt(outer(a, b)) / (a[:, None] + b[None, :])) ** (l + 1.5)


def radial_kinetic(exp_a, exp_b, l: int) -> ndarray:
    a = asarray(exp_a, dtype=float64)
    b = asarray(exp_b, dtype=float64)
    return (2 * l + 3) * outer(a, b) / (a[:, None] + b[None, :]) * radial_overlap(a, b, l)


def irrep_layout(shells: List[ndarray], symmetry: str = "xyz"):
    # Molcas orders the symmetry-adapted functions of an irrep by centre, then l, then the component
    # (m), then the contracted function (gateway_util/soctl_seward.f, loops 200-205). One atom at the
    # origin: each AO is its own SO, and under inversion an l shell lies wholly in ag (even l) or au (odd l)
    labels = irrep_labels(symmetry)
    blocks = [[] for _ in range(len(labels))]
    sizes  = [0] * len(labels)
    for l in range(len(shells)):
        n = len(shells[l])
        if n == 0:
            continue
        g = 0 if len(labels) == 1 else l % 2
        blocks[g].append((l, sizes[g], n))
        sizes[g] += (2 * l + 1) * n
    return labels, blocks, sizes


def _irrep_matrix(shells_row, blocks_row, n_row, shells_col, blocks_col, n_col, kernel) -> ndarray:
    M = zeros((n_row, n_col))
    for i in range(len(blocks_row)):
        l, off_r, nr = blocks_row[i]
        for j in range(len(blocks_col)):
            if blocks_col[j][0] != l:
                continue
            off_c, nc = blocks_col[j][1], blocks_col[j][2]
            w         = 2 * l + 1
            M[off_r:off_r + w * nr, off_c:off_c + w * nc] = kron(eye(w), kernel(shells_row[l], shells_col[l], l))
    return M


def _radial_metric(exps, l: int):
    s, U = eigh(radial_overlap(exps, exps, l))
    if not s[0] > len(exps) * EPS * s[-1]:
        raise Start_Orbital_Error(
            f"shell l={l}: overlap matrix numerically singular (smallest eigenvalue {s[0]:.3e} <= {len(exps)} x "
            f"machine epsilon x largest): its {len(exps)} functions cannot be told apart in double precision "
            f"(two exponents equal or nearly equal)"
        )
    return s, U


def _irrep_metric_parts(shells, blocks, n):
    # X and its inverse XtS = X^T S: X^T S X = 1, so X^T S maps AO coefficients to S-orthonormal coordinates
    X       = zeros((n, n))
    XtS     = zeros((n, n))
    lam_min = 1.0
    for i in range(len(blocks)):
        l, off, nl = blocks[i]
        s, U       = _radial_metric(shells[l], l)
        lam_min    = min(lam_min, float(s[0]))
        w          = 2 * l + 1
        sl         = slice(off, off + w * nl)
        X[sl, sl]   = kron(eye(w), U @ diag(1.0 / sqrt(s)))
        XtS[sl, sl] = kron(eye(w), diag(sqrt(s)) @ U.T)
    return X, XtS, lam_min


def _l_weights(C: ndarray, S: ndarray, blocks) -> ndarray:
    W = zeros((C.shape[1], len(blocks)))
    for i in range(len(blocks)):
        l, off, nl = blocks[i]
        sl         = slice(off, off + (2 * l + 1) * nl)
        part       = C[sl, :]
        W[:, i]    = ((S[sl, sl] @ part) * part).sum(axis=0)
    return W


def _l_pure(W: ndarray) -> bool:
    # every orbital within PURE_TOL of one l, its l-weights taken as fractions of its own norm, so that a norm
    # off 1 by rounding does not count as impurity (version 6; version 5 compared the unnormalised largest weight)
    total = W.sum(axis=1)
    return bool((total > 0.0).all() and (W.max(axis=1) >= (1.0 - PURE_TOL) * total).all())


def _inverse_sqrt(M: ndarray):
    mu, W = eigh(M)
    if not mu[0] > 0.0:
        return mu, None
    return mu, W @ diag(1.0 / sqrt(mu)) @ W.T


def _radial_rank(C_block: ndarray, l: int, n_l: int, to_coords: ndarray):
    # the radial functions an l-pure set of orbitals uses: every orbital is a (2l+1) x n_l array (component,
    # primitive); the span of all its rows, in S-orthonormal coordinates, is the radial space of the set
    k = C_block.shape[1]
    if k == 0:
        return 0, zeros((n_l, 0))
    w    = 2 * l + 1
    rows = zeros((k * w, n_l))
    for c in range(k):
        rows[c * w:(c + 1) * w, :] = C_block[:, c].reshape(w, n_l)
    _, sv, Vt = svd(rows @ to_coords.T)
    r = int((sv > RANK_TOL * sv[0]).sum()) if sv[0] > 0.0 else 0
    return r, Vt[:r].T


def _fix_sign(v: ndarray) -> ndarray:
    i = int(np_abs(v).argmax())
    return -v if v[i] < 0.0 else v


def _key(t: float) -> float:
    return float(f"{t:.{KEY_DIGITS - 1}e}")


def _complement_eig(V: ndarray, T: ndarray):
    # S-orthonormal coordinates: the complement of span(V) and the kinetic eigenvectors inside it,
    # unique up to sign where the kinetic eigenvalues are distinct
    n = T.shape[0]
    r = V.shape[1]
    if r == 0:
        Qp = eye(n)
    else:
        Q, _ = qr(V, mode="complete")
        Qp   = Q[:, r:]
    t, W = eigh(Qp.T @ T @ Qp)
    return t, Qp @ W


def _simple(t) -> bool:
    for j in range(1, len(t)):
        if not abs(t[j] - t[j - 1]) > GAP_TOL * max(abs(t[j]), abs(t[j - 1])):
            return False
    return True


def _remove(Z: ndarray, Ph: ndarray) -> ndarray:
    # classical Gram-Schmidt twice: one pass leaves O(eps) of Ph in Z, which a small singular value of Z
    # later divides
    if Ph.shape[1] == 0:
        return Z
    Z = Z - Ph @ (Ph.T @ Z)
    return Z - Ph @ (Ph.T @ Z)


def _polar(Z: ndarray):
    P, sv, Qt = svd(Z, full_matrices=False)
    return P @ Qt, sv


def _virtuals(Phi, Psi, shells, blocks, n_b, S_bb, T_bb, X):
    # returns the virtual block, the rule used, and whether every kinetic eigenvalue it rests on is simple
    # (then the block is unique up to the signs). Phi = X^T S Psi, the occupied block in S-orthonormal coordinates
    n_occ = Psi.shape[1]
    if n_occ == n_b:
        return zeros((n_b, 0)), "none", True
    W    = _l_weights(Psi, S_bb, blocks) if n_occ else zeros((0, len(blocks)))
    pure = n_occ == 0 or _l_pure(W)
    if pure:
        found  = []
        rules  = []
        unique = True
        for i in range(len(blocks)):
            l, off, nl = blocks[i]
            w          = 2 * l + 1
            s, U       = _radial_metric(shells[l], l)
            to_coords  = diag(sqrt(s)) @ U.T
            from_coord = U @ diag(1.0 / sqrt(s))
            Tc         = from_coord.T @ radial_kinetic(shells[l], shells[l], l) @ from_coord
            cols       = [k for k in range(n_occ) if int(W[k].argmax()) == i]
            C_block    = Psi[off:off + w * nl, cols]
            r, V_r     = _radial_rank(C_block, l, nl, to_coords)
            if r * w == len(cols):
                # the occupied l-space is (radial space) x (all components): its complement is the radial
                # complement in every component, and each kinetic eigenvalue is exactly (2l+1)-fold
                t, Vc = _complement_eig(V_r, Tc)
                for j in range(Vc.shape[1]):
                    radial = _fix_sign(from_coord @ Vc[:, j])
                    for m in range(w):
                        v = zeros(n_b)
                        v[off + m * nl:off + (m + 1) * nl] = radial
                        found.append(((_key(t[j]), l, m, j), v))
                rules.append(f"l={l} radial")
            else:
                coords  = kron(eye(w), to_coords) @ C_block
                t, Vc   = _complement_eig(coords, kron(eye(w), Tc))
                back    = kron(eye(w), from_coord)
                for j in range(Vc.shape[1]):
                    v = zeros(n_b)
                    v[off:off + w * nl] = _fix_sign(back @ Vc[:, j])
                    found.append(((_key(t[j]), l, 0, j), v))
                rules.append(f"l={l} general")
            unique = unique and _simple(t)
        found.sort(key=lambda item: item[0])
        V    = zeros((n_b, len(found)))
        for j in range(len(found)):
            V[:, j] = found[j][1]
        rule = "radial" if all(r.endswith("radial") for r in rules) else "general (" + ", ".join(rules) + ")"
        # remove what the virtuals still share with the occupied block and make the set orthonormal again,
        # in S-orthonormal coordinates (Lowdin = polar factor: unique and closest to the above)
        Vc    = zeros((n_b, V.shape[1]))
        for i in range(len(blocks)):
            l, off, nl = blocks[i]
            s, U       = _radial_metric(shells[l], l)
            sl         = slice(off, off + (2 * l + 1) * nl)
            Vc[sl, :]  = kron(eye(2 * l + 1), diag(sqrt(s)) @ U.T) @ V[sl, :]
        Vc, sv = _polar(_remove(Vc, Phi))
        if not sv[-1] > 0.5:
            raise Start_Orbital_Error(f"virtual block is linearly dependent after removing the occupied part ({sv[-1]:.2e})")
        return X @ Vc, rule, unique
    Q, _  = qr(Phi, mode="complete")
    Z     = X @ Q[:, n_occ:]
    t, Wt = eigh(Z.T @ T_bb @ Z)
    V     = Z @ Wt
    for j in range(V.shape[1]):
        V[:, j] = _fix_sign(V[:, j])
    return V, "general (occupied orbitals not l-pure)", _simple(t)


_FORTRAN_NO_E = re.compile(r"^([+-]?\d*\.\d*)([+-]\d{3})$")


def _to_float(token: str) -> float:
    t = token.replace("D", "E").replace("d", "E")
    m = _FORTRAN_NO_E.match(t)
    if m:
        t = m.group(1) + "E" + m.group(2)
    return float(t)


def _section(lines: List[str], tag: str) -> Optional[int]:
    for i in range(len(lines)):
        if lines[i].rstrip() == tag:
            return i
    return None


def _section_numbers(lines: List[str], start: int) -> List[float]:
    vals = []
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line.startswith("#"):
            break
        if line.startswith("*") or not line.strip():
            continue
        for tok in line.split():
            vals.append(_to_float(tok))
    if not all(isfinite(v) for v in vals):
        raise Start_Orbital_Error(f"section {lines[start]}: a number is not finite")
    return vals


def _orbital_records(lines: List[str], start: int, n_bas, n_orb, path) -> List[ndarray]:
    # #ORB orbital by orbital: a '* ORBITAL  irrep  index' line, then exactly nBas numbers, so a number missing in
    # one orbital and one extra in the next cannot pass as a correct total
    blocks = [zeros((n_bas[g], n_orb[g])) for g in range(len(n_bas))]
    want   = []
    for g in range(len(n_bas)):
        if n_bas[g] == 0:
            continue
        for j in range(n_orb[g]):
            want.append((g, j))
    i = start + 1
    for k in range(len(want)):
        g, j = want[k]
        while i < len(lines) and not lines[i].strip():
            i += 1
        head = lines[i].split() if i < len(lines) else []
        if len(head) != 4 or head[0] != "*" or head[1].upper() != "ORBITAL" or head[2:] != [str(g + 1), str(j + 1)]:
            raise Start_Orbital_Error(
                f"{path}: #ORB: expected '* ORBITAL {g + 1} {j + 1}', found '{lines[i].strip() if i < len(lines) else 'end of file'}'"
            )
        i   += 1
        vals = []
        while i < len(lines) and not lines[i].startswith("*") and not lines[i].startswith("#"):
            for tok in lines[i].split():
                vals.append(_to_float(tok))
            i += 1
        if len(vals) != n_bas[g]:
            raise Start_Orbital_Error(f"{path}: #ORB orbital {g + 1} {j + 1} holds {len(vals)} numbers, nBas is {n_bas[g]}")
        blocks[g][:, j] = vals
    while i < len(lines) and not lines[i].startswith("#"):
        if lines[i].strip():
            raise Start_Orbital_Error(f"{path}: #ORB: '{lines[i].strip()}' after the last orbital")
        i += 1
    for g in range(len(blocks)):
        if not isfinite(blocks[g]).all():
            raise Start_Orbital_Error(f"{path}: #ORB irrep {g + 1}: a coefficient is not finite")
    return blocks


def _read_ints(lines: List[str], start: int, count: int):
    vals = []
    i    = start
    while len(vals) < count:
        if not lines[i].startswith("*"):
            vals.extend(int(t) for t in lines[i].split())
        i += 1
    return vals[:count], i


def _parsed(what: str, source, read):
    # every reader raises Start_Orbital_Error, never a plain Python error, on a file it cannot read
    try:
        return read()
    except (ValueError, IndexError, OSError, UnicodeDecodeError, LinAlgError, ZeroDivisionError, OverflowError) as e:
        raise Start_Orbital_Error(f"{_name(source)}: cannot read {what}: {type(e).__name__}: {e}") from e


def read_orbital_file(path) -> Orbital_File:
    return _parsed("the orbital file", path, lambda: _read_orbital_file(Path(path)))


def _read_orbital_file(path: Path) -> Orbital_File:
    lines = path.read_text().splitlines()
    if not lines or not re.match(r"^#INPORB 2\.\d+\s*$", lines[0]):
        raise Start_Orbital_Error(f"{path}: not an INPORB 2.x file (first line '{lines[0] if lines else ''}')")
    tags = [lines[i].rstrip() for i in range(len(lines)) if lines[i].startswith("#")]
    for t in ("#INFO", "#ORB", "#OCC", "#INDEX"):
        if tags.count(t) > 1:
            raise Start_Orbital_Error(f"{path}: section {t} appears {tags.count(t)} times")
    i_info = _section(lines, "#INFO")
    if i_info is None:
        raise Start_Orbital_Error(f"{path}: no #INFO section")
    title  = lines[i_info + 1]
    head   = lines[i_info + 2].split()
    if len(head) != 3:
        raise Start_Orbital_Error(f"{path}: #INFO line '{lines[i_info + 2].strip()}' needs three numbers (UHF, irreps, 0)")
    i_uhf  = int(head[0])
    n_sym  = int(head[1])
    if i_uhf != 0:
        raise Start_Orbital_Error(f"{path}: UHF orbital files are not supported")
    if n_sym < 1:
        raise Start_Orbital_Error(f"{path}: #INFO gives {n_sym} irreps")
    n_bas, nxt = _read_ints(lines, i_info + 3, n_sym)
    n_orb, _   = _read_ints(lines, nxt, n_sym)

    i_orb = _section(lines, "#ORB")
    if i_orb is None:
        raise Start_Orbital_Error(f"{path}: no #ORB section")
    for g in range(n_sym):
        if n_bas[g] < 0 or not 0 <= n_orb[g] <= n_bas[g]:
            raise Start_Orbital_Error(f"{path}: irrep {g + 1}: nBas {n_bas[g]}, nOrb {n_orb[g]}")
    coefficients = _orbital_records(lines, i_orb, n_bas, n_orb, path)

    occupations = None
    i_occ       = _section(lines, "#OCC")
    if i_occ is not None:
        vals = _section_numbers(lines, i_occ)
        if len(vals) != sum(n_orb):
            raise Start_Orbital_Error(f"{path}: #OCC holds {len(vals)} numbers, nOrb needs {sum(n_orb)}")
        occupations = []
        k           = 0
        for g in range(n_sym):
            occupations.append(array(vals[k:k + n_orb[g]]))
            k += n_orb[g]

    type_index = None
    i_ind      = _section(lines, "#INDEX")
    if i_ind is not None:
        groups = []
        for i in range(i_ind + 1, len(lines)):
            line = lines[i]
            if line.startswith("#"):
                break
            if line.startswith("*"):
                groups.append("")
                continue
            if not groups:
                raise Start_Orbital_Error(f"{path}: #INDEX line before the first '*' line")
            groups[-1] += line[2:12].replace(" ", "")
        if len(groups) != n_sym:
            raise Start_Orbital_Error(f"{path}: #INDEX has {len(groups)} irreps, file has {n_sym}")
        type_index = []
        for g in range(n_sym):
            text = groups[g].replace("F", "f").replace("I", "i").replace("S", "s").replace("D", "d")
            for c in text:
                if c not in TYPE_LETTERS:
                    raise Start_Orbital_Error(f"{path}: unknown type letter '{c}' in #INDEX")
            if len(text) != n_orb[g]:
                raise Start_Orbital_Error(f"{path}: #INDEX irrep {g + 1} has {len(text)} letters, nOrb {n_orb[g]}")
            type_index.append(text)

    return Orbital_File(n_bas, coefficients, occupations, type_index, title)


def _fmt(v: float) -> str:
    # (1X,ES21.14) as in property_util/inporbfmt.fh; Python writes a 3-digit exponent as E-100, which with a
    # sign is one character too wide for the fixed-format read, so tiny values are written as zero. A value that
    # rounds up to 1e100 is caught on the formatted field itself (version 6: -9.999999999999998e99 passed v5)
    if abs(v) < 1.0e-99:
        v = 0.0
    s = f"{v:21.14E}"
    if not (abs(v) < 1.0e100 and len(s) == 21 and abs(float(s)) < 1.0e100):
        raise Start_Orbital_Error(f"value {v} does not fit the (ES21.14) field of the orbital file")
    return " " + s


def _as_file(C: ndarray) -> ndarray:
    out = zeros(C.shape)
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            out[i, j] = float(_fmt(C[i, j]))
    return out


def write_orbital_file(path, orb: Orbital_File) -> Path:
    path = Path(path)
    path.write_text(_orbital_text(orb))
    return path


def _orbital_text(orb: Orbital_File) -> str:
    n_orb  = orb.n_orb
    if "\n" in orb.title or "\r" in orb.title:
        raise Start_Orbital_Error(f"orbital file title {orb.title!r} holds a line break")
    out    = ["#INPORB 2.2", "#INFO", orb.title]
    out.append(f"{0:8d}{orb.n_sym:8d}{0:8d}")
    out.append("".join(f"{n:8d}" for n in orb.n_bas))
    out.append("".join(f"{n:8d}" for n in n_orb))
    out.append("#ORB")
    for g in range(orb.n_sym):
        C = orb.coefficients[g]
        for j in range(n_orb[g]):
            out.append(f"* ORBITAL{g + 1:5d}{j + 1:5d}")
            for k in range(0, orb.n_bas[g], 5):
                out.append("".join(_fmt(C[i, j]) for i in range(k, min(k + 5, orb.n_bas[g]))))
    if orb.occupations is not None:
        out.append("#OCC")
        out.append("* OCCUPATION NUMBERS")
        for g in range(orb.n_sym):
            o = orb.occupations[g]
            for k in range(0, n_orb[g], 5):
                out.append("".join(_fmt(o[i]) for i in range(k, min(k + 5, n_orb[g]))))
    if orb.type_index is not None:
        out.append("#INDEX")
        for g in range(orb.n_sym):
            out.append("* 1234567890")
            t = orb.type_index[g]
            for k in range(0, n_orb[g], 10):
                out.append(f"{(k // 10) % 10} {t[k:k + 10]}")
    return "\n".join(out) + "\n"


class _Line(str):
    # one input record; after_eq is True when an '=' split it from the record before it (same ';' record)
    after_eq = False


def _input_lines(source) -> List[str]:
    # the input as pymolcas hands it to a module (Tools/pymolcas/emil_grammar.py, molcas_wrapper.py sanitize):
    # ';' ends a record, a record starting with '*' or '//' is a comment to the end of the line, '//' starts a
    # comment, and every '=' becomes a line break, in title lines too. Each record keeps whether an '=' split it
    # from the record before (after_eq). '/*' outside a comment raises (block comments are not read); version 5
    # also raised on '/*' inside a comment
    def read():
        return str(source) if _is_text(source) else Path(source).read_text()
    text = _parsed("the input", source, read)
    out  = []
    for line in text.splitlines():
        records = line.split(";")
        for r in range(len(records)):
            rec  = records[r]
            head = rec.lstrip()
            if head.startswith("*") or head.startswith("//"):
                break
            cut = rec.find("//")
            if cut >= 0:
                rec = rec[:cut]
            if "/*" in rec and not head.startswith(">"):
                raise Start_Orbital_Error(f"{_name(source)}: '/* ... */' block comments are not supported ('{rec.strip()}')")
            pieces = rec.split("=")
            for p in range(len(pieces)):
                x          = _Line(pieces[p])
                x.after_eq = p > 0
                out.append(x)
            if cut >= 0:
                break
    return out


def _module_name(head: str) -> str:
    # '&RASSCF', '&RASSCF &END' -> 'RASSCF'; the whole first word, so '&RASSCF_x' is not &RASSCF
    return head.split()[0][1:].upper() if head.split() else ""


def _module_blocks(lines: List[str], names) -> List[List[str]]:
    # a module's input runs to the next '&' module, '>' EMIL command (emil_grammar.py, ModuleEnd) or 'End of input'
    found = []
    start = None
    for i in range(len(lines)):
        head = lines[i].strip().upper()
        if start is not None and (head.startswith("&") or head.startswith(">") or head.startswith("END OF INPUT")):
            found.append(lines[start + 1:i])
            start = None
        if start is None and head.startswith("&"):
            for k in range(len(names)):
                if _module_name(head) == names[k].upper():
                    start = i
    if start is not None:
        found.append(lines[start + 1:])
    return found


def _template_lines(source) -> List[str]:
    # the records of a template-family input: its modules are among TEMPLATE_MODULES and it holds no EMIL command
    # (a '>' line could copy or rename files, which the module cannot follow)
    lines = _input_lines(source)
    for i in range(len(lines)):
        head = lines[i].strip()
        if head.startswith(">"):
            raise Start_Orbital_Error(f"{_name(source)}: EMIL command '{head}'; {FAMILY}")
        if head.startswith("&") and _module_name(head) not in TEMPLATE_MODULES:
            raise Start_Orbital_Error(
                f"{_name(source)}: module '{head.split()[0]}' is not one of &{', &'.join(TEMPLATE_MODULES)}; {FAMILY}"
            )
    return lines


def _key4(line: str) -> str:
    # the first four characters of a record, upper case, padded with blanks, as Molcas compares keywords
    return line.strip()[:4].upper().ljust(4) if line.strip() else ""


def _is_basis_end(line: str) -> bool:
    # gateway_util/rdctl_seward.f ends the basis block at a line whose first four characters are 'END '
    return _key4(line) == "END "


def _keywords(block: List[str], source="input", module: str = "RASSCF") -> Dict[str, List[int]]:
    # the general keyword scanner of version 5, kept for Shared/projectorb.py; the module itself reads &RASSCF and
    # &SEWARD with _rasscf_keys and _seward_keys (version 6), which accept only the template family.
    # Line numbers of every keyword by its first four characters. Title and FILEORB take the next non-blank line
    # as their value (Get_Ln); text on the keyword line itself is ignored by Molcas, so it raises, and a value
    # holding '=' is cut there by pymolcas, so it raises too. module "RASSCF": rasscf/scan_inp.f skips exactly one
    # raw line after TITL and FILE, so a value after a blank line is also scanned as a keyword: it raises if it
    # starts like a &RASSCF keyword; rasscf/setpos.f then finds the first line starting with a keyword, value lines
    # included, so a value line that starts like a keyword the input sets raises. module "SEWARD": read line by
    # line (gateway_util/rdctl_seward.f), the value lines of Title and Symmetry are consumed, FILEORB is not a
    # keyword there, and the inline basis (Basis set ... End of basis) is not scanned for keywords
    rasscf = module == "RASSCF"
    takes  = ("TITL", "FILE") if rasscf else ("TITL", "SYMM")
    keys   = {}
    i      = 0
    while i < len(block):
        key = _key4(block[i])
        if not key:
            i += 1
            continue
        keys.setdefault(key.rstrip(), []).append(i)
        if key in takes:
            words = block[i].split()
            if len(words) > 1:
                raise Start_Orbital_Error(
                    f"{_name(source)}: '{block[i].strip()}': Molcas ignores text on the {words[0]} line and takes "
                    f"the next line as its value; put the value on its own line (or write '{words[0]} = ...')"
                )
            j = i + 1
            while j < len(block) and not block[j].strip():
                j += 1
            if j >= len(block):
                raise Start_Orbital_Error(f"{_name(source)}: no value after '{block[i].strip()}'")
            if j + 1 < len(block) and getattr(block[j + 1], "after_eq", False):
                raise Start_Orbital_Error(
                    f"{_name(source)}: the value of {words[0]}, '{block[j].strip()} = {block[j + 1].strip()}', holds "
                    f"'=': pymolcas breaks the line there, so '{block[j + 1].strip()}' becomes an input line of its "
                    f"own; write the value without '='"
                )
            if rasscf:
                if j > i + 1 and _key4(block[j]) in RASSCF_KEYWORDS:
                    raise Start_Orbital_Error(
                        f"{_name(source)}: the value '{block[j].strip()}' of {words[0]} follows a blank line; RASSCF "
                        f"skips only the one line after {words[0]} (rasscf/scan_inp.f), so it would also read "
                        f"'{block[j].strip()}' as the keyword {_key4(block[j]).strip()}; remove the blank line"
                    )
                i += 2
            else:
                i = j + 1
            continue
        if not rasscf and key == "BASI":
            j = i + 1
            while j < len(block) and not _is_basis_end(block[j]):
                j += 1
            i = j + 1
            continue
        i += 1
    if rasscf:
        for key in keys:
            if key.ljust(4) not in RASSCF_KEYWORDS:
                continue
            for j in range(len(block)):
                if _key4(block[j]) == key.ljust(4):
                    if j != keys[key][0]:
                        raise Start_Orbital_Error(
                            f"{_name(source)}: the line '{block[j].strip()}' is the value of Title or FILEORB but "
                            f"starts like the keyword {key}; Molcas would read it as that keyword"
                        )
                    break
    return keys


def _after_eq(line) -> bool:
    return getattr(line, "after_eq", False)


def _value_lines(block: List[str], i: int, count: int, source) -> List[int]:
    # the record numbers of the `count` value lines of the keyword at record i: 'Key = value' (pymolcas made the
    # value the next record) or the next non-blank lines. Text on the keyword line, an empty value after '=',
    # a value line starting with '=' and a second '=' in one record raise
    name  = _name(source)
    words = block[i].split()
    if len(words) > 1:
        raise Start_Orbital_Error(
            f"{name}: '{block[i].strip()}': Molcas ignores values on the keyword line and reads the next line; "
            f"write '{words[0]} = {' '.join(words[1:])}' or put the values on the next line"
        )
    out = []
    j   = i + 1
    for k in range(count):
        if k == 0 and j < len(block) and _after_eq(block[j]):
            if not block[j].strip():
                raise Start_Orbital_Error(f"{name}: no value after '{block[i].strip()} ='")
        else:
            while j < len(block) and not block[j].strip() and not _after_eq(block[j]):
                j += 1
            if j >= len(block):
                raise Start_Orbital_Error(f"{name}: '{block[i].strip()}' is missing a value line")
            if _after_eq(block[j]):
                raise Start_Orbital_Error(f"{name}: a value line of '{block[i].strip()}' starts with '='")
        if j + 1 < len(block) and _after_eq(block[j + 1]):
            raise Start_Orbital_Error(
                f"{name}: '{block[j].strip()} = {block[j + 1].strip()}': a second '=' in one record (the value of "
                f"'{block[i].strip()}'); pymolcas would make '{block[j + 1].strip()}' a line of its own"
            )
        out.append(j)
        j += 1
    return out


def _numbers(text: str, count: int, source, what: str) -> List[float]:
    words = text.split()
    try:
        vals = [_to_float(words[k]) for k in range(len(words))]
    except ValueError:
        vals = []
    if len(vals) != count or not all(isfinite(v) for v in vals):
        raise Start_Orbital_Error(f"{_name(source)}: '{what}' needs {count} number(s), got '{text.strip()}'")
    return vals


def _rasscf_keys(block: List[str], source) -> Dict[str, List[int]]:
    # &RASSCF of the template family: every record is an accepted keyword (ACCEPTED_RASSCF) or one of its value
    # lines; anything else raises, a keyword given twice raises (setpos.f would take the first). CIRoot takes one
    # line, plus a roots line and, for more than one root, a weights line, unless its third number is 1
    name = _name(source)
    keys = {}
    i    = 0
    while i < len(block):
        if not block[i].strip():
            i += 1
            continue
        if _after_eq(block[i]):
            raise Start_Orbital_Error(f"{name}: '{block[i].strip()}' in &RASSCF follows a second '=' in one record")
        key = _key4(block[i]).rstrip()
        if key not in ACCEPTED_RASSCF:
            raise Start_Orbital_Error(
                f"{name}: '{block[i].strip()}' in &RASSCF is not an accepted keyword (accepted: {RASSCF_NAMES}); "
                f"{FAMILY}"
            )
        if key in keys:
            raise Start_Orbital_Error(
                f"{name}: &RASSCF gives '{block[i].strip()}' twice; RASSCF reads the first and ignores the other "
                f"(setpos.f); give it once"
            )
        keys[key] = [i]
        kind      = ACCEPTED_RASSCF[key]
        count     = 1
        if kind == "ciroot":
            first = _ints(block[_value_lines(block, i, 1, source)[0]], source, block[i].strip())
            if not (len(first) == 3 and first[2] == 1):
                count = 2 if len(first) < 1 or first[0] <= 1 else 3
        lines = _value_lines(block, i, count, source)
        text  = block[lines[0]]
        if kind == "reals3":
            _numbers(text, 3, source, block[i].strip())
        elif kind == "real":
            _numbers(text, 1, source, block[i].strip())
        elif kind == "int" and len(_ints(text, source, block[i].strip())) != 1:
            raise Start_Orbital_Error(f"{name}: '{block[i].strip()}' needs one whole number, got '{text.strip()}'")
        elif kind == "path" and _key4(text) in RASSCF_KEYWORDS:
            raise Start_Orbital_Error(
                f"{name}: the FileOrb value '{text.strip()}' starts like the &RASSCF keyword {_key4(text).strip()}; "
                f"Molcas could read it as that keyword (rasscf/scan_inp.f, setpos.f)"
            )
        i = lines[-1] + 1
    return keys


def _seward_keys(block: List[str], source) -> Dict[str, List[int]]:
    # &SEWARD of the template family (ACCEPTED_SEWARD), read record by record as rdctl_seward.f does; any other
    # record raises, among them everything that changes the basis or the symmetry in another way (Coord, Group,
    # XBAS, ZMAT, RICD, Cartesian, End before the end of the section)
    name = _name(source)
    keys = {}
    i    = 0
    while i < len(block):
        if not block[i].strip():
            i += 1
            continue
        if _after_eq(block[i]):
            raise Start_Orbital_Error(f"{name}: '{block[i].strip()}' in &SEWARD follows a second '=' in one record")
        key = _key4(block[i]).rstrip()
        if key not in ACCEPTED_SEWARD:
            raise Start_Orbital_Error(
                f"{name}: '{block[i].strip()}' in &SEWARD is not an accepted keyword (accepted: Title, Symmetry, "
                f"Basis set, Expert, Finite, NoPack, RX2C); {FAMILY}"
            )
        if key in keys:
            raise Start_Orbital_Error(f"{name}: &SEWARD gives '{block[i].strip()}' twice; give it once (one atom)")
        keys[key] = [i]
        kind      = ACCEPTED_SEWARD[key]
        if kind == "flag":
            if len(block[i].split()) > 1 or (i + 1 < len(block) and _after_eq(block[i + 1])):
                raise Start_Orbital_Error(f"{name}: '{block[i].strip()}' in &SEWARD takes no value")
            i += 1
        elif kind == "line":
            i = _value_lines(block, i, 1, source)[-1] + 1
        else:
            j = i + 1
            while j < len(block) and not _is_basis_end(block[j]):
                j += 1
            if j >= len(block):
                raise Start_Orbital_Error(f"{name}: no 'End of basis' after '{block[i].strip()}'")
            i = j + 1
    return keys


def _value(block: List[str], i: int, source) -> str:
    # Molcas reads a keyword's value from the next line and ignores the rest of the keyword line itself,
    # so numbers there mean the input does not say what its author meant
    words = block[i].split()
    if len(words) > 1:
        raise Start_Orbital_Error(
            f"{_name(source)}: '{block[i].strip()}': Molcas ignores values on the keyword line and reads the next "
            f"line; write '{words[0]} = {' '.join(words[1:])}' or put the values on the next line"
        )
    j = i + 1
    while j < len(block) and not block[j].strip():
        j += 1
    if j >= len(block):
        raise Start_Orbital_Error(f"{_name(source)}: no value after '{block[i].strip()}'")
    return block[j]


def _ints(text: str, source, what: str) -> List[int]:
    # the Fortran list-directed integers the templates use: values separated by blanks or by one comma, 'r*c' for
    # r copies of c. A null value (',,', a leading or trailing comma, 'r*'), '/', a sign on r, '_' and anything
    # else raise, and so do more than MAX_INTS values, checked before a repeat is expanded (version 6; version 5
    # read '3,,6' as 3 6, where Fortran leaves the middle value unchanged)
    t    = text.strip()
    bad  = t.startswith(",") or t.endswith(",") or re.search(r",\s*,", t) is not None
    out  = []
    toks = t.replace(",", " ").split()
    for k in range(len(toks)):
        if bad:
            break
        m = _REPEAT.match(toks[k])
        if m and 1 <= int(m.group(1)) <= MAX_INTS - len(out):
            out += [int(m.group(2))] * int(m.group(1))
        elif _INT.match(toks[k]) and len(out) < MAX_INTS:
            out.append(int(toks[k]))
        else:
            bad = True
    if bad:
        raise Start_Orbital_Error(f"{_name(source)}: '{what}' needs whole numbers, got '{text.strip()}'")
    return out


def _seward(source):
    # the one &SEWARD section of the input and its keywords (&GATEWAY is not in the template family)
    blocks = _module_blocks(_template_lines(source), ["SEWARD"])
    if len(blocks) != 1:
        raise Start_Orbital_Error(f"{_name(source)}: {len(blocks)} &SEWARD sections; the template family has one")
    keys = _seward_keys(blocks[0], source)
    if "BASI" not in keys:
        raise Start_Orbital_Error(f"{_name(source)}: no 'Basis set' in &SEWARD")
    return blocks[0], keys


def _seward_block(source) -> List[str]:
    return _seward(source)[0]


def read_symmetry(source) -> str:
    block, keys = _seward(source)
    if "SYMM" not in keys:
        return ""
    return " ".join(_value(block, keys["SYMM"][0], source).split()).lower()


def read_inline_basis(source) -> List[ndarray]:
    return _basis_data(source)[1]


def _basis_data(source):
    block, keys    = _seward(source)
    z, shells, xyz = _parsed("the basis block", source, lambda: _inline_block(block, keys["BASI"][0], source))
    if any(v != 0.0 for v in xyz):
        raise Start_Orbital_Error(f"{_name(source)}: the atom is at {xyz}; the template family has it at the origin")
    return z, shells


def _basis_record(body: List[str], pos: int, count: int, what: str, source):
    # one Fortran list-directed read of `count` numbers: it starts on a new line and takes whole lines; numbers
    # left over on its last line raise (Molcas would skip them, the generated block has none)
    words = []
    while len(words) < count:
        if pos >= len(body):
            raise Start_Orbital_Error(f"{_name(source)}: the basis block ends inside {what}")
        words += body[pos].split()
        pos   += 1
    if len(words) > count:
        raise Start_Orbital_Error(
            f"{_name(source)}: '{body[pos - 1].strip()}': {len(words) - count} number(s) more than {what} takes; the "
            f"generated basis block starts each record on a new line"
        )
    return words, pos


def _whole(token: str, source, what: str) -> int:
    if not _INT.match(token):
        raise Start_Orbital_Error(f"{_name(source)}: {what}: '{token}' is not a whole number")
    return int(token)


def _inline_block(block: List[str], i_basis: int, source):
    # the inline basis as parsing.format_basis_block writes it, record by record: 'Z l_max', then per shell
    # 'n_prim n_contracted', the exponents, one row of the contraction matrix per primitive; then one centre line,
    # a label and three coordinates. Any other line (Charge, Nuclear, Spherical, Cartesian, a unit, a second centre)
    # raises (version 6; version 5 read the numbers as one flat sequence and skipped some keywords)
    name = _name(source)
    j    = i_basis + 1
    while j < len(block) and not block[j].strip():
        j += 1
    if j >= len(block) or "/inline" not in block[j].replace(" ", "").lower():
        raise Start_Orbital_Error(f"{name}: the basis block is not an inline basis ('/ inline')")
    end = j + 1
    while end < len(block) and not _is_basis_end(block[end]):
        end += 1
    if end >= len(block):
        raise Start_Orbital_Error(f"{name}: no 'End of basis' after the inline basis")
    body       = [block[k] for k in range(j + 1, end) if block[k].strip()]
    head, pos  = _basis_record(body, 0, 2, "the line 'nuclear charge, l_max'", source)
    z          = _to_float(head[0])
    l_max      = _whole(head[1], source, "l_max")
    if not (isfinite(z) and z >= 1.0 and z == int(z)):
        raise Start_Orbital_Error(f"{name}: nuclear charge {head[0]}: the template family has a whole Z >= 1")
    if l_max < 0:
        raise Start_Orbital_Error(f"{name}: l_max {l_max} in the inline basis")
    shells = []
    for l in range(l_max + 1):
        dims, pos = _basis_record(body, pos, 2, f"the size line of shell l={l}", source)
        n_prim    = _whole(dims[0], source, f"shell l={l}")
        n_con     = _whole(dims[1], source, f"shell l={l}")
        if n_prim < 0 or n_con < 0:
            raise Start_Orbital_Error(f"{name}: shell l={l}: {n_prim} primitives, {n_con} functions")
        words, pos = _basis_record(body, pos, n_prim, f"the exponents of shell l={l}", source)
        exps       = [_to_float(words[k]) for k in range(n_prim)]
        coef       = zeros((n_prim, n_con))
        for p in range(n_prim):
            row, pos = _basis_record(body, pos, n_con, f"row {p + 1} of the contraction matrix of shell l={l}", source)
            for c in range(n_con):
                coef[p, c] = _to_float(row[c])
        if n_con != n_prim or not (coef == eye(n_prim)).all():
            raise Start_Orbital_Error(f"{name}: shell l={l} is contracted; only uncontracted shells are supported")
        shells.append(array(exps, dtype=float64))
    rest = body[pos:]
    if len(rest) != 1 or len(rest[0].split()) != 4:
        if not rest:
            what = "no centre line"
        elif len(rest[0].split()) == 4:
            what = f"'{rest[1].strip()}' after the centre line"
        else:
            what = f"'{rest[0].strip()}'"
        raise Start_Orbital_Error(
            f"{name}: after the shells the basis block holds exactly one centre line (label x y z): {what} is not "
            f"supported; {FAMILY}"
        )
    words = rest[0].split()
    xyz   = tuple(_to_float(words[c]) for c in range(1, 4))
    if not all(isfinite(v) for v in xyz):
        raise Start_Orbital_Error(f"{name}: centre '{rest[0].strip()}': a coordinate is not finite")
    return z, shells, xyz


def _rasscf_block(source):
    blocks = _module_blocks(_template_lines(source), ["RASSCF"])
    if not blocks:
        raise Start_Orbital_Error(f"{_name(source)}: no &RASSCF section")
    return blocks[0], len(blocks)


def _rasscf(source):
    # the one &RASSCF section and its keywords; a second &RASSCF section raises (it would start from the first
    # one's orbitals), and so does any keyword outside ACCEPTED_RASSCF
    block, count = _rasscf_block(source)
    if count > 1:
        raise Start_Orbital_Error(
            f"{_name(source)}: {count} &RASSCF sections; the module reads one, and a later section would start from "
            f"the orbitals of the one before"
        )
    return block, _rasscf_keys(block, source)


def rasscf_spaces(source, n_irreps: int) -> Dict[str, List[int]]:
    # the orbital spaces of the job's &RASSCF section. Empty when it names none: RASSCF then takes the
    # spaces from the start file's #INDEX (proc_inp.f, iOrbData = 3); otherwise unnamed spaces are 0
    block, keys = _rasscf(source)
    found       = {}
    for key in SPACE_KEYWORDS:
        if key not in keys:
            continue
        i    = keys[key][0]
        vals = _ints(_value(block, i, source), source, block[i].strip())
        if len(vals) != n_irreps:
            raise Start_Orbital_Error(
                f"{_name(source)}: '{block[i].strip()}' gives {len(vals)} numbers {vals}, the symmetry has {n_irreps} irreps"
            )
        if any(v < 0 for v in vals):
            raise Start_Orbital_Error(f"{_name(source)}: '{block[i].strip()}' gives a negative number {vals}")
        found[SPACE_KEYWORDS[key]] = vals
    return _complete_spaces(found, n_irreps)


def _complete_spaces(spaces: Dict[str, List[int]], n_irreps: int) -> Dict[str, List[int]]:
    if not spaces:
        return {}
    out = dict(spaces)
    for code in OCCUPIED_TYPES:
        out.setdefault(code, [0] * n_irreps)
    return out


def _one_int(block, keys, key, source) -> Optional[int]:
    # Spin, Symmetry and Charge are read as one integer (proc_inp.f, Read(Line,*)); more numbers raise
    if key not in keys:
        return None
    i    = keys[key][0]
    vals = _ints(_value(block, i, source), source, block[i].strip())
    if len(vals) != 1:
        raise Start_Orbital_Error(f"{_name(source)}: '{block[i].strip()}' needs one whole number, got {vals}")
    return vals[0]


def _next_line(block: List[str], i: int, source) -> int:
    j = i + 1
    while j < len(block) and not block[j].strip():
        j += 1
    if j >= len(block):
        raise Start_Orbital_Error(f"{_name(source)}: CIRoot is missing a line")
    return j


def read_state(source) -> Dict[str, object]:
    # what the input says about the electronic state; None where the input does not say (a Molcas default)
    z, _        = _basis_data(source)
    n_irreps    = len(irrep_labels(read_symmetry(source)))
    block, keys = _rasscf(source)
    state       = {"nuclear charge": z}
    state["spin"] = _one_int(block, keys, "SPIN", source)
    if state["spin"] is not None and state["spin"] < 1:
        raise Start_Orbital_Error(f"{_name(source)}: Spin {state['spin']}: the multiplicity is at least 1")
    state["state symmetry"] = _one_int(block, keys, "SYMM", source)
    if state["state symmetry"] is not None and not 1 <= state["state symmetry"] <= n_irreps:
        raise Start_Orbital_Error(
            f"{_name(source)}: state Symmetry {state['state symmetry']}: the symmetry has irreps 1 to {n_irreps}"
        )
    state["charge"]           = _one_int(block, keys, "CHAR", source)
    state["active electrons"] = None
    if "NACT" in keys:
        # proc_inp.f: three numbers (electrons, RAS1 holes, RAS3 electrons), or one, then 0 0
        i    = keys["NACT"][0]
        vals = _ints(_value(block, i, source), source, block[i].strip())
        if len(vals) not in (1, 3) or any(v < 0 for v in vals):
            raise Start_Orbital_Error(
                f"{_name(source)}: '{block[i].strip()}' needs one number or three (electrons, RAS1 holes, RAS3 "
                f"electrons), none negative; got {vals}"
            )
        state["active electrons"] = tuple(vals) if len(vals) == 3 else (vals[0], 0, 0)
    state["roots"] = None
    if "CIRO" in keys:
        # proc_inp.f: nroots lroots [1 = all, equal weights]; otherwise a line of root numbers and, for more
        # than one root, a line of integer weights (each weight / their sum). Molcas ignores numbers beyond
        # those it reads; here they raise, as does a third field other than 0 or 1
        i    = keys["CIRO"][0]
        vals = _ints(_value(block, i, source), source, block[i].strip())
        if len(vals) not in (2, 3):
            raise Start_Orbital_Error(f"{_name(source)}: CIRoot {vals}: needs nroots lroots, or nroots lroots 1")
        n, lroots = vals[0], vals[1]
        if n < 1 or lroots < n:
            raise Start_Orbital_Error(f"{_name(source)}: CIRoot {vals}: needs 1 <= nroots <= lroots")
        if len(vals) == 3 and vals[2] not in (0, 1):
            raise Start_Orbital_Error(f"{_name(source)}: CIRoot {vals}: the third number is 1 (equal weights) or absent")
        if len(vals) == 3 and vals[2] == 1:
            roots   = tuple(range(1, n + 1))
            weights = tuple(Fraction(1, n) for _ in range(n))
        else:
            j     = _next_line(block, _next_line(block, i, source), source)
            roots = tuple(_ints(block[j], source, "CIRoot roots"))
            if len(roots) != n:
                raise Start_Orbital_Error(f"{_name(source)}: CIRoot gives {len(roots)} root numbers for {n} roots")
            if len(set(roots)) != n or min(roots) < 1 or max(roots) > lroots:
                raise Start_Orbital_Error(f"{_name(source)}: CIRoot root numbers {list(roots)}: must be distinct, 1 to {lroots}")
            if n == 1:
                weights = (Fraction(1),)
            else:
                # Molcas accepts a weight of 0 (a root solved but not averaged); a negative weight or all zero raise
                j2 = _next_line(block, j, source)
                w  = _ints(block[j2], source, "CIRoot weights")
                if len(w) != n or min(w) < 0 or sum(w) <= 0:
                    raise Start_Orbital_Error(f"{_name(source)}: CIRoot weights '{block[j2].strip()}' for {n} roots")
                weights = tuple(Fraction(w[k], sum(w)) for k in range(n))
        state["roots"] = (n, lroots, roots, tuple(str(x) for x in weights))
    return state


def _space_sums(spaces: Dict[str, List[int]]) -> Dict[str, int]:
    return {code: sum(spaces.get(code, [])) for code in OCCUPIED_TYPES}


def _effective_state(source, spaces: Dict[str, List[int]], n_irreps: int) -> Dict[str, object]:
    # the state RASSCF will solve for, from the input and the orbital spaces it will run with (rasscf/proc_inp.f
    # lines 1758-1820 for Nactel and Charge, 1840-1880 Spin, 2054-2075 state symmetry; rasscf_init.f for the
    # roots): a field the input leaves out takes the value Molcas derives, except Spin, which Molcas takes from
    # the runfile or guesses, so it must be given. The result is checked for consistency
    raw         = read_state(source)
    _, keys     = _rasscf(source)
    z           = raw["nuclear charge"]
    ze          = int(z + 0.5)
    s           = _space_sums(spaces)
    core        = s["f"] + s["i"]
    nash        = s["1"] + s["2"] + s["3"]
    name        = _name(source)
    eff         = {"nuclear charge": z}
    how         = {}
    if raw["spin"] is None:
        raise Start_Orbital_Error(
            f"{name}: no Spin in &RASSCF; RASSCF would take it from the runfile or guess it (proc_inp.f); give it"
        )
    if raw["active electrons"] is not None:
        nact, nh1, ne3 = raw["active electrons"]
        if raw["charge"] is not None:
            if "INAC" in keys or n_irreps > 1:
                derived = ze - 2 * core - nact
                if raw["charge"] != derived:
                    raise Start_Orbital_Error(
                        f"{name}: Charge {raw['charge']}, but nuclear charge {z}, {core} frozen + inactive orbitals and "
                        f"Nactel {nact} make the charge {derived}; RASSCF ignores Charge here (proc_inp.f, CHARGE and "
                        f"NACTEL with INACTIVE or symmetry) and uses {derived}"
                    )
                how["charge"] = "given, agrees with Nactel and the spaces"
            else:
                raise Start_Orbital_Error(
                    f"{name}: Charge and Nactel without Inactive and without symmetry: RASSCF then derives Inactive "
                    f"from them (proc_inp.f), which the module does not follow; give Inactive"
                )
        else:
            how["charge"] = "derived from Nactel and the spaces"
        charge = ze - 2 * core - nact
        how["active electrons"] = "given"
    else:
        charge = raw["charge"] if raw["charge"] is not None else 0
        nact   = ze - charge - 2 * core
        nh1    = 0
        ne3    = 0
        how["charge"]           = "given" if raw["charge"] is not None else "default 0"
        how["active electrons"] = "derived from the charge and the spaces"
    if nact < 0 or nact > 2 * nash:
        raise Start_Orbital_Error(
            f"{name}: {nact} active electrons (nuclear charge {z}, charge {charge}, {core} frozen + inactive orbitals) "
            f"do not fit {nash} active orbitals"
        )
    if nh1 > 2 * s["1"] or ne3 > 2 * s["3"]:
        raise Start_Orbital_Error(
            f"{name}: Nactel asks for {nh1} RAS1 holes and {ne3} RAS3 electrons with {s['1']} RAS1 and {s['3']} RAS3 orbitals"
        )
    spin2 = raw["spin"] - 1
    if spin2 > nact or (nact - spin2) % 2 != 0 or spin2 > 2 * nash - nact:
        raise Start_Orbital_Error(
            f"{name}: Spin {raw['spin']} is not possible with {nact} electrons in {nash} active orbitals"
        )
    if raw["state symmetry"] is not None:
        sym = raw["state symmetry"]
        how["state symmetry"] = "given"
    else:
        # proc_inp.f: 1, except for high spin (Spin = number of active orbitals + 1): the product of the irreps
        # holding an odd number of active orbitals
        sym0 = 0
        if raw["spin"] == nash + 1:
            for g in range(n_irreps):
                n_g = spaces["1"][g] + spaces["2"][g] + spaces["3"][g]
                if n_g % 2 == 1:
                    sym0 = sym0 ^ g
        sym = sym0 + 1
        how["state symmetry"] = "derived (Molcas default)"
    roots = raw["roots"] if raw["roots"] is not None else (1, 1, (1,), ("1",))
    how["roots"] = "given" if raw["roots"] is not None else "default (CIRoot 1 1 1)"
    eff["charge"]           = charge
    eff["active electrons"] = (nact, nh1, ne3)
    eff["spin"]             = raw["spin"]
    eff["state symmetry"]   = sym
    eff["roots"]            = (roots[0], roots[2], roots[3])
    eff["lroots"]           = roots[1]
    eff["how"]              = how
    return eff


def _compare_states(reference_basis, new_basis, spaces: Dict[str, List[int]], n_irreps: int) -> List[str]:
    # the state each input describes, as RASSCF will run it with the given orbital spaces (the reference's #INDEX,
    # which both inputs' spaces were checked against); every field compared. The CIRoot search size (lroots) is
    # not compared: it does not change which roots are averaged with which weights
    if not (_is_input(reference_basis) and _is_input(new_basis)):
        return ["not compared: the reference and the job must both be given as Molcas inputs"]
    states = {"reference": _effective_state(reference_basis, spaces, n_irreps),
              "job":       _effective_state(new_basis, spaces, n_irreps)}
    out    = []
    for who in states:
        e = states[who]
        out.append(f"{who} input: nuclear charge {e['nuclear charge']}, charge {e['charge']} ({e['how']['charge']}), "
                   f"active electrons {e['active electrons']} ({e['how']['active electrons']}), spin {e['spin']}, "
                   f"state symmetry {e['state symmetry']} ({e['how']['state symmetry']}), roots {e['roots'][1]} weights "
                   f"{list(e['roots'][2])} ({e['how']['roots']}), CIRoot search size {e['lroots']}")
    bad = []
    for k in range(len(STATE_FIELDS)):
        f    = STATE_FIELDS[k]
        a, b = states["reference"][f], states["job"][f]
        if a != b:
            bad.append(f"{f}: reference {a}, job {b}")
    if bad:
        raise Start_Orbital_Error("the job input and the reference input do not describe the same state: " + "; ".join(bad))
    if states["reference"]["lroots"] != states["job"]["lroots"]:
        out.append(f"CIRoot search size differs (reference {states['reference']['lroots']}, job "
                   f"{states['job']['lroots']}); not part of the state")
    return ["same state in both inputs (" + ", ".join(STATE_FIELDS) + ")"] + out


def _job_spaces(new_basis, job_spaces, n_irreps: int):
    given = None
    if job_spaces is not None:
        given = {}
        for code in job_spaces:
            if code not in list(OCCUPIED_TYPES + "d"):
                raise Start_Orbital_Error(f"job_spaces: unknown space '{code}' (use the letters of '{OCCUPIED_TYPES}d')")
            try:
                vals = [int(v) for v in job_spaces[code]]
                ok   = all(vals[k] == job_spaces[code][k] and vals[k] >= 0 for k in range(len(vals)))
            except (TypeError, ValueError) as e:
                raise Start_Orbital_Error(f"job_spaces['{code}']: {e}") from e
            if not ok:
                raise Start_Orbital_Error(f"job_spaces['{code}'] = {list(job_spaces[code])}: whole numbers >= 0 only")
            if len(vals) != n_irreps:
                raise Start_Orbital_Error(f"job_spaces['{code}'] has {len(vals)} numbers, the symmetry has {n_irreps} irreps")
            given[code] = vals
        given = _complete_spaces(given, n_irreps)
    if _is_input(new_basis):
        read = rasscf_spaces(new_basis, n_irreps)
        if given is not None and given != read:
            raise Start_Orbital_Error(f"job_spaces {given} differ from the job input's &RASSCF ({read or 'no space keywords'})")
        return read, "the job input's &RASSCF"
    if given is None:
        raise Start_Orbital_Error(
            "the job's orbital spaces are unknown: pass job_spaces (rasscf_spaces of the job input, {} if it "
            "names none) or pass the job input itself as new_basis"
        )
    return given, "job_spaces given by the caller"


def _count_message(label, l, k, r, w, have, rank, sv_min, noise) -> str:
    shape = f"{r} radial functions " + ("in" if r * w == k else "but not in") + f" all {w} components"
    return (
        f"irrep {label}: the new basis cannot hold the occupied orbitals of l={l}: {k} orbitals ({shape}) span only "
        f"{rank} independent directions in its {have} l={l} primitives x {w} components (smallest singular value "
        f"{sv_min:.1e}, rounding level {noise:.1e})"
    )


def _rows(blocks, l: int) -> List[int]:
    for i in range(len(blocks)):
        if blocks[i][0] == l:
            return list(range(blocks[i][1], blocks[i][1] + (2 * l + 1) * blocks[i][2]))
    return []


def _l_of(blocks, i: int) -> int:
    return blocks[i][0]


def _rounding_level(X_l, S_l, C_l, Y_l, s, n_a_l) -> float:
    # first-order rounding level of the projection Y_l = X_l^T S_l C_l of one l: the error bound of the two
    # products, plus the error of X_l itself (S^(-1/2) has a relative condition of about kappa(S) = s_max/s_min)
    n_b_l = X_l.shape[0]
    prod  = float(norm(np_abs(X_l.T) @ np_abs(S_l) @ np_abs(C_l), 2)) if C_l.size else 0.0
    y     = float(norm(Y_l, 2)) if Y_l.size else 0.0
    return EPS * ((n_a_l + n_b_l) * prod + n_b_l * float(s[-1] / s[0]) * y)


def _space_part(Yk, Ph, noise, label, code, l):
    # the earlier spaces taken out (twice), Lowdin = polar factor P Q^T of the SVD, then taken out once more and
    # made orthonormal again, so the spaces are orthogonal to rounding whatever the smallest singular value
    Yk        = _remove(Yk, Ph)
    P, sv, Qt = svd(Yk, full_matrices=False)
    if not sv[-1] > noise:
        what = f"l={l} part of the " if l is not None else ""
        raise Start_Orbital_Error(
            f"irrep {label}: the {what}{Yk.shape[1]} reference '{code}' orbitals, projected onto the new basis with "
            f"the earlier spaces taken out, span only {int((sv > noise).sum())} independent directions (smallest "
            f"singular value {sv[-1]:.1e}, rounding level {noise:.1e}): the new basis cannot hold them"
        )
    Z, sv2 = _polar(_remove(P @ Qt, Ph))
    if not sv2[-1] > 0.5:
        raise Start_Orbital_Error(
            f"irrep {label}: the reference '{code}' orbitals, made orthonormal, still lie inside the earlier spaces "
            f"after the second pass (smallest singular value {sv2[-1]:.2e}): numerical breakdown"
        )
    return Z, sv


def _default_symmetry(*bases) -> str:
    for k in range(len(bases)):
        if _is_input(bases[k]):
            return read_symmetry(bases[k])
    return "xyz"


def project_start_orbitals(
    reference: Orbital_File,
    reference_basis,
    new_basis,
    symmetry: Optional[str] = None,
    *,
    job_spaces: Optional[Dict[str, List[int]]] = None,
    ortho_tol: float        = 1.0e-6,
    ref_ortho_tol: float    = 1.0e-6,
    makeup_tol: float       = 1.0e-2,
    title: Optional[str]    = None,
):
    # a failure of a numpy routine (on non-finite numbers, say) is reported like every other refusal; these named
    # exceptions only, not every possible error
    try:
        return _project_start_orbitals(reference, reference_basis, new_basis, symmetry, job_spaces, ortho_tol,
                                       ref_ortho_tol, makeup_tol, title)
    except (LinAlgError, ZeroDivisionError, OverflowError, FloatingPointError) as e:
        raise Start_Orbital_Error(f"numerical failure while projecting: {type(e).__name__}: {e}") from e


def _project_start_orbitals(reference, reference_basis, new_basis, symmetry, job_spaces, ortho_tol, ref_ortho_tol,
                            makeup_tol, title):
    if symmetry is None:
        symmetry = _default_symmetry(new_basis, reference_basis)
    labels = irrep_labels(symmetry)
    for b in (reference_basis, new_basis):
        if _is_input(b) and irrep_labels(read_symmetry(b)) != labels:
            raise Start_Orbital_Error(f"{_name(b)}: symmetry '{read_symmetry(b)}' differs from '{symmetry}'")
    shells_a             = shell_exponents(reference_basis)
    shells_b             = shell_exponents(new_basis)
    _, blocks_a, sizes_a = irrep_layout(shells_a, symmetry)
    _, blocks_b, sizes_b = irrep_layout(shells_b, symmetry)

    if reference.n_sym != len(labels) or list(reference.n_bas) != sizes_a:
        raise Start_Orbital_Error(
            f"reference file has nBas {reference.n_bas}, the reference basis with symmetry '{symmetry}' "
            f"gives {sizes_a}: wrong basis, wrong symmetry or a contracted/Cartesian basis"
        )
    if reference.type_index is None:
        raise Start_Orbital_Error("reference file has no #INDEX section: cannot tell occupied from virtual orbitals")

    quality           = Projection_Quality(labels)
    job_spaces, where = _job_spaces(new_basis, job_spaces, len(labels))
    if job_spaces:
        bad = []
        for code in OCCUPIED_TYPES:
            ref_counts = [reference.type_index[g].count(code) for g in range(len(labels))]
            if ref_counts != job_spaces[code]:
                bad.append(f"'{code}' reference {ref_counts}, job {job_spaces[code]}")
        if bad:
            raise Start_Orbital_Error(
                "the job's &RASSCF orbital spaces differ from the reference's #INDEX, and RASSCF takes the start "
                "orbitals by position: " + "; ".join(bad)
            )
        quality.spaces_source = where + ", checked against the reference"
    else:
        quality.spaces_source = "none in " + where + ": RASSCF reads them from the file's #INDEX (the reference's)"
    ref_spaces = {code: [reference.type_index[g].count(code) for g in range(len(labels))] for code in OCCUPIED_TYPES}
    if _is_input(reference_basis):
        # the reference input's own spaces, where it names them, must be the ones its orbital file was made with
        named = rasscf_spaces(reference_basis, len(labels))
        if named:
            bad = [f"'{code}' input {named[code]}, file {ref_spaces[code]}" for code in OCCUPIED_TYPES
                   if named[code] != ref_spaces[code]]
            if bad:
                raise Start_Orbital_Error(
                    f"{_name(reference_basis)}: the reference input's &RASSCF orbital spaces differ from the reference "
                    f"orbital file's #INDEX (wrong file for this input?): " + "; ".join(bad)
                )
    quality.state = _compare_states(reference_basis, new_basis, ref_spaces, len(labels))

    new_C   = []
    new_occ = []
    new_typ = []
    for g in range(len(labels)):
        n_a, n_b = sizes_a[g], sizes_b[g]
        S_aa     = _irrep_matrix(shells_a, blocks_a[g], n_a, shells_a, blocks_a[g], n_a, radial_overlap)
        S_bb     = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_b, blocks_b[g], n_b, radial_overlap)
        S_ba     = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_a, blocks_a[g], n_a, radial_overlap)
        T_bb     = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_b, blocks_b[g], n_b, radial_kinetic)
        C_ref    = reference.coefficients[g]
        types    = reference.type_index[g]
        occ_ref  = reference.occupations[g] if reference.occupations is not None else zeros(len(types))

        ref_err              = float(np_abs(C_ref.T @ S_aa @ C_ref - eye(C_ref.shape[1])).max()) if C_ref.shape[1] else 0.0
        quality.ref_ortho[g] = ref_err
        if not ref_err <= ref_ortho_tol:
            raise Start_Orbital_Error(
                f"irrep {labels[g]}: reference orbitals are not orthonormal in the reference basis "
                f"(max |C'SC - 1| = {ref_err:.2e}); the basis does not match the orbital file"
            )

        order = []
        for c in range(len(OCCUPIED_TYPES)):
            for i in range(len(types)):
                if types[i] == OCCUPIED_TYPES[c]:
                    order.append(i)
        n_occ = len(order)
        if n_occ > n_b:
            raise Start_Orbital_Error(f"irrep {labels[g]}: {n_occ} occupied orbitals but only {n_b} new basis functions")

        if job_spaces and "d" in job_spaces:
            d = job_spaces["d"][g]
            if not 0 <= d <= n_b - n_occ:
                raise Start_Orbital_Error(
                    f"irrep {labels[g]}: Deleted {d}, but the new basis has {n_b - n_occ} orbitals beyond the "
                    f"{n_occ} occupied ones"
                )

        if n_b == 0:
            quality.l_weights[g]    = zeros((0, 0))
            quality.virtual_rule[g] = "none"
            new_C.append(zeros((0, 0)))
            new_occ.append(zeros(0))
            new_typ.append("")
            continue

        X, XtS, lam           = _irrep_metric_parts(shells_b, blocks_b[g], n_b)
        quality.lambda_min[g] = lam

        # the projections in S-orthonormal coordinates of the new basis (P_B phi = X Y). S_BA is block-diagonal
        # in l. An l-pure reference (every orbital within PURE_TOL of one l) is projected per l: each orbital
        # only through its own l, so its rounding noise in the other l is dropped instead of being enlarged
        # where the new basis holds its own l badly (Cr with 5 s primitives: an active s orbital came out 89 % d)
        C_occ = C_ref[:, order]
        W_ref = _l_weights(C_occ, S_aa, blocks_a[g]) if n_occ else zeros((0, len(blocks_a[g])))
        pure  = n_occ == 0 or _l_pure(W_ref)
        main  = [_l_of(blocks_a[g], int(W_ref[k].argmax())) for k in range(n_occ)]
        ls    = sorted(set(main)) if pure else sorted(set(blocks_a[g][i][0] for i in range(len(blocks_a[g]))))
        Y     = zeros((n_b, n_occ))
        noise = {}
        for i in range(len(ls)):
            l      = ls[i]
            cols   = [k for k in range(n_occ) if main[k] == l] if pure else list(range(n_occ))
            rows_a = _rows(blocks_a[g], l)
            rows_b = _rows(blocks_b[g], l)
            if not cols or not rows_a:
                continue
            if not rows_b:
                if pure:
                    raise Start_Orbital_Error(
                        f"irrep {labels[g]}: the new basis has no l={l} shell for the {len(cols)} occupied l={l} orbitals"
                    )
                continue
            s, _     = _radial_metric(shells_b[l], l)
            Y_l      = X[ix_(rows_b, rows_b)].T @ S_ba[ix_(rows_b, rows_a)] @ C_occ[ix_(rows_a, cols)]
            noise[l] = _rounding_level(X[ix_(rows_b, rows_b)], S_ba[ix_(rows_b, rows_a)], C_occ[ix_(rows_a, cols)], Y_l, s, len(rows_a))
            Y[ix_(rows_b, cols)] = Y_l
        held                  = (Y * Y).sum(axis=0)
        quality.rank_noise[g] = noise
        quality.route[g]      = "per l" if pure else "mixed l"
        # the dropped part, as a fraction of each orbital's norm: the other l-weights summed directly, not 1 minus
        # the largest (which mixes in the norm's own rounding and can come out negative)
        quality.offl_removed[g] = 0.0
        if pure:
            for k in range(n_occ):
                m     = int(W_ref[k].argmax())
                other = 0.0
                for j in range(W_ref.shape[1]):
                    if j != m:
                        other += float(W_ref[k, j])
                quality.offl_removed[g] = max(quality.offl_removed[g], other / float(W_ref[k].sum()))

        Phi = zeros((n_b, n_occ))
        if pure:
            # each l must hold its own occupied orbitals, whatever their m
            for i in range(len(ls)):
                l    = ls[i]
                cols = [k for k in range(n_occ) if main[k] == l]
                rows = _rows(blocks_b[g], l)
                sv   = svd(Y[ix_(rows, cols)], compute_uv=False)
                rank = int((sv > noise[l]).sum())
                if rank < len(cols):
                    rows_a = _rows(blocks_a[g], l)
                    nl     = len(rows_a) // (2 * l + 1)
                    sa, Ua = _radial_metric(shells_a[l], l)
                    r, _   = _radial_rank(C_occ[ix_(rows_a, cols)], l, nl, diag(sqrt(sa)) @ Ua.T)
                    sv_min = float(sv[-1]) if len(sv) == len(cols) else 0.0
                    raise Start_Orbital_Error(_count_message(labels[g], l, len(cols), r, 2 * l + 1, len(rows) // (2 * l + 1),
                                                             rank, sv_min, noise[l]))
            # each space in Molcas' order and, inside it, each l on its own: the earlier spaces of that l taken
            # out, then Lowdin. The start stays exactly l-pure, and Psi_k = X P Q^T as before
            done = []
            for c in range(len(OCCUPIED_TYPES)):
                code  = OCCUPIED_TYPES[c]
                in_k  = [k for k in range(n_occ) if types[order[k]] == code]
                if not in_k:
                    continue
                smallest = None
                for i in range(len(ls)):
                    l    = ls[i]
                    cols = [k for k in in_k if main[k] == l]
                    if not cols:
                        continue
                    rows  = _rows(blocks_b[g], l)
                    prev  = [k for k in done if main[k] == l]
                    Z, sv = _space_part(Y[ix_(rows, cols)], Phi[ix_(rows, prev)], noise[l], labels[g], code, l)
                    Phi[ix_(rows, cols)] = Z
                    smallest = float(sv[-1]) if smallest is None else min(smallest, float(sv[-1]))
                quality.block_held[g][code] = smallest ** 2
                done += in_k
        else:
            # a reference that mixes l: the whole projection, with one rounding level from all l
            level = float(sqrt(sum(noise[l] ** 2 for l in noise))) if noise else 0.0
            done  = []
            for c in range(len(OCCUPIED_TYPES)):
                code = OCCUPIED_TYPES[c]
                in_k = [k for k in range(n_occ) if types[order[k]] == code]
                if not in_k:
                    continue
                Z, sv = _space_part(Y[:, in_k], Phi[:, done], level, labels[g], code, None)
                Phi[:, in_k] = Z
                quality.block_held[g][code] = float(sv[-1] ** 2)
                done += in_k
        Psi = X @ Phi

        V, rule, unique           = _virtuals(Phi, Psi, shells_b, blocks_b[g], n_b, S_bb, T_bb, X)
        C_new                     = _as_file(hstack([Psi, V]))
        quality.virtual_rule[g]   = rule
        quality.virtual_unique[g] = unique

        err                    = float(np_abs(C_new.T @ S_bb @ C_new - eye(n_b)).max())
        quality.ortho_error[g] = err
        if not err <= ortho_tol:
            raise Start_Orbital_Error(
                f"irrep {labels[g]}: self-check failed, the start orbitals as written are orthonormal only to {err:.2e} "
                f"(tolerance {ortho_tol:.1e}; smallest overlap eigenvalue of the new basis {lam:.2e})"
            )

        # each written orbital against the reference orbital it came from: its weight in every l
        W_new  = _l_weights(C_new[:, :n_occ], S_bb, blocks_b[g]) if n_occ else zeros((0, len(blocks_b[g])))
        all_l  = sorted(set(_l_of(blocks_a[g], i) for i in range(len(blocks_a[g])))
                        | set(_l_of(blocks_b[g], i) for i in range(len(blocks_b[g]))))
        change = 0.0
        worst  = ""
        for k in range(n_occ):
            for i in range(len(all_l)):
                wa = 0.0
                wb = 0.0
                for j in range(len(blocks_a[g])):
                    if blocks_a[g][j][0] == all_l[i]:
                        wa = float(W_ref[k, j])
                for j in range(len(blocks_b[g])):
                    if blocks_b[g][j][0] == all_l[i]:
                        wb = float(W_new[k, j])
                if abs(wa - wb) > change:
                    change = abs(wa - wb)
                    worst  = f"reference orbital {order[k] + 1} ('{types[order[k]]}'), l={all_l[i]}: {wa:.6f} -> {wb:.6f}"
        quality.makeup_change[g] = change
        if not change <= makeup_tol:
            raise Start_Orbital_Error(
                f"irrep {labels[g]}: a written orbital does not have the l make-up of its reference orbital "
                f"({worst}; tolerance {makeup_tol:.0e}): the new basis cannot hold the reference as it is"
            )

        quality.types[g]     = "".join(types[i] for i in order)
        quality.ref_index[g] = array([i + 1 for i in order], dtype=int)
        quality.held[g]      = held
        quality.l_weights[g] = W_new
        quality.l_values[g]  = [blocks_b[g][i][0] for i in range(len(blocks_b[g]))]

        occ = zeros(n_b)
        for k in range(n_occ):
            occ[k] = occ_ref[order[k]]
        new_C.append(C_new)
        new_occ.append(occ)
        new_typ.append(quality.types[g] + "s" * (n_b - n_occ))

    if title is None:
        title = "* start orbitals projected from a reference wavefunction"
    return Orbital_File(sizes_b, new_C, new_occ, new_typ, title), quality


def space_makeup(orb: Orbital_File, basis, symmetry: Optional[str] = None) -> List[dict]:
    if symmetry is None:
        symmetry = _default_symmetry(basis)
    shells               = shell_exponents(basis)
    labels, blocks, size = irrep_layout(shells, symmetry)
    if orb.n_sym != len(labels) or list(orb.n_bas) != size:
        raise Start_Orbital_Error(f"orbital file nBas {orb.n_bas} does not match the basis layout {size}")
    if orb.type_index is None:
        raise Start_Orbital_Error("orbital file has no #INDEX section")
    out = []
    for g in range(len(labels)):
        S     = _irrep_matrix(shells, blocks[g], size[g], shells, blocks[g], size[g], radial_overlap)
        t     = orb.type_index[g]
        spans = {}
        for c in range(len(OCCUPIED_TYPES)):
            cols = [i for i in range(len(t)) if t[i] == OCCUPIED_TYPES[c]]
            if not cols:
                continue
            W     = _l_weights(orb.coefficients[g][:, cols], S, blocks[g]).sum(axis=0)
            spans[OCCUPIED_TYPES[c]] = {blocks[g][i][0]: float(W[i]) for i in range(len(blocks[g]))}
        out.append(spans)
    return out


def check_makeup(final: Orbital_File, new_basis, reference: Orbital_File, reference_basis,
                 symmetry: Optional[str] = None, tol: float = 0.5) -> List[str]:
    # how many orbitals' worth of each l every occupied space holds, final against reference. It counts l only:
    # it cannot tell two radial shells of one l apart, nor two states with the same l content
    if symmetry is None:
        symmetry = _default_symmetry(new_basis, reference_basis)
    labels = irrep_labels(symmetry)
    fin    = space_makeup(final, new_basis, symmetry)
    ref    = space_makeup(reference, reference_basis, symmetry)
    bad    = []
    for g in range(len(labels)):
        codes = sorted(set(fin[g]) | set(ref[g]), key=OCCUPIED_TYPES.index)
        for c in range(len(codes)):
            a  = ref[g].get(codes[c], {})
            b  = fin[g].get(codes[c], {})
            ls = sorted(set(a) | set(b))
            for i in range(len(ls)):
                if abs(a.get(ls[i], 0.0) - b.get(ls[i], 0.0)) > tol:
                    bad.append(
                        f"irrep {labels[g]} space '{codes[c]}' l={ls[i]}: reference {a.get(ls[i], 0.0):.2f}, "
                        f"final {b.get(ls[i], 0.0):.2f} orbitals"
                    )
    return bad


def write_projected_start(
    reference_orbital_file,
    reference_basis,
    new_basis,
    output_file,
    symmetry: Optional[str] = None,
    **kwargs,
) -> Projection_Quality:
    # the output must be a disposable orbital file: an existing file there that is not an INPORB file, or that is one
    # of the inputs, raises before anything is removed. It is then removed, so a call that raises never leaves an
    # older start behind. The job input must read the output by its full path (_check_job_reads). The new file is
    # written to a temporary file created exclusively in the output's folder and renamed onto the output, so it is
    # never seen half written and cannot overwrite another file (version 6; version 5 used the fixed name
    # '<output>.part', which could be one of the inputs)
    out = Path(output_file)
    _output_step(out, lambda: _clear_output(out, [reference_orbital_file, reference_basis, new_basis]))
    ref = read_orbital_file(reference_orbital_file)
    if _is_input(new_basis):
        _check_job_reads(new_basis, out)
    orb, qual = project_start_orbitals(ref, reference_basis, new_basis, symmetry, **kwargs)
    text      = _orbital_text(orb)
    _output_step(out, lambda: _publish(out, text))
    return qual


def _output_step(out: Path, step):
    try:
        step()
    except OSError as e:
        raise Start_Orbital_Error(f"output file {out}: {type(e).__name__}: {e}") from e


def _clear_output(out: Path, inputs):
    if not out.parent.is_dir():
        raise Start_Orbital_Error(f"output file {out}: the folder {out.parent} does not exist")
    if not (out.exists() or out.is_symlink()):
        return
    if out.is_dir():
        raise Start_Orbital_Error(f"output file {out} is a folder")
    for k in range(len(inputs)):
        if isinstance(inputs[k], Path) or (isinstance(inputs[k], str) and not _is_text(inputs[k])):
            if out.exists() and Path(inputs[k]).exists() and os.path.samefile(out, inputs[k]):
                raise Start_Orbital_Error(f"output file {out} is one of the inputs ({inputs[k]})")
    if out.exists() and not out.is_symlink():
        with open(out, "rb") as f:
            head = f.read(7)
        if head != b"#INPORB":
            raise Start_Orbital_Error(
                f"output file {out} exists and is not an orbital file; refusing to remove it (remove it yourself)"
            )
    out.unlink()


def _publish(out: Path, text: str):
    fd, tmp = tempfile.mkstemp(prefix="." + out.name + ".", suffix=".tmp", dir=out.parent)
    try:
        mask = os.umask(0o022)
        os.umask(mask)
        os.fchmod(fd, 0o666 & ~mask)
        with os.fdopen(fd, "w") as f:
            fd = None
            f.write(text)
        os.replace(tmp, out)
    except BaseException:
        if fd is not None:
            os.close(fd)
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise


def _check_job_reads(job_input, out: Path):
    # the contract (THEORY.md, Supported inputs): &RASSCF reads FileOrb, whose value is one path, absolute or
    # '$CurrDir/...' with $CurrDir the folder of the job input file (the pipeline runs every job from its own
    # folder), and that path resolved must be the output file resolved. A relative path, another variable, quotes
    # or blanks raise: Molcas resolves a relative name in its work directory, which the module cannot see.
    # Version 5 compared the last path component only and accepted LUMORB
    block, keys = _rasscf(job_input)
    name        = _name(job_input)
    if "FILE" not in keys:
        raise Start_Orbital_Error(f"{name}: &RASSCF has no FileOrb, so RASSCF would not start from {out}; {FAMILY}")
    value = _value(block, keys["FILE"][0], job_input).strip()
    if len(value.split()) != 1 or '"' in value or "'" in value:
        raise Start_Orbital_Error(f"{name}: FileOrb '{value}': one path without blanks or quotes is supported")
    path = value
    for prefix in ("$CurrDir/", "${CurrDir}/"):
        if value.startswith(prefix):
            if _is_text(job_input):
                raise Start_Orbital_Error(
                    f"{name}: FileOrb '{value}': $CurrDir is the folder of the job input file; pass the job input as "
                    f"a file, not as text"
                )
            path = os.path.join(os.path.dirname(os.path.abspath(job_input)), value[len(prefix):])
    if "$" in path:
        raise Start_Orbital_Error(f"{name}: FileOrb '{value}': only $CurrDir is supported as a variable")
    if not os.path.isabs(path):
        raise Start_Orbital_Error(
            f"{name}: FileOrb '{value}' is a relative path, which Molcas resolves in its work directory; write "
            f"'$CurrDir/{value}' or an absolute path"
        )
    if Path(path).resolve() != out.resolve():
        raise Start_Orbital_Error(f"{name}: &RASSCF reads FileOrb '{value}' = {Path(path).resolve()}, not the file "
                                  f"being written ({out.resolve()})")

import os
import re
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union
from uuid import uuid4

from numpy import abs as np_abs
from numpy import array, asarray, diag, eye, finfo, float64, hstack, isfinite, ix_, kron, ndarray, ones, outer, sqrt, zeros
from numpy.linalg import LinAlgError, eigh, norm, qr, svd

try:
    from .exponent_handler import Exponent_Set
except ImportError:
    from evo_opt.exponent_handler import Exponent_Set


# ProjectOrb, generalized from version 6: shells may be contracted in the reference and in the job (inline, or a library
# label), the job may have fewer l shells than the reference, and the optimizer's contraction templates (&GENANO with its
# >>COPY lines, several &RASSCF sections) are read. For the inputs version 6 accepts, the files are the same bytes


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
    "CHAR": "int",
    "ITER": "ints",
    "TITL": "title",
    "LUMO": "flag",
}

RASSCF_NAMES = ("FileOrb, Spin, Nactel, Inactive, Ras2, Symmetry, CIRoot, THRS, LEVShift, SDAVidson, OutOrbitals, Charge, "
                "ITERation, Title, LumOrb")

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
    "DOUG": "flag",
    "DK2H": "flag",
}

# the modules a template-family input holds; any other module, or an EMIL command line, raises
# MOTRA, CCSDT, GUGA and MRCI run after RASSCF and read its orbitals, so they do not change the start (as CASPT2);
# OutOrbitals changes only the orbitals RASSCF writes at its end
# &GENANO reads the files its >>COPY lines made from the finished calculations
TEMPLATE_MODULES = ("SEWARD", "GUESSORB", "RASSCF", "CASPT2", "MOTRA", "CCSDT", "GUGA", "MRCI", "GENANO")
AFTER_RASSCF     = ("CASPT2", "MOTRA", "CCSDT", "GUGA", "MRCI", "GENANO")
FAMILY           = "the module supports only the pipeline's template family (THEORY.md, Supported inputs)"

# the EMIL lines accepted, all after the first &RASSCF: copies of $Project.* onto the file names &GENANO reads
# (RUN001, ONE001, NAT001, or RUN00$I in a loop; ORB001 for genano_opt), in the scratch folder or in $CurrDir, their
# removal, and the loop around them
# the loop variable is one letter: EMIL exports it to the environment and does not restore it (pymolcas,
# abstract_flow.py), so a name like MOLCAS_ITER would change how a later RASSCF starts (proc_inp.f, Is_First_Iter)
_GENANO_FILE  = re.compile(r"^(?:\$(?:CurrDir|\{CurrDir\})/)?(RUN|ONE|NAT|ORB)(\d{3}|\d{0,2}\$(\{[A-Za-z]\}|[A-Za-z]))$")
_PROJECT      = re.compile(r"^\$(Project|\{Project\})\.[\w.]+(\$(\{[A-Za-z]\}|[A-Za-z]))?$")
_PROJECT_FILE = re.compile(r"^\$(?:Project|\{Project\})(\.[\w.]+)$")
_FOREACH      = re.compile(r"^FOREACH\s+([A-Za-z])\s+IN\s+\(\s*\d+(\s*,\s*\d+)*\s*\)$", re.IGNORECASE)
_VARIABLE     = re.compile(r"\$\{?([A-Za-z])\}?$")

# a basis given by a library label (B.ANO-RCC...4s3p2d.) is read from the basis_library of the Molcas installation as
# rdbsl.f and getbs.f do. Accepted are all-electron libraries with spherical functions, by the contraction type in
# basistype.tbl or the header of the library file (SEC, the 6-31G family, has Cartesian functions)
LIBRARY_TYPES = ("ANO", "CCC", "SEG", "RAF")
L_LETTERS     = "SPDFGHIK"
_SIZES        = re.compile(r"(\d+)([A-Z])")

# the norms in which the projected orbital can be closest to the reference orbital (project_start_orbitals)
WEIGHTINGS = ("overlap", "energy")

# the energy-weighted orbitals are used only if their smallest singular value is this many times their rounding level
ENERGY_MARGIN = 100.0

# the titles of the orbital files that hold occupation numbers (rasscf/write_orbital_files.f)
_NATURAL = re.compile(r"RASSCF (average \(pseudo-natural\)|natural) orbitals")

# Molcas keeps a file name in 128 characters (Include/general.fh, StartOrbFile)
PATH_LENGTH = 128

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
        self.occupations    = None
        self.cut_occupation = [0.0] * n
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
        self.weighting      = [""] * n
        self.n_functions    = [{} for _ in range(n)]
        self.contracted     = ""
        self.cut_orbitals   = [[] for _ in range(n)]
        self.cut_weight     = [0.0] * n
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

    def electrons_lost(self) -> Optional[float]:
        # the electrons of the reference that lie outside the new basis: occupation x (1 - held), and all of a cut
        # orbital. held alone also counts empty active orbitals, which matter little (Li 2p). None without occupations
        if self.occupations is None:
            return None
        lost = float(sum(self.cut_occupation))
        for g in range(len(self.held)):
            for i in range(len(self.held[g])):
                lost += float(self.occupations[g][i]) * max(0.0, 1.0 - float(self.held[g][i]))
        return lost

    def undetermined(self) -> List[str]:
        # an active orbital with exactly 2 (or 0) electrons can be turned into the inactive (virtual) orbitals of its l
        # without changing the RASSCF wavefunction, so its energy does not say where that angle should be: it follows from
        # the start. CASPT2 can depend on it. Exactly: to 1e-8 electrons, in the reference
        out = []
        if self.occupations is None:
            return out
        for g in range(len(self.held)):
            ls = [self.l_values[g][int(self.l_weights[g][i].argmax())] for i in range(len(self.held[g]))]
            for i in range(len(ls)):
                n = float(self.occupations[g][i])
                if self.types[g][i] not in "123":
                    continue
                inactive = any(self.types[g][k] == "i" and ls[k] == ls[i] for k in range(len(ls)))
                virtual  = self.n_functions[g].get(ls[i], 0) > ls.count(ls[i])
                if (n >= 2.0 - 1.0e-8 and inactive) or (n <= 1.0e-8 and virtual):
                    out.append(f"{self.irrep_labels[g]} {self.ref_index[g][i]} (l={ls[i]}, {n:.0f} electrons)")
        return out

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
        if self.contracted:
            out.append(f"contracted shells: {self.contracted}")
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
                if self.weighting[g] not in ("", "overlap"):
                    out.append(f"  weighting: {self.weighting[g]}")
                out.append(f"  projection {self.route[g]}{removed}, largest change of an orbital's l-weights "
                           f"{self.makeup_change[g]:.1e}")
            for k in range(len(self.cut_orbitals[g])):
                i, code, l = self.cut_orbitals[g][k]
                out.append(f"  cut: reference orbital {i} ('{code}', l={l}): the new basis has no l={l} shell")
            if self.cut_weight[g] > 0.0:
                out.append(f"  largest weight of a kept orbital in l shells the new basis lacks: {self.cut_weight[g]:.1e}")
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
        free = self.undetermined()
        if free:
            out.append(f"undetermined: active reference orbital(s) {', '.join(free)}: mixing them with the inactive (or, if empty, "
                       f"virtual) orbitals of the same l does not change the RASSCF energy; the result follows the start, and "
                       f"CASPT2 can depend on it")
        if self.occupations is not None:
            out.append(f"electrons of the reference outside the new basis: {self.electrons_lost():.6f}")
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
    except (TypeError, ValueError, OverflowError) as e:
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


class Shell:
    # the functions of one l: the primitives and, for a contracted shell, the matrix (primitives x functions) over
    # normalized primitives. Molcas normalizes every contracted function (gateway_util/nrmlz.f), so the columns are
    # scaled to norm 1 here. coefficients is None for an uncontracted shell (unit matrix)

    def __init__(self, exponents, contraction=None, l: int = 0):
        if isinstance(l, bool) or not isinstance(l, int) or l < 0:
            raise Start_Orbital_Error(f"Shell: l = {l!r}, a whole number >= 0 is needed")
        self.l            = l
        self.exponents    = _exponents(exponents, l, False)
        self.coefficients = None
        if contraction is None:
            return
        try:
            c = asarray(contraction, dtype=float64)
        except (TypeError, ValueError, OverflowError) as e:
            raise Start_Orbital_Error(f"shell l={l}: the contraction is not a matrix of numbers: {e}") from e
        n = len(self.exponents)
        if c.ndim != 2 or c.shape[0] != n:
            raise Start_Orbital_Error(f"shell l={l}: contraction matrix {c.shape} for {n} exponents (primitives x functions)")
        if c.shape == (n, n) and (c == eye(n)).all():
            return
        if not isfinite(c).all():
            raise Start_Orbital_Error(f"shell l={l}: a contraction coefficient is not a finite number")
        if c.shape[1] > n:
            raise Start_Orbital_Error(f"shell l={l}: {c.shape[1]} contracted functions of {n} primitives are linearly dependent")
        norm2 = ((radial_overlap(self.exponents, self.exponents, l) @ c) * c).sum(axis=0) if c.size else zeros(0)
        if not isfinite(norm2).all():
            raise Start_Orbital_Error(f"shell l={l}: the norm of a contracted function is not a finite number")
        if (norm2 < 1.0e-12).any():
            raise Start_Orbital_Error(
                f"shell l={l}: contracted function {int(norm2.argmin()) + 1} has norm^2 {norm2.min():.1e}; Molcas stops "
                f"below 1e-12 (nrmlz.f, 'zero column')"
            )
        self.coefficients = c / sqrt(norm2)

    def __len__(self) -> int:
        return len(self.exponents) if self.coefficients is None else self.coefficients.shape[1]

    @property
    def contracted(self) -> bool:
        return self.coefficients is not None

    @property
    def n_primitives(self) -> int:
        return len(self.exponents)


def _as_shell(shell, l: int) -> Shell:
    # the norm of a contracted function depends on l, so a contracted Shell belongs to the l it was made for
    if not isinstance(shell, Shell):
        return Shell(shell, None, l)
    if shell.contracted and shell.l != l:
        raise Start_Orbital_Error(f"a contracted Shell made for l={shell.l} is used as l={l}")
    return shell


def shell_exponents(basis) -> List[ndarray]:
    shells = basis_shells(basis)
    return [shells[l].exponents for l in range(len(shells))]


def basis_shells(basis) -> List[Shell]:
    # the order of the functions must be the one Molcas reads. A Molcas input is read as written, and an
    # Exponent_Set is the array parsing.format_basis_block writes (its contraction matrices are functions x
    # primitives and are written whatever contracted_shells says). A plain list carries no order of its own, so
    # its primitives must follow the package convention (strictly descending), or the caller passes the input
    if _is_input(basis):
        return read_basis_shells(basis)
    out = []
    if isinstance(basis, Exponent_Set):
        if len(basis.contractions) != len(basis.exponents):
            raise Start_Orbital_Error(
                f"Exponent_Set: {len(basis.contractions)} contraction matrices for {len(basis.exponents)} shells"
            )
        for l in range(len(basis.exponents)):
            a = _exponents(basis.exponents[l], l, True) if len(basis.exponents[l]) > 0 else zeros(0)
            try:
                c = asarray(basis.contractions[l], dtype=float64)
            except (TypeError, ValueError) as e:
                raise Start_Orbital_Error(f"shell l={l}: the contraction is not a matrix of numbers: {e}") from e
            if c.ndim != 2 or c.shape[1] != len(a):
                raise Start_Orbital_Error(f"shell l={l}: contraction matrix {c.shape} for {len(a)} exponents")
            written = zeros((c.shape[1], c.shape[0]))
            for i in range(c.shape[1]):
                for j in range(c.shape[0]):
                    written[i, j] = float(f"{c[j, i]:.{WRITTEN_DECIMALS}f}")
            out.append(Shell(a, written, l))
        return out
    for l in range(len(basis)):
        if isinstance(basis[l], Shell):
            out.append(_as_shell(basis[l], l))
            continue
        a = _exponents(basis[l], l, True) if len(basis[l]) > 0 else zeros(0)
        for k in range(1, len(a)):
            if not a[k] < a[k - 1]:
                raise Start_Orbital_Error(
                    f"shell l={l}: exponents given as a plain list must be strictly descending, the order the "
                    f"package writes them in; for any other order pass the Molcas input itself (got {list(a)})"
                )
        out.append(Shell(a, None, l))
    return out


def radial_overlap(exp_a, exp_b, l: int) -> ndarray:
    a = asarray(exp_a, dtype=float64)
    b = asarray(exp_b, dtype=float64)
    return (2.0 * sqrt(outer(a, b)) / (a[:, None] + b[None, :])) ** (l + 1.5)


def radial_kinetic(exp_a, exp_b, l: int) -> ndarray:
    a = asarray(exp_a, dtype=float64)
    b = asarray(exp_b, dtype=float64)
    return (2 * l + 3) * outer(a, b) / (a[:, None] + b[None, :]) * radial_overlap(a, b, l)


def _contract(M: ndarray, left, right) -> ndarray:
    if left is not None:
        M = left.T @ M
    return M if right is None else M @ right


def shell_overlap(a: Shell, b: Shell, l: int) -> ndarray:
    return _contract(radial_overlap(a.exponents, b.exponents, l), a.coefficients, b.coefficients)


def shell_kinetic(a: Shell, b: Shell, l: int) -> ndarray:
    return _contract(radial_kinetic(a.exponents, b.exponents, l), a.coefficients, b.coefficients)


def _shell_overlap_size(a: Shell, b: Shell, l: int) -> ndarray:
    # the sum of the absolute values of the terms of each element of shell_overlap: what its rounding error scales
    # with. The primitive overlaps are positive, so for two uncontracted shells it is the overlap itself
    return _contract(radial_overlap(a.exponents, b.exponents, l),
                     None if a.coefficients is None else np_abs(a.coefficients),
                     None if b.coefficients is None else np_abs(b.coefficients))


def _shell_energy_size(a: Shell, b: Shell, l: int) -> ndarray:
    # the same for the overlap plus the kinetic energy (both positive for primitives)
    return _contract(radial_overlap(a.exponents, b.exponents, l) + radial_kinetic(a.exponents, b.exponents, l),
                     None if a.coefficients is None else np_abs(a.coefficients),
                     None if b.coefficients is None else np_abs(b.coefficients))


def irrep_layout(shells: List[Union[Shell, ndarray]], symmetry: str = "xyz"):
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


def _radial_metric(shell: Shell, l: int):
    s, U = eigh(shell_overlap(shell, shell, l))
    n    = len(shell)
    tol  = n * EPS * s[-1]
    if shell.contracted:
        tol = max(tol, (n + 2 * shell.n_primitives) * EPS * float(norm(_shell_overlap_size(shell, shell, l), 2)))
    if not s[0] > tol:
        raise Start_Orbital_Error(
            f"shell l={l}: overlap matrix numerically singular (smallest eigenvalue {s[0]:.3e} <= {tol:.1e}, the "
            f"rounding level): its {n} functions cannot be told apart in double precision (two exponents equal or "
            f"nearly equal{', or contracted functions linearly dependent' if shell.contracted else ''})"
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
            Tc         = from_coord.T @ shell_kinetic(shells[l], shells[l], l) @ from_coord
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
        if line.lstrip().startswith(">") and (";" in line or "/*" in line or "//" in line):
            raise Start_Orbital_Error(f"{_name(source)}: EMIL command '{line.strip()}' with ';' or a comment is not supported")
        records = line.split(";")
        for r in range(len(records)):
            rec  = records[r]
            head = rec.lstrip()
            if head.startswith("*") or head.startswith("//"):
                break
            cut = rec.find("//")
            if cut >= 0:
                rec = rec[:cut]
            if "/*" in rec:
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
    lines  = _input_lines(source)
    rasscf = False
    loop   = ""
    for i in range(len(lines)):
        head = lines[i].strip()
        if head.startswith(">"):
            if _after_eq(lines[i]) or (i + 1 < len(lines) and _after_eq(lines[i + 1])):
                raise Start_Orbital_Error(f"{_name(source)}: EMIL command '{head}' with '='; {FAMILY}")
            loop = _emil(head, rasscf, loop, source)
            continue
        if loop and head:
            raise Start_Orbital_Error(f"{_name(source)}: '{head}' inside >>FOREACH; only >>COPY and >>RM; {FAMILY}")
        if head.startswith("&") and _module_name(head) not in TEMPLATE_MODULES:
            raise Start_Orbital_Error(
                f"{_name(source)}: module '{head.split()[0]}' is not one of &{', &'.join(TEMPLATE_MODULES)}; {FAMILY}"
            )
        if head.startswith("&") and _module_name(head) == "RASSCF":
            rasscf = True
        if head.startswith("&") and _module_name(head) in AFTER_RASSCF and not rasscf:
            raise Start_Orbital_Error(f"{_name(source)}: module '{head.split()[0]}' comes before &RASSCF; {FAMILY}")
    if loop:
        raise Start_Orbital_Error(f"{_name(source)}: >>FOREACH without >>ENDDO")
    return lines


def _emil(head: str, rasscf: bool, loop: str, source) -> str:
    # accepts the staging of &GENANO and nothing else; returns the variable of the loop open after this line, or ""
    text  = re.sub(r"^>{1,3}", "", head).strip()
    words = text.split()
    key   = words[0].upper() if words else ""
    ok    = False
    if key == "COPY":
        ok = len(words) == 3 and bool(_PROJECT.match(words[1])) and bool(_GENANO_FILE.match(words[2]))
    elif key == "RM":
        ok = len(words) == 2 and bool(_GENANO_FILE.match(words[1]))
    elif key == "FOREACH":
        found = _FOREACH.match(text)
        ok    = not loop and found is not None
        loop  = found.group(1) if found is not None else loop
    elif key == "ENDDO":
        ok   = bool(loop) and len(words) == 1
        loop = ""
    if key in ("COPY", "RM"):
        for k in range(1, len(words)):
            used = _VARIABLE.search(words[k])
            ok   = ok and (used is None or used.group(1) == loop)
    if not ok or not rasscf:
        raise Start_Orbital_Error(
            f"{_name(source)}: EMIL command '{head}'{'' if rasscf else ' before &RASSCF'}: only '>>COPY $Project.X "
            f"RUN001' (ONE001, NAT001, ORB001, also as $CurrDir/RUN001), '>>RM RUN001' and a >>FOREACH loop of these over whole numbers with a "
            f"one-letter variable, after &RASSCF; {FAMILY}"
        )
    return loop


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
        if kind == "flag":
            # LumOrb: how a finished reference was started; next to FileOrb it changes nothing (proc_inp.f, KeyLUMO)
            if len(block[i].split()) > 1 or (i + 1 < len(block) and _after_eq(block[i + 1])):
                raise Start_Orbital_Error(f"{name}: '{block[i].strip()}' in &RASSCF takes no value")
            i += 1
            continue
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
        elif key == "ITER" and len(_ints(text, source, block[i].strip())) != 2:
            raise Start_Orbital_Error(f"{name}: '{block[i].strip()}' needs two whole numbers, got '{text.strip()}'")
        elif key == "OUTO" and _key4(text) != "CANO":
            raise Start_Orbital_Error(f"{name}: OutOrbitals '{text.strip()}' is not accepted, only Canonical; {FAMILY}")
        elif kind == "title" and (text.strip()[0] in "!*&>" or "$" in text or re.match(r"end\s*of\s*input", text.strip(), re.I)):
            raise Start_Orbital_Error(
                f"{name}: the title '{text.strip()}' is not accepted: Molcas drops, expands or ends the input at such a line, "
                f"and then reads the next line as the title (rasscf/cpinp.f, molcas_wrapper.py)"
            )
        elif kind in ("path", "title") and _key4(text) in RASSCF_KEYWORDS:
            raise Start_Orbital_Error(
                f"{name}: the {'FileOrb value' if kind == 'path' else 'title'} '{text.strip()}' starts like the &RASSCF keyword {_key4(text).strip()}; "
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
                f"Basis set, Expert, Finite, NoPack, RX2C, Douglas-Kroll, DK2H); {FAMILY}"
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


def read_basis_shells(source) -> List[Shell]:
    return _basis_data(source)[1]


def read_inline_basis(source) -> List[ndarray]:
    # the exponents of an uncontracted basis, as in version 6
    shells = _basis_data(source)[1]
    for l in range(len(shells)):
        if shells[l].contracted:
            raise Start_Orbital_Error(f"{_name(source)}: shell l={l} is contracted; use read_basis_shells")
    return [shells[l].exponents for l in range(len(shells))]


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


def basis_library() -> Path:
    # where Molcas looks (gateway_util/findbasis.f); the driver sets MOLCAS from ~/.Molcas/molcas when it is not set
    if os.environ.get("MOLCAS_BASIS", "").strip():
        return Path(os.environ["MOLCAS_BASIS"].strip())
    if os.environ.get("MOLCAS", "").strip():
        return Path(os.environ["MOLCAS"].strip()) / "basis_library"
    driver = Path.home() / ".Molcas" / "molcas"
    words  = " ".join(_library_text(driver)).split() if driver.is_file() else []
    if words:
        return Path(words[0]) / "basis_library"
    raise Start_Orbital_Error(
        "a basis is given by a library label, but the Molcas basis library was not found: set MOLCAS to the Molcas "
        "folder (or MOLCAS_BASIS to the library folder)"
    )


def _library_text(path: Path) -> List[str]:
    try:
        return path.read_text(errors="replace").splitlines()
    except OSError as e:
        raise Start_Orbital_Error(f"{path}: cannot read: {e}") from e


def _library_sizes(text: str, label: str) -> List[int]:
    sizes = _SIZES.findall(text)
    if not sizes or "".join(n + x for n, x in sizes) != text:
        raise Start_Orbital_Error(f"basis label '{label}': the contraction '{text}' is not of the form 4s3p2d")
    if len(sizes) > len(L_LETTERS) or [x for n, x in sizes] != list(L_LETTERS[:len(sizes)]):
        raise Start_Orbital_Error(f"basis label '{label}': the shells of '{text}' are not s, p, d, ... in order")
    return [int(n) for n, x in sizes]


def library_basis(label: str, library=None):
    # nuclear charge and shells of a library label, as Molcas builds them (gateway_util/rdbsl.f, getbs.f)
    return _parsed("the basis library", f"basis label '{str(label).strip()[:80]}'", lambda: _library_basis(str(label), library))


def _library_basis(label: str, library):
    folder = Path(library) if library is not None else basis_library()
    name   = label.strip().upper()
    if (folder / "basis.tbl").is_file():
        for line in _library_text(folder / "basis.tbl"):
            words = [x for x in line.upper().split(" ") if x]
            if len(words) > 1 and not line.startswith(("#", " ")) and words[0] == name.rstrip("."):
                name = words[1]
                break
    if " " in name:
        raise Start_Orbital_Error(f"basis label '{label}': blanks in the label")
    atom, kind, author, prims, sizes, aux = (name.split(".") + [""] * 6)[:6]
    if not atom or not kind or name.split(".")[6:] not in ([], [""]):
        raise Start_Orbital_Error(f"basis label '{label}' is not of the form element.type.author.primitives.functions.")
    if kind.startswith("AUX") or author in ("PAM", "FRAGMENT") or (kind in ("ANO", "ECP", "PSD") and not sizes):
        raise Start_Orbital_Error(f"basis label '{label}': an auxiliary, PAM or fragment basis, or a type that needs the number of functions")
    file = folder / f"{kind}.{author}"
    if not author or not file.is_file():
        file = folder / kind
    if not file.is_file():
        raise Start_Orbital_Error(f"basis label '{label}': no file {kind} in the basis library {folder}")
    lines = _library_text(file)
    known = ["", ""]
    if (folder / "basistype.tbl").is_file():
        for line in _library_text(folder / "basistype.tbl"):
            words = line.split()
            if len(words) > 2 and words[0] == file.name:
                known = words[1:3]
                break
    start = None
    head  = True
    for i in range(len(lines)):
        if lines[i].startswith("/"):
            head = False
            f = (lines[i][1:].split()[0].upper().split(".") + [""] * 6)[:6] if lines[i][1:].split() else [""] * 6
            if f[0] != atom or f[1] != kind or (author and f[2] != author) or (prims and f[3] != prims) or (aux and f[5] != aux):
                continue
            if sizes and not kind.startswith("ANO") and f[4] != sizes:
                continue
            start = i
            break
        words = lines[i].split()
        if head and len(words) > 1 and words[0] == "#Contraction":
            known[0] = words[1]
        if head and len(words) > 1 and words[0] == "#AllElectron":
            known[1] = words[1]
    if start is None:
        raise Start_Orbital_Error(f"basis label '{label}' is not in the library file {file}")
    if known[0] not in LIBRARY_TYPES or known[1] not in ("AE_", "YES"):
        raise Start_Orbital_Error(
            f"basis label '{label}': the library {file.name} is of type {known}; only all-electron libraries with "
            f"spherical functions are supported ({', '.join(LIBRARY_TYPES)})"
        )
    have = _library_sizes(f[4], label)
    want = _library_sizes(sizes, label) if sizes else have
    if len(want) > len(have):
        raise Start_Orbital_Error(f"basis label '{label}': the library has shells up to l={len(have) - 1} only")
    body = []
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("/"):
            break
        if lines[i].strip() and lines[i][0] not in "*!":
            body.append(lines[i].replace(",", " "))
    return _library_block(body[2:], have, want, f"{file} ({label.strip()})")


def _library_record(body: List[str], pos: int, count: int, what: str, source: str):
    # Molcas' Read_v (integral_util/inputil.f): a Fortran list-directed read, which skips the rest of its last line
    words = []
    while len(words) < count:
        if pos >= len(body):
            raise Start_Orbital_Error(f"{source}: the entry ends inside {what}")
        words += body[pos].split()
        pos   += 1
    return words[:count], pos


def _added_functions(exps: List[float], coef: ndarray) -> int:
    # getbs.f, the loop over 212: library functions at the end of a shell that are one bare primitive count as added
    # diffuse or polarization functions, unless the whole shell is like that. When a label asks for fewer functions than
    # the library has, Molcas keeps those and leaves out the ones before them (Be.ANO-RCC-VQZP: d functions 1, 2 and 5).
    # As there: the primitives in the order of descending exponents, a second 1 in a column ends that column uncounted,
    # and a number other than 0 and 1 met before that ends the search
    rows  = sorted(range(len(exps)), key=lambda p: -exps[p])
    added = 0
    for c in range(coef.shape[1] - 1, -1, -1):
        ones = 0
        for p in rows:
            if coef[p, c] == 1.0:
                ones += 1
                if ones == 2:
                    break
            elif coef[p, c] != 0.0:
                return 0 if added == coef.shape[1] else added
        if ones < 2:
            added += 1
    return 0 if added == coef.shape[1] else added


def _library_block(body: List[str], have: List[int], want: List[int], source: str):
    pos, energies, fock = 0, False, False
    if body and body[0].strip() == "Options":
        words = [x.strip() for x in body]
        if "EndOptions" not in words:
            raise Start_Orbital_Error(f"{source}: no EndOptions")
        pos      = words.index("EndOptions") + 1
        options  = words[1:pos - 1]
        fock     = "FockOperator" in options
        energies = "OrbitalEnergies" in options or fock
        if any(x not in ("OrbitalEnergies", "FockOperator") for x in options):
            raise Start_Orbital_Error(f"{source}: options {options}")
    if pos >= len(body):
        raise Start_Orbital_Error(f"{source}: the entry is empty")
    z      = _to_float(body[pos].split()[0])
    pos   += 1
    shells = []
    if not (isfinite(z) and z >= 1.0 and z == int(z)):
        raise Start_Orbital_Error(f"{source}: nuclear charge {z}")
    for l in range(len(want)):
        if pos >= len(body):
            raise Start_Orbital_Error(f"{source}: the entry ends before shell l={l}")
        dims    = body[pos].split()
        pos    += 1
        n_prim  = _whole(dims[0], source, f"shell l={l}")
        if n_prim < 1 or (len(dims) > 1 and _INT.match(dims[1]) and int(dims[1]) != have[l]):
            raise Start_Orbital_Error(f"{source}: shell l={l}: size line '{' '.join(dims)}', but the library label says {have[l]} functions")
        if not 1 <= want[l] <= have[l]:
            raise Start_Orbital_Error(
                f"{source}: shell l={l}: {want[l]} functions asked for, the library has {have[l]}. Molcas adds bare "
                f"primitives for more; that is not supported"
            )
        words, pos = _library_record(body, pos, n_prim, f"the exponents of shell l={l}", source)
        exps       = [_to_float(words[k]) for k in range(n_prim)]
        coef       = zeros((n_prim, have[l]))
        for p in range(n_prim):
            row, pos = _library_record(body, pos, have[l], f"row {p + 1} of the contraction matrix of shell l={l}", source)
            for c in range(have[l]):
                coef[p, c] = _to_float(row[c])
        added = _added_functions(exps, coef) if want[l] < have[l] else 0
        if added > want[l] or added > max(1, have[l] - want[l]):
            raise Start_Orbital_Error(
                f"{source}: shell l={l}: {want[l]} of {have[l]} functions asked for, and the last {added} are bare "
                f"primitives, which Molcas moves over each other here (getbs.f); the basis would be wrong"
            )
        for j in range(1, added + 1):
            coef[:, want[l] - j] = coef[:, have[l] - j]
        if energies:
            count = _whole(body[pos].split()[0], source, "the number of orbital energies") if pos < len(body) else 0
            pos  += 1
            for k in range(count if fock else min(count, 1)):
                # Get_F: all on one line
                if pos >= len(body) or len(body[pos].split()) < count:
                    raise Start_Orbital_Error(f"{source}: shell l={l}: {count} orbital energies are needed on one line")
                pos += 1
        shells.append(Shell(_exponents(exps, l, False), coef[:, :want[l]], l))
    return z, shells


def _inline_block(block: List[str], i_basis: int, source):
    # the inline basis as parsing.format_basis_block writes it, record by record: 'Z l_max', then per shell
    # 'n_prim n_contracted', the exponents, one row of the contraction matrix per primitive; then one centre line,
    # a label and three coordinates. Any other line (Charge, Nuclear, Spherical, Cartesian, a unit, a second centre)
    # raises (version 6; version 5 read the numbers as one flat sequence and skipped some keywords)
    name = _name(source)
    j    = i_basis + 1
    while j < len(block) and not block[j].strip():
        j += 1
    if j >= len(block) or ("/" in block[j] and "/inline" not in block[j].replace(" ", "").lower()):
        raise Start_Orbital_Error(f"{name}: the basis is neither an inline basis ('/ inline') nor a plain library label")
    end = j + 1
    while end < len(block) and not _is_basis_end(block[end]):
        end += 1
    if end >= len(block):
        raise Start_Orbital_Error(f"{name}: no 'End of basis' after the basis")
    body = [block[k] for k in range(j + 1, end) if block[k].strip()]
    if "/" not in block[j]:
        z, shells = library_basis(block[j])
        return z, shells, _centre(body, name)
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
        shells.append(Shell(_exponents(exps, l, False) if n_prim else zeros(0), coef, l))
    return z, shells, _centre(body[pos:], name)


def _centre(rest: List[str], name: str):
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
    return xyz


def _rasscf_blocks(source) -> List[List[str]]:
    blocks = _module_blocks(_template_lines(source), ["RASSCF"])
    if not blocks:
        raise Start_Orbital_Error(f"{_name(source)}: no &RASSCF section")
    return blocks


def _rasscf(source, section: Optional[int] = None):
    # one &RASSCF section and its keywords. With several sections (neutral, cation, anion for &GENANO) the caller
    # names the one that reads the start file, counted from 0; without a name they raise, since a section
    # without a FileOrb of its own starts from the orbitals of the one before
    blocks = _rasscf_blocks(source)
    if section is None:
        if len(blocks) > 1:
            raise Start_Orbital_Error(
                f"{_name(source)}: {len(blocks)} &RASSCF sections and none chosen (job_section); a reference input has "
                f"one, and write_projected_start takes the job's section whose FileOrb is the output file"
            )
        section = 0
    if isinstance(section, bool) or not isinstance(section, int):
        raise Start_Orbital_Error(f"{_name(source)}: &RASSCF section {section!r}: a whole number, counted from 0")
    if not 0 <= section < len(blocks):
        raise Start_Orbital_Error(f"{_name(source)}: &RASSCF section {section} asked for, the input has {len(blocks)}")
    return blocks[section], _rasscf_keys(blocks[section], source)


def rasscf_spaces(source, n_irreps: int, section: Optional[int] = None) -> Dict[str, List[int]]:
    # the orbital spaces of the job's &RASSCF section. Empty when it names none: RASSCF then takes the
    # spaces from the start file's #INDEX (proc_inp.f, iOrbData = 3); otherwise unnamed spaces are 0
    block, keys = _rasscf(source, section)
    found       = {}
    if n_irreps == 1 and "CHAR" in keys and "NACT" in keys and "INAC" not in keys:
        raise Start_Orbital_Error(
            f"{_name(source)}: Charge and Nactel without Inactive and without symmetry: RASSCF then derives the inactive "
            f"orbitals itself (proc_inp.f); name Inactive"
        )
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


def read_state(source, section: Optional[int] = None) -> Dict[str, object]:
    # what the input says about the electronic state; None where the input does not say (a Molcas default)
    z, _        = _basis_data(source)
    n_irreps    = len(irrep_labels(read_symmetry(source)))
    block, keys = _rasscf(source, section)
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


def _effective_state(source, spaces: Dict[str, List[int]], n_irreps: int, section=None) -> Dict[str, object]:
    # the state RASSCF will solve for, from the input and the orbital spaces it will run with (rasscf/proc_inp.f
    # lines 1758-1820 for Nactel and Charge, 1840-1880 Spin, 2054-2075 state symmetry; rasscf_init.f for the
    # roots): a field the input leaves out takes the value Molcas derives, except Spin, which Molcas takes from
    # the runfile or guesses, so it must be given. The result is checked for consistency
    raw         = read_state(source, section)
    _, keys     = _rasscf(source, section)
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
    if sum(s.get(code, 0) for code in "13") == 0:
        n_csf = _csf_count(nact, spin2, [spaces["2"][g] for g in range(n_irreps)], sym - 1)
        if max(max(roots[2]), roots[1]) > n_csf:
            raise Start_Orbital_Error(
                f"{name}: root {max(max(roots[2]), roots[1])} asked for (CIRoot), but {nact} electrons in the active orbitals {spaces['2']} have "
                f"{n_csf} states of spin {raw['spin']} and symmetry {sym}"
            )
    eff["charge"]           = charge
    eff["active electrons"] = (nact, nh1, ne3)
    eff["spin"]             = raw["spin"]
    eff["state symmetry"]   = sym
    eff["roots"]            = (roots[0], roots[2], roots[3])
    eff["lroots"]           = roots[1]
    eff["how"]              = how
    return eff


def _compare_states(reference_basis, new_basis, spaces: Dict[str, List[int]], job_spaces: Dict[str, List[int]],
                    n_irreps: int, section=None) -> List[str]:
    # the state each input describes, as RASSCF will run it with the given orbital spaces (the reference's #INDEX
    # and, for the job, the same without the orbitals cut); every field compared. The CIRoot search size (lroots) is
    # not compared: it does not change which roots are averaged with which weights
    if not (_is_input(reference_basis) and _is_input(new_basis)):
        if _is_input(new_basis) and read_state(new_basis, section)["spin"] is not None:
            _effective_state(new_basis, job_spaces, n_irreps, section)
        return ["not compared: the reference and the job must both be given as Molcas inputs"]
    states = {"reference": _effective_state(reference_basis, spaces, n_irreps),
              "job":       _effective_state(new_basis, job_spaces, n_irreps, section)}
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


def _check_electrons(reference, reference_basis, spaces: Dict[str, List[int]], n_irreps: int):
    # a RASSCF orbital file of another ion fits the same basis and spaces, but its occupation numbers add up to other
    # electrons. Only for files of natural orbitals written by RASSCF itself; another state with as many electrons is not noticed
    if not _is_input(reference_basis) or reference.occupations is None or not _NATURAL.search(reference.title):
        return
    have = sum(float(reference.occupations[g][k]) for g in range(n_irreps) for k in range(len(reference.type_index[g]))
               if reference.type_index[g][k] in "123")
    want = _effective_state(reference_basis, spaces, n_irreps)["active electrons"][0]
    if abs(have - want) > 0.01:
        raise Start_Orbital_Error(
            f"{_name(reference_basis)}: the reference input has {want} active electrons, the active orbitals of the reference "
            f"file hold {have:.4f} (#OCC): the file is from another calculation"
        )


def _job_spaces(new_basis, job_spaces, n_irreps: int, section=None):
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
        read = rasscf_spaces(new_basis, n_irreps, section)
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
        f"{rank} independent directions in its {have} l={l} functions x {w} components (smallest singular value "
        f"{sv_min:.1e}, rounding level {noise:.1e})"
    )


def _rows(blocks, l: int) -> List[int]:
    for i in range(len(blocks)):
        if blocks[i][0] == l:
            return list(range(blocks[i][1], blocks[i][1] + (2 * l + 1) * blocks[i][2]))
    return []


def _l_of(blocks, i: int) -> int:
    return blocks[i][0]


def _rounding_level(X_l, S_l, S_size, C_l, Y_l, s, n_a_l, n_inner, ref_shell, new_shell, l) -> float:
    # first-order rounding level of the projection Y_l = X_l^T S_l C_l of one l: the error bound of the two
    # products, plus the error of X_l itself (S^(-1/2) has a relative condition of about kappa(S) = s_max/s_min).
    # S_size holds the sums of absolute terms of S_l and n_inner the lengths of the sums inside it: |S_l| and 0 for
    # uncontracted shells, more where contraction coefficients of both signs cancel. The same cancellation is in the
    # norm of the contracted functions and in their overlap matrix, so for a contracted new shell its s_max is the
    # norm of the sums of absolute terms. The norm of a contracted reference function is off by a relative amount of
    # that kind too, which scales its row of the coefficients (and can turn a projection of 0 into one above 0)
    n_b_l = X_l.shape[0]
    prod  = float(norm(np_abs(X_l.T) @ S_size @ np_abs(C_l), 2)) if C_l.size else 0.0
    y     = float(norm(Y_l, 2)) if Y_l.size else 0.0
    if new_shell.contracted:
        own = (n_b_l + 2 * new_shell.n_primitives) * float(norm(_shell_overlap_size(new_shell, new_shell, l), 2)) / float(s[0])
    else:
        own = n_b_l * float(s[-1] / s[0])
    if ref_shell.contracted and C_l.size:
        off   = 2 * ref_shell.n_primitives * float(norm(_shell_overlap_size(ref_shell, ref_shell, l), 2))
        prod += off / (n_a_l + n_b_l + n_inner) * float(norm(np_abs(X_l.T) @ np_abs(S_l) @ np_abs(C_l), 2))
    return EPS * ((n_a_l + n_b_l + n_inner) * prod + own * y)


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


def _occupied_spaces(Y, noise, spaces, main, ls, blocks, label, pure):
    # the occupied orbitals in S-orthonormal coordinates, and the smallest singular value of every space. Each space in
    # Molcas' order and, for a reference with pure l, each l on its own: the earlier spaces (of that l) taken out, then
    # Lowdin. The start stays exactly l-pure, and Psi_k = X P Q^T. A reference that mixes l takes the whole projection,
    # with one rounding level from all l
    n_occ    = len(spaces)
    Phi      = zeros((Y.shape[0], n_occ))
    smallest = {}
    level    = float(sqrt(sum(noise[l] ** 2 for l in noise))) if noise else 0.0
    done     = []
    for code in OCCUPIED_TYPES:
        in_k = [k for k in range(n_occ) if spaces[k] == code]
        if not in_k:
            continue
        if pure:
            low = []
            for l in ls:
                cols = [k for k in in_k if main[k] == l]
                if not cols:
                    continue
                rows  = _rows(blocks, l)
                prev  = [k for k in done if main[k] == l]
                Z, sv = _space_part(Y[ix_(rows, cols)], Phi[ix_(rows, prev)], noise[l], label, code, l)
                Phi[ix_(rows, cols)] = Z
                low.append(float(sv[-1]))
            smallest[code] = min(low)
        else:
            Z, sv          = _space_part(Y[:, in_k], Phi[:, done], level, label, code, None)
            Phi[:, in_k]   = Z
            smallest[code] = float(sv[-1])
        done += in_k
    return Phi, smallest


def _energy_projection(X_l, XtS_l, S_l, T_l, S_ba, T_ba, S_size, M_size, R_size, ref_norm, C_l, inner: int,
                       noise: float):
    # one l: the coefficients D that make <d|1 + T|d> smallest for d = phi - sum_b chi_b D_b, so M D = R C with
    # M = (S + T)_BB and R = (S + T)_BA. Returned in the S-orthonormal coordinates X^-1 D = X^T S D, with the rounding
    # level of these. With M scaled to a unit diagonal and z = M^-1 r the first-order error is
    # dz = M^-1 (dr - dM z); dr and dM scale with the sums of absolute terms (R_size, M_size), taken before contraction
    # coefficients of both signs cancel; inner is the length of those sums. ref_norm: the sums of absolute terms in the
    # norm of each reference function, whose error scales a column of R. None if M itself is lost in its rounding
    count  = len(S_l) + C_l.shape[0] + inner
    M      = S_l + T_l
    if not (diag(M) > 0.0).all():
        return None, noise
    d      = 1.0 / sqrt(diag(M))
    lam, U = eigh(d[:, None] * M * d[None, :])
    dM     = EPS * count * float(norm(d[:, None] * M_size * d[None, :], 2))
    if not lam[0] > 2.0 * dM:
        return None, noise
    z      = U @ ((U.T @ ((d[:, None] * (S_ba + T_ba)) @ C_l)) / lam[:, None])
    back   = XtS_l * d[None, :]
    dr     = EPS * count * float(norm((d[:, None] * R_size) @ np_abs(C_l), 2))
    dr    += EPS * inner * float(norm((d[:, None] * np_abs(S_ba + T_ba)) @ (ref_norm[:, None] * np_abs(C_l)), 2))
    dback  = EPS * count * float(norm(np_abs(X_l.T) @ (S_size * d[None, :]), 2))
    size   = float(norm(z, 2))
    return back @ z, noise + float(norm(back, 2)) * (dr + dM * size) / float(lam[0]) + dback * size


UNDIVIDED = "the overlap does not divide the energy-weighted space into the orbital spaces clearly above its rounding level"


def _energy_spaces(Y_e, lev, Y, noise, spaces, main, ls, blocks, label, pure):
    # the energy weighting (Y_e) chooses the space of all occupied orbitals, the overlap (Y) how it is divided into
    # inactive and active: RASSCF does not correct the division where an active orbital keeps 2 electrons, and CASPT2
    # depends on it. Returns the orbitals, or None and the reason. An error lev in Y_e tilts its space by lev over its
    # smallest singular value; ENERGY_MARGIN times that is the level the division must exceed. The division takes one space after the
    # other out of the next, which multiplies the error by 1 / (smallest singular value of all of them together), so that one
    # must be above the level too, not only each remainder
    n_occ = len(spaces)
    Q     = zeros((Y.shape[0], n_occ))
    tilt  = {}
    parts = [([l], _rows(blocks, l), [k for k in range(n_occ) if main[k] == l]) for l in lev] if pure else \
            [(list(lev), list(range(Y.shape[0])), list(range(n_occ)))]
    for in_l, rows, cols in parts:
        if not cols:
            continue
        P, sv, _ = svd(Y_e[ix_(rows, cols)], full_matrices=False)
        level    = float(sqrt(sum(lev[l] ** 2 for l in in_l)))
        plain    = float(sqrt(sum(noise[l] ** 2 for l in in_l)))
        if not sv[-1] > ENERGY_MARGIN * level:
            return None, f"the energy-weighted orbitals are not at least {ENERGY_MARGIN:.0f} times above their rounding level"
        Q[ix_(rows, cols)] = P
        for l in in_l:
            tilt[l] = ENERGY_MARGIN * (plain + 2.0 * level / float(sv[-1]) * float(norm(Y[ix_(rows, cols)], 2))) / sqrt(len(in_l))
        if not svd(P.T @ Y[ix_(rows, cols)], compute_uv=False)[-1] > sqrt(sum(tilt[l] ** 2 for l in in_l)):
            return None, UNDIVIDED
    try:
        return _occupied_spaces(Q @ (Q.T @ Y), tilt, spaces, main, ls, blocks, label, pure)[0], ""
    except Start_Orbital_Error:
        return None, UNDIVIDED


def _makeup_change(W_cmp, W_new, blocks_a, blocks_b, order, types):
    # the largest change of an orbital's weight in one l, and where
    all_l  = sorted(set(blocks_a[i][0] for i in range(len(blocks_a))) | set(blocks_b[i][0] for i in range(len(blocks_b))))
    change = 0.0
    worst  = ""
    for k in range(len(order)):
        for i in range(len(all_l)):
            wa = 0.0
            wb = 0.0
            for j in range(len(blocks_a)):
                if blocks_a[j][0] == all_l[i]:
                    wa = float(W_cmp[k, j])
            for j in range(len(blocks_b)):
                if blocks_b[j][0] == all_l[i]:
                    wb = float(W_new[k, j])
            if abs(wa - wb) > change:
                change = abs(wa - wb)
                worst  = f"reference orbital {order[k] + 1} ('{types[order[k]]}'), l={all_l[i]}: {wa:.6f} -> {wb:.6f}"
    return change, worst


def _cut_orbitals(C_ref: ndarray, types: str, shells_a, blocks_a, n_a: int, blocks_b):
    # the occupied reference orbitals that lie wholly (to PURE_TOL) in l shells the new basis does not have. No
    # start orbital can come from them, so they are left out and the job's spaces must be smaller by them
    have = [blocks_b[i][0] for i in range(len(blocks_b))]
    gone = [i for i in range(len(blocks_a)) if blocks_a[i][0] not in have]
    if not gone:
        return []
    out = []
    W   = _l_weights(C_ref, _irrep_matrix(shells_a, blocks_a, n_a, shells_a, blocks_a, n_a, shell_overlap), blocks_a)
    for k in range(len(types)):
        if types[k] in OCCUPIED_TYPES and W[k, gone].sum() >= (1.0 - PURE_TOL) * W[k].sum() > 0.0:
            out.append((k, types[k], blocks_a[int(W[k].argmax())][0]))
    return out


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
    job_section: Optional[int] = None,
    ortho_tol: float        = 1.0e-6,
    ref_ortho_tol: float    = 1.0e-6,
    makeup_tol: float       = 1.0e-2,
    title: Optional[str]    = None,
    weighting: str          = "overlap",
):
    # weighting: what "closest to the reference orbital" means. "overlap": the smallest <d|d> of the difference d (version
    # 6). "energy": the smallest <d|1 + T|d>, T the kinetic energy, which weighs the region near the nucleus more, for the
    # space of all occupied orbitals together; how that space is divided into them follows from the overlap
    # a failure of a numpy routine (on non-finite numbers, say) is reported like every other refusal; these named
    # exceptions only, not every possible error
    try:
        return _project_start_orbitals(reference, reference_basis, new_basis, symmetry, job_spaces, job_section,
                                       ortho_tol, ref_ortho_tol, makeup_tol, title, weighting)
    except (LinAlgError, ZeroDivisionError, OverflowError, FloatingPointError) as e:
        raise Start_Orbital_Error(f"numerical failure while projecting: {type(e).__name__}: {e}") from e


def _project_start_orbitals(reference, reference_basis, new_basis, symmetry, job_spaces, job_section, ortho_tol,
                            ref_ortho_tol, makeup_tol, title, weighting):
    if weighting not in WEIGHTINGS:
        raise Start_Orbital_Error(f"weighting '{weighting}': one of {', '.join(WEIGHTINGS)} is needed")
    if symmetry is None:
        symmetry = _default_symmetry(new_basis, reference_basis)
    labels = irrep_labels(symmetry)
    for b in (reference_basis, new_basis):
        if _is_input(b) and irrep_labels(read_symmetry(b)) != labels:
            raise Start_Orbital_Error(f"{_name(b)}: symmetry '{read_symmetry(b)}' differs from '{symmetry}'")
    shells_a             = basis_shells(reference_basis)
    shells_b             = basis_shells(new_basis)
    _, blocks_a, sizes_a = irrep_layout(shells_a, symmetry)
    _, blocks_b, sizes_b = irrep_layout(shells_b, symmetry)

    if reference.n_sym != len(labels) or list(reference.n_bas) != sizes_a:
        raise Start_Orbital_Error(
            f"reference file has nBas {reference.n_bas}, the reference basis with symmetry '{symmetry}' "
            f"gives {sizes_a}: wrong basis, wrong contraction, wrong symmetry or a Cartesian basis"
        )
    if reference.type_index is None:
        raise Start_Orbital_Error("reference file has no #INDEX section: cannot tell occupied from virtual orbitals")

    quality           = Projection_Quality(labels)
    if reference.occupations is not None and "RASSCF canonical orbitals" not in reference.title:
        # OutOrbitals Canonical: RASSCF writes 1.0 for every orbital (write_orbital_files.f)
        quality.occupations = [zeros(0) for _ in range(len(labels))]
    names             = []
    both              = [("reference", shells_a), ("job", shells_b)]
    for k in range(len(both)):
        for l in range(len(both[k][1])):
            if both[k][1][l].contracted:
                names.append(f"{both[k][0]} l={l} {both[k][1][l].n_primitives} -> {len(both[k][1][l])}")
    quality.contracted = ", ".join(names)
    job_spaces, where = _job_spaces(new_basis, job_spaces, len(labels), job_section)
    cut               = [_cut_orbitals(reference.coefficients[g], reference.type_index[g], shells_a, blocks_a[g],
                                       sizes_a[g], blocks_b[g]) for g in range(len(labels))]
    cut_text          = ", ".join(f"{cut[g][k][1]} l={cut[g][k][2]} (orbital {cut[g][k][0] + 1} of {labels[g]})"
                                  for g in range(len(labels)) for k in range(len(cut[g])))
    kept_spaces       = {}
    for code in OCCUPIED_TYPES:
        kept_spaces[code] = [reference.type_index[g].count(code) - len([1 for k in range(len(cut[g])) if cut[g][k][1] == code])
                             for g in range(len(labels))]
    if job_spaces:
        bad = []
        for code in OCCUPIED_TYPES:
            if kept_spaces[code] != job_spaces[code]:
                bad.append(f"'{code}' reference {kept_spaces[code]}, job {job_spaces[code]}")
        if bad:
            raise Start_Orbital_Error(
                "the job's &RASSCF orbital spaces differ from the reference's #INDEX, and RASSCF takes the start "
                "orbitals by position: " + "; ".join(bad)
                + (f". The new basis lacks the shell of these occupied reference orbitals, which are not counted: "
                   f"{cut_text}" if cut_text else "")
            )
        quality.spaces_source = where + ", checked against the reference"
    elif cut_text:
        raise Start_Orbital_Error(
            f"the new basis lacks the shell of these occupied reference orbitals: {cut_text}. The job is then another "
            f"calculation than the reference, so it must name its own Inactive and Ras2; {where} names none"
        )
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
    _check_electrons(reference, reference_basis, ref_spaces, len(labels))
    quality.state = _compare_states(reference_basis, new_basis, ref_spaces, kept_spaces, len(labels), job_section)

    new_C   = []
    new_occ = []
    new_typ = []
    for g in range(len(labels)):
        n_a, n_b = sizes_a[g], sizes_b[g]
        S_aa     = _irrep_matrix(shells_a, blocks_a[g], n_a, shells_a, blocks_a[g], n_a, shell_overlap)
        S_bb     = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_b, blocks_b[g], n_b, shell_overlap)
        S_ba     = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_a, blocks_a[g], n_a, shell_overlap)
        S_size   = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_a, blocks_a[g], n_a, _shell_overlap_size)
        T_bb     = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_b, blocks_b[g], n_b, shell_kinetic)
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

        if quality.occupations is not None:
            quality.cut_occupation[g] = float(sum(occ_ref[cut[g][k][0]] for k in range(len(cut[g]))))
        quality.cut_orbitals[g] = [(cut[g][k][0] + 1, cut[g][k][1], cut[g][k][2]) for k in range(len(cut[g]))]

        left  = [cut[g][k][0] for k in range(len(cut[g]))]
        order = []
        for c in range(len(OCCUPIED_TYPES)):
            for i in range(len(types)):
                if types[i] == OCCUPIED_TYPES[c] and i not in left:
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
            inner    = shells_a[l].n_primitives * shells_a[l].contracted + shells_b[l].n_primitives * shells_b[l].contracted
            noise[l] = _rounding_level(X[ix_(rows_b, rows_b)], S_ba[ix_(rows_b, rows_a)], S_size[ix_(rows_b, rows_a)], C_occ[ix_(rows_a, cols)], Y_l, s,
                                       len(rows_a), inner, shells_a[l], shells_b[l], l)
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
        elif n_occ:
            # a reference that mixes l: all occupied orbitals together, for the same reason
            level = float(sqrt(sum(noise[l] ** 2 for l in noise)))
            sv    = svd(Y, compute_uv=False)
            if not sv[-1] > level:
                raise Start_Orbital_Error(
                    f"irrep {labels[g]}: the {n_occ} occupied orbitals of the reference, projected onto the new basis, span only "
                    f"{int((sv > level).sum())} independent directions (smallest singular value {sv[-1]:.1e}, rounding level "
                    f"{level:.1e}): the new basis cannot hold them"
                )
        spaces = [types[order[k]] for k in range(n_occ)]
        Phi, smallest         = _occupied_spaces(Y, noise, spaces, main, ls, blocks_b[g], labels[g], pure)
        quality.block_held[g] = {code: smallest[code] ** 2 for code in smallest}
        quality.weighting[g]  = "overlap"
        # l shells the new basis lacks are cut, so the reference weights are taken over the l it has
        have  = [i for i in range(len(blocks_a[g])) if _rows(blocks_b[g], blocks_a[g][i][0])]
        W_cmp = W_ref
        if n_occ and len(have) < len(blocks_a[g]):
            kept                  = W_ref[:, have].sum(axis=1)
            quality.cut_weight[g] = float((1.0 - kept / W_ref.sum(axis=1)).max())
            W_cmp                 = W_ref / kept[:, None]
            for i in range(len(blocks_a[g])):
                if i not in have:
                    W_cmp[:, i] = 0.0
        if weighting == "energy" and n_occ:
            # the plain projection exists, so there is a start; it stays wherever the energy-weighted one is not resolved
            # or does not pass the same checks, and the report says so
            T_ba   = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_a, blocks_a[g], n_a, shell_kinetic)
            M_size = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_b, blocks_b[g], n_b, _shell_energy_size)
            R_size = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_a, blocks_a[g], n_a, _shell_energy_size)
            B_size = _irrep_matrix(shells_b, blocks_b[g], n_b, shells_b, blocks_b[g], n_b, _shell_overlap_size)
            Y_e    = zeros((n_b, n_occ))
            lev    = {}
            why    = ""
            for l in noise:
                cols        = [k for k in range(n_occ) if main[k] == l] if pure else list(range(n_occ))
                rows_a      = _rows(blocks_a[g], l)
                rows_b      = _rows(blocks_b[g], l)
                bb, ba      = ix_(rows_b, rows_b), ix_(rows_b, rows_a)
                inner       = 2 * shells_a[l].n_primitives * shells_a[l].contracted + 2 * shells_b[l].n_primitives * shells_b[l].contracted
                ref_norm    = kron(ones(2 * l + 1), diag(_shell_overlap_size(shells_a[l], shells_a[l], l)))
                Y_l, lev[l] = _energy_projection(X[bb], XtS[bb], S_bb[bb], T_bb[bb], S_ba[ba], T_ba[ba], B_size[bb], M_size[bb], R_size[ba],
                                                 ref_norm, C_occ[ix_(rows_a, cols)], inner, noise[l])
                if Y_l is None:
                    why = f"the matrix 1 + T of the l={l} functions is lost in its rounding errors"
                    break
                Y_e[ix_(rows_b, cols)] = Y_l
            if not why:
                Phi_e, why = _energy_spaces(Y_e, lev, Y, noise, spaces, main, ls, blocks_b[g], labels[g], pure)
            if not why:
                change, worst = _makeup_change(W_cmp, _l_weights(X @ Phi_e, S_bb, blocks_b[g]), blocks_a[g], blocks_b[g], order, types)
                if not change <= makeup_tol:
                    why = f"the energy-weighted orbitals change the l make-up ({worst})"
            if why:
                quality.weighting[g] = f"overlap, not energy: {why}"
            else:
                quality.weighting[g] = "energy"
                Phi                  = Phi_e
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
        change, worst = _makeup_change(W_cmp, W_new, blocks_a[g], blocks_b[g], order, types)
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
        quality.n_functions[g] = {l: len(_rows(blocks_b[g], l)) for l in quality.l_values[g]}

        occ = zeros(n_b)
        for k in range(n_occ):
            occ[k] = occ_ref[order[k]]
        if quality.occupations is not None:
            quality.occupations[g] = occ[:n_occ]
        new_C.append(C_new)
        new_occ.append(occ)
        new_typ.append(quality.types[g] + "s" * (n_b - n_occ))

    if title is None:
        title = "* start orbitals projected from a reference wavefunction"
    return Orbital_File(sizes_b, new_C, new_occ, new_typ, title), quality


def space_makeup(orb: Orbital_File, basis, symmetry: Optional[str] = None) -> List[dict]:
    if symmetry is None:
        symmetry = _default_symmetry(basis)
    shells               = basis_shells(basis)
    labels, blocks, size = irrep_layout(shells, symmetry)
    if orb.n_sym != len(labels) or list(orb.n_bas) != size:
        raise Start_Orbital_Error(f"orbital file nBas {orb.n_bas} does not match the basis layout {size}")
    if orb.type_index is None:
        raise Start_Orbital_Error("orbital file has no #INDEX section")
    out = []
    for g in range(len(labels)):
        S     = _irrep_matrix(shells, blocks[g], size[g], shells, blocks[g], size[g], shell_overlap)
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


def space_overlaps(orb_a: Orbital_File, basis_a, orb_b: Orbital_File, basis_b, symmetry: Optional[str] = None) -> List[dict]:
    # how far each occupied space of one wavefunction is the same as in another, whatever their bases: per irrep and
    # space the squared singular values of C_A^T S_AB C_B (the squared cosines of the principal angles), smallest
    # last. 1 is the same direction; the number of values is the smaller of the two spaces. 'fi123' is the whole
    # occupied space
    if symmetry is None:
        symmetry = _default_symmetry(basis_a, basis_b)
    given  = [basis_a, basis_b]
    for k in range(2):
        if _is_input(given[k]) and irrep_labels(read_symmetry(given[k])) != irrep_labels(symmetry):
            raise Start_Orbital_Error(f"{_name(given[k])}: symmetry '{read_symmetry(given[k])}' differs from '{symmetry}'")
    bases  = [basis_shells(basis_a), basis_shells(basis_b)]
    orbs   = [orb_a, orb_b]
    layout = [irrep_layout(bases[k], symmetry) for k in range(2)]
    labels = layout[0][0]
    for k in range(2):
        if orbs[k].n_sym != len(labels) or list(orbs[k].n_bas) != layout[k][2]:
            raise Start_Orbital_Error(f"orbital file nBas {orbs[k].n_bas} does not match the basis layout {layout[k][2]}")
        if orbs[k].type_index is None:
            raise Start_Orbital_Error("orbital file has no #INDEX section")
        for g in range(len(labels)):
            C   = orbs[k].coefficients[g]
            S   = _irrep_matrix(bases[k], layout[k][1][g], layout[k][2][g], bases[k], layout[k][1][g], layout[k][2][g], shell_overlap)
            err = float(np_abs(C.T @ S @ C - eye(C.shape[1])).max()) if C.shape[1] else 0.0
            if not err <= 1.0e-6:
                raise Start_Orbital_Error(f"irrep {labels[g]}: the orbitals of the {('first', 'second')[k]} file are not orthonormal "
                                          f"in its basis (max |C'SC - 1| = {err:.1e}); the basis does not match the file")
    out = []
    for g in range(len(labels)):
        S     = _irrep_matrix(bases[0], layout[0][1][g], layout[0][2][g], bases[1], layout[1][1][g], layout[1][2][g], shell_overlap)
        found = {}
        for code in list(OCCUPIED_TYPES) + [OCCUPIED_TYPES]:
            cols = [[i for i in range(len(orbs[k].type_index[g])) if orbs[k].type_index[g][i] in code] for k in range(2)]
            if cols[0] and cols[1]:
                M = orbs[0].coefficients[g][:, cols[0]].T @ S @ orbs[1].coefficients[g][:, cols[1]]
                try:
                    found[code] = svd(M, compute_uv=False) ** 2
                except LinAlgError as e:
                    raise Start_Orbital_Error(f"irrep {labels[g]}: numerical failure in space_overlaps: {e}") from e
        out.append(found)
    return out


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
        kwargs["job_section"] = _check_job_reads(new_basis, out, kwargs.get("job_section"))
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
    # os.open with O_EXCL applies the umask itself; reading the umask would mean setting it, for all threads of the process
    tmp = out.parent / f".{out.name}.{uuid4().hex}.tmp"
    fd  = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, out)
    except BaseException:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise


def _check_job_reads(job_input, out: Path, section: Optional[int]) -> Optional[int]:
    # the number of the &RASSCF section that reads the output file. With several sections it is the one, and the only
    # one, whose FileOrb is that file: another section with other spaces would read the same orbitals by position.
    # This holds also when the caller names the section. A FileOrb of another section that the module cannot follow
    # (a relative path, a variable) is taken for another file only if its last component has another name; $Project
    # can stand for anything, so $Project.X counts as another file only if the output does not end in .X
    if section is not None and (isinstance(section, bool) or not isinstance(section, int)):
        raise Start_Orbital_Error(f"{_name(job_input)}: job_section {section!r}: a whole number, counted from 0")
    if re.match(r"(RUN|ONE|NAT|ORB)\d+$", out.name) and any(x.startswith(">") for x in _input_lines(job_input)):
        raise Start_Orbital_Error(f"the start file must not be called {out.name}: >>COPY and >>RM lines for &GENANO write and remove such names")
    count = len(_rasscf_blocks(job_input))
    if count == 1:
        _section_reads(job_input, out, section)
        return section
    found = []
    why   = []
    for k in range(count):
        block, keys = _rasscf(job_input, k)
        if "FILE" not in keys:
            why.append(f"section {k + 1} has no FileOrb")
            continue
        try:
            path = _file_orb(block, keys, job_input)
        except Start_Orbital_Error as e:
            last = _value(block, keys["FILE"][0], job_input).strip().strip("\"'").split("/")[-1]
            tail = _PROJECT_FILE.match(last)
            if last == out.name or (tail is not None and out.name.endswith(tail.group(1))) or ("$" in last and tail is None):
                raise Start_Orbital_Error(f"&RASSCF section {k + 1} could read the start file too: {e}") from e
            why.append(f"section {k + 1}: {e}")
            continue
        _path_fits(path, job_input, k)
        if Path(path).resolve() == out.resolve():
            found.append(k)
        else:
            why.append(f"section {k + 1} reads {path}")
    if len(found) != 1:
        raise Start_Orbital_Error(
            f"{_name(job_input)}: {len(found)} of the {count} &RASSCF sections read the start file {out}, one must: "
            + ("; ".join(why) if not found else f"sections {[k + 1 for k in found]}")
        )
    if section is not None and section != found[0]:
        raise Start_Orbital_Error(
            f"{_name(job_input)}: job_section {section} (counted from 0) asked for, but section {found[0]} reads the start file {out}"
        )
    return found[0]


def _section_reads(job_input, out: Path, section: Optional[int]):
    # the contract (THEORY.md, Supported inputs): &RASSCF reads FileOrb, whose value is one path, absolute or
    # '$CurrDir/...' with $CurrDir the folder of the job input file (the pipeline runs every job from its own
    # folder), and that path resolved must be the output file resolved. A relative path, another variable, quotes
    # or blanks raise: Molcas resolves a relative name in its work directory, which the module cannot see.
    # Version 5 compared the last path component only and accepted LUMORB
    block, keys = _rasscf(job_input, section)
    name        = _name(job_input)
    if "FILE" not in keys:
        raise Start_Orbital_Error(f"{name}: &RASSCF has no FileOrb, so RASSCF would not start from {out}; {FAMILY}")
    path = _file_orb(block, keys, job_input)
    _path_fits(path, job_input)
    if Path(path).resolve() != out.resolve():
        value = _value(block, keys["FILE"][0], job_input).strip()
        raise Start_Orbital_Error(f"{name}: &RASSCF reads FileOrb '{value}' = {Path(path).resolve()}, not the file "
                                  f"being written ({out.resolve()})")


def _csf_count(n_el: int, spin2: int, n_act: List[int], sym: int) -> int:
    # the number of configuration state functions of a complete active space: determinants with M = S minus those with
    # M = S + 1, of the right symmetry. Without symmetry one irrep, with Ci two (sym 0 = gerade)
    n_g = n_act[0]
    n_u = n_act[1] if len(n_act) > 1 else 0

    def determinants(two_m):
        n_up, n_down = (n_el + two_m) // 2, (n_el - two_m) // 2
        if n_down < 0:
            return 0
        total = 0
        for i in range(n_up + 1):
            for j in range(n_down + 1):
                if len(n_act) == 1 or (i + j) % 2 == sym:
                    total += comb(n_u, i) * comb(n_g, n_up - i) * comb(n_u, j) * comb(n_g, n_down - j)
        return total

    return determinants(spin2) - determinants(spin2 + 2)


def _file_orb(block, keys, job_input) -> str:
    # the path as Molcas gets it, $CurrDir filled in
    name  = _name(job_input)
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
    return path


def _path_fits(path: str, job_input, k: Optional[int] = None):
    if len(path) > PATH_LENGTH:
        raise Start_Orbital_Error(
            f"{_name(job_input)}: {'&RASSCF section ' + str(k + 1) if k is not None else '&RASSCF'} reads '{path}', {len(path)} characters; "
            f"Molcas keeps the first {PATH_LENGTH}, which may be another file"
        )

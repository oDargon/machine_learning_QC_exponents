from pathlib import Path
from typing import List, Optional, Sequence
import re
import shutil
from numpy import array, float64, ndarray
from .exponent_handler import Exponent_Set
from .parsing import make_input_from_template, is_genano_only
from .common import Job_Status
from .start_orbitals import Start_Orbital_Error, basis_shells, write_projected_start
import subprocess





PROJECTORB_START = "start.InpOrb"
PROJECTORB_ERROR   = "projectorb_error.txt"
PROJECTORB_QUALITY = "projectorb_quality.txt"
# MOLCAS keeps the FileOrb path in a Character(128) (Include/general.fh, StartOrbFile): one character more
# and RASSCF stops with "RdVec: File not found"
PROJECTORB_PATH  = 128
# "overlap" or "energy" (see project_start_orbitals); the same for every job of a run
PROJECTORB_WEIGHTING = "overlap"


def stage_projectorb_reference(reference, submit_dir: Path, start_dir: Path) -> Optional[Path]:
    # copies the reference job (j.inp, j.RasOrb) into the run's own folder. reference: a folder name in the submit
    # dir or an absolute path; empty -> no ProjectOrb
    if not reference:
        return None
    src = Path(reference)
    if not src.is_absolute():
        src = submit_dir / src
    projectorb = start_dir / "projectorb_reference"
    projectorb.mkdir(exist_ok=True)
    for name in ("j.inp", "j.RasOrb"):
        shutil.copy(src / name, projectorb / name)
    return projectorb


def check_projectorb(projectorb: Path, template: Path, basis: Exponent_Set, check_dir: Path, *, free: Sequence[int] = ()):
    # one start file made before any job runs: a reference, template or basis that ProjectOrb refuses stops the run
    # with the module's own message (later refusals are single failed candidates). Returns its quality report. free: the
    # shells whose size changes during the run; they get the reference's primitives, which hold its orbitals, so that a
    # too small first size does not pass for a wrong reference
    check_dir.mkdir(exist_ok=True)
    if len(free) > 0:
        basis  = basis.copy(no_energy=True)
        shells = basis_shells(projectorb / "j.inp")
        for l in free:
            if l >= len(basis.exponents):
                continue
            if l < len(shells) and len(shells[l].exponents) > 0:
                basis.set_shell_exponents(l, shells[l].exponents)
            else:
                basis.uncontract_shell(l)
    make_input_from_template(check_dir / "check.input", template, basis)
    return write_projected_start(projectorb / "j.RasOrb", projectorb / "j.inp", check_dir / "check.input",
                                 check_dir / PROJECTORB_START, weighting=PROJECTORB_WEIGHTING)


class Molcas_Job:

    def __init__(
        self,
        job_id: int,
        job_dir: Path,
        template_path: Path,
        extract_path: Path,
        exponent_set: Exponent_Set,
        overwrite: bool = False,
        *,
        input_name: str = None,
        logging: bool   = False,
        name: str       = None,
        rasorbs: None | Path | str | List[Path | str] = None,
        projectorb: None | Path | str = None,

    ):
        
        self.job_id         = job_id
        self.job_dir        = Path(job_dir)
        self.template_path  = Path(template_path)
        self.extract_path   = Path(extract_path)
        self.input_name     = input_name if input_name is not None else "input"
        self.logging        = logging
        self.expo_name      = name if name is not None else "None"
        self.handle         = None #Handle used by the manager to asses job completion

        # Freeze exponent_set inside job
        self.exponent_set = exponent_set.copy(no_energy=True)
        self.overwrite    = overwrite

        # Runtime state
        self.status          = Job_Status.CREATED
        self.external_job_id = None
        self.results         = None
        self.out_ras_orbs    = []

        # Derived paths
        self.input_file   = self.job_dir / (self.input_name +".input")
        self.output_file  = self.job_dir / (self.input_name+".log")
        self.extract_file = self.job_dir / ("extractor.sh")
        self.raw_rasorbs  = rasorbs
        self.rasorb_files = []

        # ProjectOrb: folder with the reference job (j.inp, j.RasOrb). The template's &RASSCF must read
        # FileOrb $CurrDir/start.InpOrb; the start file is projected onto every job's own basis
        self.projectorb       = Path(projectorb) if projectorb is not None else None
        self.projectorb_file  = self.job_dir / PROJECTORB_START
        self.projectorb_error = None
    
    def prepare_job(self):
        if (self.logging): print(f"[MolcasJob] Preparing job '{self.job_id}' in {self.job_dir}")


        if self.status != Job_Status.CREATED:
            raise RuntimeError("Job already prepared or processed")

        self.exponent_set.label = self.job_id

        if self.job_dir.exists():
            if not self.overwrite:
                raise FileExistsError(f"Job directory {self.job_dir} already exists")
            else:
                # ---- SAFETY GUARD ----
                if len(self.job_dir.resolve().parts) < 3:
                    raise RuntimeError(
                        f"Refusing to delete shallow directory: {self.job_dir}"
                    )

                shutil.rmtree(self.job_dir)

        self.job_dir.mkdir(parents=True)

        if not self.template_path.exists():
            raise FileNotFoundError(f"Template file {self.template_path} does not exist")


        self.method              = self.extract_method_from_template()
        self.exponent_set.method = self.method

        make_input_from_template(self.input_file, self.template_path, self.exponent_set, job_id=self.job_id)
        self.make_extractor()

        self.rasorb_files = []
        for src in self._validate_rasorbs():
            dst = self.job_dir / src.name
            shutil.copy(src, dst)
            self.rasorb_files.append(dst)

        if self.projectorb is not None:
            if len(str(self.projectorb_file)) > PROJECTORB_PATH:
                raise RuntimeError(
                    f"ProjectOrb: the start file path has {len(str(self.projectorb_file))} characters, MOLCAS reads "
                    f"at most {PROJECTORB_PATH} ({self.projectorb_file}). Use a shorter work dir."
                )
            try:
                quality = write_projected_start(self.projectorb / "j.RasOrb", self.projectorb / "j.inp", self.input_file, self.projectorb_file,
                                                weighting=PROJECTORB_WEIGHTING)
                lost    = quality.electrons_lost()
                (self.job_dir / PROJECTORB_QUALITY).write_text(f"worst held {quality.worst_held():.6f}"
                                                               + (f", electrons outside the basis {lost:.6f}" if lost is not None else "") + "\n")
            except Start_Orbital_Error as e:
                # a basis the reference cannot be projected onto is a failed candidate, not a failed run:
                # the job is never submitted and scores like a failed MOLCAS job
                self.projectorb_error = str(e)
                (self.job_dir / PROJECTORB_ERROR).write_text(self.projectorb_error + "\n")
                self.status = Job_Status.FAILED
                if self.logging:
                    print(f"[MolcasJob] ProjectOrb refused job '{self.job_id}': {self.projectorb_error}")
                return

        self.status = Job_Status.PREPARED
        # self.exponent_set.save(self.job_dir)

    def _validate_rasorbs(self) -> list[Path]:
        if self.raw_rasorbs is None:
            return []

        if isinstance(self.raw_rasorbs, (str, Path)):
            items = [self.raw_rasorbs]
        elif isinstance(self.raw_rasorbs, list):
            items = self.raw_rasorbs
        else:
            raise ValueError(
                f"Invalid rasorb value: {self.raw_rasorbs}. "
                "Must be None, str, Path, or list of str/Path."
            )

        result = []
        for item in items:
            if not isinstance(item, (str, Path)): 
                raise ValueError(f"Invalid rasorb item: {item}. Must be str or Path.")

            path = Path(item)

            if not path.exists():
                raise FileNotFoundError(f"Rasorb file does not exist: {path}")

            if path.suffix.lower() != ".rasorb":
                raise ValueError(f"Invalid rasorb file extension: {path}. Expected a .Rasorb file.")

            result.append(path)

        return result

    def make_extractor(self):
        if not self.extract_path.exists():
            raise FileNotFoundError(f"Extractor file {self.extract_path} does not exist")

        shutil.copy(self.extract_path, self.extract_file)
        self.extract_file.chmod(0o755)

    def update_from_output(self):
        if self.status != Job_Status.SUBMITTED:
            raise RuntimeError("Cannot update job that wasn't submitted")
        
        if not self.output_file.exists():
            self.status = Job_Status.FAILED
            if self.logging:
                print(f"[MolcasJob] Output file not found for job '{self.job_id}'. Marked as FAILED.")
            self.save_exponent_file()
            return

        # Extract energy
        energy = self.extract_energy_from_output()

        if energy is None:
            self.status = Job_Status.FAILED
            if self.logging:
                print(f"[MolcasJob] Could not extract energy for job '{self.job_id}'. Marked as FAILED.")
            self.save_exponent_file()
            return

        # Extract MOLCAS timing ("--- Module auto spent X seconds") from end of log
        molcas_time_sec = None
        with open(self.output_file) as f:
            for line in reversed(f.readlines()):
                if "Module auto spent" in line:
                    try:
                        molcas_time_sec = float(line.split()[-2])
                    except (ValueError, IndexError):
                        pass
                    break
        self.molcas_time_sec = molcas_time_sec

        # Energy found, mark complete
        self.results = {"energy": energy, "molcas_time_sec": molcas_time_sec}
        self.status  = Job_Status.COMPLETED

        # Check for ANO file and extract resulting contractions if present
        resulting_contraction = None
        ano_files = [f for f in self.job_dir.iterdir() if f.suffix.upper() == ".ANO"]
        if ano_files:
            try:
                resulting_contraction = self._extract_ano_contractions(ano_files[0])
            except Exception as e:
                if self.logging:
                    print(f"[MolcasJob] ANO parse error for job '{self.job_id}': {e}")
                resulting_contraction = None
            if self.logging:
                print(f"[MolcasJob] ANO file found for job '{self.job_id}': {ano_files[0].name}")

        # Update exponent set
        self.exponent_set.assign_results(energy=energy, resulting_contraction=resulting_contraction, molcas_time_sec=molcas_time_sec)
        self.save_exponent_file()

        if self.logging:
            print(f"[MolcasJob] Job '{self.job_id}' completed. Energy: {energy}")

    def save_exponent_file(self, custom_location: Path | str = None):

        if custom_location is not None:
            if self.expo_name == "None":
                self.exponent_set.save(custom_location)
            else:
                self.exponent_set.save(custom_location, self.expo_name)
        else:
            if self.expo_name == "None":
                self.exponent_set.save(self.job_dir)
            else:
                self.exponent_set.save(self.job_dir, self.expo_name)

    def extract_method_from_template(self):
        """
        Extracts the method block from the template file.
        Method is defined as everything after &SEWARD,
        excluding comment (*) and blank lines.
        Line breaks are preserved between kept lines.
        """
        method_lines    = []
        in_seward_block = False

        text = self.template_path.read_text()
        if is_genano_only(text):
            # standalone GENANO job (see parsing.is_genano_only): no &SEWARD, the method is the &GENANO block
            start = re.search(r"^\s*&GENANO", text, flags=re.MULTILINE | re.IGNORECASE).start()
            return "\n".join(ln.strip() for ln in text[start:].splitlines() if ln.strip() and not ln.strip().startswith("*"))

        with open(self.template_path) as f:
            for line in f:
                stripped = line.strip()

                if not in_seward_block:
                    if stripped.upper().startswith("&SEWARD"):
                        in_seward_block = True
                    continue

                # After &SEWARD
                if not stripped:           # skip blank lines
                    continue
                if stripped.startswith("*"):  # skip Molcas comments
                    continue

                method_lines.append(stripped)

        if not in_seward_block:
            raise ValueError(
                f"&SEWARD block not found in template {self.template_path}"
            )

        method_block = "\n".join(method_lines)

        if not method_block and self.logging:
            print(f"[MolcasJob] Warning: SEWARD found but no method content detected.")

        return method_block

    # def extract_energy_from_output(self):
    #     energy = None

    #     if not self.output_file.exists():
    #         return None

    #     with open(self.output_file) as f:
    #         for line in f:
    #             if "::" in line:
    #                 parts = line.strip().split()
    #                 for token in reversed(parts):
    #                     try:
    #                         energy = float(token)
    #                         break   # stop scanning tokens in this line
    #                     except ValueError:
    #                         continue

    #     return energy
    
    # def extract_energy_from_output(self):
    #     energies = []

    #     if not self.output_file.exists():
    #         return None

    #     with open(self.output_file) as f:
    #         for line in f:
    #             if "::" in line:
    #                 if "CASPT2 Root" in line:
    #                     parts = line.strip().split()
    #                     for token in reversed(parts):
    #                         try:
    #                             energy = float(token)
    #                             energies.append(energy)
    #                             break
    #                         except ValueError:
    #                             continue

    #     if not energies:
    #         return None

    #     return sum(energies) / len(energies)

    
    def extract_energy_from_output(self):
        if not self.output_file.exists():
            return None

        if not self.extract_file.exists():
            return None

        try:
            result = subprocess.run(
                [str(self.extract_file), str(self.output_file)],
                cwd=self.job_dir,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            if self.logging:
                print(f"[MolcasJob] Extractor failed for job '{self.job_id}': {e.stderr.strip()}")
            return None

        output = result.stdout.strip()

        if not output:
            return None

        try:
            return float(output)
        except ValueError:
            if self.logging:
                print(f"[MolcasJob] Invalid extractor output for job '{self.job_id}': {output}")
            return None
 
    def _extract_ano_contractions(self, ano_file: Path) -> Optional[List[ndarray]]:
        with open(ano_file) as f:
            lines = [ln.strip() for ln in f if ln.strip()]

        shells = []
        i = 0
        while i < len(lines):
            parts = lines[i].split()
            if len(parts) != 2:
                if self.logging:
                    print(f"[MolcasJob] Unexpected ANO header line: '{lines[i]}'")
                return None
            try:
                n_prim, n_cont = int(parts[0]), int(parts[1])
            except ValueError:
                if self.logging:
                    print(f"[MolcasJob] Non-integer ANO header in shell {len(shells)}: '{lines[i]}'")
                return None
            i += 1

            rows = []
            for row_idx in range(n_prim):
                vals = []
                while len(vals) < n_cont:
                    if i >= len(lines):
                        if self.logging:
                            print(f"[MolcasJob] Unexpected end of ANO file in shell {len(shells)}, row {row_idx}")
                        return None
                    try:
                        vals.extend(map(float, lines[i].split()))
                    except ValueError:
                        if self.logging:
                            print(f"[MolcasJob] Non-numeric ANO data in shell {len(shells)}, row {row_idx}: '{lines[i]}'")
                        return None
                    i += 1
                if len(vals) != n_cont:
                    if self.logging:
                        print(f"[MolcasJob] ANO row width mismatch in shell {len(shells)}: expected {n_cont}, got {len(vals)}")
                    return None
                rows.append(vals)

            # ANO stores (n_prim x n_cont); our convention is (n_cont x n_prim)
            shells.append(array(rows, dtype=float64).T)

        if len(shells) != len(self.exponent_set.exponents):
            if self.logging:
                print(
                    f"[MolcasJob] ANO shell count ({len(shells)}) does not match "
                    f"exponent shells ({len(self.exponent_set.exponents)}) for job '{self.job_id}'"
                )
            return None

        for l, (mat, n_prim_expected) in enumerate(zip(shells, self.exponent_set.lengths)):
            if mat.shape[1] != n_prim_expected:
                if self.logging:
                    print(
                        f"[MolcasJob] ANO shell {l} primitive count mismatch: "
                        f"got {mat.shape[1]}, expected {n_prim_expected}"
                    )
                return None

        return shells

    def mark_submitted(self):

        if self.status != Job_Status.PREPARED:
            raise RuntimeError("Cannot submit unprepared job")

        self.status = Job_Status.SUBMITTED

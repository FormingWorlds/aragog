# Installation

!!! note
    The standard way of installing this version of Aragog is within the PROTEUS Framework, as described in the [PROTEUS installation guide](https://proteus-framework.org/PROTEUS/installation.html#9-install-submodules-as-editable).  
    
## Quick install

The basic procedure is to install Aragog into a Python environment. For example, if you are using a Conda distribution to create and manage Python environments (e.g. [Anaconda](https://www.anaconda.com/download)), create a new environment noting that Aragog requires Python >= 3.12. Once created, make sure to activate the environment. To achieve this, terminal commands are given below, but you can also use the Anaconda Navigator (or similar GUI) to create and activate environments:

```sh
conda create -n aragog python
conda activate aragog
```

Alternatively, you can create and activate a [virtual environment](https://docs.python.org/3/library/venv.html).

Install Aragog and check that Python can load CVODE.

```sh
python -m pip install fwl-aragog
aragog --versions
```

Look for `CVODE usable: yes`. If Aragog cannot import `sundials4py`, the entropy solver uses SciPy `BDF` for a stratified core and `Radau` otherwise.

## Developer install

```sh
git clone git@github.com:FormingWorlds/aragog.git aragog
cd aragog
```

### System dependencies

The [sundials4py 7.9.0 wheels](https://pypi.org/project/sundials4py/7.9.0/#files) include the serial SUNDIALS library.
For standard CPython 3.12 and 3.13, use Linux x86-64 (glibc 2.27 or later, or musl 1.2 or later), macOS on Intel, or macOS on Apple silicon.
PyPI has no Linux ARM64 wheel for this release.
On an ARM Mac, a native Python environment uses the macOS ARM64 wheel.
A Linux container needs an x86-64 environment, for example a Docker image built and run with `--platform linux/amd64`.

### Editable install

```sh
python -m pip install -e .
python -m pip install -e ".[docs,test]"  # include documentation and test tools
```

The `cvode` and `jax` extras are aliases for the standard solver installation.

## Production solver path: SUNDIALS CVODE + JAX analytic Jacobian

Aragog installs `sundials4py`, JAX and Equinox as core dependencies.
The default `solver_method = "cvode"` selects CVODE with BDF and Newton iteration.
PROTEUS registers the factory for the analytic Jacobian.
Without a registered factory, CVODE estimates the Jacobian by finite differences.

## Running on HPC clusters

Aragog uses the **serial** CVODE binding and never calls `MPI_Init` or any other MPI primitive. The solver is single-process; parallelism in PROTEUS-coupled runs is exposed through ensembles of independent runs (e.g. one SLURM job per planet, or `pytest -n auto` for the local test suite), not through MPI within a single integration.

That deliberate choice surfaces three failure modes on shared HPC modules where MPI libraries are loaded by default. None are bugs in Aragog; all are environment-level conflicts that the local stacks can introduce.

### MPI_Comm_dup before MPI_INIT

```text
*** The MPI_Comm_dup() function was called before MPI_INIT was invoked.
*** This is disallowed by the MPI standard.
*** Your MPI job will now abort.
```

An MPI-enabled dependency such as netCDF4 can load an incompatible MPI library when the shell already has an MPI module loaded.

Fix: unload the MPI module before launching Aragog.

```bash
module unload openmpi   # or: module purge && module load <minimal stack>
which mpirun || echo "MPI cleared"
aragog run config.toml --eos-dir "$ARAGOG_TEST_EOS_DIR"
```

For SLURM job scripts, prefer the same `module purge` + targeted load pattern at the top of the batch file; do not let the cluster's site-default `module load openmpi` propagate into the job environment. Reference for the underlying mpi4py initialisation behaviour: [mpi4py docs (3.0.1 PDF)](https://mpi4py.readthedocs.io/_/downloads/en/3.0.1/pdf/).

### Mismatched conda + system MPI

Symptom: `import netCDF4` raises a dynamic-loader error mentioning a missing `libmpi.so.<N>` or version mismatch. Cause: the conda environment built `netCDF4` against `libmpi` from `conda-forge`, but `LD_LIBRARY_PATH` points at the system OpenMPI install loaded by `module load`.

Fix: keep the conda env self-contained. Either install `nompi` builds (`conda install -c conda-forge "netcdf4=*=nompi*"`) or run with the conda env's own `libmpi` first on the path (`module purge` typically restores this).

### `mpiexec` / `srun` wrappers

Aragog must NOT be launched through `mpiexec`, `mpirun`, or `srun --mpi=pmi2`. Doing so spawns multiple ranks each running the same serial integration, which is at best wasteful (every rank computes the same trajectory) and at worst gives nondeterministic NetCDF output if multiple ranks try to write to the same file. The job script should call `aragog run …` (or PROTEUS's `proteus start …`) directly.

If you need ensembles, parallelise across array tasks (`#SBATCH --array=0-99`) and let each task run a single serial Aragog integration.

## Equation-of-state tables

The entropy solver requires a directory of pressure-entropy (P-S) lookup tables in the SPIDER format. The files needed and their format are documented in [Reference: data](../Reference/data.md).

In production runs (PROTEUS-coupled or standalone), Aragog uses the [PALEOS](https://scixplorer.org/abs/2026arXiv260503741A/abstract) multiphase equation of state (Attia et al. (2026)[^cite-attia2026]). PALEOS extends the entropy axis down to 0 K and uses a phase-aware blend of independent solid and liquid sub-tables joined through the lever rule on $\phi$, which gives a usable EOS down to fully solid late-stage mantle states where the original SPIDER table extrapolates. PROTEUS produces the PALEOS tables on-the-fly through Zalmoxis from a configured composition and P-T melting curve.

For SPIDER-parity reproduction or older reference runs, Aragog also accepts the Wolf & Bower (2018)[^cite-wolfbower2018] RTpress liquid EOS through the `phase_solid` / `phase_liquid` config keys.

For a standalone install, point the `eos_dir` argument of `EntropySolver.from_file()` at any directory containing the ten required files; the canonical file list and schema are documented in [Reference: data](../Reference/data.md).

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [arXiv:2605.03741](https://arxiv.org/abs/2605.03741).
[^cite-wolfbower2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO3 melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59–74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).

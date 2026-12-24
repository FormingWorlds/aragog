# Tools

Scripts that build stored references, run verification cases and make figures. Each script states its inputs and outputs in its module docstring.

## Cell mass in stored references

The files `subgrid_lid_v0_reference.npz`, `mesh_refinement_off_reference.npz`, `mlt_switch_width_w0.npz` and `rheology_off_main_reference.npz` in `tests/reference/` hold rates in which the mass of a cell is its volume times the density of the entropy tables. The solver takes that mass from the structure. Tests that read these files use the `mass_from_tables` fixture of `tests/conftest.py`, which puts the table density in place of the structure density, so they compare every other term of the rates.

## Switch width in stored references

The width $w$ of the mixing-length switch (`mlt_switch_width`) changes the eddy diffusivity near $\partial S/\partial r = 0$, so each stored reference holds one width:

- The stored arrays of `verification/generate_rheology_off_reference.py` (`tests/reference/rheology_off_main_reference.npz`, built with `--main-tree` in a checkout of the commit it names) and `verification/generate_mesh_refinement_off_reference.py` (`tests/reference/mesh_refinement_off_reference.npz`) come from commits with the hard switch only; their tests run the current code at $w = 0$. The 4 arrays of the first file with the separation flux of a mush come from its `updated_commit`, with $w = 0$ set by the script: `--main-tree` in a checkout of that commit and `--update rhs/gravsep/mushy rhs/gravmix/mushy`.
- The 4 SSC generators set $w = 0$, because their stored files hold states of the hard switch: `verification/generate_ssc_0d_reference_benchmarks.py`, `verification/generate_ssc_scaling_exponents_benchmarks.py`, `verification/generate_ssc_solver_wiring_benchmarks.py` and `verification/evaluate_mlt_top_slope_calibration.py`. `verification/run_surface_lid_v5_rows.py` (`tests/reference/surface_lid_v5_rows.json`) runs its rows through the last one and has $w = 0$ too. The solvers of `tests/test_mlt_calibration_smoke.py::test_stagnant_lid_scaling_exponents` and `tests/test_rheology_verification_smoke.py::test_0d_stagnant_lid_reference_and_yield_thinning` on these files use $w = 0$ too. The case_06 state of the onset law (`tests/reference/ssc_case_06_onset_law.json`, built by `tests/reference/build_ssc_case_06_law.py`) takes the default width. The generator inputs of the 4 files differ from their records, so `--check` warns; a generator builds its file again only with `--full`.
- `verification/run_verification.py`, `verification/run_ic_heating_verification.py` and `tests/reference/build_surface_lid_c3_molten.py` set no width and take the default ($10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$). A change of the default can change their references: build again each one whose test then fails, and give the law difference in the commit.
- A comparison with SPIDER sets $w = 0$, the hard switch of SPIDER at every node except the 2 boundary nodes: `verification/run_spider_parity.py`, `verification/run_spider_parity_flux.py` and `verification/run_spider_parity_qrs.py`.
- The hard-switch array file `tests/reference/mlt_switch_width_w0.npz` is built by `tests/reference/build_mlt_switch_width_w0.py` in a checkout of the commit that the file names; at $w = 0$ the current law differs from it only in $\kappa_h$ at the CMB node with inner boundary condition 1.

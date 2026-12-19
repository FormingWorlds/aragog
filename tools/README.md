# Tools

Scripts that build stored references, run verification cases and make figures. Each script states its inputs and outputs in its module docstring.

## Switch width in stored references

The width $w$ of the mixing-length switch (`mlt_switch_width`) changes the eddy diffusivity near $\partial S/\partial r = 0$, so each stored reference holds one width:

- A reference of the current Aragog law takes the default width ($10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$): `verification/generate_rheology_off_reference.py` (`tests/reference/rheology_off_main_reference.npz`), `verification/run_verification.py`, `verification/run_ic_heating_verification.py`, `verification/generate_ssc_solver_wiring_benchmarks.py`, `verification/generate_mesh_refinement_off_reference.py`, `verification/generate_alpha_mush_reference.py`, `verification/generate_ssc_0d_reference_benchmarks.py`, `verification/generate_ssc_scaling_exponents_benchmarks.py`, `verification/evaluate_mlt_top_slope_calibration.py` (`tests/reference/ssc_mlt_top_slope_calibration.json`), `verification/run_surface_lid_v5_rows.py` (`tests/reference/surface_lid_v5_rows.json`) and `tests/reference/build_surface_lid_c3_molten.py` set no width. A change of the default can change these references: build again each one whose test then fails, and give the law difference in the commit. Of their stored references only `rheology_off_main_reference.npz` holds runs at the default width; the others hold runs of the hard switch, and their tests pass at the default width. The generator inputs of `tests/reference/ssc_solver_wiring_benchmarks.json` differ from its record, so `--check` warns, and the generator builds it again only with `--full`.
- A comparison with SPIDER sets $w = 0$, the hard switch of SPIDER at every node except the 2 boundary nodes: `verification/run_spider_parity.py`, `verification/run_spider_parity_flux.py` and `verification/run_spider_parity_qrs.py`.
- The hard-switch array file `tests/reference/mlt_switch_width_w0.npz` is built by `tests/reference/build_mlt_switch_width_w0.py` in a checkout of the commit that the file names; at $w = 0$ the current law differs from it only in $\kappa_h$ at the CMB node.

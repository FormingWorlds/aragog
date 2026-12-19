"""Build and check Aragog on a Python 3.12 PROTEUS installation with the test dependencies.

Run python check_joint_platform.py ARAGOG_CHECKOUT NEW_OUTPUT_DIRECTORY.
Set PROTEUS_DIR, RAD_DIR, FWL_DATA and ARAGOG_TEST_EOS_DIR before the check.
A local wheel directory can supply the build dependencies and sundials4py via PIP_FIND_LINKS.
"""

from __future__ import annotations

import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# The reference columns are time (yr), temperatures (K), melt fraction,
# fluxes (W/m²) and atmospheric water (kg). The last 3 limits are in J, 1 and 1.
STATE = ('T_magma', 'T_cmb', 'Phi_global', 'F_int', 'F_cmb', 'H2O_kg_atm')
ENERGY = ('step_solver_residual_J', 'E_core_residual_frac', 'E_residual_cons_frac')
REFERENCE = {
    'mqcore': """
0.0 3712.886641745756 6310.082388349131 1.0 15629.64278646359 0.0 1.308227835265988e+19
1.0 3712.886641745756 6310.082388349131 1.0 15629.64278646359 0.0 1.308227835265988e+19
2.0 3725.0535022714344 6310.079737964764 1.0 15629.64278646359 1068.449631991537 1.3094320179720819e+19
""",
    'three': """
0.0 3720.414394850411 8550.536125806322 1.0 15750.631451551359 5357088086.109117 1.5506356623071695e+18
1.0 3720.414394850411 8550.536125806322 1.0 15750.631451551359 5357088086.109117 1.5506356623071695e+18
2.0 3740.2971171395607 8515.767477162244 1.0 15750.631451551359 12846832.835816123 1.5536671426169188e+18
32.0 3740.0034818008585 8515.067230709223 1.0 16073.255518071583 8654.461458202204 1.5536216624824975e+18
62.0 3739.7098782903286 8514.367449618578 1.0 16068.458476112804 8647.855186002784 1.5535762085131456e+18
162.00062 3738.731327004962 8512.035164502398 1.0 16063.662927631354 8644.689216496052 1.5534248683147325e+18
322.001612 3737.166703845519 8508.30602048762 1.0 16047.686863253348 8634.980642762474 1.5531833781584801e+18
578.0031992000002 3734.666005853814 8502.345823038715 1.0 16022.164908707939 8619.472311257932 1.5527986642480218e+18
987.6057387200004 3730.6717832617396 8492.825938812774 1.0 15981.431151908537 8594.72678983355 1.5521873851498644e+18
1642.969801952001 3724.298629532905 8477.636077831237 1.0 15916.515645803032 8555.316215942323 1.5512202000548122e+18
2691.5523031232024 3714.146450116261 8453.439235642796 1.0 15813.308782535363 8492.7227488162 1.5497002829577846e+18
4369.284304997124 3698.141587516158 8415.418743421213 1.0 15649.84652086275 8393.768124126529 1.5473560166559145e+18
7053.6555079954 3672.8949725123625 8355.508937240837 1.0 15394.491825273171 8239.500528363746 1.5437868667491313e+18
11348.649432792641 3633.6363057643953 8262.543247813737 1.0 14997.482382643906 8000.555670184584 1.5385463399004055e+18
18220.639712468226 3573.402974219517 8120.432984056109 1.0 14394.09802598712 7639.410538382095 1.5312127690148844e+18
23718.231936208693 3528.3318990058674 8014.467243599131 1.0 13500.936386583415 7128.727474805239 1.5262504790585116e+18
28116.305715201066 3494.0512550488647 7934.079476387973 1.0 12857.987576262418 6793.902093535325 1.5227534803533156e+18
""",
}
LIMITS = {
    'mqcore': [
        0.0002196697325871355,
        8.9181949988415e-05,
        4.824094333027995e-08,
        0.0007232833831949392,
        0.01362310605327366,
        1259119089287168.0,
        851528256621527.9,
        3.3955809455901346e-06,
        4.2388164008522835e-05,
    ],
    'three': [
        0.018168471661283547,
        0.23431079103920638,
        4.219432353180785e-06,
        0.21992151201629895,
        2508.121488092467,
        2.4319980833734656e16,
        2791379983285757.0,
        0.0010713674584492622,
        0.0006034038087029752,
    ],
}
PINS = {
    'paleos_iron_eos_table_pt.dat': '9db5825c37ed873d13940b1d58863afa',
    'paleos_mgsio3_eos_table_pt.dat': 'ad42e3550974fb173861a02402b12b41',
    'paleos_mgsio3_tables_pt_proteus_solid.dat': 'a9d7bbbd8eea01e07106d4fe993d9d11',
    'paleos_mgsio3_tables_pt_proteus_liquid.dat': 'a99e32bfbb59a5d70db7b384b7caa346',
}


def build(source, out):
    """Build and import the solver in a fresh directory, then run each check."""
    if out.is_relative_to(source):
        raise ValueError('Choose an output directory outside the source tree')
    out.mkdir(parents=True)
    env = os.environ.copy()
    env.update(
        JAX_ENABLE_X64='1',
        JAX_PLATFORMS='cpu',
        OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
    )
    env.pop('PROTEUS_OUTPUT_PATH', None)
    env.pop('PYTHONOPTIMIZE', None)
    env.pop('SETUPTOOLS_SCM_PRETEND_VERSION', None)
    env.pop('SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FWL_ARAGOG', None)
    script = str(Path(__file__).resolve())
    with tempfile.TemporaryDirectory() as root:
        work = Path(root)
        pkg = work / 'package'
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=source, text=True
        ).strip()
        print('Aragog', commit, flush=True)
        subprocess.run(
            ['git', 'clone', '--local', '--no-checkout', str(source), str(pkg)], check=True
        )
        subprocess.run(['git', 'checkout', '--detach', commit], cwd=pkg, check=True)
        target = work / 'installed'
        pip = [sys.executable, '-m', 'pip', '--disable-pip-version-check']
        subprocess.run(
            pip + ['wheel', '--no-deps', '-w', str(out), str(pkg)],
            cwd=work,
            env=env,
            check=True,
        )
        [wheel] = out.glob('fwl_aragog-*.whl')
        print('WHEEL', wheel, hashlib.sha256(wheel.read_bytes()).hexdigest(), flush=True)
        subprocess.run(
            pip
            + [
                'install',
                '--no-deps',
                '--target',
                str(target),
                str(wheel),
                'sundials4py==7.9.0',
            ],
            cwd=work,
            env=env,
            check=True,
        )
        env['PYTHONPATH'] = os.pathsep.join(map(str, [target, pkg]))
        env['CHECK_TARGET'] = str(target)
        failed = []
        for case in ('solver', 'mqcore', 'three'):
            with (out / (case + '.log')).open('w') as stream:
                rc = subprocess.run(
                    [sys.executable, '-u', script, '--case', case, str(out)],
                    cwd=pkg,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                ).returncode
            print('RESULT', case, rc, flush=True)
            if rc:
                failed.append(case)
        if failed:
            raise SystemExit('Failed ' + ', '.join(failed))


def check_imports():
    """Require the wheel and the installed PROTEUS sources in each process."""
    import importlib.metadata

    import proteus
    import sundials4py

    import aragog
    from aragog.solver.cvode import available

    for m in (aragog, sundials4py, proteus):
        root = Path(os.environ['PROTEUS_DIR' if m is proteus else 'CHECK_TARGET']).resolve()
        print(m.__file__)
        assert Path(m.__file__).resolve().is_relative_to(root)
    assert available() and importlib.metadata.version('sundials4py') == '7.9.0'


def solver_tests(out):
    """Exercise the binding, option routing and stored Radau comparison."""
    from xml.etree import ElementTree

    import pytest

    xml = out / 'solver.xml'
    files = [
        'tests/test_' + s + '.py'
        for s in ('cvode', 'cvode_options', 'cvode_options_smoke', 'cvode_call_replay')
    ]
    assert (
        pytest.main(['-o', 'pythonpath=', '-q', '-rxXs', '--junitxml=' + str(xml), *files]) == 0
    )
    check_imports()
    cases = ElementTree.parse(xml).findall('.//testcase')
    assert all(any(c.get('classname').endswith(Path(f).stem) for c in cases) for f in files)
    skipped = [c.get('name') for c in cases if c.find('skipped') is not None]
    assert set(skipped) == {
        'test_every_cell_ends_within_the_bound_of_its_radau_reference',
        'test_the_cmb_node_ends_within_the_bound_of_its_radau_reference',
    }, skipped
    assert any(c.get('name') == 'test_strict_newton_meets_both_radau_bounds' for c in cases)


def compare(case, out):
    """Check all saved states after initialisation against the reference at rtol 1e-10.

    For each field the limit is its peak absolute error across the full plain
    run plus the range of the six peak errors. The three energy columns use
    peak absolute residuals in place of errors against a reference.
    """
    import numpy as np

    reference = np.loadtxt(REFERENCE[case].splitlines())
    with (out / 'runtime_helpfile.csv').open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    keys = ('Time', *STATE, *ENERGY)
    data = np.array([[float(r[k]) for k in keys] for r in rows])
    assert len(data) == len(reference) + 2 and np.isfinite(data).all()
    assert np.all(data[:2, 0] == 0.0)
    data = data[2:]
    np.testing.assert_array_equal(data[:, 0], reference[:, 0])
    errors = np.abs(data[:, 1:7] - reference[:, 1:])
    residuals = np.abs(data[:, 7:])
    peaks = np.column_stack((errors, residuals))
    failed = []
    for field, column, limit in zip(keys[1:], peaks.T, LIMITS[case], strict=True):
        i = column.argmax()
        value = column[i]
        margin = limit - value
        print(f'{case} {field} at {data[i, 0]} yr value={value} limit={limit} margin={margin}')
        if margin < 0:
            failed.append(field)
    assert not failed, failed


def coupled(case, here):
    """Run through the last required checkpoint and compare the saved rows."""
    import tomlkit
    from proteus import Proteus
    from proteus.data import (
        EOS_PALEOS_IRON,
        EOS_PALEOS_MGSIO3,
        EOS_PALEOS_MGSIO3_UNIFIED,
        dataset_dir,
    )

    from aragog.solver import entropy_solver as es

    target = 500.0
    for key, files, rev in [
        (EOS_PALEOS_IRON, ['iron_eos_table_pt'], 24929219),
        (EOS_PALEOS_MGSIO3_UNIFIED, ['mgsio3_eos_table_pt'], 24929219),
        (
            EOS_PALEOS_MGSIO3,
            ['mgsio3_tables_pt_proteus_solid', 'mgsio3_tables_pt_proteus_liquid'],
            25242964,
        ),
    ]:
        folder = dataset_dir(key)
        assert folder.name == f'r{rev}', folder
        for part in files:
            p = folder / f'paleos_{part}.dat'
            with p.open('rb') as f:
                digest = hashlib.file_digest(f, 'md5').hexdigest()
            print('PALEOS v2', p, digest)
            assert PINS[p.name] == digest
    assert es._CVODE_AVAILABLE

    factory = es._cvode
    n = 0
    solve_cvode = es.EntropySolver._solve_cvode

    def setup(self, *args, **kw):
        """Apply the measured settings to each call."""
        self.set_cvode_newton_options(
            nonlin_conv_coef=1e-6, lsetup_frequency=1, jac_eval_frequency=1
        )
        assert self.parameters.energy.mlt_switch_width == self.state._mlt_switch_width == 1e-8
        return solve_cvode(self, *args, **kw)

    def monitor(*args, **kw):
        """Read the actual CVODE controls and count completed calls."""
        solver = factory(*args, **kw)
        values = [
            solver.settings[k]
            for k in ('NonlinConvCoef', 'LSetupFrequency', 'JacEvalFrequency')
        ]
        assert values == [1e-6, 1, 1] and solver.rtol == kw['rtol'] == 1e-8, (
            values,
            solver.rtol,
        )
        print('SETTERS', *values, solver.rtol)

        class Trace:
            """Expose the native live counters."""

            def __getattr__(self, key):
                """Pass properties to the integrator."""
                return getattr(solver, key)

            def solve(self, ts, y):
                """Refuse any failed return."""
                nonlocal n
                result = solver.solve(ts, y)
                n += 1
                print('CALL', n, int(result.flag), solver.get_info()['NumSteps'])
                assert int(result.flag) in (0, 2)
                return result

        return Trace()

    es.EntropySolver._solve_cvode = setup
    es._cvode = monitor
    cfg = tomlkit.parse(
        (Path(os.environ['PROTEUS_DIR']) / 'input/minimal_quick.toml').read_text()
    )
    cfg['planet']['delta_T_super'] = target
    out = here / case
    stop = cfg['params']['stop']
    stop['strict'] = False
    stop['iters'] = {
        'enabled': True,
        'minimum': 0,
        'maximum': len(REFERENCE[case].split()) // 7 + 1,
    }
    stop['time'] = {'minimum': 0.0}
    cfg['params'].setdefault('out', {}).update(
        path=str(out), plot_mod='none', archive_mod='none'
    )
    if case == 'three':
        cfg['planet']['mass_tot'] = 3.0
    else:
        cfg.setdefault('interior_energetics', {}).setdefault('aragog', {})['core_bc'] = (
            'core_module'
        )
    p = here / (case + '.toml')
    p.write_text(tomlkit.dumps(cfg))
    r = Proteus(config_path=str(p))
    assert r.config.interior_energetics.aragog.solver_method == 'cvode'
    assert r.config.planet.temperature_mode == 'liquidus_super'
    assert r.config.planet.delta_T_super == target
    assert r.config.planet.mass_tot == (3 if case == 'three' else 1)
    assert r.config.atmos_clim.module == 'dummy'
    assert r.config.interior_energetics.aragog.core_bc == (
        'core_module' if case == 'mqcore' else 'energy_balance'
    )
    assert r.config.atmos_clim.dummy.gamma == 0.8
    r.init_directories()
    assert Path(r.directories['output']).resolve() == out
    t = time.monotonic()
    try:
        r.start(offline=True)
    finally:
        print('FINISH', time.monotonic() - t, n)
    assert n
    compare(case, out)


def main():
    """Run each calculation in a fresh process with the wheel first on the path."""
    if not __debug__:
        raise SystemExit('Enable assertions')
    if len(sys.argv) == 3:
        build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
        return
    if len(sys.argv) != 4 or sys.argv[1] != '--case':
        raise SystemExit('Usage: check_joint_platform.py ARAGOG_CHECKOUT NEW_OUTPUT_DIRECTORY')
    case = sys.argv[2]
    here = Path(sys.argv[3])
    check_imports()
    if case == 'solver':
        solver_tests(here)
    else:
        coupled(case, here)


if __name__ == '__main__':
    main()

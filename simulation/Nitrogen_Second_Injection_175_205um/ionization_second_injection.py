"""Exploratory second ionisation-injection region added to the original restricted run.

The ORIGINAL N5+ profile, helium correction and laser are unchanged to z=175 um.
A NEW independent N5+ species is introduced at z=175--205 um: 5 um smooth
on/off ramps and a 20 um plateau of 0.2e24 nitrogen nuclei/m^3. Helium drops
locally by 0.5e24 nuclei/m^3 so 2*n_He+5*(n_N1+n_N2) stays at
11e24 free electrons/m^3 in the post-first-taper region *before* K-shell
ionisation. The fully stripped reference density locally rises to 11.4e24;
there is no intended bulk pre-K density ramp. The actual self-consistent
plasma density can differ during field ionisation and charge transport.

This run starts from iteration zero: it is not a checkpoint restart of the
original restricted simulation, because the added downstream species must
be populated from the outset and must follow a self-consistent PIC evolution.
Use run_second_injection.py to start or resume this independent run.

The second nitrogen ions and their released electrons are separate species:
    nitrogen_electrons: first N5+ region, unchanged from original run
    second_nitrogen_electrons: newly released N5+ K-shell electrons at 175-205 um
    electrons: initially loaded neutralising electrons plus He+ ionisation


Grid, laser, solver, timestep, Nm=2, 2 x 2 x 8 sampling, seed and diagnostic
periods are retained from the original ionisation baseline. This is a new
physical gas-profile comparison, not a continuation of a convergence case.

Diagnostic species include electrons, nitrogen_electrons and
second_nitrogen_electrons. The five pre-ionised electrons per N5+ nucleus are
part of the initial `electrons` species. Use (species name, ID) for tracking.

Outputs default to runs/second_injection_175_205um_run in the project root:
    diags/hdf5: E, B, electron charge-density maps and uz >= 1 electrons.
    particle_history/hdf5: unfiltered records of all three electron species.
    checkpoints: fields and all six species, including ion charge states.
    run_config.json: parameters, software versions and completion status.

Fields and selected particles: every 50 steps, ending at iteration 10750.
Unfiltered histories: every 200 steps, plus iteration 10750. First appearance
is a sampled observation, not the exact ionisation time; uz >= 1 alone is
not a trapping criterion. Missing particles may have left the moving window.
The charge-density maps are rho_electrons, rho_nitrogen_electrons and
rho_second_nitrogen_electrons. Divide their sum by -e for the total
free-electron number density. Net plasma charge density is different.

Restart restores the latest checkpoint before setting up the moving window,
and runs only the remaining steps. Stochastic ionisation after a restart is
not guaranteed to reproduce an uninterrupted run particle for particle.

Source: https://fbpic.github.io/example_input/ionization_script.html
"""

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path

# Respect an existing thread setting; use up to ten threads by default.
os.environ.setdefault('NUMBA_NUM_THREADS', str(min(10, os.cpu_count() or 1)))

import numpy as np
from scipy.constants import c, e, m_e, m_p


# Domain and resolution used for R8/C4: dz = 50 nm, dr = 400 nm.
use_cuda = False
n_order = -1
Nz = 1200
zmin = -30.e-6
zmax = 30.e-6
Nr = 100
rmax = 40.e-6
Nm = 2
dt = (zmax - zmin) / Nz / c
boundaries = {'z': 'open', 'r': 'open'}
p_nz, p_nr, p_nt = 2, 2, 8
p_rmax = 38.e-6

# Original gas composition and entrance. Densities count atoms/nuclei, not N2.
n_He = 2.e24
n_N = 1.e24
n_He_accelerator = (2*n_He + 7*n_N)/2
nitrogen_full_end = 100.e-6
nitrogen_taper_length = 10.e-6
# Second region: [175,180] um entrance, [180,200] um plateau,
# [200,205] um exit, with a fixed second-N5+ species and its own electrons.
n_N_second = 0.2e24
second_start = 175.e-6
second_ramp = 5.e-6
second_plateau = 20.e-6
second_end = second_start + 2*second_ramp + second_plateau
profile_name = 'N100_T10_SecondN175_205_n02_preK_compensated'
helium_level_start = 1
nitrogen_level_start = 5
p_zmin = 0.
ramp_length = 20.e-6
p_zmax = 1.e-3  # Well beyond the front of the window throughout this run.

# Original laser placement and focus; coordinates are NOT shifted to C4's.
a0 = 4.
w0 = 5.e-6
tau = 16.e-15
z0 = -5.e-6
z_foc = 20.e-6
lambda0 = .8e-6
theta_pol = 0.
v_window = c

window_travel = 540.e-6
N_step = round(window_travel / (v_window * dt))
diag_period = 50
history_period = 200
last_snapshot = (N_step - 1) // diag_period * diag_period
checkpoint_period = 2000
random_seed = 0  # Retained from the official ionisation example.


def dens_func(z, r):
    """Original sine-squared entrance, followed by a uniform plateau."""
    rise = np.clip(np.asarray(z) / ramp_length, 0., 1.)
    return np.sin(.5 * np.pi * rise) ** 2


def nitrogen_fraction(z):
    """Unit concentration to 100 um, cosine taper to zero at 110 um."""
    phase = np.clip((np.asarray(z)-nitrogen_full_end)/nitrogen_taper_length, 0., 1.)
    return .5*(1.+np.cos(np.pi*phase))


def nitrogen_profile(z, r):
    return dens_func(z, r)*nitrogen_fraction(z)


def second_fraction(z):
    """Smoothed rectangular 175--205 um pulse; 5 um cosine entrance/exit."""
    z = np.asarray(z)
    up = np.clip((z-second_start)/second_ramp, 0., 1.)
    down = np.clip((second_end-z)/second_ramp, 0., 1.)
    return (.5-.5*np.cos(np.pi*up))*(.5-.5*np.cos(np.pi*down))


def second_nitrogen_profile(z, r):
    return dens_func(z, r)*second_fraction(z)


def helium_profile(z, r):
    # Retain the original helium density upstream; compensate the 5 outer
    # nitrogen electrons (not 7) during only the second nitrogen region.
    original = 1.+(n_He_accelerator/n_He-1.)*(1.-nitrogen_fraction(z))
    return dens_func(z, r)*(original - 2.5*n_N_second/n_He*second_fraction(z))


def electron_profile(z, r):
    # Initial neutrality: He+ plus the five pre-stripped electrons of BOTH N5+
    # species. He+ subsequently ionises to He2+ in the driving laser.
    n_initial = (n_He*helium_profile(z,r) + 5*n_N*nitrogen_profile(z,r)
                 + 5*n_N_second*second_nitrogen_profile(z,r))
    return n_initial/(n_He+5*n_N)


def density_columns(z):
    r = np.zeros_like(z)
    he = n_He*helium_profile(z, r)
    nitrogen = n_N*nitrogen_profile(z, r)
    nitrogen2 = n_N_second*second_nitrogen_profile(z, r)
    n_initial = he + 5*(nitrogen + nitrogen2)
    n_preK = 2*he + 5*(nitrogen + nitrogen2)
    n_full = 2*he + 7*(nitrogen + nitrogen2)
    return np.column_stack((np.asarray(z)*1.e6, he, nitrogen, nitrogen2,
                            n_initial, n_preK, n_full))


def parameters():
    """Record the setup and check that a restart uses the same parameters."""
    keys = (
        'use_cuda', 'n_order', 'Nz', 'zmin', 'zmax', 'Nr', 'rmax', 'Nm',
        'dt', 'boundaries', 'p_nz', 'p_nr', 'p_nt', 'p_rmax', 'n_He', 'n_N',
        'helium_level_start', 'nitrogen_level_start', 'p_zmin', 'ramp_length',
        'p_zmax', 'a0', 'w0', 'tau', 'z0', 'z_foc', 'lambda0', 'theta_pol',
        'v_window', 'window_travel', 'N_step', 'diag_period', 'history_period',
        'last_snapshot', 'checkpoint_period', 'random_seed',
    )
    record = {key: globals()[key] for key in keys}
    record.update(profile_name=profile_name, nitrogen_full_end=nitrogen_full_end,
                  nitrogen_taper_length=nitrogen_taper_length,
                  n_He_accelerator=n_He_accelerator, n_N_second=n_N_second,
                  second_start=second_start, second_ramp=second_ramp,
                  second_plateau=second_plateau, second_end=second_end,
                  second_density_compensation='constant_2He_plus_5N_pre_K')
    return record


def baseline_reference():
    path = Path(__file__).with_name('ionization_baseline_reference.json')
    return json.loads(path.read_text())


def validate_baseline(path):
    """Read-only comparison with the completed, archived ionisation baseline."""
    config = Path(path)/'run_config.json'
    if not config.is_file():
        raise ValueError(f'Missing completed baseline configuration: {config}')
    record = json.loads(config.read_text())
    expected = baseline_reference()
    if record.get('parameters') != expected['parameters']:
        raise ValueError('Baseline configuration differs from the archived ionisation reference.')
    if record.get('completed_iteration') != N_step:
        raise ValueError('The baseline completion record must show iteration 10800.')
    if not np.isclose(record.get('simulation_time_s', -1), N_step*dt, rtol=0, atol=.01*dt):
        raise ValueError('Baseline completion time does not match 10800 timesteps.')
    if record.get('threads') is not None and str(record['threads']) != '10':
        raise ValueError('The recorded baseline did not use the expected ten Numba threads.')
    current = parameters()
    unexpected = [k for k,v in expected['parameters'].items() if current.get(k) != v]
    if unexpected:
        raise ValueError('Unintended input changes: '+', '.join(unexpected))
    return record


def validate_original_restricted(path):
    """Read-only check against the completed original restricted reference run."""
    path = Path(path).expanduser().resolve()
    cfg_path = path/'run_config.json'
    if not cfg_path.is_file():
        raise ValueError(f'Original restricted run configuration not found: {cfg_path}')
    actual = json.loads(cfg_path.read_text())
    expected = json.loads(Path(__file__).with_name('original_restricted_reference.json').read_text())
    if actual.get('parameters') != expected['parameters']:
        raise ValueError('Original restricted run parameters disagree with archived reference.')
    if actual.get('completed_iteration') != N_step:
        raise ValueError('Original restricted reference run is not completed at iteration 10800.')
    if not np.isclose(actual.get('simulation_time_s', -1), N_step*dt, rtol=0, atol=.01*dt):
        raise ValueError('Original restricted run completion time is inconsistent.')
    # Ensure our own parameters match the original in every original key,
    # except the explicitly documented gas-profile additions.
    orig = expected['parameters']
    allow = {'profile_name'}
    bad = [k for k in orig if k not in allow and parameters().get(k) != orig[k]]
    if bad:
        raise ValueError('Unintended changes from original restricted inputs: '+', '.join(bad))
    return actual


def code_fingerprint():
    files = (Path(__file__), Path(__file__).with_name('ionization_baseline_reference.json'),
             Path(__file__).with_name('original_restricted_reference.json'))
    return hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()


def check_software():
    versions = {}
    for package, expected in baseline_reference()['software'].items():
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
        if versions[package] != expected:
            raise ValueError(f'{package}: baseline used {expected}, current environment reports {versions[package]}. Use the existing baseline environment.')
    return versions


def validate_setup():
    """Numerical, physical and profile-continuity tests, without FBPIC import."""
    z = np.array([-1., 0., 5., 10., 15., 20., 100.])*1.e-6
    np.testing.assert_allclose(dens_func(z, z),
        [0., 0., .1464466094067262, .5, .8535533905932737, 1., 1.], atol=1e-14)
    np.testing.assert_allclose((zmax-zmin)/Nz, 50e-9, rtol=1e-12)
    np.testing.assert_allclose(rmax/Nr, 400e-9, rtol=1e-12)
    np.testing.assert_allclose(N_step*dt*v_window, window_travel, rtol=1e-12)
    if p_nt < 4*Nm or not 0 < p_rmax < rmax:
        raise ValueError('Insufficient angular sampling or invalid plasma radius.')
    if zmax + window_travel >= p_zmax:
        raise ValueError('Plasma endpoint enters the moving window.')
    if not (ramp_length < nitrogen_full_end < nitrogen_full_end+nitrogen_taper_length
            < second_start < second_start+second_ramp < second_end-second_ramp
            < second_end < window_travel):
        raise ValueError('Invalid or overlapping injection intervals.')
    z = np.linspace(0, p_zmax, 20001)
    vals = density_columns(z)
    # Keys: z, helium, first N, second N, initial free electrons, pre-K, fully stripped.
    nhe, nfirst, nsecond = vals[:,1], vals[:,2], vals[:,3]
    np.testing.assert_allclose(vals[:,4], nhe+5*nfirst+5*nsecond, rtol=1e-14)
    np.testing.assert_allclose(vals[:,5], 2*nhe+5*(nfirst+nsecond), rtol=1e-14)
    np.testing.assert_allclose(vals[:,6], 2*nhe+7*(nfirst+nsecond), rtol=1e-14)
    np.testing.assert_allclose((n_He+5*n_N)*electron_profile(z,z), vals[:,4], rtol=1e-14)
    if np.any(vals[:,1:] < 0) or np.any(~np.isfinite(vals)):
        raise ValueError('Negative or nonfinite prescribed density.')
    sample_z = np.array([110, 174, 175, 177.5, 180, 190, 200, 202.5, 205, 210, 540])*1e-6
    frac = second_fraction(sample_z)
    np.testing.assert_allclose(frac, [0,0,0,.5,1,1,1,.5,0,0,0], atol=1e-12)
    # The entire post-first-taper profile has n_preK = 11e24.
    np.testing.assert_allclose(vals[z>=110e-6,5], 11e24, rtol=2e-14)
    # One fully stripped 3.6% bump ONLY during the second region.
    np.testing.assert_allclose(vals[z>=110e-6,6], 11e24 + 2*n_N_second*second_fraction(z[z>=110e-6]), rtol=2e-14)
    # Original inputs remain identical to the first restricted run until z=175 um.
    upstream = z < second_start
    orig_N = n_N*dens_func(z,z)*nitrogen_fraction(z)
    orig_He = n_He*dens_func(z,z)*(1+(n_He_accelerator/n_He-1)*(1-nitrogen_fraction(z)))
    np.testing.assert_allclose(vals[upstream,1], orig_He[upstream], rtol=1e-14)
    np.testing.assert_allclose(vals[upstream,2], orig_N[upstream], rtol=1e-14)
    np.testing.assert_allclose(vals[upstream,3], 0., atol=1e-9)
    mid = density_columns(np.array([190e-6]))[0]
    np.testing.assert_allclose(mid[1:7]/1e24, [5,0,.2,6,11,11.4], atol=1e-12)
    post = density_columns(np.array([210e-6]))[0]
    np.testing.assert_allclose(post[1:7]/1e24, [5.5,0,0,5.5,11,11], atol=1e-12)


def print_setup(output):
    print(f'Output: {output}', flush=True)
    print(f'Original restricted injector unchanged: N 1.0e24 nuclei/m3 until 100 um, '
          f'cosine exit 100--110 um.', flush=True)
    print(f'Second independent N5+ injector: {n_N_second:.2e} nuclei/m3; '
          f'cosine entry 175--180 um, plateau 180--200 um, exit 200--205 um.', flush=True)
    print('Helium: 5.5e24 outside second zone, falls smoothly to 5.0e24 inside.', flush=True)
    print('Post-110-um 2*He + 5*N pre-K reference density = 11.0e24 m^-3 everywhere.', flush=True)
    print('At second plateau, fully stripped reference density = 11.4e24 m^-3.', flush=True)
    print('Initial free-electron density at second plateau = 6.0e24 m^-3 '
          '(He starts singly ionised).',flush=True)
    print(f'Grid {Nz}x{Nr}, Nm={Nm}, dt={dt:.5e} s; '
          f'laser a0={a0:g}, w0={w0*1e6:g} um, tau={tau*1e15:g} fs.', flush=True)
    print(f'Target {N_step} iterations, travel {window_travel*1e6:.0f} um; '
          f'fields/selected particles every {diag_period}, histories every {history_period}, '
          f'checkpoints every {checkpoint_period}.', flush=True)
    print('Species: electrons, nitrogen_electrons, second_nitrogen_electrons. '
          'Existing run directories are read-only.', flush=True)


def correct_restart_counter():
    """Repair the FBPIC 0.27 tracker-counter typo within this process only."""
    from fbpic.particles.tracking.tracking import ParticleTracker
    if getattr(ParticleTracker.overwrite_ids, '_restricted_counter_fix', False):
        return
    original = ParticleTracker.overwrite_ids
    def overwrite_ids(tracker, ids, comm):
        original(tracker, ids, comm)
        if comm.size != 1:
            raise RuntimeError('This run supports one CPU process.')
        minimum = int(np.max(ids))+1 if len(ids) else 0
        tracker.next_attributed_id = max(int(tracker.next_attributed_id),
            int(getattr(tracker, 'next_attibuted_id', 0)), minimum)
    overwrite_ids._restricted_counter_fix = True
    ParticleTracker.overwrite_ids = overwrite_ids


def configure_diagnostics(sim, electrons, nitrogen_electrons,
                          second_nitrogen_electrons, output):
    from fbpic.openpmd_diag import (FieldDiagnostic, ParticleDiagnostic,
                                   ParticleChargeDensityDiagnostic)
    species = {'electrons': electrons, 'nitrogen_electrons': nitrogen_electrons,
               'second_nitrogen_electrons': second_nitrogen_electrons}
    diags = str(output/'diags')
    histories = str(output/'particle_history')
    sim.diags = [
        FieldDiagnostic(diag_period, sim.fld, fieldtypes=['E','B'],
                        comm=sim.comm, write_dir=diags),
        ParticleChargeDensityDiagnostic(diag_period, sim, species, write_dir=diags),
        ParticleDiagnostic(diag_period, species, select={'uz': [1., None]},
                           particle_data=['position','momentum','weighting','E','B'],
                           comm=sim.comm, write_dir=diags),
        ParticleDiagnostic(history_period, species, comm=sim.comm, write_dir=histories),
    ]
    if last_snapshot % history_period != 0:
        sim.diags.append(ParticleDiagnostic(diag_period, species, comm=sim.comm,
                         write_dir=histories, iteration_min=last_snapshot,
                         iteration_max=last_snapshot+1))


def create_simulation(output, restart=False):
    """Create the four species, load initial data and set up diagnostics."""
    from fbpic.main import Simulation
    from fbpic.lpa_utils.laser import add_laser_pulse
    from fbpic.lpa_utils.laser.laser_profiles import GaussianLaser
    from fbpic.openpmd_diag import set_periodic_checkpoint, restart_from_checkpoint
    from fbpic.utils.random_seed import set_random_seed

    set_random_seed(random_seed)
    sim = Simulation(Nz, zmax, Nr, rmax, Nm, dt, zmin=zmin,
                     n_order=n_order, use_cuda=use_cuda, boundaries=boundaries)
    if sim.comm.size != 1:
        raise RuntimeError('Use one CPU process, without mpirun.')
    loading = dict(p_zmin=p_zmin, p_zmax=p_zmax,
                   p_rmax=p_rmax, p_nz=p_nz, p_nr=p_nr, p_nt=p_nt)
    # Keep this species order for checkpoint compatibility.
    helium = sim.add_new_species(q=e, m=4. * m_p, n=n_He, dens_func=helium_profile, **loading)
    nitrogen = sim.add_new_species(q=5 * e, m=14. * m_p, n=n_N, dens_func=nitrogen_profile, **loading)
    electrons = sim.add_new_species(q=-e, m=m_e,
                                    n=n_He + 5 * n_N, dens_func=electron_profile, **loading)
    nitrogen_electrons = sim.add_new_species(q=-e, m=m_e,
                                            continuous_injection=False)
    # Append the new ion and electron species, leaving the original four in
    # their previous order. Both nitrogen targets are independent for IDs,
    # charge, energy and injection-history analysis.
    nitrogen_second = sim.add_new_species(q=5*e, m=14.*m_p, n=n_N_second,
                                         dens_func=second_nitrogen_profile, **loading)
    second_nitrogen_electrons = sim.add_new_species(q=-e, m=m_e,
                                                   continuous_injection=False)
    helium.make_ionizable('He', target_species=electrons,
                          level_start=helium_level_start)
    nitrogen.make_ionizable('N', target_species=nitrogen_electrons,
                            level_start=nitrogen_level_start)
    nitrogen_second.make_ionizable('N', target_species=second_nitrogen_electrons,
                                   level_start=nitrogen_level_start)

    checkpoint_dir = str(output / 'checkpoints')
    if restart:
        # Restores particle IDs and ion charge states, before moving-window setup.
        correct_restart_counter()
        restart_from_checkpoint(sim, checkpoint_dir=checkpoint_dir)
    else:
        electrons.track(sim.comm)
        nitrogen_electrons.track(sim.comm)
        second_nitrogen_electrons.track(sim.comm)
        add_laser_pulse(sim, GaussianLaser(
            a0, w0, tau, z0, zf=z_foc, lambda0=lambda0, theta_pol=theta_pol))

    sim.set_moving_window(v=v_window)
    configure_diagnostics(sim, electrons, nitrogen_electrons,
                          second_nitrogen_electrons, output)
    set_periodic_checkpoint(sim, checkpoint_period, checkpoint_dir=checkpoint_dir)
    return sim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[2]
    parser.add_argument('--output-dir', type=Path,
                        default=project/'runs/second_injection_175_205um_run')
    parser.add_argument('--baseline', type=Path,
                        default=project/'runs/ionization_run')
    parser.add_argument('--original', type=Path,
                        default=project/'runs/restricted_100um_run')
    parser.add_argument('--dry-run', action='store_true',
                        help='Validate and print settings, without writing files or importing FBPIC.')
    parser.add_argument('--self-test', action='store_true',
                        help='Test density and neutrality profiles without requiring simulation files.')
    parser.add_argument('--restart', action='store_true',
                        help='Continue from latest checkpoint of this independent second-injection run.')
    args = parser.parse_args()
    validate_setup()
    if args.self_test:
        print('Second-injection density, neutrality and upstream-identity self-test passed.', flush=True)
        return
    output = args.output_dir.expanduser().resolve()
    baseline = args.baseline.expanduser().resolve()
    original = args.original.expanduser().resolve()
    validate_baseline(baseline)
    validate_original_restricted(original)
    if len({str(output),str(baseline),str(original)}) != 3:
        parser.error('Output must not equal either reference run.')
    if any(a in b.parents or b in a.parents for a in (output,) for b in (baseline,original)):
        parser.error('Output must be separate from reference directories.')
    print_setup(output)
    if args.dry_run:
        print('Dry-run passed. No simulation was started or files written.', flush=True)
        return
    config_path = output/'run_config.json'
    if args.restart:
        if not config_path.is_file():
            parser.error('Cannot resume: missing own run_config.json.')
        record = json.loads(config_path.read_text())
        if (record.get('parameters') != parameters() or
            record.get('case') != profile_name or
            record.get('input_fingerprint') != code_fingerprint()):
            parser.error('Own run config, input code or references changed; refusing restart.')
        if record.get('completed_iteration',0)>=N_step:
            print('Already completed.',flush=True)
            return
        if not any((output/'checkpoints').rglob('*.h5')):
            parser.error('Cannot resume: no checkpoint saved.')
    else:
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error('Output is occupied; use --restart for this run or select a new output.')
        record = dict(parameters=parameters(), completed_iteration=0,
                      case=profile_name, baseline_path=str(baseline),
                      original_path=str(original), input_fingerprint=code_fingerprint())

    try:
        import fbpic.main
    except ImportError as exc:
        parser.error(f'Activate the fbpic environment first: {exc}')
    versions = check_software()
    if not args.restart:
        record['software'] = versions
        record['threads'] = os.environ.get('NUMBA_NUM_THREADS')
        record['thread_environment'] = {key: os.environ.get(key) for key in (
            'NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}
        output.mkdir(parents=True,exist_ok=True)
        config_path.write_text(json.dumps(record,indent=2)+'\n')
        (output/'run_input.py').write_bytes(Path(__file__).read_bytes())
        for filename in ('ionization_baseline_reference.json','original_restricted_reference.json'):
            (output/filename).write_bytes(Path(__file__).with_name(filename).read_bytes())
        np.savetxt(output/'prescribed_density_profile.csv',
                   density_columns(np.linspace(0, window_travel, 2161)),delimiter=',',
                   header='z_um,helium_nuclei_m-3,first_N_nuclei_m-3,second_N_nuclei_m-3,initial_free_electrons_m-3,preK_reference_electrons_m-3,fully_stripped_reference_electrons_m-3',
                   comments='')
    sim = create_simulation(output, restart=args.restart)
    remaining = max(0, N_step-int(sim.iteration))
    print(f'Starting at iteration {sim.iteration}; {remaining} steps left.', flush=True)
    if remaining:
        sim.step(remaining)
    record['completed_iteration']=int(sim.iteration)
    record['simulation_time_s']=float(sim.time)
    config_path.write_text(json.dumps(record,indent=2)+'\n')
    print(f'Finished at iteration {sim.iteration}. Last regular diagnostic: {last_snapshot}.',flush=True)


if __name__ == '__main__':
    main()


# FBPIC upstream licence
# “Fourier-Bessel Particle-In-Cell (FBPIC)”, Copyright (c) 2016,
# University of Hamburg and The Regents of the University of California,
# through Lawrence Berkeley National Laboratory (subject to receipt of
# any required approvals from the U.S. Dept. of Energy).  All rights
# reserved."
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
# (1) Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
#
# (2) Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.
#
# (3) Neither the name of the University of Hamburg, University of
# California, Lawrence Berkeley National Laboratory, U.S. Dept. of Energy
# nor the names of its contributors may be used to endorse or promote
# products derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE
#
# You are under no obligation whatsoever to provide any bug fixes,
# patches, or upgrades to the features, functionality or performance of
# the source code ("Enhancements") to anyone; however, if you choose to
# make your Enhancements available either publicly, or directly to
# Lawrence Berkeley National Laboratory, without imposing a separate
# written license agreement for such Enhancements, then you hereby grant
# the following license: a non-exclusive, royalty-free perpetual license
# to install, use, modify, prepare derivative works, incorporate into
# other computer software, distribute, and sublicense such enhancements
# or derivative works thereof, in binary and source code form.

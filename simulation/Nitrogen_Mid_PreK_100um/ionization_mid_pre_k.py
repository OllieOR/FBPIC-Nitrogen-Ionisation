"""Restricted nitrogen injector with an intermediate pre-K-shell density rise.

Use run_mid_pre_k.py to check, start or resume this separate run.

The original mixture and sine-squared entrance are retained through 100 um.
Nitrogen falls smoothly to zero over 100--110 um, while helium increases to
5.0e24 m^-3. After helium is fully ionised and before nitrogen K-shell release,
2*n_He(z)+5*n_N(z) rises from 9.e24 to 1.e25 m^-3 across the same taper.
The initial free-electron density changes from 7.e24 to 5.e24 m^-3.
The fully stripped reference changes from 11.e24 to 10.e24 m^-3.
Ions remain mobile and ionizable. Actual density evolves during the run.

Grid, laser, solver, timestep, Nm=2, 2 x 2 x 8 sampling, seed and diagnostic
periods are retained from the original ionisation baseline. This is a new
physical gas-profile comparison, not a continuation of a convergence case.

Species names in the diagnostics:
    electrons: initial free electrons, plus electrons released from He+.
    nitrogen_electrons: inner-shell electrons released from N5+ and N6+.
The initial five free electrons per nitrogen ion belong to `electrons`.
Identify a tracked particle by BOTH its species name and ID.

The launcher defaults to runs/restricted_100um_mid_pre_k_run:
    diags/hdf5: E, B, electron charge-density maps and uz >= 1 electrons.
    particle_history/hdf5: unfiltered records of both electron species.
    checkpoints: fields and all four species, including ion charge states.
    run_config.json: parameters, software versions and completion status.

Fields and selected particles: every 50 steps, ending at iteration 10750.
Unfiltered histories: every 200 steps, plus iteration 10750. First appearance
is a sampled observation, not the exact ionisation time; uz >= 1 alone is
not a trapping criterion. Missing particles may have left the moving window.
The charge-density maps are rho_electrons and rho_nitrogen_electrons; divide
their sum by -e for total free-electron number density. Net rho is different.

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
n_He_accelerator = 5.e24
nitrogen_full_end = 100.e-6
nitrogen_taper_length = 10.e-6
profile_name = 'N100_T10_He_moderate_pre_K_upramp'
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
output_name = 'restricted_100um_mid_pre_k_run'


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


def helium_profile(z, r):
    # add_new_species uses n=n_He; its relative profile can exceed one.
    return dens_func(z, r)*(1.+(n_He_accelerator/n_He-1.)*(1.-nitrogen_fraction(z)))


def electron_profile(z, r):
    # Neutrality at loading: n_free = n_He(z) + 5*n_N(z).
    return (n_He*helium_profile(z,r)+5*n_N*nitrogen_profile(z,r))/(n_He+5*n_N)


def density_columns(z):
    r = np.zeros_like(z)
    he, nitrogen = n_He*helium_profile(z,r), n_N*nitrogen_profile(z,r)
    return np.column_stack((np.asarray(z)*1.e6, he, nitrogen, he+5*nitrogen,
                            2*he+5*nitrogen, 2*he+7*nitrogen))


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
                  n_He_accelerator=n_He_accelerator)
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


def code_fingerprint():
    files = (Path(__file__), Path(__file__).with_name('ionization_baseline_reference.json'))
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
    """Check the density profile, resolution and physical run length."""
    z = np.array([-1., 0., 5., 10., 15., 20., 100.]) * 1.e-6
    np.testing.assert_allclose(
        dens_func(z, np.zeros_like(z)),
        [0., 0., .1464466094067262, .5, .8535533905932737, 1., 1.],
        atol=1.e-14)
    np.testing.assert_allclose((zmax - zmin) / Nz, 50.e-9, rtol=1.e-12)
    np.testing.assert_allclose(rmax / Nr, 400.e-9, rtol=1.e-12)
    np.testing.assert_allclose(N_step * dt * v_window, window_travel, rtol=1.e-12)
    if p_nt < 4 * Nm or not 0. < p_rmax < rmax:
        raise ValueError('Check angular sampling and the loaded plasma radius.')
    if zmax + window_travel >= p_zmax:
        raise ValueError('The plasma endpoint would enter the moving window.')
    if not ramp_length < nitrogen_full_end < nitrogen_full_end+nitrogen_taper_length < window_travel:
        raise ValueError('Invalid nitrogen restriction interval.')
    z = np.linspace(0., p_zmax, 20001)
    values = density_columns(z)
    f = dens_func(z, np.zeros_like(z))
    n_pre_k_upstream = 2*n_He + 5*n_N
    n_full_upstream = 2*n_He + 7*n_N
    n_downstream = 2*n_He_accelerator
    taper = 1. - nitrogen_fraction(z)
    expected_pre_k = f * (n_pre_k_upstream + (n_downstream - n_pre_k_upstream)*taper)
    expected_full = f * (n_full_upstream + (n_downstream - n_full_upstream)*taper)
    np.testing.assert_allclose(values[:,4], expected_pre_k, rtol=1.e-14)
    np.testing.assert_allclose(values[:,5], expected_full, rtol=1.e-14)
    np.testing.assert_allclose((n_He+5*n_N)*electron_profile(z,z), values[:,3], rtol=1.e-14)
    np.testing.assert_allclose(nitrogen_fraction(np.array([0,100,105,110,200])*1.e-6), [1,1,.5,0,0], atol=1.e-14)
    taper_end = nitrogen_full_end + nitrogen_taper_length
    np.testing.assert_allclose(values[z>=taper_end,1], n_He_accelerator, rtol=1.e-14)
    np.testing.assert_allclose(
        density_columns(np.array([100., 105., 110.]) * 1.e-6)[:,1:] / 1.e24,
        [[2., 1., 7., 9., 11.], [3.5, .5, 6., 9.5, 10.5],
         [5., 0., 5., 10., 10.]], atol=1.e-12)
    if np.any(values < 0):
        raise ValueError('Negative prescribed density.')


def print_setup(output):
    print(f'Output: {output}', flush=True)
    print(f'Target: {N_step:,} steps, {N_step * dt * 1.e12:.6f} ps, '
          f'{window_travel * 1.e6:.1f} um window travel; no intermediate stop.')
    print('Original mixture: n_He=2e24 m^-3 (He+), n_N=1e24 m^-3 (N5+).')
    print('Nitrogen: original mixture to 100 um; smooth fall over 100--110 um; zero beyond.')
    print('Prescribed densities in 1e24 m^-3:')
    print('z (um)   He nuclei    N nuclei    Loaded e-     Pre-K e-    Fully stripped')
    for z_um, *densities in density_columns(np.array([100., 105., 110.]) * 1.e-6):
        print(f'{z_um:6.0f}' + ''.join(f'{n/1.e24:12.2f}' for n in densities))
    print('Plasma entrance: 0--20 um; endpoint 1000 um. Mobile helium and nitrogen ions.')
    print('Laser: a0=4, w0=5 um, tau=16 fs, lambda0=0.8 um; '
          'centre=-5 um, focus=20 um.')
    print(f'Grid: {Nz} x {Nr}, Nm={Nm}; z=-30 to +30 um, r=0 to 40 um; '
          'open boundaries, dz=50 nm, dr=400 nm.')
    print(f'Sampling: {p_nz} x {p_nr} x {p_nt}; electron IDs in both species.')
    print(f'Fields/selected particles every {diag_period} steps through '
          f'{last_snapshot}; full histories every {history_period} steps '
          f'plus {last_snapshot}. Checkpoints every {checkpoint_period} steps.')
    print('Separate output; existing baseline inputs, diagnostics and checkpoints are read-only.',flush=True)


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


def configure_diagnostics(sim, electrons, nitrogen_electrons, output):
    from fbpic.openpmd_diag import (
        FieldDiagnostic, ParticleDiagnostic, ParticleChargeDensityDiagnostic,
    )

    species = {'electrons': electrons, 'nitrogen_electrons': nitrogen_electrons}
    diags = str(output / 'diags')
    histories = str(output / 'particle_history')
    sim.diags = [
        FieldDiagnostic(diag_period, sim.fld, fieldtypes=['E', 'B'],
                        comm=sim.comm, write_dir=diags),
        ParticleChargeDensityDiagnostic(diag_period, sim, species,
                                        write_dir=diags),
        ParticleDiagnostic(
            diag_period, species, select={'uz': [1., None]},
            particle_data=['position', 'momentum', 'weighting', 'E', 'B'],
            comm=sim.comm, write_dir=diags),
        ParticleDiagnostic(history_period, species, comm=sim.comm,
                           write_dir=histories),
    ]
    if last_snapshot % history_period != 0:
        sim.diags.append(ParticleDiagnostic(
            diag_period, species, comm=sim.comm, write_dir=histories,
            iteration_min=last_snapshot, iteration_max=last_snapshot + 1))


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
    helium.make_ionizable('He', target_species=electrons,
                          level_start=helium_level_start)
    nitrogen.make_ionizable('N', target_species=nitrogen_electrons,
                            level_start=nitrogen_level_start)

    checkpoint_dir = str(output / 'checkpoints')
    if restart:
        # Restores particle IDs and ion charge states, before moving-window setup.
        correct_restart_counter()
        restart_from_checkpoint(sim, checkpoint_dir=checkpoint_dir)
    else:
        electrons.track(sim.comm)
        nitrogen_electrons.track(sim.comm)
        add_laser_pulse(sim, GaussianLaser(
            a0, w0, tau, z0, zf=z_foc, lambda0=lambda0, theta_pol=theta_pol))

    sim.set_moving_window(v=v_window)
    configure_diagnostics(sim, electrons, nitrogen_electrons, output)
    set_periodic_checkpoint(sim, checkpoint_period, checkpoint_dir=checkpoint_dir)
    return sim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true',
                        help='Check and print settings without running or writing files.')
    parser.add_argument('--restart', action='store_true',
                        help='Continue the latest checkpoint in this output directory.')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    validate_setup()
    baseline = args.baseline.expanduser().resolve()
    validate_baseline(baseline)
    if output == baseline or output in baseline.parents or baseline in output.parents:
        parser.error('Restricted output must be separate from the original baseline.')
    print_setup(output)
    if args.dry_run:
        return

    config_path = output / 'run_config.json'
    if args.restart:
        if not config_path.is_file():
            parser.error('No saved run_config.json in this output directory.')
        record = json.loads(config_path.read_text())
        if record['parameters'] != parameters():
            parser.error('Parameters differ from the saved run. Restore its setup '
                         'or choose a new output directory.')
        if record.get('input_fingerprint') != code_fingerprint():
            parser.error('Restricted input code/reference differs from the saved run.')
        if record.get('completed_iteration', 0) >= N_step:
            print('This run has already completed all target steps.', flush=True)
            return
        if not any((output / 'checkpoints').rglob('*.h5')):
            parser.error('No checkpoint found in this output directory.')
    else:
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error('Output path is occupied. Choose a new --output-dir, '
                         'or use --restart for this same run.')
        record = {'parameters': parameters(), 'completed_iteration': 0,
                  'case': profile_name, 'baseline_path': str(baseline),
                  'input_fingerprint': code_fingerprint()}

    # Check dependencies before creating the output directory.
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
        output.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(record, indent=2) + '\n')
        (output/'run_input.py').write_bytes(Path(__file__).read_bytes())
        (output/'ionization_baseline_reference.json').write_bytes(
            Path(__file__).with_name('ionization_baseline_reference.json').read_bytes())

    sim = create_simulation(output, restart=args.restart)
    remaining = max(0, N_step - int(sim.iteration))
    print(f'Starting at {sim.iteration}; running {remaining:,} remaining steps.',
          flush=True)
    if remaining:
        sim.step(remaining)
    record['completed_iteration'] = int(sim.iteration)
    record['simulation_time_s'] = float(sim.time)
    config_path.write_text(json.dumps(record, indent=2) + '\n')
    print(f'Finished at iteration {sim.iteration}. Last regular diagnostic: '
          f'{last_snapshot}.', flush=True)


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

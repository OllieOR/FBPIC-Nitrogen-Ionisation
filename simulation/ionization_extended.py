"""Extended FBPIC helium/nitrogen example, for a single CPU process.

Run in the existing fbpic environment:
    python ionization_extended.py --dry-run
    python -u ionization_extended.py
    python -u ionization_extended.py --restart

The official example's gas densities, charge states, sine-squared entrance,
laser centre and focus are retained. Nitrogen is present throughout the
plasma. Both ion species remain mobile, as in the original example.

Numerical changes: the R8/C4 domain, open boundaries and 2 x 2 x 8 sampling;
CPU execution; 10,800 steps (540 um window travel); electron IDs; checkpoints.
This compares complete setups with R8/C4, not injection at matched density.

Species names in the diagnostics:
    electrons: initial free electrons, plus electrons released from He+.
    nitrogen_electrons: inner-shell electrons released from N5+ and N6+.
The initial five free electrons per nitrogen ion belong to `electrons`.
Identify a tracked particle by BOTH its species name and ID.

Output defaults to ionization_run beside this script:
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
    return {key: globals()[key] for key in keys}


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


def print_setup(output):
    initial_ne = helium_level_start * n_He + nitrogen_level_start * n_N
    print(f'Output: {output}', flush=True)
    print(f'Target: {N_step:,} steps, {N_step * dt * 1.e12:.6f} ps, '
          f'{window_travel * 1.e6:.1f} um window travel; no intermediate stop.')
    print('Original mixture: n_He=2e24 m^-3 (He+), n_N=1e24 m^-3 (N5+).')
    print(f'Plateau electron density initially: {initial_ne:.3e} m^-3; '
          f'if fully stripped: {2 * n_He + 7 * n_N:.3e} m^-3.')
    print('Plasma: sine-squared entrance at 0--20 um; plateau to 1000 um; '
          'nitrogen throughout. Mobile helium and nitrogen ions.')
    print('Laser: a0=4, w0=5 um, tau=16 fs, lambda0=0.8 um; '
          'centre=-5 um, focus=20 um.')
    print(f'Grid: {Nz} x {Nr}, Nm={Nm}; z=-30 to +30 um, r=0 to 40 um; '
          'open boundaries, dz=50 nm, dr=400 nm.')
    print(f'Sampling: {p_nz} x {p_nr} x {p_nt}; electron IDs in both species.')
    print(f'Fields/selected particles every {diag_period} steps through '
          f'{last_snapshot}; full histories every {history_period} steps '
          f'plus {last_snapshot}. Checkpoints every {checkpoint_period} steps.')
    # Full-box scale only: ionisation is local, and early boxes are not full.
    per_species = Nz * (p_rmax / rmax * Nr) * p_nz * p_nr * p_nt
    count = len(range(0, N_step, history_period))
    count += int(last_snapshot % history_period != 0)
    # Initially loaded electrons + one per He ion + up to two per N ion.
    history_gib = count * (4 * per_species) * 8 * 8 / 1024 ** 3
    print(f'Conservative full-box history scale: {history_gib:.1f} GiB if '
          'all ions ionised everywhere. Fields, selected particles and '
          'checkpoints add space. Actual ionisation is spatially limited.',
          flush=True)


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
    loading = dict(dens_func=dens_func, p_zmin=p_zmin, p_zmax=p_zmax,
                   p_rmax=p_rmax, p_nz=p_nz, p_nr=p_nr, p_nt=p_nt)
    # Keep this species order for checkpoint compatibility.
    helium = sim.add_new_species(q=e, m=4. * m_p, n=n_He, **loading)
    nitrogen = sim.add_new_species(q=5 * e, m=14. * m_p, n=n_N, **loading)
    electrons = sim.add_new_species(q=-e, m=m_e,
                                    n=n_He + 5 * n_N, **loading)
    nitrogen_electrons = sim.add_new_species(q=-e, m=m_e,
                                            continuous_injection=False)
    helium.make_ionizable('He', target_species=electrons,
                          level_start=helium_level_start)
    nitrogen.make_ionizable('N', target_species=nitrogen_electrons,
                            level_start=nitrogen_level_start)

    checkpoint_dir = str(output / 'checkpoints')
    if restart:
        # Restores particle IDs and ion charge states, before moving-window setup.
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
    parser = argparse.ArgumentParser(description='Extended helium/nitrogen FBPIC run.')
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'ionization_run')
    parser.add_argument('--dry-run', action='store_true',
                        help='Check and print settings without running or writing files.')
    parser.add_argument('--restart', action='store_true',
                        help='Continue the latest checkpoint in this output directory.')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    validate_setup()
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
        if record.get('completed_iteration', 0) >= N_step:
            print('This run has already completed all target steps.', flush=True)
            return
        if not any((output / 'checkpoints').rglob('*.h5')):
            parser.error('No checkpoint found in this output directory.')
    else:
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error('Output path is occupied. Choose a new --output-dir, '
                         'or use --restart for this same run.')
        record = {'parameters': parameters(), 'completed_iteration': 0}

    # Check dependencies before creating the output directory.
    try:
        import fbpic.main
    except ImportError as exc:
        parser.error(f'Activate the fbpic environment first: {exc}')
    versions = {}
    for package in ('fbpic', 'numpy', 'scipy', 'numba', 'h5py', 'openPMD-viewer'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = 'not installed'
    if not args.restart:
        record['software'] = versions
        record['threads'] = os.environ.get('NUMBA_NUM_THREADS')
        output.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(record, indent=2) + '\n')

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

"""Fresh 1 mm FBPIC six-species simulation: 5% molecular N2 equivalent in N1.

Derived directly from the archived 20% N1 double-injection input. N1 nitrogen
nuclei reduced from 1e24 to 0.4230769e24 m^-3 and helium increased from 2e24
to 4.0192308e24, holding FULLY STRIPPED electron density at 11e24 m^-3
inside N1. The pre-K density consequently rises from 9 to 10.153846e24.
The first nitrogen spatial gate (0-100 um + 100-110 taper) is unchanged.
N2 (175-205 um, n_N2=0.2e24) and its helium pre-K compensation are unchanged.
All grid, laser, species, seed, diagnostics and solver parameters are unchanged;
travel is 1 mm, plasma loading ends at 1.2 mm, and N_step=20000.
This is a FRESH simulation, never a restart of the 20% double run.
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
n_N2_gas_fraction_first = 0.05  # fraction of nitrogen molecules among He + N2 molecules
n_N = (11.e24*n_N2_gas_fraction_first)/(1.+6.*n_N2_gas_fraction_first)
n_He = (11.e24-7.*n_N)/2.  # keep fully stripped first-zone reference at 11e24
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
profile_name = 'N1_5pct_N100_T10_SecondN175_205_n02_full11_1mm'
helium_level_start = 1
nitrogen_level_start = 5
p_zmin = 0.
ramp_length = 20.e-6
p_zmax = 1.2e-3  # Match executed flat pre-K and double-injection 1 mm cases.

# Original laser placement and focus; coordinates are NOT shifted to C4's.
a0 = 4.
w0 = 5.e-6
tau = 16.e-15
z0 = -5.e-6
z_foc = 20.e-6
lambda0 = .8e-6
theta_pol = 0.
v_window = c

window_travel = 1.e-3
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
                  n_He_accelerator=n_He_accelerator, n_N2_gas_fraction_first=n_N2_gas_fraction_first, n_N_second=n_N_second,
                  second_start=second_start, second_ramp=second_ramp,
                  second_plateau=second_plateau, second_end=second_end,
                  second_density_compensation='constant_2He_plus_5N_pre_K')
    return record


def original_double_reference():
    return json.loads(Path(__file__).with_name('original_double_reference.json').read_text())


def validate_original_double(path):
    """Check executed 20%-N1 double-run source against the archived reference."""
    path = Path(path).expanduser().resolve()
    cfg_path = path/'run_config.json'
    source_path = path/'run_input.py'
    if not (cfg_path.is_file() and source_path.is_file()):
        raise ValueError(f'Missing original double run_config.json/run_input.py in {path}')
    actual = json.loads(cfg_path.read_text())
    ref = original_double_reference()
    if actual.get('parameters') != ref['parameters']:
        raise ValueError('Original double-run parameters do not match archived executed source.')
    if actual.get('input_fingerprint') != ref['input_fingerprint']:
        raise ValueError('Original double-run fingerprint differs from archived source.')
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != ref['source_sha256']:
        raise ValueError('Original double-run run_input.py differs from the archived source.')
    if actual.get('completed_iteration') != 10800:
        raise ValueError('Original double reference must be complete at 10800 iterations.')
    if not np.isclose(actual.get('simulation_time_s',-1.),10800*dt,rtol=0,atol=.01*dt):
        raise ValueError('Original double-run recorded completion time is inconsistent.')
    new = parameters()
    allowed = {'n_N','n_He','n_He_accelerator','profile_name','p_zmax',
               'window_travel','N_step','last_snapshot','n_N2_gas_fraction_first'}
    bad = [key for key,value in ref['parameters'].items()
           if key not in allowed and new.get(key) != value]
    if bad:
        raise ValueError('Unexpected changes from original double simulation: '+', '.join(bad))
    return actual


def code_fingerprint():
    sources=(Path(__file__),Path(__file__).with_name('original_double_reference.json'))
    return hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()


def check_software():
    versions={}
    for package, expected in original_double_reference()['software'].items():
        try:versions[package]=metadata.version(package)
        except metadata.PackageNotFoundError:versions[package]=None
        if versions[package]!=expected:
            raise ValueError(f'{package}: original used {expected}, current environment uses {versions[package]}')
    return versions


def validate_setup():
    """Check model, charge neutrality, gas-fraction conversion, and continuity."""
    np.testing.assert_allclose((zmax-zmin)/Nz,50e-9,rtol=1e-12)
    np.testing.assert_allclose(rmax/Nr,400e-9,rtol=1e-12)
    np.testing.assert_allclose(N_step,20000,rtol=0,atol=0)
    np.testing.assert_allclose(N_step*dt*v_window,window_travel,rtol=1e-12)
    assert last_snapshot==19950 and p_zmax==1.2e-3
    if not (p_nt>=4*Nm and 0<p_rmax<rmax and zmax+window_travel<p_zmax):
        raise ValueError('Numerical sampling or plasma-loading endpoint invalid')
    if not (ramp_length<nitrogen_full_end<nitrogen_full_end+nitrogen_taper_length
            <second_start<second_start+second_ramp<second_end-second_ramp
            <second_end<window_travel):
        raise ValueError('N1 and N2 regions overlap or are outside propagation')
    fraction=(n_N/2)/(n_He+n_N/2)
    np.testing.assert_allclose(fraction,n_N2_gas_fraction_first,rtol=1e-14)
    np.testing.assert_allclose(2*n_He+7*n_N,11e24,rtol=1e-14)
    np.testing.assert_allclose(n_He_accelerator,5.5e24,rtol=1e-14)
    grid=np.linspace(0,p_zmax,24001)
    val=density_columns(grid)
    he,N1,N2=val[:,1],val[:,2],val[:,3]
    np.testing.assert_allclose(val[:,4],he+5*(N1+N2),rtol=1e-14)
    np.testing.assert_allclose(val[:,5],2*he+5*(N1+N2),rtol=1e-14)
    np.testing.assert_allclose(val[:,6],2*he+7*(N1+N2),rtol=1e-14)
    np.testing.assert_allclose((n_He+5*n_N)*electron_profile(grid,np.zeros_like(grid)),
                               val[:,4],rtol=1e-14)
    if not np.isfinite(val).all() or (val[:,1:]<0).any():
        raise ValueError('Negative or nonfinite plasma densities')
    z=np.array([90,100,105,110,175,177.5,180,190,200,202.5,205,230,1000])*1e-6
    v=density_columns(z)/1e24
    # At N1 plateau: fully stripped constant, lower N fraction, higher pre-K than 20% control.
    np.testing.assert_allclose(v[0,1:7],
        [n_He/1e24,n_N/1e24,0,(n_He+5*n_N)/1e24,
         (2*n_He+5*n_N)/1e24,11],rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(v[3,1:7],[5.5,0,0,5.5,11,11],atol=1e-12)
    np.testing.assert_allclose(v[7,1:7],[5,0,.2,6,11,11.4],atol=1e-12)
    np.testing.assert_allclose(v[-1,1:7],[5.5,0,0,5.5,11,11],atol=1e-12)
    np.testing.assert_allclose(v[:,2],n_N*nitrogen_profile(z,z)/1e24,atol=1e-12)
    np.testing.assert_allclose(v[:,3],n_N_second*second_nitrogen_profile(z,z)/1e24,atol=1e-12)
    np.testing.assert_allclose(val[grid>=110e-6,5],11e24,rtol=2e-14)
    np.testing.assert_allclose(val[grid>=110e-6,6],
        11e24+2*n_N_second*second_fraction(grid[grid>=110e-6]),rtol=2e-14)
    # N1 taper compensates for fully stripped N density, 2*He+7*N1=11e24,
    # including across the 100-110 um taper (N2 absent there).
    s=(grid>=ramp_length)&(grid<second_start)
    np.testing.assert_allclose(val[s,6],11e24,rtol=2e-14)
    if not (np.allclose(second_fraction(np.array([175.,205.])*1e-6),0,atol=1e-12)
            and np.allclose(second_fraction(np.array([180.,200.])*1e-6),1,atol=1e-12)):
        raise ValueError('N2 ramps changed')
    return True


def print_setup(output):
    print('NEW FRESH RUN · first injector 5% N2 gas fraction; second injector unchanged',flush=True)
    print(f'  Output (new): {output}',flush=True)
    print(f'  N1 nuclei: {n_N/1e24:.8f} x10^24 m^-3; helium: {n_He/1e24:.8f} x10^24 m^-3',flush=True)
    print(f'  N1 equivalent N2 molecular fraction: {100*n_N2_gas_fraction_first:.2f}%; N1 0-100 um, taper 100-110 um',flush=True)
    print(f'  N2 unchanged: {n_N_second/1e24:.2f} x10^24 m^-3 at 175-205 um; local He compensation unchanged',flush=True)
    print('  N1 fully stripped density: 11.0e24; N1 pre-K: %.6fe24 m^-3' % ((2*n_He+5*n_N)/1e24),flush=True)
    print('  N2 pre-K density: 11.0e24; N2 fully stripped: 11.4e24 m^-3',flush=True)
    print(f'  Grid {Nz}x{Nr}, Nm={Nm}, particles/cell={p_nz}x{p_nr}x{p_nt}, dt={dt:.6e} s',flush=True)
    print(f'  Laser a0={a0:g}, w0={w0*1e6:g} um, tau={tau*1e15:g} fs',flush=True)
    print(f'  Plasma endpoint={p_zmax*1e6:.0f} um, travel={window_travel*1e6:.0f} um, N_step={N_step}',flush=True)
    print(f'  Fields every {diag_period}; histories every {history_period}; checkpoints every {checkpoint_period}',flush=True)
    print('  Six species preserved: N1 and N2 injected electrons are tracked separately.',flush=True)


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
    """Create six species, load plasma and diagnostics."""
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


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    project=Path(__file__).resolve().parents[2]
    parser.add_argument('--output-dir',type=Path,
        default=project/'runs/double_injection_N1_5pct_1mm_run')
    parser.add_argument('--reference',type=Path,
        default=project/'runs/second_injection_175_205um_run')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--restart',action='store_true')
    parser.add_argument('--smoke-steps',type=int,default=0,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.smoke_steps and (args.restart or not (1<=args.smoke_steps<=50)):
        parser.error('smoke steps must be 1..50 and require a fresh run')
    validate_setup()
    if args.self_test:
        print('SELF TEST PASSED: 5% gas composition, neutrality, N1 taper, unchanged N2, full 1 mm endpoint.',flush=True)
        return 0
    output=args.output_dir.expanduser().resolve()
    reference=args.reference.expanduser().resolve()
    validate_original_double(reference)
    if output==reference or reference in output.parents or output in reference.parents:
        parser.error('Output may not overlap the original double-run directory')
    print_setup(output)
    config_path=output/'run_config.json'
    if args.restart:
        if not config_path.is_file():parser.error('Cannot restart: no own run_config.json')
        record=json.loads(config_path.read_text())
        if (record.get('parameters')!=parameters() or record.get('case')!=profile_name
                or record.get('input_fingerprint')!=code_fingerprint()):
            parser.error('Run parameters or source fingerprint differ; refusing restart.')
        if record.get('completed_iteration',0)>=N_step:
            print('Already complete.',flush=True);return 0
        if not any((output/'checkpoints').rglob('*.h5')):
            parser.error('Unfinished output has no checkpoint; cannot restart')
    else:
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error('Output occupied; cannot start fresh here')
        record=dict(parameters=parameters(),completed_iteration=0,
            case=profile_name,reference_path=str(reference),
            reference_fingerprint=original_double_reference()['input_fingerprint'],
            input_fingerprint=code_fingerprint())
    if args.dry_run:
        print('DRY RUN PASSED: no files written.',flush=True)
        return 0
    try:import fbpic.main
    except ImportError as exc:parser.error(f'Activate fbpic conda environment: {exc}')
    versions=check_software()
    if not args.restart:
        record.update(software=versions,threads=os.environ.get('NUMBA_NUM_THREADS'),
                      thread_environment={key:os.environ.get(key) for key in (
                         'NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})
        output.mkdir(parents=True,exist_ok=True)
        config_path.write_text(json.dumps(record,indent=2)+'\n')
        (output/'run_input.py').write_bytes(Path(__file__).read_bytes())
        (output/'original_double_reference.json').write_bytes(
            Path(__file__).with_name('original_double_reference.json').read_bytes())
        np.savetxt(output/'prescribed_density_profile.csv',
           density_columns(np.linspace(0,window_travel,4001)),delimiter=',',
           header='z_um,helium_nuclei_m-3,first_N_nuclei_m-3,second_N_nuclei_m-3,initial_free_electrons_m-3,preK_reference_electrons_m-3,fully_stripped_reference_electrons_m-3',comments='')
    sim=create_simulation(output,restart=args.restart)
    steps=max(0,N_step-int(sim.iteration))
    if sim.iteration > N_step:
        raise ValueError('Restored checkpoint lies beyond intended endpoint')
    print(f'Starting at iteration {sim.iteration}; executing {steps} remaining steps.',flush=True)
    if args.smoke_steps:steps=min(steps,args.smoke_steps)
    if steps:sim.step(steps)
    target_iteration=args.smoke_steps if args.smoke_steps else N_step
    if int(sim.iteration)!=target_iteration:raise RuntimeError('FBPIC did not reach the target iteration')
    record['completed_iteration']=int(sim.iteration)
    record['simulation_time_s']=float(sim.time)
    if args.smoke_steps:record['smoke_test_only']=True
    config_path.write_text(json.dumps(record,indent=2)+'\n')
    print(f'FINISHED at iteration {sim.iteration}; smoke-test={bool(args.smoke_steps)}; final regular snapshot {last_snapshot}.',flush=True)
    return 0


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

#!/usr/bin/env python3
"""Safe launcher for a fresh 1 mm, N1 5%-N2-molecule-equivalent double-injection FBPIC run."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import ionization_first5_second_1mm as case

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RUNS = (PROJECT/'runs').resolve()
PROTECTED = (
    'ionization_run', 'restricted_100um_run', 'second_injection_175_205um_run',
    'second_injection_175_205um_1mm_extension',
    'restricted_100um_flat_pre_k_1mm_run',
    'restricted_100um_1mm_matched_control',
)
DEFAULT = (RUNS/'double_injection_N1_5pct_1mm_run').resolve()


def safe_paths(output, reference):
    output = output.resolve()
    reference = reference.resolve()
    if not output.is_relative_to(RUNS):
        raise ValueError('Output must be inside the project runs/ directory')
    protected = [reference,*(RUNS/name for name in PROTECTED)]
    for path in protected:
        path = path.resolve()
        if output == path or output in path.parents or path in output.parents:
            raise ValueError(f'Output path overlaps a protected run: {path}')
    return output,reference


def action_for(output, reference):
    case.validate_setup()
    case.validate_original_double(reference)
    safe_paths(output,reference)
    cfgpath = output/'run_config.json'
    if not output.exists():return 'fresh'
    if not output.is_dir():raise ValueError(f'Output is not a directory: {output}')
    if not any(output.iterdir()):return 'fresh'
    if not cfgpath.is_file():raise ValueError(f'Output occupied without a matching config: {output}')
    cfg = json.loads(cfgpath.read_text())
    if cfg.get('smoke_test_only'):
        raise ValueError('Cannot use smoke-test output for production continuation')
    if cfg.get('case') != case.profile_name or cfg.get('parameters') != case.parameters():
        raise ValueError('Existing output belongs to different simulation parameters')
    if cfg.get('input_fingerprint') != case.code_fingerprint():
        raise ValueError('Existing run has different saved source fingerprint')
    if cfg.get('reference_fingerprint') != case.original_double_reference()['input_fingerprint']:
        raise ValueError('Reference fingerprint differs in prior run')
    completed = cfg.get('completed_iteration',0)
    if not isinstance(completed,int) or completed<0 or completed>case.N_step:
        raise ValueError('Invalid iteration marker in existing run')
    if completed == case.N_step:
        if abs(cfg.get('simulation_time_s',-1)-case.N_step*case.dt)>.01*case.dt:
            raise ValueError('Completion time does not agree with iteration count')
        return 'complete'
    if any((output/'checkpoints').rglob('data*.h5')):return 'resume'
    raise ValueError('Partial run has no checkpoint: preserve it and use a NEW output directory')


def terminate(proc):
    if proc.poll() is not None:return
    for sig,timeout in ((signal.SIGINT,20),(signal.SIGTERM,5)):
        try:
            os.killpg(proc.pid,sig)
            proc.wait(timeout=timeout)
            return
        except ProcessLookupError:return
        except subprocess.TimeoutExpired:continue
    os.killpg(proc.pid,signal.SIGKILL)
    proc.wait()


def print_profile():
    import numpy as np
    z=np.array([90.,100.,105.,110.,175.,177.5,180.,190.,200.,202.5,205.,210.,900.])*1e-6
    rows=case.density_columns(z)
    print('\nPRESCRIBED INPUT DENSITY (nuclei/electrons in units of 1e24 m^-3)')
    print('z_um       He        N1       N2        initially_free    pre_K        fully_stripped')
    for row in rows:
        print(f'{row[0]:6.1f} '+' '.join(f'{x/1e24:10.5f}' for x in row[1:]))


def run_child(args,reference,output,smoke):
    cmd=[sys.executable,'-u',str(HERE/'ionization_first5_second_1mm.py'),
         '--reference',str(reference),'--output-dir',str(output)]
    if smoke:cmd += ['--smoke-steps','50']
    elif args=='resume':cmd.append('--restart')
    env=os.environ.copy()
    env.update(NUMBA_NUM_THREADS='10',PYTHONUNBUFFERED='1')
    logname='double_injection_N1_5pct_1mm_smoke.log' if smoke else 'double_injection_N1_5pct_1mm.log'
    log_path=output.parent/logname
    with log_path.open('a') as log:
        proc=subprocess.Popen(cmd,env=env,start_new_session=True,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1)
        try:
            for line in proc.stdout:
                print(line,end='',flush=True)
                log.write(line);log.flush()
            rc=proc.wait()
        except KeyboardInterrupt:
            terminate(proc)
            print('Interrupted; resume only from a completed periodic checkpoint.',file=sys.stderr)
            return 130
    if rc:return rc if rc>0 else 1
    if smoke:
        rec=json.loads((output/'run_config.json').read_text())
        if rec.get('completed_iteration')!=50 or not rec.get('smoke_test_only'):
            raise ValueError('Smoke test did not save its expected completion record')
        print('SMOKE TEST PASSED · 50 steps from iteration zero; no production data touched')
    elif action_for(output,reference)!='complete':
        raise ValueError('Child returned without a verified 20000-iteration completion marker')
    else:
        print('FULL RUN COMPLETE · use the leading-bunch analysis package')
    return 0


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--dry-run',action='store_true')
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--smoke-test',action='store_true')
    group.add_argument('--run',action='store_true')
    ap.add_argument('--reference',type=Path,default=RUNS/'second_injection_175_205um_run')
    ap.add_argument('--output-dir',type=Path,default=DEFAULT)
    a=ap.parse_args(argv)
    if a.self_test:
        case.validate_setup()
        print('Self-test passed: 5% N1 gas fraction, fully stripped compensation, N2 unchanged, 1 mm travel.')
        return 0
    reference=a.reference.expanduser().resolve()
    output=a.output_dir.expanduser().resolve()
    if a.smoke_test:output=output.with_name(output.name+'_smoke')
    for envvar in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','MV2_COMM_WORLD_SIZE'):
        if int(os.environ.get(envvar,'1'))>1:
            raise ValueError('One-process CPU run only; do not use mpirun')
    action=action_for(output,reference) if not a.smoke_test else 'smoke'
    if a.smoke_test:
        safe_paths(output,reference)
        case.validate_setup();case.validate_original_double(reference)
        if output.exists() and any(output.iterdir()):
            raise ValueError('Smoke-test directory occupied; never overwrite it')
    print('\nPLAN: N1 5% molecular N2-equivalent, N2 untouched, FRESH 1 mm run')
    print('  Source 20% double run (READ ONLY):',reference)
    case.print_setup(output)
    print('  Planned action:',action)
    print_profile()
    if a.dry_run or (not a.smoke_test and not a.run):
        print('DRY RUN PASSED: no files created or modified.')
        return 0
    if action=='complete':
        print('Already complete; no operation.')
        return 0
    case.check_software()
    output.parent.mkdir(parents=True,exist_ok=True)
    lockfile=HERE/'.n1_5pct_launch.lock'
    with lockfile.open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Another N1 5% launcher is running')
        if not a.smoke_test:
            action=action_for(output,reference)
            if action=='complete':return 0
        return run_child(action,reference,output,a.smoke_test)


if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,OSError,KeyError,AssertionError) as err:
        sys.exit(f'RUN REFUSED: {err}')

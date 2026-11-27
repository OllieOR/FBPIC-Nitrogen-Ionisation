"""Check, start or resume the restricted-nitrogen run with a 9 to 10 pre-K-shell density rise."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import ionization_mid_pre_k as case

HERE = Path(__file__).resolve().parent


def plan(output, baseline):
    case.validate_setup()
    case.validate_baseline(baseline)
    if output == baseline or output in baseline.parents or baseline in output.parents:
        raise ValueError('Choose a restricted output separate from the baseline.')
    record = output/'run_config.json'
    if not output.exists() or (output.is_dir() and not any(output.iterdir())):
        return 'new'
    if not record.is_file():
        raise ValueError(f'Occupied output has no matching restricted configuration: {output}')
    saved = json.loads(record.read_text())
    if saved.get('case') != case.profile_name or saved.get('parameters') != case.parameters():
        raise ValueError('Occupied output belongs to different inputs. No simulation files were changed.')
    if saved.get('input_fingerprint') != case.code_fingerprint():
        raise ValueError('Saved run and current restricted input code/reference differ.')
    if saved.get('threads') is not None and str(saved['threads']) != '10':
        raise ValueError('Saved restricted run used a different thread count.')
    if saved.get('completed_iteration', 0) >= case.N_step:
        if (saved['completed_iteration'] != case.N_step or
            abs(saved.get('simulation_time_s',-1)-case.N_step*case.dt) > .01*case.dt):
            raise ValueError('Restricted completion marker is inconsistent.')
        return 'complete'
    if any((output/'checkpoints').rglob('*.h5')):
        return 'resume'
    raise ValueError('Restricted output is unfinished but has no saved checkpoint. '
                     'Retain it and choose another --output-dir for a new run.')


def stop_child(process):
    if process.poll() is not None:
        return
    for sig, seconds in ((signal.SIGINT, 20), (signal.SIGTERM, 5)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=seconds)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            pass
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path.home()/'fbpic-projects'/'nitrogen-ionization')
    parser.add_argument('--baseline',type=Path,help='Path to the completed uniform-ionisation run.')
    parser.add_argument('--output-dir',type=Path,help='Separate directory for this control run.')
    parser.add_argument('--dry-run',action='store_true',help='Check the setup without starting FBPIC or creating run output.')
    args=parser.parse_args()
    runs = args.project.expanduser().resolve() / 'runs'
    baseline = args.baseline
    if baseline is None:
        baseline = runs/'ionization_run'
        if not (baseline/'run_config.json').is_file():
            baseline = runs/'ionisation_run'
    baseline = baseline.expanduser().resolve()
    output = (args.output_dir or runs/case.output_name).expanduser().resolve()
    try:
        for key in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','MV2_COMM_WORLD_SIZE'):
            if int(os.environ.get(key,'1'))>1:
                raise ValueError('Use one CPU process; do not launch through mpirun.')
        action=plan(output,baseline)
        case.print_setup(output)
        print(f'Planned action: {action}; Numba threads: 10.',flush=True)
        if args.dry_run:
            print('Checks only. No run output was created and no simulation was started.',flush=True)
            return 0
        if action=='complete':
            print('Verified completed run; nothing to start.',flush=True)
            return 0
        case.check_software()
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.with_name(f'.{output.name}.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('Another restricted-run launcher/installer is active.')
            action=plan(output,baseline)
            if action=='complete':
                return 0
            command=[sys.executable,'-u',str(HERE/'ionization_mid_pre_k.py'),
                     '--baseline',str(baseline),'--output-dir',str(output)]
            if action=='resume':command.append('--restart')
            env=os.environ.copy()
            env.update(NUMBA_NUM_THREADS='10',PYTHONUNBUFFERED='1')
            # Preserve inherited FFT/OpenMP settings; no performance tuning here.
            log_path=output.with_name(f'{output.name}.log')
            print(f'Action: {action}. Log: {log_path}',flush=True)
            with log_path.open('a') as log:
                process=subprocess.Popen(command,env=env,start_new_session=True,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                try:
                    for line in process.stdout:
                        print(line,end='',flush=True);log.write(line);log.flush()
                    code=process.wait()
                except KeyboardInterrupt:
                    stop_child(process)
                    print('\nStopped. No extra checkpoint was created; rerun the launcher to use the latest saved checkpoint.',file=sys.stderr)
                    return 130
            if code:
                print(f'Run stopped with exit code {code}. Rerun this launcher to resume if a checkpoint exists.',file=sys.stderr)
                return code if code>0 else 1
            if plan(output,baseline)!='complete':
                raise ValueError('Process ended without a verified completion marker.')
            print('Restricted run completed at iteration 10800.',flush=True)
            return 0
    except (OSError,ValueError,KeyError) as exc:
        print(f'Cannot run restricted case: {exc}',file=sys.stderr)
        return 1


if __name__=='__main__':
    raise SystemExit(main())

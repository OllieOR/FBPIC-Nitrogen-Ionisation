#!/usr/bin/env python3
"""Check, start, or safely resume the SECOND nitrogen-injection FBPIC simulation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import ionization_second_injection as case

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def action_for(output, baseline, original):
    case.validate_setup()
    case.validate_baseline(baseline)
    case.validate_original_restricted(original)
    for ref in (baseline, original):
        if output == ref or output in ref.parents or ref in output.parents:
            raise ValueError('Second-injection output must be separate from reference runs.')
    config_path=output/'run_config.json'
    if not output.exists() or (output.is_dir() and not any(output.iterdir())):
        return 'new'
    if not config_path.is_file():
        raise ValueError(f'Output directory is occupied, without matching run_config.json: {output}')
    record=json.loads(config_path.read_text())
    if record.get('case')!=case.profile_name or record.get('parameters')!=case.parameters():
        raise ValueError('Output belongs to different run inputs; refusing to overwrite.')
    if record.get('input_fingerprint')!=case.code_fingerprint():
        raise ValueError('Source/reference fingerprint changed; refusing restart.')
    if record.get('threads') is not None and str(record['threads'])!='10':
        raise ValueError('Existing run used a different Numba thread count.')
    if record.get('completed_iteration',0)>=case.N_step:
        if (record['completed_iteration']!=case.N_step or
                abs(record.get('simulation_time_s',-1)-case.N_step*case.dt)>.01*case.dt):
            raise ValueError('Run completion marker is inconsistent.')
        return 'complete'
    if any((output/'checkpoints').rglob('*.h5')):
        return 'resume'
    raise ValueError('Unfinished output has no checkpoint. Preserve it and use a new output path.')


def stop_child(process):
    if process.poll() is not None:
        return
    for sig, seconds in ((signal.SIGINT,20),(signal.SIGTERM,5)):
        try:
            os.killpg(process.pid,sig)
            process.wait(timeout=seconds)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            pass
    os.killpg(process.pid,signal.SIGKILL)
    process.wait()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=PROJECT/'runs/ionization_run')
    parser.add_argument('--original',type=Path,default=PROJECT/'runs/restricted_100um_run')
    parser.add_argument('--output-dir',type=Path,default=PROJECT/'runs/second_injection_175_205um_run')
    parser.add_argument('--dry-run',action='store_true',help='Check setup, sources and output path without writing.')
    parser.add_argument('--self-test',action='store_true',help='Test density arithmetic without source files or FBPIC.')
    args=parser.parse_args()
    if args.self_test:
        case.validate_setup()
        print('Second-injection density and charge-neutrality self-test passed.',flush=True)
        return 0
    baseline,original,output=(p.expanduser().resolve() for p in (args.baseline,args.original,args.output_dir))
    try:
        for key in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','MV2_COMM_WORLD_SIZE'):
            if int(os.environ.get(key,'1'))>1:
                raise ValueError('This CPU configuration uses one process, not MPI.')
        action=action_for(output,baseline,original)
        case.print_setup(output)
        print(f'Planned action: {action}; Numba threads: 10.',flush=True)
        if args.dry_run:
            print('Validated. No files written and no simulation started.',flush=True)
            return 0
        if action=='complete':
            print('Second-injection simulation already completed; nothing to do.',flush=True)
            return 0
        case.check_software()
        output.parent.mkdir(parents=True,exist_ok=True)
        lock_path=HERE/'.second_injection.lock'
        with lock_path.open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('Another second-injection launcher is active.')
            action=action_for(output,baseline,original)
            if action=='complete':
                return 0
            command=[sys.executable,'-u',str(HERE/'ionization_second_injection.py'),
                     '--baseline',str(baseline),'--original',str(original),'--output-dir',str(output)]
            if action=='resume':
                command.append('--restart')
            env=os.environ.copy()
            env.update(NUMBA_NUM_THREADS='10',PYTHONUNBUFFERED='1')
            log_path=output.parent/'second_injection_175_205um.log'
            print(f'Action: {action}; log: {log_path}',flush=True)
            with log_path.open('a') as logfile:
                process=subprocess.Popen(command,env=env,start_new_session=True,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                try:
                    for line in process.stdout:
                        print(line,end='',flush=True)
                        logfile.write(line)
                        logfile.flush()
                    rc=process.wait()
                except KeyboardInterrupt:
                    stop_child(process)
                    print('Stopped. Restart only from the last periodic checkpoint.',file=sys.stderr)
                    return 130
            if rc:
                print(f'FBPIC exited with code {rc}; restart only if a checkpoint exists.',file=sys.stderr)
                return rc if rc>0 else 1
            if action_for(output,baseline,original)!='complete':
                raise ValueError('Child process exited without verified completion marker.')
            print('Second nitrogen-injection run finished at iteration 10800.',flush=True)
            return 0
    except (OSError,ValueError,KeyError) as exc:
        print(f'Cannot launch second-injection run: {exc}',file=sys.stderr)
        return 1

if __name__=='__main__':
    raise SystemExit(main())

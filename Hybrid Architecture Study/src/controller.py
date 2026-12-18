"""Slurm round controller: afterany -> inspect artifacts/accounting -> resume or advance.

An allocation is not a completed trial. TIMEOUT/node failure can resume; user
cancellation, OOM and scientific/code failures stop explicitly. No Slurm requeue
policy is assumed. Submission records and kernel locks prevent duplicate chains.
"""
import json
import os
from pathlib import Path
import subprocess
import time
from collections import Counter
from src.config import Settings
from src.continuation import FileLock

RECOVERABLE = {'TIMEOUT', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED'}


def submit_job(arguments):
    output = subprocess.check_output(['sbatch', '--parsable', *arguments], text=True).strip().split(';')[0]
    if not output.isdigit(): raise RuntimeError(f'Unexpected sbatch response: {output}')
    return output


def active(job):
    # A missing scheduler response is not permission to submit a duplicate.
    command = ['squeue','-h','-j',str(job),'-o','%i']
    result = subprocess.run(command,text=True,capture_output=True)
    if result.returncode:
        if 'invalid job id' in result.stderr.lower(): return False
        raise RuntimeError(f'squeue failed: {result.stderr.strip()}')
    return bool(result.stdout.strip())


def accounting(job):
    output = subprocess.check_output(['sacct','--array','-X','-n','-P','-j',str(job),
                                      '--format=JobID,State,ExitCode'], text=True)
    result = {}
    for line in output.splitlines():
        fields = line.strip().split('|')
        if len(fields) == 3 and '.' not in fields[0]:
            result[fields[0]] = (fields[1].split()[0].rstrip('+'), fields[2])
    return result


def classify(saved, scheduler):
    """Pure policy, covered independently of live Slurm or GPU training."""
    state, code = scheduler
    if state in ('PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED'):
        return 'active'
    if state in RECOVERABLE: return 'resume'
    if saved.get('state') == 'failed': return 'fatal'
    if saved.get('state') == 'paused' and code == '75:0' and state == 'FAILED': return 'resume'
    # Local/manual cooperative pauses can be resubmitted without Slurm accounting.
    if saved.get('state') == 'paused' and state == 'LOCAL': return 'resume'
    return 'fatal'


def dispatch(path, automatic=False, previous=None):
    from run import ROOT, read, write, load_plan, task_complete, make_plan, select
    from src.data.design import file_digest
    path = Path(path).resolve(); plan = load_plan(path)
    digest = file_digest(path)
    folder = path.parent/'submissions'; folder.mkdir(parents=True,exist_ok=True)
    current = folder/f'{path.stem}.current.json'
    with FileLock(folder/f'{path.stem}.controller.lock'):
        record_path = Path(read(current)['record']) if current.exists() else None
        record = read(record_path) if record_path else None
        if record and record['plan_sha256'] != digest: raise ValueError('Submission plan changed.')
        if previous is not None and (record_path is None or record_path != Path(previous).resolve()):
            print('Ignoring obsolete continuation controller.',flush=True); return
        if record:
            automatic = automatic or record['automatic']
            if active(record['array']):
                print(f'Array {record["array"]} is still active; no duplicate submission.',flush=True); return
            if previous is None and record.get('controller') and active(record['controller']):
                print(f'Continuation {record["controller"]} is already queued/running.',flush=True); return
        pending, failures = [], []
        states = accounting(record['array']) if record else {}
        for index, row in enumerate(plan['tasks']):
            cfg = Settings(**row)
            if task_complete(cfg,plan,path,index): continue
            marker = Path(cfg.outdir)/'run_status.json'
            saved = read(marker) if marker.exists() else {}
            if record and index in record['indices']:
                job = f'{record["array"]}_{index}'
                # Accounting can lag the afterany controller slightly. Poll only
                # unresolved records, never guess that an unknown job timed out.
                for attempt in range(4):
                    if job in states: break
                    time.sleep(2); states = accounting(record['array'])
                if job not in states:
                    raise RuntimeError(f'Accounting not ready for {job}; rerun submit after it appears.')
                decision = classify(saved,states[job])
                if decision == 'active': raise RuntimeError(f'{job} is unexpectedly active; no duplicate.')
                if decision != 'resume':
                    failures.append(dict(index=index,job=job,scheduler=states[job],status=saved));continue
            elif saved.get('state') == 'failed':
                failures.append(dict(index=index,status=saved));continue
            elif saved.get('state') == 'running':
                raise RuntimeError(f'Trial {index} has untracked running ownership; inspect it before resubmitting.')
            pending.append(index)
        if failures:
            target = folder/f'{path.stem}.failures.json'
            write(target,dict(plan_sha256=digest,failures=failures))
            raise RuntimeError(f'{len(failures)} trial(s) failed/cancelled; inspect {target}. No automatic retry.')
        if not pending:
            done = folder/f'{path.stem}.complete.json'
            if plan['stage'] == 'tune':
                winner = path.parent/'hybrid.winner.json'
                if not done.exists():
                    select(path,winner)
                    write(done,dict(plan_sha256=digest,winner_sha256=file_digest(winner)))
                elif read(done)['winner_sha256'] != file_digest(winner):
                    raise ValueError('Completed search winner changed.')
                if automatic:
                    final_path = path.parent/'hybrid_final.json'
                    make_plan(plan['binding_path'],'final',final_path,winner)
                    dispatch(final_path,automatic=True)
                else: print(f'Search complete. Winner: {winner}',flush=True)
            else:
                if not done.exists():
                    from src.analysis.comparison import compare
                    compare(path,str(ROOT/'outputs/comparison'))
                    write(done,dict(plan_sha256=digest,comparison='outputs/comparison'))
                print('Final trials and FNO comparison complete.',flush=True)
            return
        account = os.environ.get('SBATCH_ACCOUNT')
        if not account: raise ValueError('Set SBATCH_ACCOUNT.')
        parallel = int(os.environ.get('MAX_PARALLEL','5'))
        if parallel < 1: raise ValueError('MAX_PARALLEL must be positive.')
        control = read(plan['binding_path'])['control']
        maximum = int(os.environ.get('MAX_ALLOCATIONS',str(control.get('max_allocations',20))))
        if maximum < 1: raise ValueError('MAX_ALLOCATIONS must be positive.')
        history = [read(p) for p in folder.glob(f'{path.stem}_round_*.json')]
        counts = Counter(i for r in history for i in r['indices'])
        exceeded = [i for i in pending if counts[i] >= maximum]
        if exceeded: raise RuntimeError(f'Allocation limit {maximum} reached for {exceeded}; inspect progress before increasing MAX_ALLOCATIONS.')
        batch_size = int(os.environ.get('SUBMISSION_BATCH_SIZE',str(control.get('submission_batch_size',50))))
        if batch_size < 1: raise ValueError('SUBMISSION_BATCH_SIZE must be positive.')
        # Pending indices remain ordered: recover earlier trials before starting
        # further configurations. Keep the scheduler queue bounded as well.
        pending = pending[:batch_size]
        number = len(history)
        target = folder/f'{path.stem}_round_{number:03d}.json'
        array_spec = ','.join(map(str,pending))+f'%{parallel}'
        array = submit_job([f'--account={account}',f'--job-name=arch_{plan["stage"]}',
            f'--array={array_spec}','jobs/sunbird/gpu.sh',str(path)])
        # Record the array before submitting its controller. If that submission
        # fails, `submit --plan` can recover after checking this recorded array.
        record = dict(plan_sha256=digest,plan=str(path),automatic=automatic,
                      indices=pending,array=array,controller=None,round=number,max_allocations=maximum)
        write(target,record);write(current,dict(record=str(target.resolve())))
        controller = submit_job([f'--account={account}',f'--dependency=afterany:{array}',
            '--job-name=arch_continue','jobs/sunbird/cpu.sh','continue','--plan',str(path),
            '--record',str(target.resolve()),*(['--auto'] if automatic else [])])
        record['controller'] = controller;write(target,record)
        print(f'{plan["stage"]}: round {number}, {len(pending)} trials, array {array}, continuation {controller}',flush=True)


def pipeline(args):
    from run import ROOT,make_plan
    from src.baselines import prepare
    binding = ROOT/'plans/binding.json'
    prepare(args.config,binding)
    path = ROOT/'plans/hybrid_tune.json'
    make_plan(binding,'tune',path)
    dispatch(path,automatic=True)


def submit(args):
    dispatch(args.plan,args.auto)


def continue_run(args):
    dispatch(args.plan,args.auto,args.record)


def status(args):
    from run import load_plan,read,task_complete
    plan = load_plan(args.plan);counts = Counter()
    for i,row in enumerate(plan['tasks']):
        cfg = Settings(**row)
        marker = Path(cfg.outdir)/'run_status.json'
        saved = read(marker) if marker.exists() else {}
        state = 'complete' if task_complete(cfg,plan,args.plan,i) else saved.get('state','not_started')
        counts[state] += 1
    print(json.dumps(dict(stage=plan['stage'],trials=len(plan['tasks']),states=dict(counts)),indent=2))

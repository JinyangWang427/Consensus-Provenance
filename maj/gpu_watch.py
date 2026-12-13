"""Single-device guard for the local plurality pilot. Requires no GPU libraries."""
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/maj-gpu'
TZ = timezone(timedelta(hours=8))
PERIOD = 30
HOLD = 120
MAX_RUN = 1200
SHARED = Path('/tmp/gp-condorcet-workshop.lock')


def now():
    return datetime.now(TZ).isoformat(timespec='seconds')


def query(name, fields):
    rows = subprocess.check_output(
        ['nvidia-smi', '--query-'+name+'='+fields, '--format=csv,noheader,nounits'],
        text=True, stderr=subprocess.PIPE, timeout=7)
    return [r.strip() for r in rows.splitlines() if r.strip()]


def sample():
    single, = query('gpu','index,uuid,utilization.gpu,memory.used,memory.free,memory.total')
    idx, uid, pct, used, free, total = [x.strip() for x in single.split(',')]
    pct, used, free, total = map(int, (pct, used, free, total))
    if idx!='0' or not uid or not (0<=pct<=100 and 0<=used<=total and 0<=free<=total):
        raise ValueError('invalid device telemetry')
    rows=query('compute-apps','pid')
    pids=[] if rows==['No running processes found'] else [int(x) for x in rows]
    return dict(gpu=uid, utilization_pct=pct, used_mib=used, free_mib=free, total_mib=total,
                compute_processes=len(pids))


def idle(s):
    return (s['utilization_pct']<=5 and s['used_mib']<=2048
            and s['free_mib']>=8192 and s['compute_processes']==0)


def advance(previous, current, tick):
    if not idle(current):
        return None
    if previous is None or previous[0]!=current['gpu'] or tick-previous[2]>PERIOD*1.5:
        return current['gpu'],tick,tick
    return current['gpu'],previous[1],tick


def write(path, content):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(content,indent=2)+'\n')
    tmp.replace(path)


def report(state, details, **extra):
    row = dict(time=now(), state=state, watcher_pid=os.getpid(), **details, **extra)
    directory=BASE/'batch' if extra.get('experiment')=='maj.batch_live' else BASE
    write(directory/'status.json',row)
    hist=directory/'samples.jsonl'
    if hist.exists() and hist.stat().st_size >= 5*1024*1024:
        hist.replace(directory/'previous.jsonl')
    with hist.open('a') as handle:
        print(json.dumps(row), file=handle)


def lock(path):
    fd=os.open(path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return os.fdopen(fd,'r+')
    except BaseException:
        os.close(fd)
        raise


def guard(uid, baseline=False, *, batch=False):
    folder=BASE/'baseline' if baseline else BASE
    worker='maj.baseline_live' if baseline else 'maj.live_pilot'
    if batch:
        folder,worker=BASE/'batch','maj.batch_live'
    # Cooperate with the pre-existing workshop launcher on this machine.
    with lock(SHARED) as shared:
        fresh=sample()
        if not idle(fresh) or fresh['gpu']!=uid or (BASE/'STOP').exists():
            return
        if not (folder/'armed').exists() or (folder/'pilot.json').exists():
            return
        with (folder/'pilot.log').open('a') as f:
            print(now(),'launch',file=f,flush=True)
            job=subprocess.Popen([sys.executable,'-B','-u','-m',worker],
                cwd=ROOT, stdout=f,stderr=subprocess.STDOUT,pass_fds=(shared.fileno(),),
                env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                     'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
            started=time.monotonic()
            reason=None
            try:
                while job.poll() is None:
                    state=sample()
                    runtime=int(time.monotonic()-started)
                    report('running',state,worker_pid=job.pid,runtime_seconds=runtime,experiment=worker)
                    if (BASE/'STOP').exists() or not (folder/'armed').exists():
                        reason='stopped'
                    elif state['gpu']!=uid or state['compute_processes']>1:
                        reason='sharing detected'
                    elif runtime>=MAX_RUN:
                        reason='time limit'
                    if reason:
                        break
                    try:
                        job.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if job.poll() is None:
                    job.terminate()
                    try:
                        job.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        job.kill()
                        job.wait()
            if reason=='sharing detected':
                report('yielded',fresh,experiment=worker,reason=reason)
                return
            if job.returncode==75:  # worker saw a competing process at startup
                report('yielded',fresh,experiment=worker,reason='busy before model load')
                return
            if reason!='stopped' and (job.returncode or not (folder/'pilot.json').exists()):
                write(folder/'failure.json',dict(time=now(),code=job.returncode,reason=reason or 'see pilot.log'))
            (folder/'armed').unlink(missing_ok=True)


def watch(baseline=False):
    folder=BASE/'baseline' if baseline else BASE
    folder.mkdir(exist_ok=True)
    stable=None
    with lock(BASE/'watch.lock'):
        while not (BASE/'STOP').exists():
            tick=time.monotonic()
            try:
                current=sample()
                stable=advance(stable,current,tick)
                age=0 if stable is None else int(tick-stable[1])
                kind='busy' if stable is None else ('ready' if age>=HOLD else 'confirming')
                armed=(folder/'armed').exists()
                if (folder/'pilot.json').exists():
                    phase='completed'
                elif (folder/'failure.json').exists():
                    phase='needs_review'
                else:
                    phase='queued' if armed else 'unarmed'
                report(kind,current,idle_seconds=age,pilot=phase,
                       experiment='maj.baseline_live' if baseline else 'maj.live_pilot')
                if kind=='ready' and phase=='queued':
                    try:
                        guard(current['gpu'],baseline)
                    except BlockingIOError:
                        report('other_workshop',current)
                    stable=None
            except (ValueError,OSError,subprocess.SubprocessError) as exc:
                stable=None
                report('telemetry_or_launch_error',{},message=str(exc)[:500])
            time.sleep(max(1,PERIOD-(time.monotonic()-tick)))
        report('stopped',{})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--baseline',action='store_true',help='Run the paired upstream test in its own output folder')
    args=parser.parse_args()
    if args.once:
        state=sample()
        print(json.dumps(dict(time=now(),idle=idle(state),**state)))
    else:
        BASE.mkdir(parents=True,exist_ok=True)
        def finish(*_):
            raise SystemExit(0)
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,finish)
        watch(args.baseline)

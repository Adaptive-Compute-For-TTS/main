"""Supervise a resumable GPU collector and CPU pack uploader outside chat.

The OS locks permit attaching to jobs already running without starting a second
teacher. Only explicitly transient collection errors receive bounded retries.
Windows is held awake while this process runs; no power-plan setting is changed.
"""
from __future__ import annotations
import argparse,ctypes,json,os,subprocess,sys,time
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
from team_review.collect import CampaignLock
from team_review.plan import write,PROJECT


@contextmanager
def awake():
    if os.name!='nt':
        yield;return
    function=ctypes.windll.kernel32.SetThreadExecutionState
    if not function(0x80000001):raise OSError('Could not hold system awake')
    try:yield
    finally:function(0x80000000)


def locked(path):
    try:
        with CampaignLock(path):pass
    except (RuntimeError,PermissionError):return True
    return False


def read(path):return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def recoverable_collection_error(message):
    error=str(message).lower()
    if error.startswith(('valueerror(', 'assertionerror(')):
        return False
    return (error.startswith('permissionerror(') or any(token in error for token in
        ('out of memory','hip error','timeout','connectionerror','connection error')))


def supervise(campaign,output,gpu_python,repo=None,tag=None,reuse_root=None,reuse_observations=None):
    campaign,output=Path(campaign).resolve(),Path(output).resolve()
    campaign.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    gpu_python=Path(gpu_python).resolve()
    if not gpu_python.is_file():raise ValueError('GPU Python does not exist')
    if bool(repo)!=bool(tag):raise ValueError('Repository and release tag must be supplied together')
    state_file=campaign/'OVERNIGHT_STATUS.json';state=read(state_file)
    retries=state.get('collection_retries',0);next_retry=0;spawn_times={};children=[]
    env=dict(os.environ,PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',
        HF_HUB_CACHE=str(PROJECT.parent/'.local/cpu-collection/model-cache'),CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def spawn(name,command):
        with (campaign/f'{name}.supervised.log').open('a',encoding='utf-8') as log:
            child=subprocess.Popen(command,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        children.append(child);spawn_times[name]=time.time();return child.pid
    with CampaignLock(campaign/'supervisor.lock'),awake():
        while True:
            now=time.time();progress=read(campaign/'progress.json');watch=read(output/'WATCH_STATUS.json')
            state={'status':'running','pid':os.getpid(),'updated_utc':datetime.now(timezone.utc).isoformat(),
                'collection_retries':retries,'collection':progress,'packaging':watch,
                'chat_required':False,'automatic_labels':False,'automatic_training':False}
            if watch.get('status')=='integrity_error':
                state.update(status='needs_attention',reason='Pack integrity validation failed; no bypass or overwrite');write(state_file,state);return state
            if progress.get('status')=='complete' and watch.get('status')=='complete':
                state['status']='complete';write(state_file,state);return state
            if not locked(campaign/'collector.lock') and progress.get('status')!='complete' and now-spawn_times.get('collector',0)>30:
                if progress.get('status')=='failed':
                    transient=recoverable_collection_error(progress.get('error',''))
                    if not transient or retries>=3:
                        state.update(status='needs_attention',reason='Collection failed; refusing to bypass validation',error=progress.get('error'))
                        write(state_file,state);return state
                    if not next_retry:next_retry=now+300
                if not next_retry or now>=next_retry:
                    if next_retry:retries+=1;next_retry=0
                    command=[str(gpu_python),'-u','-m','team_review.collect','--campaign',str(campaign)]
                    if reuse_root and reuse_observations:command+=['--reuse-root',str(reuse_root),'--reuse-observations',str(reuse_observations)]
                    state['spawned_collector_pid']=spawn('collector',command)
            if not locked(output/'watch.lock') and now-spawn_times.get('packager',0)>30:
                command=[sys.executable,'-u','-m','team_review.watch','--campaign',str(campaign),'--output',str(output)]
                if repo:command+=['--repo',repo,'--tag',tag]
                state['spawned_packager_pid']=spawn('packager',command)
            state['next_collection_retry_unix']=next_retry or None;write(state_file,state)
            children[:]=[child for child in children if child.poll() is None]
            time.sleep(45)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu-python',type=Path,required=True);p.add_argument('--repo');p.add_argument('--tag')
    p.add_argument('--reuse-root',type=Path);p.add_argument('--reuse-observations',type=Path)
    a=p.parse_args();supervise(a.campaign,a.output,a.gpu_python,a.repo,a.tag,a.reuse_root,a.reuse_observations)

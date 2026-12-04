"""Package and optionally upload completed review packs independently of chat.

Never generates labels, launches a second collector, or overwrites release assets.
Safe to restart: receipts, archive checksums and remote SHA-256 digests are checked.
"""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,time,zipfile
from pathlib import Path
from datetime import datetime,timezone
from team_review.packs import package_ready
from team_review.plan import write
from team_review.collect import CampaignLock
from team_review.audit import audit
from team_review.hub import write_hub


def gh(*args):
    result=subprocess.run(['gh',*args],capture_output=True,text=True,encoding='utf-8',timeout=900)
    if result.returncode:raise RuntimeError(result.stderr.strip() or 'GitHub CLI failed')
    return result.stdout


def publish(repo,tag,pack):
    archive=Path(pack['zip']);actual=hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual!=pack['zip_sha256']:raise ValueError('Archive changed after packaging')
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None:raise ValueError('Archive CRC failure')
    release=json.loads(gh('api',f'repos/{repo}/releases/tags/{tag}'))
    asset=next((a for a in release['assets'] if a['name']==archive.name),None)
    if asset is None:
        gh('release','upload',tag,str(archive),'--repo',repo)
        release=json.loads(gh('api',f'repos/{repo}/releases/tags/{tag}'))
        asset=next(a for a in release['assets'] if a['name']==archive.name)
    if asset.get('digest')!='sha256:'+actual or asset['size']!=archive.stat().st_size:
        raise ValueError('Remote release asset has different or unverifiable content; no overwrite attempted')
    return {'name':archive.name,'sha256':actual,'bytes':asset['size'],'url':asset['browser_download_url']}


def watch(campaign,output,repo=None,tag=None,poll=45,once=False):
    campaign,output=Path(campaign).resolve(),Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    with CampaignLock(output/'watch.lock'):
        old=output/'WATCH_STATUS.json'
        uploaded=json.loads(old.read_text(encoding='utf-8')).get('uploaded',{}) if old.exists() else {}
        failures=0;last_rows=-1
        while True:
            now=datetime.now(timezone.utc).isoformat()
            try:
                progress=json.loads((campaign/'progress.json').read_text(encoding='utf-8'))
                source=campaign/'observations.unscored.jsonl'
                count=sum(bool(line.strip()) for line in source.read_text(encoding='utf-8').splitlines()) if source.exists() else 0
                if count!=last_rows or not (output/'READY_STATUS.json').exists():
                    if count:
                        audit_result=audit(campaign,full_audio=progress['status']=='complete',allow_incomplete=progress['status']!='complete')
                        write(output/'admin/CAMPAIGN_AUDIT.json',audit_result)
                    overview=package_ready(campaign,output);last_rows=count
                else:overview=json.loads((output/'READY_STATUS.json').read_text(encoding='utf-8'))
                if repo:
                    for pack in overview['packs']:
                        name=Path(pack['zip']).name
                        if name not in uploaded:
                            uploaded[name]=publish(repo,tag,pack)
                            print('Published verified pack: '+name,flush=True)
                finished=progress['status']=='complete' and overview['packs_ready']==overview['packs_planned']
                if finished:
                    audit_result=audit(campaign,full_audio=True)
                    if not audit_result['collection_complete']:raise ValueError('Collection claims complete but audit coverage differs')
                    write(output/'admin/CAMPAIGN_AUDIT.json',audit_result)
                status={'status':'complete' if finished else 'watching','pid':os.getpid(),'updated_utc':now,
                    'collection':progress,'packs_ready':overview['packs_ready'],'packs_planned':overview['packs_planned'],
                    'uploaded':uploaded,'release_url':f'https://github.com/{repo}/releases/tag/{tag}' if repo else None,
                    'new_human_labels':0,'automatic_training':False}
                write(old,status)
                write_hub(output,overview,now,status['release_url'],collection=progress)
                report=(f"WatAI nine-budget team review\nUpdated: {now}\n"
                    f"Collection status: {progress['status']}\nCollection error: {progress.get('error','none')}\n"
                    f"Authenticated observations: {count}/1080\nReady packs: {overview['packs_ready']}/12\n"
                    f"Uploaded packs: {len(uploaded)}\nRelease: {status['release_url'] or 'local only'}\n"
                    "Extract each full ZIP and open START_HERE.html. See TEAM_LABELING_V2.md for instructions.\n"
                    "Assign paired packs to different listeners. Human labels created automatically: 0.\n"
                    "New nine-head training requires actual returned reviews; no model is trained on invented labels.\n")
                (output/'READ_ME_FIRST.txt').write_text(report,encoding='utf-8')
                print(f"{now}: {count}/1080 observations, {overview['packs_ready']}/12 packs, {len(uploaded)} uploads",flush=True)
                failures=0
                if finished or once:return status
            except ValueError as exc:
                write(old,{'status':'integrity_error','updated_utc':now,'error':str(exc),'uploaded':uploaded})
                raise
            except Exception as exc:
                failures+=1
                write(old,{'status':'retrying','updated_utc':now,'error':repr(exc),'consecutive_errors':failures,'uploaded':uploaded})
                print('Retryable packaging/network error: '+repr(exc),flush=True)
                if once:raise
            time.sleep(min(max(poll,5)*max(1,min(failures,8)),360))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repo');p.add_argument('--tag');p.add_argument('--poll',type=int,default=45);p.add_argument('--once',action='store_true')
    a=p.parse_args()
    if bool(a.repo)!=bool(a.tag):p.error('--repo and --tag must be supplied together')
    watch(a.campaign,a.output,a.repo,a.tag,a.poll,a.once)

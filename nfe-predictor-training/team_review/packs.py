"""Build only complete, authenticated, blinded packs of100 listening tasks."""
from __future__ import annotations
import argparse,csv,hashlib,json,random,shutil,zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
from team_review.plan import sha,write,freeze
from team_review.protocol import PROTOCOL_RECORD

TEMPLATE=Path(__file__).with_name('review.html')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def package_ready(campaign,output):
    campaign,output=Path(campaign).resolve(),Path(output).resolve()
    plan=read(campaign/'campaign_plan.json')
    output.mkdir(parents=True,exist_ok=True);(output/'admin').mkdir(exist_ok=True)
    freeze(output/'admin/campaign_plan.json',plan)
    freeze(output/'admin/protocol.json',PROTOCOL_RECORD)
    source=campaign/'observations.unscored.jsonl'
    rows=[json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line] if source.exists() else []
    lookup={(row['context_id'],row['nfe']):row for row in rows}
    all_tasks={};ready=[];verified={}
    def audio(row,side,pack):
        source=Path(row[side+'_audio_path']).resolve()
        if not source.is_relative_to(campaign):raise ValueError('Audio escapes the authenticated campaign')
        pcm=row[side+'_audio_sha256'];rate=row[side+'_sample_rate']
        if source not in verified:
            samples,sr=sf.read(source,dtype='float32')
            if (samples.ndim!=1 or not len(samples) or not np.isfinite(samples).all() or sr!=rate
                    or hashlib.sha256(samples.tobytes()).hexdigest()!=pcm
                    or digest(source)!=row[side+'_file_sha256']):raise ValueError('Audio identity/validity mismatch')
            verified[source]=(pcm,len(samples)/sr,sr,row[side+'_file_sha256'])
        if (verified[source][0]!=pcm or verified[source][2]!=rate
                or verified[source][3]!=row[side+'_file_sha256']):
            raise ValueError('One audio path has inconsistent declared identities')
        dest=pack/'audio'/f'{pcm}.wav';dest.parent.mkdir(exist_ok=True)
        if not dest.exists():shutil.copyfile(source,dest)
        return dest.relative_to(pack).as_posix(),verified[source][1]
    for specification in plan['packs']:
        number=specification['pack_number'];pack_id=f"{plan['dataset_id']}-pack{number:02d}"
        assignments=[(context,budget,'primary') for context in specification['primary_context_ids'] for budget in plan['budgets']]
        assignments += [(item['context_id'],item['nfe'],'audit') for item in specification['audit_candidates']]
        if len(assignments)!=100:raise ValueError('A pack must have exactly100 review assignments')
        missing=[(c,b) for c,b,_ in assignments if (c,b) not in lookup]
        if missing:continue
        pack=output/f'pack-{number:02d}';receipt=output/'admin'/f'pack-{number:02d}.json'
        if receipt.exists():
            saved=read(receipt)
            if saved['template_sha256']!=digest(TEMPLATE):raise ValueError('Do not silently change an already-built review UI')
            ready.append(saved);all_tasks.update(saved['admin_tasks']);continue
        pack.mkdir(exist_ok=True)
        # Nine randomized passes: each primary context appears once per pass.
        # Repeat-audit assignments are mixed in, and never identified to listeners.
        rng=random.Random(int(sha([plan['plan_sha256'],pack_id])[:16],16))
        per_context={c:rng.sample(plan['budgets'],9) for c in specification['primary_context_ids']}
        ordered=[]
        for i in range(9):
            order=rng.sample(specification['primary_context_ids'],10)
            ordered.extend((c,per_context[c][i],'primary') for c in order)
        for c,b,role in assignments[90:]:ordered.insert(rng.randrange(len(ordered)+1),(c,b,role))
        ui_tasks=[];admin={}
        for ordinal,(context,budget,role) in enumerate(ordered):
            row=lookup[(context,budget)]
            if (row['quality_pass'] is not None or not row['matched_context']
                    or not row.get('reference_replay_verified')):raise ValueError('Only exact, unreviewed controlled candidates may enter this campaign')
            token=sha([plan['dataset_id'],row['comparison_id'],budget])
            task_id=sha([pack_id,ordinal,token])[:32]
            candidate,duration=audio(row,'candidate',pack);reference,ref_duration=audio(row,'reference',pack)
            item={'task_id':task_id,'candidate_token':token,'text':row['text'],'patch_index':row['patch_index'],
                'target_start_s':row['patch_index']*.16,'target_end_s':(row['patch_index']+1)*.16,
                'candidate_audio':candidate,'reference_audio':reference,'candidate_duration_s':duration,'reference_duration_s':ref_duration,
                'candidate_audio_sha256':row['candidate_audio_sha256'],'reference_audio_sha256':row['reference_audio_sha256'],
                'anchor_state_hash':row['anchor_state_hash'],'noise_hash':row['noise_hash']}
            if any(key in item for key in ('nfe','split','role')):raise ValueError('Blinded task exposes its condition')
            ui_tasks.append(item)
            admin[task_id]={'pack_id':pack_id,'candidate_token':token,'assignment_role':role,
                            'source_context_id':context,'nfe':budget,'observation':row}
        files={p.relative_to(pack).as_posix():digest(p) for p in sorted((pack/'audio').glob('*.wav'))}
        payload={'schema':'watai-team-review-pack-v2','dataset_id':plan['dataset_id'],'pack_id':pack_id,
            'pack_number':number,'tasks':ui_tasks,'protocol':PROTOCOL_RECORD,'audio_file_sha256':files}
        payload['pack_sha256']=sha(payload)
        write(pack/'PACK_MANIFEST.json',payload)
        document=TEMPLATE.read_text(encoding='utf-8').replace('__PACK_DATA__',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<','\\u003c'))
        (pack/'START_HERE.html').write_text(document,encoding='utf-8')
        (pack/'README.txt').write_text('Extract the entire ZIP. Open START_HERE.html. Enter your real reviewer ID, read and acknowledge the protocol, then review a manageable subset. Export CSV and JSON regularly. Return the files to Rababb. NFE values and split identities are intentionally hidden. Do not give paired packs to the same reviewer. No Python, GPU, account or payment is needed for offline listening. Unknown is allowed; do not guess.\n',encoding='utf-8')
        write(pack/'SHA256.json',{p.relative_to(pack).as_posix():digest(p) for p in sorted(pack.rglob('*')) if p.is_file() and p.name!='SHA256.json'})
        archive=output/f'pack-{number:02d}.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for file in sorted(pack.rglob('*')):
                if file.is_file():z.write(file,pack.name+'/'+file.relative_to(pack).as_posix())
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise ValueError('Corrupt review archive')
        result={'pack_id':pack_id,'pack_number':number,'tasks':100,'paired_pack':specification['audit_source_pack'],
                'pack_sha256':payload['pack_sha256'],'template_sha256':digest(TEMPLATE),
                'zip':str(archive),'zip_bytes':archive.stat().st_size,'zip_sha256':digest(archive),'admin_tasks':admin}
        write(receipt,result);ready.append(result);all_tasks.update(admin)
        print(f'Ready: pack-{number:02d},100 tasks,{archive.stat().st_size/1e6:.1f}MB',flush=True)
    write(output/'admin/task_index.json',{'dataset_id':plan['dataset_id'],'protocol':PROTOCOL_RECORD,
        'ready_packs':[{k:v for k,v in r.items() if k not in ('admin_tasks','zip')} for r in ready],
        'tasks':all_tasks})
    assignment_path=output/'ASSIGNMENTS.csv'
    assigned={}
    if assignment_path.exists():
        with assignment_path.open(newline='',encoding='utf-8-sig') as stream:
            assigned={r['pack']:r.get('reviewer_id','') for r in csv.DictReader(stream)}
    assignment_tmp=output/'ASSIGNMENTS.csv.tmp'
    with assignment_tmp.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['pack','reviewer_id','paired_pack_must_have_different_reviewer','tasks','ready'])
        for p in plan['packs']:
            name=f"pack-{p['pack_number']:02d}"
            writer.writerow([name,assigned.get(name,''),f"pack-{p['audit_source_pack']:02d}",100,any(r['pack_number']==p['pack_number'] for r in ready)])
    assignment_tmp.replace(assignment_path)
    overview={'dataset_id':plan['dataset_id'],'primary_observations_available':len(rows),
        'primary_observations_planned':plan['primary_observations'],'packs_ready':len(ready),'packs_planned':len(plan['packs']),
        'review_tasks_ready':100*len(ready),'new_human_labels':0,
        'packs':[{k:v for k,v in r.items() if k!='admin_tasks'} for r in ready]}
    write(output/'READY_STATUS.json',overview)
    return overview


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=package_ready(a.campaign,a.output)
    print(json.dumps({k:v for k,v in r.items() if k!='packs'},indent=2))

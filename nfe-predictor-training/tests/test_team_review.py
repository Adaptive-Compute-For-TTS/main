"""Synthetic contract fixtures only; none of these are listening labels or deliverables."""
import csv,json,hashlib
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from team_review.plan import create_plan,sha,write,freeze
from team_review.protocol import PROTOCOL_RECORD
from team_review.packs import package_ready
from team_review.merge import merge,validate_review
from training.pilot import dump_jsonl
from training.contracts import CANDIDATE_NFES,FEATURE_SCHEMA_VERSION


def test_plan_is_balanced_grouped_and_independently_audited():
    p=create_plan();assert p==create_plan()
    assert p['primary_observations']==1080 and p['review_assignments']==1200
    assert p['contexts_by_split']=={'train':72,'val':24,'test':24}
    assert p['contexts_by_position']=={'first':40,'middle':40,'last':40}
    assert len({x['prompt_family_id'] for x in p['prompts']})==60
    audited=[]
    for pack in p['packs']:
        assert pack['audit_source_pack']!=pack['pack_number']
        assert len(pack['primary_context_ids'])==10
        audited.extend(x['context_id'] for x in pack['audit_candidates'])
    assert len(audited)==len(set(audited))==120
    assert create_plan(2)['review_assignments']==600


def test_freeze_roundtrips_json_tuples_and_rejects_changes(tmp_path):
    path=tmp_path/'plan.json';freeze(path,{'roles':('first','last')});freeze(path,{'roles':('first','last')})
    with pytest.raises(ValueError):freeze(path,{'roles':('first','middle')})


@pytest.fixture(scope='module')
def campaign(tmp_path_factory):
    base=tmp_path_factory.mktemp('SYNTHETIC_TEAM_REVIEW_TEST_ONLY');root=base/'campaign';root.mkdir()
    p=create_plan();p['dataset_id']='unit-test-only-not-real-listening-data';p.pop('plan_sha256');p['plan_sha256']=sha(p)
    write(root/'campaign_plan.json',p)
    audio=root/'generation/fixture.wav';audio.parent.mkdir()
    samples=(np.sin(np.arange(23040)/100)*.03).astype('float32');sf.write(audio,samples,48000,subtype='FLOAT')
    pcm=hashlib.sha256(samples.tobytes()).hexdigest();filehash=hashlib.sha256(audio.read_bytes()).hexdigest()
    rows=[]
    for c in p['contexts']:
        idx={'first':0,'middle':1,'last':2}[c['role']];cid=sha(c['context_id'])
        for nfe in CANDIDATE_NFES:
            rows.append(dict(schema_version='patch-nfe-v2',comparison_id=cid,experiment_id=sha('unit-fixture'),
                prompt_id=c['id'],prompt_family_id=c['prompt_family_id'],speaker_id='unit-test-voice',text=c['text'],
                context_id=c['context_id'],patch_id=c['context_id'],dataset_id=p['dataset_id'],split=c['split'],
                patch_index=idx,nfe=nfe,seed=c['seed'],checkpoint_id=p['checkpoint_id'],conditioning_id='unit-conditioning',
                anchor_state_hash=sha(['unit-anchor',cid]),noise_hash=sha(['unit-noise',cid]),prepatch_llm_hidden_hash=sha(['unit-hidden',cid]),
                reference_audio_sha256=pcm,candidate_audio_sha256=pcm,reference_file_sha256=filehash,candidate_file_sha256=filehash,
                reference_audio_path=str(audio),candidate_audio_path=str(audio),reference_sample_rate=48000,candidate_sample_rate=48000,
                reference_replay_verified=True,matched_context=True,match_errors=[],quality_pass=None,label_protocol=None,
                solver='euler',feature_schema_version=FEATURE_SCHEMA_VERSION,record_status='measured',audio_valid=True,
                not_truncated=True,counterfactual_reviewed=None,quality_measurements={},generation_config={'precision':'float16','test_fixture':True}))
    dump_jsonl(root/'observations.unscored.jsonl',rows)
    packs=base/'packs';result=package_ready(root,packs)
    assert result['packs_ready']==12
    index=json.loads((packs/'admin/task_index.json').read_text(encoding='utf-8'))
    return root,packs,index,rows


def review(index,task_id,person='unit-test-reviewer',verdict='pass',reference='pass'):
    t=index['tasks'][task_id];r=t['observation'];pack=next(p for p in index['ready_packs'] if p['pack_id']==t['pack_id'])
    return dict(dataset_id=index['dataset_id'],pack_id=t['pack_id'],pack_sha256=pack['pack_sha256'],
        protocol_version=PROTOCOL_RECORD['version'],protocol_sha256=PROTOCOL_RECORD['sha256'],task_id=task_id,
        candidate_token=t['candidate_token'],**{k:r[k] for k in ('candidate_audio_sha256','reference_audio_sha256','anchor_state_hash','noise_hash')},
        reviewer_id=person,reviewed_at='2026-12-03T10:00:00Z',candidate_verdict=verdict,reference_verdict=reference,
        defects=[] if verdict=='pass' else ['click_noise_tremor'],notes='Synthetic test fixture; not a real listening judgment',
        protocol_acknowledged=True,listening_attested=True,listening_method='browser',candidate_playback_observed=True,
        reference_playback_observed=True,reference_reviewed_at='2026-12-03T09:59:00Z',revision=1)


def test_packs_have_100_tasks_and_do_not_expose_conditions(campaign):
    _,packs,index,_=campaign
    assert len(index['tasks'])==1200
    for n in range(1,13):
        data=json.loads((packs/f'pack-{n:02d}/PACK_MANIFEST.json').read_text(encoding='utf-8'))
        assert len(data['tasks'])==100
        assert all(not {'nfe','split','assignment_role'}&t.keys() for t in data['tasks'])
        assert '__PACK_DATA__' not in (packs/f'pack-{n:02d}/START_HERE.html').read_text(encoding='utf-8')


@pytest.mark.parametrize('field',['candidate_audio_sha256','reference_audio_sha256','noise_hash','pack_sha256','protocol_sha256','listening_attested'])
def test_returned_reviews_reject_identity_or_attestation_changes(campaign,field):
    _,_,index,_=campaign;r=review(index,next(iter(index['tasks'])))
    r[field]=False if field=='listening_attested' else 'wrong'
    with pytest.raises(ValueError):validate_review(r,index)


def test_csv_and_json_exports_of_one_revision_are_equivalent(campaign,tmp_path):
    root,packs,index,_=campaign;r=review(index,next(iter(index['tasks'])))
    j=tmp_path/'reviews.json';j.write_text(json.dumps({'reviews':[r]}))
    c=tmp_path/'reviews.csv'
    with c.open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(r));w.writeheader();w.writerow({k:json.dumps(v) if isinstance(v,(list,bool)) else v for k,v in r.items()})
    result=merge(root,packs,[j,c],tmp_path/'merged')
    assert result['known_labels']==1 and result['latest_task_reviewer_records']==1


def test_disagreement_stays_unknown_and_repeats_are_not_extra_targets(campaign,tmp_path):
    root,packs,index,rows=campaign;groups=defaultdict(list)
    for tid,t in index['tasks'].items():groups[t['candidate_token']].append(tid)
    pair=next(t for t in groups.values() if len(t)==2)
    records=[review(index,pair[0],'unit-A','pass'),review(index,pair[1],'unit-B','fail')]
    file=tmp_path/'reviews.json';file.write_text(json.dumps({'reviews':records}))
    report=merge(root,packs,[file],tmp_path/'merged')
    assert report['known_labels']==0 and report['canonical_observations']==1080
    assert report['independent_known_pairs']==1 and report['independent_known_agreement']==0
    assert report['adjudication_items']==1


def test_uncertain_reference_quarantines_comparative_labels(campaign,tmp_path):
    root,packs,index,_=campaign;r=review(index,next(iter(index['tasks'])),reference='unknown')
    file=tmp_path/'reviews.json';file.write_text(json.dumps({'reviews':[r]}))
    result=merge(root,packs,[file],tmp_path/'merged')
    assert result['known_labels']==0 and result['adjudication_items']==1


def test_training_export_learns_all_nine_heads_only_from_training_families(campaign,tmp_path):
    from team_review.train import train
    from features.patch_state import STATE_SCHEMA,summarize_hidden
    from training.state_predictor import StatePredictor
    root,packs,index,rows=campaign
    reviews=[];unknown_val=next(r['comparison_id'] for r in rows if r['split']=='val')
    for tid,t in index['tasks'].items():
        verdict='pass' if int(t['candidate_token'][:2],16)%2 else 'fail'
        if t['observation']['comparison_id']==unknown_val:verdict='unknown'
        number=next(p['pack_number'] for p in index['ready_packs'] if p['pack_id']==t['pack_id'])
        reviews.append(review(index,tid,'unit-A' if number%2 else 'unit-B',verdict))
    file=tmp_path/'SYNTHETIC_reviews.json';file.write_text(json.dumps({'reviews':reviews}))
    merged=tmp_path/'merge';merge(root,packs,[file],merged)
    capture=root/'capture';capture.mkdir(exist_ok=True);contexts={r['comparison_id']:r for r in rows}
    rng=np.random.default_rng(123);raw=rng.normal(size=(120,1536)).astype('float32');np.savez(capture/'unit_hidden.npz',hidden=raw)
    records=[]
    for i,r in enumerate(contexts.values()):
        state={k:r[k] for k in ('comparison_id','prompt_id','seed','patch_index','checkpoint_id','conditioning_id','anchor_state_hash','noise_hash','reference_audio_sha256')}
        state.update(state_feature_schema=STATE_SCHEMA,state_features=summarize_hidden(raw[i],None),llm_hidden_hash=r['prepatch_llm_hidden_hash'],exact_reference_replay=True,canonical_equivalence=True,raw_hidden_file='unit_hidden.npz',raw_hidden_row=i)
        records.append(state)
    dump_jsonl(capture/'state_features.jsonl',records)
    write(capture/'SHA256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in capture.iterdir() if p.name!='SHA256.json'})
    write(root/'progress.json',{'status':'complete'})
    output=tmp_path/'SYNTHETIC_MODEL_NOT_FOR_DEPLOYMENT'
    result=train(root,merged/'observations.train_val_only.jsonl',output,epochs=1,hidden_dims=(8,4),minimum=1)
    assert result['all_nine_heads_trained'] and not result['test_labels_used']
    assert result['validation']['contexts']==24 and result['validation']['observed']==23*9
    budget_report=json.loads((output/'validation_budget_report.json').read_text(encoding='utf-8'))
    assert budget_report['unknown_outcomes']==9 and budget_report['contexts']==24
    model=StatePredictor(output);example=json.loads((output/'example_input.json').read_text())
    scores=model.score(example['text'],example['patch_index'],example['state_features'],hidden=example['hidden'])['pass_probabilities']
    assert all(scores[str(b)] is not None for b in CANDIDATE_NFES)
    assert len(model.metadata['train_families'])==36
    assert model.metadata['heldout_families']
    assert model.metadata['synthetic_fixture'] is True
    import subprocess,sys
    code='import runpy,sys;sys.argv=["predict.py","--input","example_input.json","--experimental"];runpy.run_path("predict.py",run_name="__main__");assert "torch" not in sys.modules'
    isolated=subprocess.run([sys.executable,'-E','-c',code],cwd=output,capture_output=True,text=True,check=True)
    result=json.loads(isolated.stdout)
    assert all(result['pass_probabilities'][str(b)] is not None for b in CANDIDATE_NFES)


def test_packaging_refresh_preserves_actual_assignment_names(campaign):
    root,packs,_,_=campaign
    assignment=packs/'ASSIGNMENTS.csv'
    with assignment.open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
    rows[0]['reviewer_id']='unit-assignee'
    with assignment.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    package_ready(root,packs)
    with assignment.open(newline='',encoding='utf-8') as stream:
        assert next(csv.DictReader(stream))['reviewer_id']=='unit-assignee'


def test_nine_head_export_refuses_single_budget_reviews(campaign,tmp_path):
    from team_review.train import train
    root,packs,index,_=campaign
    tid=next(tid for tid,t in index['tasks'].items() if t['observation']['split']=='train')
    file=tmp_path/'SYNTHETIC_single_review.json';write(file,{'reviews':[review(index,tid)]})
    merged=tmp_path/'merged';merge(root,packs,[file],merged)
    write(root/'progress.json',{'status':'complete'})
    with pytest.raises(ValueError,match='actual known training labels per budget'):
        train(root,merged/'observations.train_val_only.jsonl',tmp_path/'must-not-export',minimum=1)
    assert not (tmp_path/'must-not-export').exists()


def test_watch_once_packages_without_github_or_training(campaign,tmp_path,monkeypatch):
    from team_review.watch import watch
    root,_,_,_=campaign
    monkeypatch.setattr('team_review.watch.audit',lambda *a,**k:{'passed':True,'collection_complete':True})
    write(root/'progress.json',{'status':'complete'})
    status=watch(root,tmp_path/'local-only',once=True)
    assert status['status']=='complete' and status['packs_ready']==12
    assert status['uploaded']=={} and status['new_human_labels']==0
    assert status['automatic_training'] is False


def test_adjudication_requires_current_protocol_and_listening(campaign,tmp_path):
    root,packs,index,_=campaign;tid=next(iter(index['tasks']));r=review(index,tid,'unit-A','fail')
    file=tmp_path/'review.json';write(file,{'reviews':[r]})
    d={'kind':'candidate','key':r['candidate_token'],'verdict':'pass','reviewer_id':'unit-adjudicator',
        'reviewed_at':'2026-12-03T11:00:00Z','notes':'Synthetic adjudication fixture only','listening_attested':True}
    decisions=tmp_path/'decisions.jsonl';dump_jsonl(decisions,[d])
    with pytest.raises(ValueError,match='exact current protocol'):
        merge(root,packs,[file],tmp_path/'rejected',decisions)
    d.update(protocol_version=PROTOCOL_RECORD['version'],protocol_sha256=PROTOCOL_RECORD['sha256'])
    dump_jsonl(decisions,[d]);result=merge(root,packs,[file],tmp_path/'valid',decisions)
    assert result['known_labels']==1


def test_independent_audit_checks_budget_grid_and_actual_target_noise(campaign,tmp_path):
    import shutil
    from team_review.audit import audit
    source,_,_,all_rows=campaign;root=tmp_path/'SYNTHETIC_AUDIT';root.mkdir()
    shutil.copyfile(source/'campaign_plan.json',root/'campaign_plan.json')
    rows=deepcopy([r for r in all_rows if r['context_id']==all_rows[0]['context_id']])
    r=rows[0];target=r['patch_index'];reference=root/'reference';reference.mkdir()
    shutil.copyfile(r['reference_audio_path'],reference/'audio.wav')
    patches=[{'anchor_state_hash':r['anchor_state_hash'],'noise_hash':r['noise_hash'],
              'llm_hidden_hash':r['prepatch_llm_hidden_hash'],'patch_output_hash':sha('unit-output')} for _ in range(3)]
    trace={'reference_nfe':32,'nfe_per_patch':[32]*3,'patches':patches,'audio_sha256':r['reference_audio_sha256']}
    write(reference/'trace.json',trace)
    write(reference/'cached_all32_replay.json',{'passed':True,'audio_sha256':trace['audio_sha256'],
        'source_trace_sha256':hashlib.sha256((reference/'trace.json').read_bytes()).hexdigest()})
    for row in rows:
        directory=root/f"nfe-{row['nfe']}";directory.mkdir()
        shutil.copyfile(row['candidate_audio_path'],directory/'audio.wav')
        candidate=deepcopy(trace);candidate['nfe_per_patch'][target]=row['nfe'];write(directory/'trace.json',candidate)
        row['candidate_audio_path']=str(directory/'audio.wav');row['reference_audio_path']=str(reference/'audio.wav')
    dump_jsonl(root/'observations.unscored.jsonl',rows);write(root/'canonical_equivalence.json',{'passed':True})
    report=audit(root)
    assert report['passed'] and report['contexts_complete']==1 and not report['collection_complete']
    assert set(report['counts_by_budget'])==set(CANDIDATE_NFES)
    # Restarted collectors may expose cached rows for an unfinished later
    # context. Active journal audits report this, while final audits stay strict.
    dump_jsonl(root/'observations.unscored.jsonl',rows[:-1])
    with pytest.raises(ValueError,match='all nine budgets'):audit(root)
    pending=audit(root,allow_incomplete=True)
    assert pending['contexts_complete']==0 and not pending['collection_complete']
    assert pending['pending_contexts'][0]['missing_budgets']==[rows[-1]['nfe']]
    dump_jsonl(root/'observations.unscored.jsonl',[*rows,rows[0]])
    with pytest.raises(ValueError,match='Duplicate budget'):audit(root,allow_incomplete=True)
    dump_jsonl(root/'observations.unscored.jsonl',rows)
    changed=root/'nfe-4/trace.json';candidate=json.loads(changed.read_text())
    candidate['patches'][target]['noise_hash']=sha('corrupted-noise');write(changed,candidate)
    with pytest.raises(ValueError,match='state/noise prefix differs'):audit(root)


def test_supervisor_probe_recognizes_another_process_lock(tmp_path):
    import subprocess,sys
    from team_review.run import locked
    lock=tmp_path/'worker.lock'
    code='from pathlib import Path; from team_review.collect import CampaignLock; import sys,time\nwith CampaignLock(Path(sys.argv[1])):\n print("locked",flush=True)\n time.sleep(30)'
    child=subprocess.Popen([sys.executable,'-c',code,str(lock)],stdout=subprocess.PIPE,text=True)
    try:
        assert child.stdout.readline().strip()=='locked'
        assert locked(lock) is True
    finally:
        child.terminate();child.wait(timeout=10);child.stdout.close()
    # Windows may finish releasing file locks shortly after process exit signals.
    import time
    deadline=time.monotonic()+3
    while locked(lock) and time.monotonic()<deadline:time.sleep(.02)
    assert locked(lock) is False


def test_supervisor_does_not_retry_integrity_failure_or_launch_another_teacher(tmp_path,monkeypatch):
    import sys
    from team_review.run import supervise
    root=tmp_path/'campaign';root.mkdir();output=tmp_path/'packs';output.mkdir()
    write(root/'progress.json',{'status':'failed','error':'ValueError: Completed artifact changed'})
    def forbidden(*a,**k):raise AssertionError('A validation failure must not spawn another process')
    monkeypatch.setattr('team_review.run.subprocess.Popen',forbidden)
    state=supervise(root,output,sys.executable)
    assert state['status']=='needs_attention' and state['collection_retries']==0


def test_supervisor_exits_only_after_both_workers_complete(tmp_path,monkeypatch):
    import sys
    from team_review.run import supervise
    root=tmp_path/'campaign';root.mkdir();output=tmp_path/'packs';output.mkdir()
    write(root/'progress.json',{'status':'complete'})
    write(output/'WATCH_STATUS.json',{'status':'complete'})
    def forbidden(*a,**k):raise AssertionError('Completed work should not start new workers')
    monkeypatch.setattr('team_review.run.subprocess.Popen',forbidden)
    assert supervise(root,output,sys.executable)['status']=='complete'


def test_publish_checks_remote_digest_without_overwriting_existing_asset(campaign,monkeypatch):
    from team_review.watch import publish
    _,packs,index,_=campaign
    receipt=json.loads((packs/'admin/pack-01.json').read_text())
    asset={'name':'pack-01.zip','size':receipt['zip_bytes'],'digest':'sha256:WRONG','browser_download_url':'https://unit-test.invalid/never-published'}
    calls=[]
    def fake_gh(*args):calls.append(args);return json.dumps({'assets':[asset]})
    monkeypatch.setattr('team_review.watch.gh',fake_gh)
    with pytest.raises(ValueError,match='Remote release asset'):publish('unit-test/never-real','test-tag',receipt)
    assert len(calls)==1 and calls[0][0]=='api'


def test_publish_verifies_uploaded_zip_crc_size_and_server_digest(campaign,monkeypatch):
    from team_review.watch import publish
    _,packs,_,_=campaign;receipt=json.loads((packs/'admin/pack-01.json').read_text())
    asset={'name':'pack-01.zip','size':receipt['zip_bytes'],'digest':'sha256:'+receipt['zip_sha256'],'browser_download_url':'https://unit-test.invalid/never-published'}
    calls=[]
    def fake_gh(*args):
        calls.append(args)
        return '' if args[0]=='release' else json.dumps({'assets':[] if len(calls)==1 else [asset]})
    monkeypatch.setattr('team_review.watch.gh',fake_gh)
    result=publish('unit-test/never-real','test-tag',receipt)
    assert result['sha256']==receipt['zip_sha256']
    assert [call[0] for call in calls]==['api','release','api']


def test_nine_budget_evaluation_exposes_unknowns_and_uses_common_paired_cases():
    from team_review.evaluate import evaluate
    p=np.full((2,9),.2);p[0,0]=.98;p[1,2]=.99
    y=np.ones((2,9));y[0,0]=0;m=np.ones((2,9));m[1,2]=0
    report=evaluate(p,y,m,families=['unit-family-A','unit-family-B'],comparison_ids=['unit-a','unit-b'])
    policy=report['threshold_sweep']['0.95']
    assert policy['selection_counts']['4']==1 and policy['selection_counts']['8']==1
    assert policy['known_selected_failures']==1 and policy['unknown_selected_outcomes']==1
    assert policy['fully_reviewed_paired_contexts']==1 and policy['paired_failure_rate']==1
    assert report['fixed_budget_baselines']['32']['fully_reviewed_paired_contexts']==1
    assert report['by_budget']['4']['missed_failures_at_threshold']==1
    assert not report['threshold_selected'] and not report['quality_certified']


def test_evaluation_does_not_infer_monotonicity_or_label_unknown_as_success():
    from team_review.evaluate import evaluate
    p=np.array([[.97,.3,.99,.2,.1,.2,.1,.1,.99]])
    y=np.array([[1,0,0,1,1,1,1,1,1]]);m=np.ones((1,9))
    report=evaluate(p,y,m,families=['unit-family'],comparison_ids=['unit-context'])
    assert report['threshold_sweep']['0.95']['selected_nfe_by_context']['unit-context']==4
    assert report['by_budget']['6']['failure_recall_at_threshold']==1
    assert report['by_budget']['8']['missed_failures_at_threshold']==1
    assert report['by_budget']['32']['failure_recall_at_threshold'] is None
    unknown=evaluate(p,y,np.zeros((1,9)),families=['unit-family'],comparison_ids=['unit-context'])
    assert unknown['unknown_outcomes']==9 and unknown['known_outcomes']==0
    assert unknown['threshold_sweep']['0.95']['paired_failure_rate'] is None


def test_packager_rejects_inconsistent_hashes_for_cached_shared_audio(campaign,tmp_path):
    import shutil
    source,_,index,old_rows=campaign;root=tmp_path/'SYNTHETIC_BAD_AUDIO';root.mkdir()
    shutil.copyfile(source/'campaign_plan.json',root/'campaign_plan.json')
    shutil.copyfile(old_rows[0]['candidate_audio_path'],root/'unit.wav')
    rows=deepcopy(old_rows)
    second_task=list(index['tasks'].values())[1]
    for row in rows:
        row['candidate_audio_path']=str(root/'unit.wav');row['reference_audio_path']=str(root/'unit.wav')
        if row['context_id']==second_task['source_context_id'] and row['nfe']==second_task['nfe']:
            row['candidate_audio_sha256']=sha('corrupted-shared-file-claim')
    dump_jsonl(root/'observations.unscored.jsonl',rows)
    with pytest.raises(ValueError,match='inconsistent declared identities'):package_ready(root,tmp_path/'must-reject')

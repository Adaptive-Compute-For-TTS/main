"""Mine likely failures and low-risk controls without inventing listening labels.

Automatic findings are a search aid. They are not patch-nfe-v2 targets, a trained
quality model, calibrated thresholds, or a representative held-out evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf


def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def finding(row, diagnostic):
    """Transparent exploratory flags; None never means a clean result."""
    reference, candidate = row.get('reference_quality') or {}, row.get('candidate_quality') or {}
    r_val, c_val = row.get('reference_validation') or {}, row.get('candidate_validation') or {}
    issues, reference_issues = [], []
    missing = []
    for side, quality, validation in [('reference', reference, r_val), ('candidate', candidate, c_val)]:
        dest = reference_issues if side == 'reference' else issues
        if validation.get('ok') is False:
            dest.append(side + '_signal_screen_failed')
        elif validation.get('ok') is not True:
            missing.append(side + '_signal_screen_missing')
        if validation.get('checks', {}).get('at_cap'):
            dest.append(side + '_generation_cap')
        for metric in ('wer', 'cer'):
            value = quality.get(metric)
            if type(value) not in (float, int) or not np.isfinite(value):
                missing.append(side + '_' + metric + '_missing')
            elif value > .1:
                dest.append(side + '_' + metric + '_above_0.1')
    metrics = diagnostic.get('diagnostics') or {}
    drop = metrics.get('reference_minus_candidate:tts_naturalness:mos_pred')
    spectral = metrics.get('aligned_log_mel_rmse_db')
    ending = metrics.get('aligned_ending_400ms_log_mel_rmse_db')
    if any(v is None or not np.isfinite(v) for v in (spectral, ending)):
        missing.append('spectral_evidence_missing')
    if drop is None or not np.isfinite(drop):
        missing.append('naturalness_score_missing')
    elif row['nfe'] != 32 and drop >= .5:
        issues.append('naturalness_drop_at_least_0.5')
    if row['nfe'] != 32 and spectral is not None and spectral >= 6:
        issues.append('aligned_spectral_difference_at_least_6db')
    if row['nfe'] != 32 and ending is not None and ending >= 6:
        issues.append('ending_spectral_difference_at_least_6db')
    matched = row.get('matched_context') is True and not row.get('match_errors')
    if not matched:
        missing.append('unmatched_counterfactual_context')
    if row.get('audio_integrity_verified') is not True:
        missing.append('unverified_audio_integrity')
    # A weak reference is not evidence that the changed NFE caused a failure.
    if reference_issues:
        status = 'reference_problem'
    elif not matched or row.get('audio_integrity_verified') is not True:
        status = 'insufficient_evidence'
    elif any(x in issues for x in ('candidate_signal_screen_failed','candidate_generation_cap')):
        # ASR is deliberately skipped for invalid audio; that missing transcript
        # must not hide the signal/cap issue from the listening queue.
        status = 'flagged_for_listening'
    elif missing:
        status = 'insufficient_evidence'
    elif issues:
        status = 'flagged_for_listening'
    else:
        status = 'no_issue_detected'
    def finite_nonnegative(value):
        return max(0., float(value)) if value is not None and np.isfinite(value) else 0.
    priority = 2*finite_nonnegative(drop) + finite_nonnegative(spectral)/10 + finite_nonnegative(ending)/10
    priority += sum('wer' in x or 'cer' in x or 'signal' in x for x in issues)
    return {'automatic_status': status, 'automatic_issues': issues, 'reference_issues': reference_issues,
            'missing_evidence': missing, 'search_priority': priority,
            'naturalness_drop': drop, 'aligned_spectral_difference_db': spectral,
            'ending_spectral_difference_db': ending,
            'human_quality_pass': row.get('quality_pass'),
            'human_review_status': row.get('review_status', 'unreviewed'),
            'new_listening_label_created': False}


def recovery_candidates(records):
    """Do not present known human Pass/Fail contradictions as useful recovery."""
    recoveries=[]
    for r in records:
        if (r['nfe'] != 4 or r['automatic_status'] != 'flagged_for_listening'
                or r['human_quality_pass'] is True):
            continue
        better=[x for x in records if x['comparison_id']==r['comparison_id'] and x['nfe'] in (8,16)
                and x['automatic_status']=='no_issue_detected' and x['human_quality_pass'] is not False]
        if better:
            recoveries.append({'comparison_id':r['comparison_id'],'prompt_id':r['prompt_id'],
                               'seed':r['seed'],'patch_index':r['patch_index'],'flagged_nfe':4,
                               'cleaner_screen_budgets':[x['nfe'] for x in better],
                               'search_priority':r['search_priority'],
                               'human_confirmed_recovery':r['human_quality_pass'] is False and any(x['human_quality_pass'] is True for x in better)})
    return sorted(recoveries,key=lambda r:r['search_priority'],reverse=True)


def reviewed_recoveries(records):
    """Actual low-budget Fail / higher-budget Pass, independent of proxy scores."""
    results=[]
    for low in records:
        if low['nfe']!=4 or low['human_quality_pass'] is not False:
            continue
        group=[r for r in records if r['comparison_id']==low['comparison_id']]
        passing=sorted(r['nfe'] for r in group if r['nfe']>4 and r['human_quality_pass'] is True)
        if passing:
            unresolved=sorted(r['nfe'] for r in group if 4<r['nfe']<passing[0] and r['human_quality_pass'] is None)
            results.append({**{k:low[k] for k in ('comparison_id','prompt_id','seed','patch_index')},
                            'reviewed_nfe4_failure':True,'observed_passing_higher_budgets':passing,
                            'lowest_observed_passing_budget':passing[0],
                            'unresolved_tested_lower_budgets':unresolved,
                            'all_tested_lower_budgets_reviewed_fail':not unresolved,
                            'scope':'Observed tested budgets only; no optimality claim for untested heads'})
    return results


def build(observations, diagnostics, audio_root, output):
    observations, diagnostics = Path(observations), Path(diagnostics)
    audio_root, output = Path(audio_root).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new failure-search output directory')
    source_hash = hashlib.sha256(observations.read_bytes()).hexdigest()
    rows = load(observations)
    if not rows:
        raise ValueError('No observations to inspect')
    diagnostic_rows = load(diagnostics)
    indexed = {(r['comparison_id'], r['nfe']): r for r in diagnostic_rows}
    if len(indexed) != len(diagnostic_rows) or len({(r['comparison_id'],r['nfe']) for r in rows}) != len(rows):
        raise ValueError('Duplicate observation identity')
    if set(indexed) != {(r['comparison_id'], r['nfe']) for r in rows}:
        raise ValueError('Diagnostic identities differ from observation identities')
    records = []
    for r in rows:
        d = indexed[(r['comparison_id'], r['nfe'])]
        if d.get('quality_pass') is not r.get('quality_pass'):
            raise ValueError('Human-label snapshot changed since scoring')
        records.append({**{k:r[k] for k in ('comparison_id','prompt_id','seed','patch_index','nfe')},
                        'text': r['text'], **finding(r,d)})
    # Prefer low-budget deterioration with a cleaner higher-budget counterpart.
    recoveries = recovery_candidates(records)
    strongest_four = sorted((r for r in records if r['nfe']==4 and r['human_quality_pass'] is None
                            and r['automatic_status']=='flagged_for_listening'),
                           key=lambda r:r['naturalness_drop'] if r['naturalness_drop'] is not None else 0., reverse=True)
    selected = list(dict.fromkeys(r['comparison_id'] for r in strongest_four[:2]))
    selected.extend(r['comparison_id'] for r in recoveries[:3])
    # Include flagged examples and low-risk controls for every budget; avoid
    # pretending reference32 self-comparison is evidence of good absolute audio.
    for budget in (4,8,16,32):
        group = [r for r in records if r['nfe']==budget]
        for statuses, count, descending in [({'flagged_for_listening'},2,True),
                                             ({'reference_problem'},1,True),
                                             ({'no_issue_detected'},1,False)]:
            choices = sorted((r for r in group if r['automatic_status'] in statuses),
                             key=lambda r:r['search_priority'], reverse=descending)
            selected.extend(r['comparison_id'] for r in choices[:count])
        if group and all(r['automatic_status']=='insufficient_evidence' for r in group):
            selected.append(max(group,key=lambda r:r['search_priority'])['comparison_id'])
    selected = list(dict.fromkeys(selected))
    original = {(r['comparison_id'],r['nfe']):r for r in rows}
    output.mkdir(parents=True)
    ui_rows = []
    copied = set()
    for cid in selected:
        for budget in (4,8,16,32):
            if (cid,budget) not in original:
                continue
            r = dict(original[(cid,budget)])
            for side in ('candidate','reference'):
                path = (audio_root/r[side+'_audio_path']).resolve()
                if not path.is_relative_to(audio_root):
                    raise ValueError('Audio escapes source package')
                samples, rate = sf.read(path,dtype='float32')
                if hashlib.sha256(samples.tobytes()).hexdigest()!=r[side+'_audio_sha256'] or rate != r[side+'_sample_rate']:
                    raise ValueError('Source waveform does not match recorded identity')
                name = 'audio/'+r[side+'_audio_sha256']+'.wav'
                if name not in copied:
                    destination = output/name
                    destination.parent.mkdir(exist_ok=True)
                    shutil.copyfile(path,destination)
                    copied.add(name)
                r[side+'_audio_path'] = name
            r['finding'] = next(x for x in records if (x['comparison_id'],x['nfe'])==(cid,budget))
            ui_rows.append(r)
    by_budget = {}
    for b in (4,8,16,32):
        group = [r for r in records if r['nfe']==b]
        by_budget[str(b)] = {'observations':len(group), 'automatic_status_counts':dict(Counter(r['automatic_status'] for r in group)),
                            'human_pass':sum(r['human_quality_pass'] is True for r in group),
                            'human_fail':sum(r['human_quality_pass'] is False for r in group),
                            'human_unknown':sum(r['human_quality_pass'] is None for r in group),
                            'known_passes_flagged':sum(r['human_quality_pass'] is True and r['automatic_status']=='flagged_for_listening' for r in group),
                            'known_failures_flagged':sum(r['human_quality_pass'] is False and r['automatic_status']=='flagged_for_listening' for r in group)}
    summary = {'schema':'nfe-failure-discovery-v1', 'source_sha256':source_hash,
               'diagnostics_sha256':hashlib.sha256(diagnostics.read_bytes()).hexdigest(),
               'by_budget':by_budget, 'possible_low_budget_recoveries':recoveries,
               'actual_reviewed_low_budget_recoveries':reviewed_recoveries(records),
               'actual_human_failure_cases':[r for r in records if r['human_quality_pass'] is False],
               'review_queue_contexts':len(selected),'review_queue_rows':len(ui_rows),
               'human_labels_created':0,'quality_team_protocol_approved':False,
               'purpose':'Exploratory case discovery; not representative evaluation or training labels',
               'automatic_thresholds':{'wer_absolute':.1,'cer_absolute':.1,'naturalness_drop':.5,'spectral_difference_db':6.,'ending_difference_db':6.},
               'thresholds_calibrated':False, 'human_listening_performed_by_agent':False}
    (output/'findings.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records),encoding='utf-8')
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    fields = ['comparison_id','nfe','prompt_id','patch_index','candidate_audio_path','reference_audio_path',
              'experiment_id','candidate_audio_sha256','reference_audio_sha256','anchor_state_hash','noise_hash',
              'listening_pass','notes','reviewer_id','reviewed_at','listening_attested']
    with (output/'listening_review_template.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r.get(k,'') if k not in ('listening_pass','notes','reviewer_id','reviewed_at','listening_attested') else '' for k in fields} for r in ui_rows)
    data=json.dumps({'rows':ui_rows,'fields':fields},ensure_ascii=False).replace('<','\\u003c')
    (output/'START_HERE.html').write_text(HTML.replace('__DATA__',data),encoding='utf-8')
    assert hashlib.sha256(observations.read_bytes()).hexdigest()==source_hash
    return summary


HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Focused NFE review</title>
<style>body{font:16px/1.5 system-ui;max-width:950px;margin:30px auto;padding:0 20px;color:#192d3c}section{border:1px solid #ccd7df;padding:20px;margin:20px 0}button,input,select,textarea{font:inherit;padding:8px;margin:5px}audio{display:block;width:100%}textarea{width:90%}pre{white-space:pre-wrap;overflow-wrap:anywhere}.notice{background:#fff1d4;padding:16px}</style>
<h1>Focused patch-level NFE review</h1><p class="notice">This queue was selected to find failures; it cannot estimate their population rate. Automatic flags are not listening labels. Compare pronunciation, weird sounds, endings, prosody and speaker continuity. NFE 32 is not guaranteed correct. Do not mark Pass simply because words are correct.</p>
<p>Only review as many as you want. Existing review files remain unchanged. Decisions here are saved separately.</p><label>Reviewer <input id="reviewer" placeholder="Your actual name"></label><button id="download">Download listening_reviews_focused.csv</button><p id="progress"></p><p id="message" role="status"></p>
<section><button id="previous">Previous</button><input id="number" type="number" min="1" value="1"><button id="next">Next</button><select id="budget"><option value="">All budgets</option><option>4</option><option>8</option><option>16</option><option>32</option></select><button id="pending">Next unreviewed</button><h2 id="title"></h2><p id="prompt"></p><p id="interval"></p><h3>Fixed 32 reference</h3><audio id="reference" controls preload="none"></audio><h3>Candidate</h3><audio id="candidate" controls preload="none"></audio><button id="nearReference">Reference near target</button><button id="nearCandidate">Candidate near target</button>
<p><label><input id="attest" type="checkbox">I actually listened to both recordings with context.</label></p><label>Notes<textarea id="notes"></textarea></label><button data-label="pass">Pass</button><button data-label="fail">Fail</button><button data-label="unknown">Unknown</button><button id="clear">Clear</button><p id="decision"></p>
<details><summary>Automatic evidence (inspect after listening to reduce bias)</summary><pre id="evidence"></pre><p>Differences may be harmless. No automatic verdict is a training label.</p></details></section>
<script>const DATA=__DATA__,rows=DATA.rows,fields=DATA.fields,$=id=>document.getElementById(id),key=r=>r.comparison_id+'|'+r.nfe;const storageKey='watai-focused-v1-'+rows[0].experiment_id;let saved={},index=0;try{saved=JSON.parse(localStorage.getItem(storageKey)||'{}')}catch(e){}function persist(){try{localStorage.setItem(storageKey,JSON.stringify(saved))}catch(e){$('message').textContent='Browser storage unavailable; download CSV before closing.'}}
function show(){const r=rows[index],s=saved[key(r)]||{};$('number').value=index+1;$('number').max=rows.length;$('title').textContent=r.prompt_id+' / seed '+r.seed+' / patch '+r.patch_index+' / NFE '+r.nfe;$('prompt').textContent=r.text;$('interval').textContent='Approximate changed patch: '+(r.patch_index*.16).toFixed(2)+'–'+((r.patch_index+1)*.16).toFixed(2)+' seconds; also listen to the full utterance.';$('reference').src=r.reference_audio_path;$('candidate').src=r.candidate_audio_path;$('notes').value=s.notes||'';$('attest').checked=s.listening_attested==='true';$('decision').textContent=s.listening_pass?'Saved: '+s.listening_pass:'Unreviewed';$('evidence').textContent=JSON.stringify({finding:r.finding,reference:r.reference_quality,candidate:r.candidate_quality},null,2);$('progress').textContent=Object.keys(saved).length+' / '+rows.length+' marked across '+(rows.length/4)+' comparison contexts';}
function move(step,pending=false){for(let n=1;n<=rows.length;n++){const i=(index+step*n+rows.length*2)%rows.length,r=rows[i];if((!$('budget').value||String(r.nfe)===$('budget').value)&&(!pending||!saved[key(r)])){index=i;show();return}}$('message').textContent='No matching pending item.'}
$('previous').onclick=()=>move(-1);$('next').onclick=()=>move(1);$('pending').onclick=()=>move(1,true);$('number').onchange=()=>{index=Math.max(0,Math.min(rows.length-1,Number($('number').value)-1));show()};for(const [button,audio]of [['nearReference','reference'],['nearCandidate','candidate']])$(button).onclick=()=>{const a=$(audio);a.currentTime=Math.max(0,rows[index].patch_index*.16-.5);a.play().catch(e=>$('message').textContent=e.message)};
document.querySelectorAll('[data-label]').forEach(b=>b.onclick=()=>{const label=b.dataset.label;if(!$('attest').checked||!$('reviewer').value.trim()){return $('message').textContent='Enter your name and attest listening first.'}if(label!=='pass'&&!$('notes').value.trim()){return $('message').textContent='Add a short reason for Fail or Unknown.'}saved[key(rows[index])]={listening_pass:label,notes:$('notes').value,reviewer_id:$('reviewer').value.trim(),reviewed_at:new Date().toISOString(),listening_attested:'true'};persist();$('message').textContent='Saved locally. Download CSV periodically.';show()});$('clear').onclick=()=>{delete saved[key(rows[index])];persist();show()};function escapeCSV(v){return '"'+String(v??'').replaceAll('"','""')+'"'}$('download').onclick=()=>{const lines=[fields.map(escapeCSV).join(',')];for(const r of rows){const s=saved[key(r)]||{};lines.push(fields.map(k=>escapeCSV(k in s?s[k]:['listening_pass','notes','reviewer_id','reviewed_at','listening_attested'].includes(k)?'':r[k])).join(','))}const u=URL.createObjectURL(new Blob([lines.join('\r\n')],{type:'text/csv;charset=utf-8'})),a=document.createElement('a');a.href=u;a.download='listening_reviews_focused.csv';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};show();</script></html>'''


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations',type=Path,required=True)
    parser.add_argument('--diagnostics',type=Path,required=True)
    parser.add_argument('--audio-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    print(json.dumps(build(args.observations,args.diagnostics,args.audio_root,args.output),indent=2))


if __name__=='__main__':
    main()

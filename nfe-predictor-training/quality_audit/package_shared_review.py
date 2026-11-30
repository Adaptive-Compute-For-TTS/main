"""Package all original pilot audio with current reviews for offline sharing."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

import soundfile as sf

PROJECT=Path(__file__).resolve().parents[1]
SNAPSHOTS=PROJECT/'datasets/patch_pilot_v1/review_updates'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_bytes((json.dumps(value,indent=2,allow_nan=False)+'\n').encode())


def build(original,discovery,output):
    original,discovery,output=map(lambda p:Path(p).resolve(),(original,discovery,output))
    if output.exists() or output.with_suffix('.zip').exists():raise ValueError('Use a new package destination')
    source=SNAPSHOTS/'2026-11-30_state_v1/observations.training_v2.jsonl'
    rows=[json.loads(l) for l in source.read_text(encoding='utf-8').splitlines() if l.strip()]
    output.mkdir(parents=True)
    shutil.copytree(original,output/'source_original')
    shutil.copytree(discovery,output/'source_seed44')
    for name in ('2026-11-30_csv10','2026-11-30_focused2','2026-11-30_state_v1'):
        shutil.copytree(SNAPSHOTS/name,output/'evidence'/name)
    shutil.copyfile(PROJECT/'docs/protocol_unification_proposal.md',output/'PROTOCOL_PROPOSAL.md')
    base={};verified={};ui=[]
    known_families={r['prompt_family_id'] for r in rows if r['quality_pass'] is not None}
    for row in rows:
        item=dict(row)
        for side in ('candidate','reference'):
            given=Path(row[side+'_audio_path'])
            path=given.resolve() if given.is_absolute() else (original/given).resolve()
            if path.is_relative_to(original):relative=Path('source_original')/path.relative_to(original)
            elif path.is_relative_to(discovery):relative=Path('source_seed44')/path.relative_to(discovery)
            else:raise ValueError('Audio escapes the two controlled source folders')
            destination=output/relative
            if relative not in verified:
                samples,rate=sf.read(destination,dtype='float32')
                verified[relative]=(hashlib.sha256(samples.tobytes()).hexdigest(),rate)
            if verified[relative]!=(row[side+'_audio_sha256'],row[side+'_sample_rate']):raise ValueError('Original audio identity changed')
            item[side+'_audio_path']=relative.as_posix()
        item['source_label_protocol']=(row.get('label_protocol') or ('rababb-human-listening-initial-test-v1'
            if row['experiment_id'].startswith('3068951b') else 'rababb-human-listening-focused-initial-v1'))
        review=row.get('manual_review')
        if review:
            base[row['comparison_id']+'|'+str(row['nfe'])]={
                'listening_pass':review['recorded_verdict'],'notes':review.get('notes',''),
                'reviewer_id':review['reviewer_id'],'reviewed_at':review['reviewed_at'],
                'listening_attested':str(review.get('listening_attested',False)).lower()}
        ui.append(item)
    # Start with unknown families and review their reference control first.
    ui.sort(key=lambda r:(r['prompt_family_id'] in known_families,r['prompt_id'],r['seed'],r['patch_index'],
                          {32:0,4:1,8:2,16:3}[r['nfe']]))
    document=(original/'START_HERE.html').read_text(encoding='utf-8')
    prefix,tail=document.split('const DATA=',1);_,suffix=tail.split(';\nconst rows=',1)
    fields=['comparison_id','nfe','prompt_id','patch_index','candidate_audio_path','reference_audio_path',
        'experiment_id','candidate_audio_sha256','reference_audio_sha256','anchor_state_hash','noise_hash',
        'source_label_protocol','listening_pass','notes','reviewer_id','reviewed_at','listening_attested']
    payload=json.dumps({'rows':ui,'fields':fields},allow_nan=False).replace('<','\\u003c')
    document=prefix+'const DATA='+payload+';\nconst rows='+suffix
    document=document.replace("storageKey='watai-review-'+rows[0].experiment_id", "storageKey='watai-shared-review-"+sha(source)[:20]+"'")
    initial='const BASE_REVIEWS='+json.dumps(base).replace('<','\\u003c')+';\nlet saved={...BASE_REVIEWS},index=0; try{saved={...BASE_REVIEWS,...JSON.parse(localStorage.getItem(storageKey)||\'{}\')}}catch(e){}'
    document=re.sub(r'let saved=\{\},index=0;.*?catch\(e\)\{\}',lambda _:initial,document,count=1)
    document=document.replace('saved=incoming;persist();','saved={...BASE_REVIEWS,...incoming};persist();')
    document=document.replace("el('attest').checked=s.listening_attested==='true'", "el('attest').checked=s.reviewer_id===el('reviewer').value.trim()&&s.listening_attested==='true'")
    document=document.replace('Original GPU audio; 288 observations. Review the reference and candidate, including the changed patch and surrounding context. No labels are prefilled.',
        'Original GPU audio from both pilot batches: 324 observations. The existing 73 explicit reviews are preloaded (70 known outcomes and three Unknowns). There are 251 unreviewed rows. Review a manageable subset; export CSV regularly. Both initial protocol IDs remain separate.')
    document=document.replace('max="288"','max="324"')
    document=document.replace("a.download='listening_reviews.csv'","a.download='listening_reviews_shared.csv'")
    document=document.replace('After review, use <code>export_reviewed.py</code> with the actual approved protocol record.',
        'Send the exported CSV back for identity-checked merging. Keep both source protocols until the proposed common rules are agreed; see <a href="PROTOCOL_PROPOSAL.md">the protocol proposal</a>.')
    document=document.replace('<li>Pronunciation and intelligibility at the changed patch and in the full utterance.</li>',
        '<li>Pronunciation and intelligibility at the changed patch and in the full utterance.</li><li>Natural intonation variation is acceptable. Unnatural or meaning-changing intonation fails. Automatic ASR/MOS screens are evidence to adjudicate; they do not constitute a new listening verdict.</li>')
    # Preserve raw labels for duplicate reference rows; skip redundant playback only.
    document=document.replace('<p id="progress"></p>','<label><input id="repeatControls" type="checkbox"> Include repeated reference controls in the pending queue</label><p id="progress"></p>')
    marker="const el=id=>document.getElementById(id), key=r=>r.comparison_id+'|'+r.nfe;"
    document=document.replace(marker,marker+"\nfunction pending(r){if(saved[key(r)])return false;if(r.nfe===32&&!el('repeatControls').checked&&rows.some(x=>x.nfe===32&&key(x)!==key(r)&&x.candidate_audio_sha256===r.candidate_audio_sha256&&saved[key(x)]))return false;return true}")
    document=document.replace('if(!saved[key(rows[i])])','if(pending(rows[i]))')
    document=document.replace(';show();\n</script>',";el('reviewer').onchange=()=>show();const firstPending=rows.findIndex(pending);if(firstPending>=0)index=firstPending;show();\n</script>")
    (output/'START_HERE.html').write_bytes(document.encode())
    (output/'README.md').write_bytes(('''# Shared WatAI audio-review folder

Extract the entire ZIP, then open the top-level START_HERE.html in a browser.
No Python, GPU, CUDA, Modal, account or payment method is needed for listening.
If a browser cannot play a float WAV, open its displayed file in an audio player.

Enter your real reviewer name. Use Next unreviewed, listen to both clips with
context, mark Pass/Fail/Unknown and download listening_reviews_shared.csv.
Return that CSV for identity-checked merging. Existing judgments retain their
actual reviewer and timestamp; a new attestation is required for a different
reviewer. The page restores CSV files after checking audio/context identity.

Every clip plays the whole utterance. Only the specified candidate patch changes
NFE; the other patches use 32. These are controlled patch interventions, not
full adaptive-policy quality labels. The approximately 160-ms target interval
needs surrounding audio. NFE 32 is not automatically acceptable.

The current data has 52 Pass, 18 Fail and 254 unknown outcomes. Three Unknowns
were explicit reviews, leaving 251 unreviewed rows. Rows reuse reference clips;
the pending queue skips repeated reviewed reference controls without filling
their labels. Review a useful subset, not every row. The protocol proposal
describes the reference/ASR disagreement and the decisions needed to unify.

source_original is the complete original audio-review folder, unchanged.
source_seed44 is the complete additional controlled collection. Use the top-level
page for current labels; the archived original page began with blank reviews.
evidence contains exact CSV-10, Focused-2 and combined initial snapshots.
Neither this package nor its page approves a unified/final quality protocol.

Mac status: Shivani reported all 194 shared-branch tests passed on her Mac.
That collaborator result is separate from this agent's Windows executions.
''').encode())
    (output/'review_index.json').write_bytes((json.dumps({'purpose':'Portable playback index, not an approved training export',
        'base_dataset_sha256':sha(source),'rows':ui},allow_nan=False)+'\n').encode())
    report={'base_dataset_sha256':sha(source),'observations':len(rows),'original_waveform_files':len(verified),
            'unique_pcm_hashes':len({v[0] for v in verified.values()}),'seeded_explicit_reviews':len(base),
            'known_pass':52,'known_fail':18,'unknown_outcomes':254,'unreviewed_rows':251,
            'human_labels_created':0,'protocol_unified':False,'reviewer_messages_sent':False}
    write(output/'verification.json',report)
    write(output/'SHA256.json',{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()})
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():z.write(p,output.name+'/'+p.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('ZIP integrity failure')
    result={**report,'archive':str(archive),'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size}
    write(output.with_name(output.name+'_verification.json'),result)
    print(json.dumps(result,indent=2));return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original','discovery','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();build(a.original,a.discovery,a.output)


if __name__=='__main__':main()

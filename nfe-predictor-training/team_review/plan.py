"""Frozen nine-budget campaign design; planning never creates quality labels."""
from __future__ import annotations
from collections import Counter
import hashlib,json,re
from pathlib import Path

from training.contracts import CANDIDATE_NFES

PROJECT=Path(__file__).resolve().parents[1]
PROTOCOL='watai-team-patch-listening-v2.0'
CATEGORIES=('plain','numbers','names_rare_words','acronyms_abbreviations','prosody','phonetic')
NEW={
 'plain':[
  'A small paper boat floated beneath the bridge.',
  'Please leave the blue folder beside my chair.',
  'The garden gate was open when we arrived.',
  'Someone left a warm scarf near the window.',
  'Her umbrella dried slowly by the kitchen door.',
  'We found the missing key inside the cupboard.',
  'The train paused briefly beside a quiet platform.',
  'A narrow path leads from the orchard to the lake.'],
 'numbers':[
  'Flight 307 departs at 6:45 tomorrow morning.',
  'The recipe needs 2.5 cups of flour.',
  'Room 218 is on the second floor.',
  'Call extension 504 after lunch.',
  'The parcel weighs 0.75 kilograms.',
  'Please enter code 9081 to continue.',
  'The balance is $18.06, including tax.',
  'By 2035, the population could reach 1.2 million.'],
 'names_rare_words':[
  'Maya described the telescope to her younger brother.',
  'Daniel explained how photosynthesis works.',
  'The orchestra rehearsed a complicated melody.',
  'Amira found a tiny ammonite beside the river.',
  'Eleanor studies the migration of butterflies.',
  'The technician adjusted the microscope carefully.',
  'Helsinki welcomed the visiting astronomers.',
  'The archaeologist discovered an unusual inscription.'],
 'acronyms_abbreviations':[
  'Please copy the PDF onto the USB drive.',
  'Our API returns JSON for every request.',
  'The MRI appointment is tomorrow afternoon.',
  'Check the CPU temperature before starting.',
  'Dr. Patel will meet the new interns.',
  'The Wi-Fi password is on the noticeboard.',
  'Send the URL to the QA team.',
  'The GPS signal disappeared near the tunnel.'],
 'prosody':[
  'Really? I thought you had already finished!',
  'No, I asked for the green one.',
  'If you insist, I will try again.',
  'That was close... much too close.',
  'Are we meeting outside, or near the stairs?',
  'Please be careful with that glass!',
  'You remembered my birthday? That means a lot.',
  'I wanted to help; I simply arrived too late.'],
 'phonetic':[
  'Three fresh trout splashed through the stream.',
  'Bright brass bells rang before breakfast.',
  'The crisp crust cracked beneath the knife.',
  'Soft shoes shuffled across the polished floor.',
  'A curious squirrel scrambled up the spruce.',
  'The trusted guide crossed the narrow bridge.',
  'Freshly washed sheets fluttered in the breeze.',
  'Strong spring storms swept across the coast.']}
RESERVE={
 'plain':['The lantern flickered beside an empty bench.','A visitor waited patiently in the hallway.','The dog carried its blanket to the porch.','She folded the letter and placed it in a drawer.','Our neighbors planted a cherry tree last summer.'],
 'numbers':['The discount is 12.5 percent today.','Platform 9 closes at 11:20 tonight.','We counted 46 chairs and 13 tables.','This medicine box contains 24 sealed packets.','The recording lasts 3 minutes and 8 seconds.'],
 'names_rare_words':['Lina presented her research on ocean currents.','The museum displayed a magnificent mosaic.','Noah repaired the broken barometer.','A biologist photographed the unusual caterpillar.','The geologist examined a translucent crystal.'],
 'acronyms_abbreviations':['The LED changed from red to green.','Please restart the SQL service this evening.','The FAQ includes a short HTML example.','Ms. Taylor checked the delivery schedule.','The USB-C connector fits the new laptop.'],
 'prosody':['Oh! I did not expect to see you here.','You called twice, and nobody answered?','I agree with the idea, but the timing is difficult.','Stop... listen to the sound outside.','Thank you; I could not have managed alone.'],
 'phonetic':['The silver scissors slipped from the shelf.','Careful climbers crossed a crumbling cliff.','Several cheerful children chased the shuttle.','The baker sprinkled crushed nuts over the bread.','Thin threads twisted tightly around the spool.']}


def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def write(path,value):
    from training.atomic_io import atomic_replace
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');atomic_replace(temp,path)


def freeze(path,value):
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=json.loads(json.dumps(value)):
            raise ValueError('Different frozen campaign: '+str(path))
    else:write(path,value)


def create_plan(stage=1):
    if stage not in (1,2):raise ValueError('Stage must be1 or2')
    old=json.loads((PROJECT/'configs/patch_pilot_prompts_v1.json').read_text(encoding='utf-8'))
    prompts=[]
    for ci,category in enumerate(CATEGORIES):
        base=[x for x in old if x['category']==category]
        specs=([(x['id'],x['text'],True) for x in base]+[(f'team2-{ci+1}-{i+1:02d}',text,False) for i,text in enumerate(NEW[category])]) if stage==1 else [(f'team2-reserve-{ci+1}-{i+1:02d}',text,False) for i,text in enumerate(RESERVE[category])]
        for index,(pid,text,reuse) in enumerate(specs):
            if stage==1:split='train' if index<6 else 'val' if index<8 else 'test'
            else:split='train' if index<3 else 'val' if index==3 else 'test'
            prompt=dict(id=pid,prompt_family_id=pid,text=text,category=category,split=split,
                seed=42 if reuse else 1001+int(sha(pid)[:6],16)%90000,reuse_original_audio=reuse)
            prompt['roles']=[('first','middle'),('middle','last'),('first','last')][len(prompts)%3]
            prompts.append(prompt)
    normalized=[' '.join(re.findall(r'\w+',p['text'].casefold())) for p in prompts]
    if len(set(normalized))!=len(prompts):raise ValueError('Duplicate normalized prompt families')
    # Round-robin categories within each split. Each pack has3 train families,
    # one validation family and one test family; each contributes two contexts.
    queues={}
    for split in ('train','val','test'):
        bycat=[[p for p in prompts if p['category']==category and p['split']==split] for category in CATEGORIES]
        if split=='test':bycat=bycat[3:]+bycat[:3]
        queues[split]=[p for i in range(max(map(len,bycat))) for group in bycat if i<len(group) for p in [group[i]]]
    contexts=[];packs=[];pack_count=12 if stage==1 else 6
    for pack_number in range(1,pack_count+1):
        selected=[]
        for split,count in [('train',3),('val',1),('test',1)]:
            for _ in range(count):
                prompt=queues[split].pop(0)
                for role in prompt['roles']:
                    context={**prompt,'role':role,'context_id':f"{prompt['id']}--{role}",'primary_pack':pack_number}
                    contexts.append(context);selected.append(context['context_id'])
        packs.append({'pack_number':pack_number,'primary_context_ids':selected,
                      'audit_source_pack':pack_number+1 if pack_number%2 else pack_number-1,
                      'primary_tasks':90,'independent_repeat_tasks':10,'tasks':100})
    for pack in packs:
        other=packs[pack['audit_source_pack']-1]['primary_context_ids']
        pack['audit_candidates']=[{'context_id':cid,'nfe':CANDIDATE_NFES[(i+10*(pack['pack_number']-1))%9]} for i,cid in enumerate(other)]
    plan={'schema':'watai-team-nine-nfe-plan-v2','dataset_id':f'watai-team-nine-nfe-stage{stage}-v2',
          'stage':stage,'protocol_version':PROTOCOL,'budgets':list(CANDIDATE_NFES),
          'reference_nfe':32,'conditioning':'unconditioned SOAR pilot voice; no reference audio',
          'checkpoint_id':'dots-studio/dots.tts-soar@2f9b3e18d70d670d4c701da2dc55ded5755815ce',
          'precision':'float16','guidance_scale':1.2,'speaker_scale':1.5,'max_generate_length':500,
          'prompts':prompts,'contexts':contexts,'packs':packs,
          'primary_observations':len(contexts)*9,'review_assignments':pack_count*100,
          'independent_repeat_assignments':len(contexts),
          'families_by_split':dict(Counter(p['split'] for p in prompts)),
          'contexts_by_split':dict(Counter(c['split'] for c in contexts)),
          'contexts_by_position':dict(Counter(c['role'] for c in contexts)),
          'protocol_status':'Operational proposal authorized for collection; no team consensus or final quality approval fabricated',
          'new_quality_labels':0,'expansion_automatic':False}
    plan['plan_sha256']=sha(plan)
    return plan


def save_plan(directory,stage=1):
    directory=Path(directory);plan=create_plan(stage);directory.mkdir(parents=True,exist_ok=True)
    freeze(directory/'campaign_plan.json',plan)
    return plan


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',type=int,default=1)
    a=p.parse_args();r=save_plan(a.output,a.stage)
    print(json.dumps({k:r[k] for k in ('dataset_id','primary_observations','review_assignments','families_by_split','contexts_by_split','contexts_by_position')},indent=2))

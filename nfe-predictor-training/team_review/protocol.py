"""Human-readable operational protocol. Creation does not assert team approval."""
from team_review.plan import PROTOCOL,sha

PROTOCOL_RECORD={
 'version':PROTOCOL,'status':'New campaign operational protocol; joint/final approval not recorded',
 'target':'Per-target-patch acceptable speech under a matched fixed32 prefix and fixed32 remaining patches.',
 'instructions':[
  'Use a quiet environment, comfortable fixed listening volume and preferably headphones. Work in short sessions and take breaks.',
  'Read the prompt. Listen to the reference and candidate with the highlighted target and surrounding speech; replay the complete utterance when needed.',
  'Candidate NFE, train/validation/test split and repeat-audit role are hidden. Do not infer a verdict from compute or an automatic score.',
  'Pass: acceptable pronunciation/content, natural intonation, stable voice and no objectionable artifacts attributable to the intervention.',
  'Fail: wrong/missing/repeated content, unnatural or meaning-changing intonation, unintended voice changes, clicks, tremor, harsh/weird sounds or unintended truncation. Select the observed defect and add a short note.',
  'Natural intonation variation is acceptable. A visible waveform or pitch difference alone is not a Fail.',
  'Unknown: uncertainty, unfamiliar legitimate pronunciation, an unreliable reference or a technical playback problem. Explain why; do not guess.',
  'Rate reference acceptability separately. High-budget32 is not automatically acceptable. A bad/unknown reference keeps comparison eligibility unresolved without erasing the recorded candidate opinion.',
  'The candidate player contains a whole utterance, but the label belongs to one controlled target-patch intervention. Do not assign it to every patch.',
  'Some clips may sound identical. Review them normally. Save/export regularly; you may pause a pack and return later.',
  'Enter your real reviewer ID, acknowledge this protocol and attest actual listening. Do not submit automated or invented listening labels.',
  'Return the CSV/JSON. Independent-review disagreements remain Unknown until an actual adjudicator resolves them. Old protocol labels are not silently merged.'
 ],
 'defects':['pronunciation_content','missing_repeated_words','unnatural_intonation','speaker_continuity','click_noise_tremor','ending_truncation','playback_problem','reference_uncertain','other'],
 'outcomes':['pass','fail','unknown'],'automatic_labels_allowed':False,
 'full_policy_claim':'These labels do not certify new mixed-budget adaptive rollouts.'}
PROTOCOL_RECORD['sha256']=sha(PROTOCOL_RECORD)

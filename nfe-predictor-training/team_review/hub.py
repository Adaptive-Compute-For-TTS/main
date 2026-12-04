"""A local, read-only launch page for the campaign manager."""
from html import escape
from pathlib import Path


def write_hub(output,overview,updated,release=None,collection=None):
    output=Path(output);ready={p['pack_number']:p for p in overview['packs']};cards=[]
    for n in range(1,overview['packs_planned']+1):
        p=ready.get(n)
        if p:
            body=(f'<p>100 tasks · {p["zip_bytes"]/1e6:.1f} MB</p>'
                f'<a href="pack-{n:02d}/START_HERE.html">Open review</a> '
                f'<a href="pack-{n:02d}.zip" download>Download ZIP</a>'
                f'<p class="small">ZIP SHA-256: {escape(p["zip_sha256"])}</p>')
        else:body='<p>Still generating. This pack will appear after all its audio is verified.</p>'
        cards.append(f'<section><h2>Pack {n:02d}</h2>{body}</section>')
    remote=f'<a href="{escape(release,quote=True)}">Private team downloads</a>' if release else ''
    collection=collection or {}
    state=escape(collection.get('status','unknown'))
    if state=='failed':
        banner=f'<p role="status"><strong>Collection stopped.</strong> {escape(collection.get("error",""))} Completed packs remain available. Check the recovery status before assuming more packs are generating.</p>'
    else:
        banner=f'<p role="status">Collection status: {state}.</p>'
    count=overview['primary_observations_available'];total=overview['primary_observations_planned']
    document=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><meta http-equiv="refresh" content="60"><title>WatAI team review packs</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;background:#eff5f7;color:#183444;margin:0}}main{{max-width:1080px;margin:auto;padding:35px 22px}}h1,h2{{line-height:1.25}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:16px}}section,.intro{{padding:20px;background:white;border:1px solid #cbdae3;border-radius:10px;margin:14px 0}}a{{display:inline-block;color:#076e7b;margin:6px 15px 6px 0;font-weight:650}}progress{{width:100%;height:20px}}.small{{font-size:12px;overflow-wrap:anywhere;color:#526a79}}</style>
<main><h1>WatAI team listening packs</h1><div class="intro"><strong>{overview['packs_ready']} of {overview['packs_planned']} packs ready · {count} of {total} comparisons verified</strong><progress value="{count}" max="{total}"></progress>{banner}
<p>Each pack has 100 blinded listening tasks. Share the ZIP, extract the whole folder, then open its START_HERE.html. No installation is needed. Return exported CSV and JSON privately to Rababb; partial packs are useful.</p>
<p>Use Pass / Fail / Unknown. Natural intonation variation is acceptable. Unnatural intonation, weird sounds, missing words and other audible defects should be recorded. Listen with target context and check reference quality too.</p>
<p>Manager: use ASSIGNMENTS.csv. Paired packs 01/02, 03/04, 05/06, 07/08, 09/10 and 11/12 need different reviewers. Keep the admin folder private. Ready audio has no automatic quality labels.</p>{remote}
<p class="small">Updated {escape(updated)}. This launch page refreshes once per minute; review pages do not refresh automatically. Planned collection covers all nine budgets. New model training needs actual returned reviews.</p></div><div class="grid">{''.join(cards)}</div></main></html>'''
    pending=output/'START_HERE.html.tmp';pending.write_text(document,encoding='utf-8');pending.replace(output/'START_HERE.html')

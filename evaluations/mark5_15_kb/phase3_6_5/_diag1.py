"""3.6.5-B diagnostic: pin the QN1/QN4 tokenizer-miss + QN5 tie mechanism
against the ACTUAL 69-note P universe and the production tokenizer constants.
Read-only. Writes nothing."""
import json, re, sys, io
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, r'D:\Ryukai')
from src.study_assistant import NoteStore, RETRIEVAL_TOP_K, RETRIEVAL_THRESHOLD

NOTES = Path.home() / '.ryukai' / 'notes'
acc = json.loads(Path(r'D:\Ryukai\evaluations\mark5_15_kb\phase3_6_4\CORPUS_ACCOUNTING.json').read_text(encoding='utf-8'))
P = set(acc['lane_ids']['P'])
dump = json.loads(Path(r'D:\Ryukai\evaluations\mark5_15_kb\phase3_6_4\_personal_notes_dump.json').read_bytes().decode('utf-8'))
print('dump keys:', list(dump[0].keys()))
# dump has id/title/tags/created/excerpt — excerpt is the content snippet.
allp_text = [x['title'] + ' ' + x.get('excerpt', '') + ' ' + ' '.join(x.get('tags', [])) for x in dump]
def toks(t):
    ts = re.findall(r'\w+', t.lower())
    return [w for w in ts if w not in NoteStore.STOPWORDS and len(w) > 1]

GEN = NoteStore.GENERIC
def informative(query):
    return [t for t in toks(query) if t not in GEN]

print('\n=== informative terms (query minus GENERIC) + P-lane df ===')
for label, q in [
    ('QN1', 'What did I write in my notes about iterating in JavaScript?'),
    ('QN4', 'What is in my web security note about cross-site scripting?'),
    ('QN5', 'What loop syntax did I note down for Python?'),
]:
    inf = informative(q)
    dfts = {t: sum(1 for a in allp_text if t in toks(a)) for t in inf}
    print(f'{label}: informative={inf}')
    for t, df in dfts.items():
        print(f'    df_P({t!r}) = {df}')

print('\n=== target notes: exact fields + tokens ===')
for d in dump:
    for rep in ('2b7b29d2', 'f7910c9c', '4705afc0', 'e7010fd1'):
        if d['id'].startswith(rep):
            txt = d['title'] + ' ' + d.get('excerpt', '') + ' ' + ' '.join(d.get('tags', []))
            print(f"{rep}: title={d['title']!r} tags={d.get('tags')} tokens={toks(txt)}")
            break

print('\n=== T1 alias terms P-lane df ===')
for t in ('js', 'xss', 'loops', 'loop', 'iteration', 'cross', 'site', 'scripting', 'script', 'alert', 'web', 'security'):
    print(f'    df_P({t!r}) = {sum(1 for a in allp_text if t in toks(a))}')

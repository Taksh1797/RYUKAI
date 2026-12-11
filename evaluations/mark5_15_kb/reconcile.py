"""Phase 1 reconciliation: disk PDFs vs docstore."""
import json, os, glob, sys
sys.stdout.reconfigure(encoding='utf-8')

doc_dir = os.path.expanduser('~/.ryukai/docstore/docs')
stored = {}
for f in os.listdir(doc_dir):
    with open(os.path.join(doc_dir, f), 'r', encoding='utf-8') as fp:
        d = json.load(fp)
    stored[d['filename']] = d

pdf_dir = 'data/import/CT601-N/ARTIFICIAL INTELLIGENCE'
disk = sorted(os.path.basename(p) for p in glob.glob(os.path.join(pdf_dir, '*.pdf')))

print('=== On disk but NOT in docstore (not ingested) ===')
for n in disk:
    if n not in stored:
        print(f'  {n}')
print()
print('=== In docstore but NOT on disk ===')
for n in sorted(stored):
    if n not in disk:
        print(f'  {n}')
print()
print(f'Disk PDFs: {len(disk)}, Docstore docs: {len(stored)}')
"""Assess extraction quality of docstore documents."""
import json, os, sys
sys.stdout.reconfigure(encoding='utf-8')

doc_dir = os.path.expanduser('~/.ryukai/docstore/docs')
files = sorted(os.listdir(doc_dir))

print('=== Extraction Quality Assessment ===')
total_chars = 0
total_pages = 0

for f in files:
    with open(os.path.join(doc_dir, f), 'r', encoding='utf-8') as fp:
        d = json.load(fp)
    pages = d.get('pages', [])
    text_len = sum(len(p) for p in pages if isinstance(p, str))
    avg_per_page = text_len // max(1, len(pages))
    total_chars += text_len
    total_pages += len(pages)
    status = 'LOW' if avg_per_page < 300 else 'OK' if avg_per_page < 800 else 'HIGH'
    print(f'{d["doc_id"]}: {d["filename"]} ({len(pages)}p) - total: {text_len}, avg/page: {avg_per_page} [{status}]')

print(f'\nTotal: {total_chars} chars across {total_pages} pages = {total_chars//max(1,total_pages)} avg/page')
print(f'Total docs: {len(files)}')
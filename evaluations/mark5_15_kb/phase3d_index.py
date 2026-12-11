import json
from pathlib import Path

# Load docstore manifest
manifest_path = Path.home() / '.ryukai' / 'docstore' / 'manifest.json'
with open(manifest_path, 'r', encoding='utf-8') as f:
    manifest = json.load(f)

# Count entries with retrieval content
manifest_entries = list(manifest.values())
print(f'Docstore manifest entries: {len(manifest_entries)}')

# Sample first entry structure
if manifest_entries:
    sample = manifest_entries[0]
    print(f'Sample entry keys: {list(sample.keys()) if isinstance(sample, dict) else type(sample).__name__}')

# Count how many have pages with text
docs_with_text = 0
docs_image_only = 0
docs_dir = Path.home() / '.ryukai' / 'docstore' / 'docs'
for doc_file in docs_dir.glob('doc-*.json'):
    with open(doc_file, 'r', encoding='utf-8') as f:
        doc = json.load(f)
    pages = doc.get('pages', [])
    has_text = any(len(page) > 10 for page in pages if page)
    if has_text:
        docs_with_text += 1
    else:
        docs_image_only += 1

print(f'\nDocs with extractable text: {docs_with_text}')
print(f'Docs image-only (no text): {docs_image_only}')

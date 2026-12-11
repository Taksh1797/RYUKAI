import json

with open('evaluations/mark5_15_kb/source_inventory.json', 'r', encoding='utf-8') as f:
    inventory = json.load(f)

# Count by extraction status
status_counts = {}
for s in inventory:
    status = s['extraction_status']
    status_counts[status] = status_counts.get(status, 0) + 1

print('Extraction status breakdown:')
for status, count in sorted(status_counts.items()):
    print(f'  {status}: {count}')

# Count newly ingested vs pre-existing
new_sources = [s for s in inventory if 'Phase 3' in s.get('notes', '')]
print(f'\nNewly ingested (Phase 3): {len(new_sources)}')
for s in new_sources:
    sid = s['source_id']
    fname = s['filename']
    estatus = s['extraction_status']
    tier = s.get('extraction_quality_tier', 'unknown')
    print(f'  {sid}: {fname} - {estatus} ({tier})')

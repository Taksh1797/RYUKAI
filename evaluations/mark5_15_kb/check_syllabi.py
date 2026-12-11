"""Full text of both AI syllabi for comparison."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pypdf import PdfReader

for name in ['CE602 - Artificial Intelligence.pdf', 'CT601-N Artificial Intelligence.pdf']:
    path = f'data/import/CT601-N/ARTIFICIAL INTELLIGENCE/{name}'
    print(f'========== {name} ==========')
    r = PdfReader(path)
    for i, page in enumerate(r.pages):
        t = page.extract_text() or ''
        print(f'--- Page {i+1} ---')
        print(t)
    print()
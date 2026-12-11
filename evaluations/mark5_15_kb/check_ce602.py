"""Check CE602 PDF - possible other-subject syllabus."""
import sys, os
sys.stdout.reconfigure(encoding='utf-8')
from pypdf import PdfReader

pdf_path = 'data/import/CT601-N/ARTIFICIAL INTELLIGENCE/CE602 - Artificial Intelligence.pdf'
print(f'File: {os.path.basename(pdf_path)}')
print(f'Size: {os.path.getsize(pdf_path)} bytes')
r = PdfReader(pdf_path)
print(f'Pages: {len(r.pages)}')
for i, page in enumerate(r.pages):
    t = (page.extract_text() or '')[:500]
    print(f'--- Page {i+1} ---')
    print(t)
    print()
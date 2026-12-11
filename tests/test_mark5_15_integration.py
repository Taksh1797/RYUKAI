"""Phase 3.6.1 focused integration tests — read-only checks on the live docstore."""
import json, os, hashlib
import pytest

INV = 'D:/ryukai/evaluations/mark5_15_kb/source_inventory.json'
MANIFEST = os.path.expanduser('~/.ryukai/docstore/manifest.json')
DOCS = os.path.expanduser('~/.ryukai/docstore/docs')
OCR = 'D:/ryukai/data/processed/ocr/_batch353'
EXPECTED = {'SRC-CT601-046':13,'SRC-CT601-047':1,'SRC-CT601-052':2,'SRC-CT601-057':123}
SRC_TO_DOC = {'SRC-CT601-046':'doc-9de2dba4242da78e','SRC-CT601-047':'doc-fd9bdd1401a77d94',
              'SRC-CT601-052':'doc-a1ad598f66c898d0','SRC-CT601-057':'doc-e141686cdf4e9fe7'}

inv = {r['source_id']: r for r in json.load(open(INV, encoding='utf-8'))}
manifest = json.load(open(MANIFEST, encoding='utf-8'))

@pytest.mark.parametrize('src,n', sorted(EXPECTED.items()))
def test_page_count(src, n):
    d = json.load(open(os.path.join(DOCS, SRC_TO_DOC[src]+'.json'), encoding='utf-8'))
    assert len(d['pages']) == n == inv[src]['page_count']

def test_total_139():
    total = sum(len(json.load(open(os.path.join(DOCS, SRC_TO_DOC[s]+'.json'), encoding='utf-8'))['pages']) for s in EXPECTED)
    assert total == 139

@pytest.mark.parametrize('src', sorted(EXPECTED))
def test_no_empty_pages(src):
    d = json.load(open(os.path.join(DOCS, SRC_TO_DOC[src]+'.json'), encoding='utf-8'))
    assert all(p.strip() for p in d['pages'])

@pytest.mark.parametrize('src', sorted(EXPECTED))
def test_chars_match_ocr_artifacts(src):
    d = json.load(open(os.path.join(DOCS, SRC_TO_DOC[src]+'.json'), encoding='utf-8'))
    ddir = os.path.join(OCR, src)
    files = sorted(f for f in os.listdir(ddir) if f.endswith('.txt') and not f.startswith('UNSUITABLE'))
    disk = sum(len(open(os.path.join(ddir,f), encoding='utf-8').read()) for f in files)
    assert sum(len(p) for p in d['pages']) == disk

@pytest.mark.parametrize('src', sorted(EXPECTED))
def test_provenance_position_mapping(src):
    # page list position N (0-based) must equal OCR page file p(N+1) 1-based
    d = json.load(open(os.path.join(DOCS, SRC_TO_DOC[src]+'.json'), encoding='utf-8'))
    ddir = os.path.join(OCR, src)
    files = sorted(f for f in os.listdir(ddir) if f.endswith('.txt') and not f.startswith('UNSUITABLE'))
    for i, f in enumerate(files):
        assert d['pages'][i] == open(os.path.join(ddir,f), encoding='utf-8').read()

@pytest.mark.parametrize('src', sorted(EXPECTED))
def test_metadata_unchanged(src):
    d = json.load(open(os.path.join(DOCS, SRC_TO_DOC[src]+'.json'), encoding='utf-8'))
    rec = inv[src]
    assert d['sha256'] == rec['sha256']
    assert d['filename'] == rec['filename']
    assert d['doc_id'] == SRC_TO_DOC[src]

@pytest.mark.parametrize('src', sorted(EXPECTED))
def test_source_id_once(src):
    assert sum(1 for v in manifest.values() if v['doc_id']==SRC_TO_DOC[src]) == 1
    assert sum(1 for r in json.load(open(INV,encoding='utf-8')) if r.get('source_id')==src) == 1

def test_citation_survives():
    kb = open('D:/ryukai/knowledge_base/universities/ksv/sem6/CT601-N/A_syllabus/CT601-U1.md', encoding='utf-8').read()
    assert 'SRC-CT601-057' in kb

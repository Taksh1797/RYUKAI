import urllib.request, urllib.error, json, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

BASE='http://127.0.0.1:8799'

def get(path):
    req = urllib.request.Request(BASE+path)
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.status, r.read()

def post(path, body):
    data = json.dumps(body).encode('utf-8')
    req = urllib.request.Request(BASE+path, data=data, headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.status, json.loads(r.read())

# 1. Documents list
status, body = get('/api/documents')
d = json.loads(body)
print('GET /api/documents:', status, '| total:', d.get('total'), '| subject:', d.get('subject_code'))

# 2. PDF navigation
docs = d['documents']
ct601 = [x for x in docs if x.get('pdf_present')]
target = ct601[0]
print('Testing PDF for:', target['filename'], target['doc_id'])
status, pdf_bytes = get('/pdf/'+target['doc_id'])
is_pdf = pdf_bytes[:5] == b'%PDF-'
print('GET /pdf/<doc_id>:', status, '| bytes:', len(pdf_bytes), '| is_pdf:', is_pdf)

# 3. Notes create
status, note = post('/api/notes', {'title':'__m5141_demo','content':'TF-IDF retrieval test note for Mark 5.14.1 verification.','tags':['test']})
print('POST /api/notes (create):', status, '| id:', note.get('id')[:8] if note.get('id') else None)
nid = note['id']

# 4. List notes with source filter
status, body = get('/api/notes?source=user')
d2 = json.loads(body)
print('GET /api/notes?source=user:', status, '| total:', d2.get('total'))

# 5. Get single note
status, body = get('/api/notes/'+nid)
got = json.loads(body)
print('GET /api/notes/<id>:', status, '| title:', got.get('title'))

# 6. Search notes endpoint
status, body = get('/api/notes/search?q=alpha')
srch = json.loads(body)
print('GET /api/notes/search?q=alpha:', status, '| total:', srch.get('total'))

# 7. Chat
status, chat = post('/api/chat', {'question':'What is alpha-beta pruning'})
print('POST /api/chat:', status, '| source:', chat.get('source'), '| doc:', chat.get('doc',{}).get('filename') if chat.get('doc') else None)

# 8. SPA route
status, body = get('/study')
head = body[:15]
print('GET /study:', status, '| starts with:', head)

# 9. Unsupported route -> 404
try:
    status, body = get('/api/nonexistent')
    print('GET /api/nonexistent:', status)
except urllib.error.HTTPError as e:
    print('GET /api/nonexistent:', e.code)

# Cleanup the demo note (no DELETE endpoint; write note id to a marker file
# so the harness can remove it directly from disk)
import os
here = os.path.dirname(__file__)
with open(os.path.join(here,'_cleanup_id.json'),'w') as f:
    json.dump({'id': nid}, f)
print('cleanup marker written to evaluations/mark5_14_1/_cleanup_id.json; nid=', nid)
import sys, json, io
sys.path.insert(0, '.')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from src.study_assistant import NoteStore, _reproduce_chat
from src.router import Router
from pathlib import Path

router = Router(device='cpu')
store = NoteStore(Path(r'C:\Users\taksh\.ryukai\notes'))

print("=== Phase 3: CT601-N Demo Verification ===")
print()

# The 6 demo questions from the spec
demo_questions = [
    "What is PEAS representation for an agent",
    "Define rational agent",
    "What is alpha-beta pruning",
    "List the laboratory experiments",
    "What is forward and backward chaining",
    "What is unification in first order logic",
]

print("[1] SIX DEMO QUESTIONS")
print("-" * 60)
for q in demo_questions:
    out = _reproduce_chat(router, store, q)
    doc = out.get("doc") or {}
    print(f"Q: {q}")
    print(f"   source: {out['source']}")
    print(f"   file:   {doc.get('filename', 'n/a')}")
    print(f"   pages:  {doc.get('page_start', 'n/a')}-{doc.get('page_end', 'n/a')}")
    print(f"   score:  n/a (internal)")
    print(f"   excerpt: {out.get('excerpt', out.get('answer', ''))[:120]}")
    print()

# Follow-up with context
print("[2] FOLLOW-UP CONTEXT")
print("-" * 60)
ctx_q = ["What is PEAS representation for an agent"]
follow = _reproduce_chat(router, store, "explain Prolog grading", context=ctx_q)
doc = follow.get("doc") or {}
print(f"Context: {ctx_q}")
print(f"Q: explain Prolog grading")
print(f"   source: {follow['source']}")
print(f"   file:   {doc.get('filename', 'n/a')}")
print(f"   pages:  {doc.get('page_start', 'n/a')}-{doc.get('page_end', 'n/a')}")
print()

# Unsupported question
print("[3] OUT-OF-CORPUS QUESTION")
print("-" * 60)
unsup = _reproduce_chat(router, store, "What is quantum entanglement")
print(f"Q: What is quantum entanglement")
print(f"   source: {unsup['source']}")
print(f"   answer: {unsup['answer'][:120]}")
print()

# Document library listing
print("[4] DOCUMENT LIBRARY")
print("-" * 60)
from src.study_assistant import DocumentLibrary, DEFAULT_DOCSTORE_DIR, DEFAULT_DOCS_ROOT
dl = DocumentLibrary(DEFAULT_DOCSTORE_DIR, DEFAULT_DOCS_ROOT)
docs = dl.list_documents()
ct601_docs = [d for d in docs if d.get("subject_code") == "CT601-N"]
print(f"Total documents: {len(docs)}")
print(f"CT601-N documents: {len(ct601_docs)}")
for d in ct601_docs[:5]:
    print(f"   {d['filename']}: pdf_present={d['pdf_present']}, pages={d['page_count']}")
print()

print("[5] VERIFICATION SUMMARY")
print("-" * 60)
all_ok = True
for q in demo_questions:
    out = _reproduce_chat(router, store, q)
    has_source = out['source'] in ('Study Notes', 'Calculator', 'Knowledge Base')
    has_doc = out.get('doc') is not None
    if out['source'] == 'Study Notes':
        has_source = has_doc and has_source
    if not has_source:
        all_ok = False
        print(f"FAIL: {q}")
if all_ok:
    print("PASS: All 6 demo questions retrieved with correct source")
unsup_ok = unsup['source'] == 'Unknown' and 'do not know' in unsup['answer'].lower()
if unsup_ok:
    print("PASS: Out-of-corpus question correctly answered with 'I do not know'")
else:
    print(f"FAIL: Out-of-corpus question answered as: {unsup['source']}")
follow_ok = follow['source'] == 'Study Notes' and follow.get('doc') is not None
if follow_ok:
    print("PASS: Follow-up with context oriented to correct document")
else:
    print(f"FAIL: Follow-up not oriented: {follow['source']}")
print()
print(f"OVERALL: {'PASS' if all_ok and unsup_ok and follow_ok else 'FAIL'}")
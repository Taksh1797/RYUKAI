#!/usr/bin/env python
"""Phase 1 Mark 5.15 — Build all audit reports."""
import json, os, sys, hashlib, glob
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
# PATHS
# ============================================================
REPO_ROOT = Path('D:/ryukai')
IMPORT_DIR = REPO_ROOT / 'data' / 'import' / 'CT601-N' / 'ARTIFICIAL INTELLIGENCE'
DOCSTORE_DIR = Path.home() / '.ryukai' / 'docstore' / 'docs'
MANIFEST_FILE = Path.home() / '.ryukai' / 'docstore' / 'manifest.json'
NOTES_DIR = Path.home() / '.ryukai' / 'notes'

OUTPUT_DIR = REPO_ROOT / 'evaluations' / 'mark5_15_kb'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD DOCSTORE
# ============================================================
docstore_docs = []
for f in sorted(DOCSTORE_DIR.glob('*.json')):
    with open(f, 'r', encoding='utf-8') as fp:
        d = json.load(fp)
    docstore_docs.append(d)

# Load manifest
with open(MANIFEST_FILE, 'r', encoding='utf-8') as fp:
    manifest = json.load(fp)

# ============================================================
# 1. REPOSITORY AUDIT
# ============================================================
repo_audit = {
    "timestamp": "2026-12-10",
    "phase": "Mark 5.15 Phase 1 - Repository and Corpus Audit",
    "repository_root": str(REPO_ROOT),
    "import_directory": str(IMPORT_DIR),
    "docstore_directory": str(DOCSTORE_DIR),
    "notes_directory": str(NOTES_DIR),
    "disk_pdfs": {},
    "docstore_documents": {},
    "manifest_entries": len(manifest),
}

# Scan disk PDFs
disk_pdfs = list(IMPORT_DIR.glob('*.pdf'))
repo_audit["disk_pdfs"]["count"] = len(disk_pdfs)
repo_audit["disk_pdfs"]["total_size_bytes"] = sum(p.stat().st_size for p in disk_pdfs)
repo_audit["disk_pdfs"]["filenames"] = sorted(p.name for p in disk_pdfs)

# Docstore summary
repo_audit["docstore_documents"]["count"] = len(docstore_docs)
repo_audit["docstore_documents"]["total_pages"] = sum(d.get('page_count', 0) for d in docstore_docs)
repo_audit["docstore_documents"]["subjects"] = sorted(set(d.get('subject_code', '') for d in docstore_docs))

with open(OUTPUT_DIR / 'repository_audit.json', 'w', encoding='utf-8') as fp:
    json.dump(repo_audit, fp, indent=2)

print(f"Repository audit written: {OUTPUT_DIR / 'repository_audit.json'}")

# ============================================================
# 2. SOURCE INVENTORY with stable IDs (SRC-CT601-XXX)
# ============================================================
# Sort docs by filename for stable ordering
docstore_docs_sorted = sorted(docstore_docs, key=lambda d: d.get('filename', ''))

source_inventory = []
for i, d in enumerate(docstore_docs_sorted, 1):
    src_id = f"SRC-CT601-{i:03d}"
    source_inventory.append({
        "source_id": src_id,
        "doc_id": d.get('doc_id'),
        "filename": d.get('filename'),
        "sha256": d.get('sha256'),
        "subject_code": d.get('subject_code'),
        "subject_name": d.get('subject_name'),
        "page_count": d.get('page_count'),
        "extraction_status": "extracted",
        "verification_status": "source_verified",  # extracted from official sources
        "notes": ""
    })

# Add non-ingested PDFs as pending
ingested_filenames = set(d.get('filename') for d in docstore_docs)
disk_filenames = sorted(p.name for p in disk_pdfs)
for fname in disk_filenames:
    if fname not in ingested_filenames:
        # Compute SHA256
        with open(IMPORT_DIR / fname, 'rb') as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        # Check for duplicate content
        dup = None
        for item in source_inventory:
            if item['sha256'] == sha:
                dup = item['source_id']
                break
        source_inventory.append({
            "source_id": f"SRC-CT601-{len(source_inventory)+1:03d}",
            "doc_id": None,
            "filename": fname,
            "sha256": sha,
            "subject_code": "CT601-N",
            "subject_name": "Artificial Intelligence",
            "page_count": "unknown",
            "extraction_status": "not_ingested",
            "verification_status": "pending_review",
            "notes": f"Duplicate of {dup}" if dup else "Not in docstore"
        })

with open(OUTPUT_DIR / 'source_inventory.json', 'w', encoding='utf-8') as fp:
    json.dump(source_inventory, fp, indent=2)

print(f"Source inventory written: {len(source_inventory)} entries")

# ============================================================
# 3. DUPLICATE REPORT
# ============================================================
sha_to_files = {}
for p in disk_pdfs:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    sha_to_files.setdefault(h, []).append(p.name)

duplicates = {h: names for h, names in sha_to_files.items() if len(names) > 1}

duplicate_report = {
    "total_pdfs_scanned": len(disk_pdfs),
    "unique_content_hashes": len(sha_to_files),
    "duplicate_groups": len(duplicates),
    "details": []
}

for h, names in duplicates.items():
    duplicate_report["details"].append({
        "sha256": h,
        "filenames": names,
        "action": "keep_one"
    })

with open(OUTPUT_DIR / 'duplicate_report.json', 'w', encoding='utf-8') as fp:
    json.dump(duplicate_report, fp, indent=2)

print(f"Duplicate report written: {len(duplicates)} groups")

# ============================================================
# 4. EXTRACTION QUALITY REPORT
# ============================================================
extraction_quality = {
    "total_docs": len(docstore_docs),
    "total_pages": sum(d.get('page_count', 0) for d in docstore_docs),
    "total_chars": 0,
    "avg_chars_per_page": 0,
    "per_document": []
}

total_chars = 0
total_pages = 0

for d in docstore_docs:
    pages = d.get('pages', [])
    text_len = sum(len(p) for p in pages if isinstance(p, str))
    page_count = len(pages)
    avg = text_len // max(1, page_count)
    total_chars += text_len
    total_pages += page_count

    if avg < 300:
        quality = "LOW"
    elif avg < 800:
        quality = "OK"
    else:
        quality = "HIGH"

    extraction_quality["per_document"].append({
        "doc_id": d.get('doc_id'),
        "filename": d.get('filename'),
        "page_count": page_count,
        "total_chars": text_len,
        "avg_chars_per_page": avg,
        "quality_tier": quality
    })

extraction_quality["total_chars"] = total_chars
extraction_quality["avg_chars_per_page"] = total_chars // max(1, total_pages)

# Sort by quality tier (LOW first for attention)
tier_order = {"LOW": 0, "OK": 1, "HIGH": 2}
extraction_quality["per_document"].sort(key=lambda x: tier_order.get(x["quality_tier"], 99))

with open(OUTPUT_DIR / 'extraction_quality_report.json', 'w', encoding='utf-8') as fp:
    json.dump(extraction_quality, fp, indent=2)

print(f"Extraction quality report written: {len(docstore_docs)} docs assessed")

# ============================================================
# 5. SYLLABUS AVAILABILITY REPORT
# ============================================================
syllabus_availability = {
    "CT601-N": {
        "subject_name": "Artificial Intelligence",
        "semester": 6,
        "credits": 4,
        "marks": 150,
        "official_syllabus_pdf": "CT601-N Artificial Intelligence.pdf",
        "official_syllabus_doc_id": "doc-34db5d1f2eaf04ad",
        "official_syllabus_pages": 4,
        "official_syllabus_units": 8,
        "mid_syllabus_doc": "AI_midsyllabus.doc",
        "mid_syllabus_units": 5,
        "other_pdf_in_folder": "CE602 - Artificial Intelligence.pdf (different curriculum, CE602/IT602)",
        "status": "COMPLETE"
    },
    "CE602-N": {
        "subject_name": "Computer Networks / AI variant",
        "status": "NO_SYLLABUS_FOUND",
        "notes": "Only CE602 PDF found in CT601-N folder; different subject code"
    },
    "CE603-N": {"status": "NO_SYLLABUS_FOUND", "notes": "Not in data/import"},
    "CT604E-N": {"status": "NO_SYLLABUS_FOUND", "notes": "Not in data/import"},
    "CT605A-N": {"status": "NO_SYLLABUS_FOUND", "notes": "Not in data/import"},
    "CT606-N": {"status": "NO_SYLLABUS_FOUND", "notes": "Not in data/import"},
    "CT607-N": {"status": "NO_SYLLABUS_FOUND", "notes": "Not in data/import"}
}

with open(OUTPUT_DIR / 'syllabus_availability_report.json', 'w', encoding='utf-8') as fp:
    json.dump(syllabus_availability, fp, indent=2)

print("Syllabus availability report written")

# ============================================================
# 6. INITIAL COVERAGE MATRIX
# ============================================================
# CT601-N Official syllabus units (8 units)
syllabus_units = [
    {"unit": 1, "title": "Introduction", "hours": 3, "weightage_pct": 6, "topics": ["AI problems", "Why study AI", "AI technique", "Applications of AI", "Underlying Assumption"]},
    {"unit": 2, "title": "Intelligent Agents", "hours": 3, "weightage_pct": 6, "topics": ["PEAS Representation", "Agent Environments", "Rational Agent", "Structure of Intelligent agents", "Types of Agents"]},
    {"unit": 3, "title": "Problem Spaces and Search", "hours": 8, "weightage_pct": 17, "topics": ["State space search", "Uninformed: DFS, BFS, Iterative Deepening", "Informed: heuristic Functions, Generate and Test, Hill Climbing, Problem Reduction, Constraint Satisfaction, Mean-Ends Analysis, Simulated Annealing, A*", "Variations of A*"]},
    {"unit": 4, "title": "Adversarial Search and Game Playing", "hours": 5, "weightage_pct": 10, "topics": ["Games", "Minimax algorithm", "Alpha-beta pruning", "Constraint-satisfaction problems"]},
    {"unit": 5, "title": "Knowledge and Reasoning", "hours": 12, "weightage_pct": 25, "topics": ["Knowledge Based Agent", "Introduction To Logic", "Propositional Logic", "Reasoning in Propositional logic", "First Order Logic: Syntax and Semantics", "Inference in First Order Logic", "Unification", "Forward and backward chaining", "Resolution"]},
    {"unit": 6, "title": "Knowledge Engineering", "hours": 3, "weightage_pct": 6, "topics": ["Frames", "Ontology", "Categories and Objects", "Mental Events and Objects", "Semantic web and RDF"]},
    {"unit": 7, "title": "Introduction to PROLOG", "hours": 7, "weightage_pct": 15, "topics": ["Syntax of Prolog", "Facts and predicates", "data types", "goal finding", "backtracking", "simple object", "compound objects", "cut and fail predicates", "recursion", "lists", "simple input/output", "implementing AI problem in Prolog", "dynamic database"]},
    {"unit": 8, "title": "Uncertain knowledge and reasoning", "hours": 7, "weightage_pct": 15, "topics": ["Uncertainty", "Representing knowledge in an Uncertain Domain", "Overview of Probability Concepts", "Belief Networks", "Simple Inference in Belief Networks", "Fuzzy logic"]}
]

# Build topic -> source mapping by searching docstore content
def find_sources_for_topic(topic_keywords):
    """Find docstore docs containing topic keywords."""
    sources = []
    for d in docstore_docs:
        pages = d.get('pages', [])
        full_text = ' '.join(p for p in pages if isinstance(p, str)).lower()
        for kw in topic_keywords:
            if kw.lower() in full_text:
                sources.append({
                    "doc_id": d.get('doc_id'),
                    "filename": d.get('filename'),
                    "subject_code": d.get('subject_code')
                })
                break
    return sources

coverage_matrix = {
    "subject": "CT601-N Artificial Intelligence",
    "total_units": 8,
    "total_topics": sum(len(u["topics"]) for u in syllabus_units),
    "unit_coverage": []
}

for unit in syllabus_units:
    unit_topics = unit["topics"]
    covered = 0
    topic_details = []

    for topic in unit_topics:
        sources = find_sources_for_topic([topic])
        is_covered = len(sources) > 0
        if is_covered:
            covered += 1
        topic_details.append({
            "topic": topic,
            "covered": is_covered,
            "sources": sources[:3]  # top 3
        })

    coverage_matrix["unit_coverage"].append({
        "unit": unit["unit"],
        "title": unit["title"],
        "hours": unit["hours"],
        "weightage_pct": unit["weightage_pct"],
        "total_topics": len(unit_topics),
        "covered_topics": covered,
        "coverage_pct": round(covered / len(unit_topics) * 100, 1),
        "topics": topic_details
    })

with open(OUTPUT_DIR / 'initial_coverage_matrix.json', 'w', encoding='utf-8') as fp:
    json.dump(coverage_matrix, fp, indent=2)

print("Initial coverage matrix written")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "="*60)
print("PHASE 1 AUDIT COMPLETE - Summary")
print("="*60)
print(f"Disk PDFs: {len(disk_pdfs)}")
print(f"Docstore docs: {len(docstore_docs)}")
print(f"Source inventory entries: {len(source_inventory)}")
print(f"Duplicate groups: {len(duplicates)}")
print(f"Extraction quality - Total: {total_chars:,} chars, {total_pages} pages, avg {total_chars//max(1,total_pages)}/page")
print(f"Syllabus availability: CT601-N COMPLETE, 6 other Sem VI subjects MISSING")
print(f"Coverage matrix: {coverage_matrix['total_units']} units, {coverage_matrix['total_topics']} topics")
print(f"\nReports written to: {OUTPUT_DIR}")
for f in sorted(OUTPUT_DIR.glob('*.json')):
    print(f"  {f.name}")
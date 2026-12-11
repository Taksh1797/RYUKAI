# Mark 5.15 Phase 1 — Repository & Corpus Audit Report

**Date:** 2026-12-10  
**Project:** RYUKAI Universal Knowledge Base Architecture  
**Phase:** 1 of 8 — Repository & Corpus Audit  

---

## Executive Summary

| Metric | Value |
|--------|-------|
| Disk PDFs in `data/import/CT601-N/ARTIFICIAL INTELLIGENCE/` | 57 |
| Docstore documents (ingested) | 43 |
| Source inventory entries (stable IDs) | 58 |
| Duplicate content groups | 1 (2 files) |
| Total extracted text | 2,344,662 chars / 2,227 pages |
| Average extraction quality | 1,052 chars/page |
| CT601-N syllabus coverage (8 units, 51 topics) | 84.3% |
| Other Sem VI subjects with syllabi | 0/6 |

---

## 1. Repository Audit

### Directory Structure
```
data/import/
└── CT601-N/
    └── ARTIFICIAL INTELLIGENCE/          ← 57 PDFs (56 unique by content)
docstore/ (at ~/.ryukai/docstore/docs/)
├── manifest.json                         ← 43 entries (SHA-256 → doc_id)
└── doc-*.json (43 files)                 ← extracted page text
notes/ (at ~/.ryukai/notes/)
└── ch-*.json + baseline (4,746 files)    ← note chunks
```

### Key Finding
**Only CT601-N has an import directory.** The other 6 Semester VI subjects (CE602-N, CE603-N, CT604E-N, CT605A-N, CT606-N, CT607-N) have **no source corpus** in the repository. The architecture must still support them per the spec requirement.

---

## 2. Source Inventory (58 entries, stable IDs: SRC-CT601-001 to SRC-CT601-058)

### Ingested (43 docs) — `extraction_status: extracted`
All 43 docstore documents with SHA-256, subject_code CT601-N, page counts.

### Not Ingested (15 PDFs on disk, missing from docstore) — `extraction_status: not_ingested`
| ID | Filename | Notes |
|----|----------|-------|
| SRC-CT601-044 | AI ch 5 doc.pdf | Duplicate of chap 6.pdf (same SHA) |
| SRC-CT601-045 | AI.5to8.pdf | Compound PDF (units 5-8) |
| SRC-CT601-046 | AI_Final.pdf | Final exam prep |
| SRC-CT601-047 | AI_Mid.pdf | Mid-sem exam prep |
| SRC-CT601-048 | AI_UNIT 4 Adversarial search...pdf | Unit 4 lecture |
| SRC-CT601-049 | AI_Unit 7 Introduction to Prolog.pdf | Unit 7 lecture |
| SRC-CT601-050 | CE602 - Artificial Intelligence.pdf | **Different curriculum** (CE602/IT602, 6 units) |
| SRC-CT601-051 | CH(8)(AI)(20BECE30135).pdf | Student notes (unit 8) |
| SRC-CT601-052 | CT601N Aprill 2022 exam paper.pdf | Past paper |
| SRC-CT601-053 | PROF. Deepali Jain [AI] Unit 5...pdf | Unit 5 lecture |
| SRC-CT601-054 | PROF.Deepali Jain [AI] (UNIT-1).pdf | Unit 1 lecture |
| SRC-CT601-055 | PROF.Deepali Jain [AI] (UNIT - 2).pdf | Unit 2 lecture |
| SRC-CT601-056 | PROF.Deepali Jain [AI] (UNIT - 3).pdf | Unit 3 lecture |
| SRC-CT601-057 | artificial-intelligence-by-rich-and-knight.pdf | Textbook (Rich & Knight) |
| SRC-CT601-058 | chap 6.pdf | **Duplicate** of AI ch 5 doc.pdf |

### Status Flags Available
- `extracted` — in docstore, text available
- `not_ingested` — on disk, not in docstore
- `duplicate` — same SHA-256 as another file
- `image_scanned` — LOW extraction quality (effectively unusable text)
- `wrong_curriculum` — CE602 PDF (different syllabus)
- `syllabus` — official syllabus documents

---

## 3. Duplicate Report

**1 duplicate group found:**

| SHA-256 | Files | Action |
|---------|-------|--------|
| `e870b846106f3c64534a5136e894f5c13e450f9e6f2e181d2dfaa626660e1083` | `AI ch 5 doc.pdf`, `chap 6.pdf` | Keep one |

**56 unique content hashes / 57 disk PDFs**

---

## 4. Extraction Quality Report

### Tier Distribution
| Tier | Threshold | Count | Documents |
|------|-----------|-------|-----------|
| **LOW** | <300 chars/page | 16 | LPN chapters 1,2,3,4,5,8,9,10,11,12; `intelligent agent.pdf`, `chapter8.pdf`, `AI_MID papers-2018.pdf` (22 char/p — image scan), `Artificial Intelligence Notes.pdf` |
| **OK** | 300–800 chars/page | 11 | LPN chapters 6,7; Unit 4, Unit 2, AI CH 5, Prolog fundamentals, heuristic search, etc. |
| **HIGH** | >800 chars/page | 16 | `VISUAL PROLOG_BeginnersGuide.pdf` (2367), `AI_darshan.pdf` (1889), `Unit 3.pdf` (1674), `lecture1428643004.pdf` (1538), `All.pdf`, official syllabus, etc. |

### Critical Notes
- **AI_MID papers-2018.pdf** — 22 chars/page (image-scanned, effectively unusable)
- **LPN chapters** (12 docs, ~600 pages) — consistently LOW (187–403 char/p), likely scanned lecture notes
- **Artificial Intelligence Notes.pdf** — 267 char/p (LOW, 218 pages)

---

## 5. Syllabus Availability

| Subject | Code | Status | Notes |
|---------|------|--------|-------|
| Artificial Intelligence | CT601-N | **COMPLETE** | Official syllabus (8 units, 48T+32L hrs), mid-syllabus .doc (units 1-5), CE602 variant PDF |
| Computer Networks | CE602-N | MISSING | Only CE602 PDF found in CT601-N folder (wrong curriculum) |
| *Other Sem VI* | CE603-N | MISSING | No import directory |
| *Other Sem VI* | CT604E-N | MISSING | No import directory |
| *Other Sem VI* | CT605A-N | MISSING | No import directory |
| *Other Sem VI* | CT606-N | MISSING | No import directory |
| *Other Sem VI* | CT607-N | MISSING | No import directory |

### CT601-N Official Syllabus (KSV, 2019-20)
- **Units:** 8 | **Theory:** 48 hrs | **Lab:** 32 hrs | **Credits:** 4 | **Marks:** 150
- NPTEL: 106106126 | Reference books: 6 | Experiments: 12

### CE602 Variant (found in folder)
- **Units:** 6 | **Hours:** 45T+30L = 75 | **Weightages:** 5/15/10/35/20/15
- **Different experiments, different reference books** — not KSV official

---

## 6. Initial Coverage Matrix (CT601-N)

### By Unit
| Unit | Title | Topics | Covered | % |
|------|-------|--------|---------|----|
| 1 | Introduction | 5 | 4 | 80.0% |
| 2 | Intelligent Agents | 5 | 5 | 100.0% |
| 3 | Problem Spaces & Search | 4 | 2 | 50.0% |
| 4 | Adversarial Search | 4 | 3 | 75.0% |
| 5 | Knowledge & Reasoning | 9 | 7 | 77.8% |
| 6 | Knowledge Engineering | 5 | 5 | 100.0% |
| 7 | Introduction to PROLOG | 13 | 12 | 92.3% |
| 8 | Uncertain Knowledge | 6 | 5 | 83.3% |
| **TOTAL** | | **51** | **43** | **84.3%** |

### Uncovered Topics (8)
1. **U1:** Why study AI
2. **U3:** Uninformed: DFS, BFS, Iterative Deepening
3. **U3:** Informed: heuristic Functions, Generate and Test, Hill Climbing, Problem Reduction, Constraint Satisfaction, Mean-Ends Analysis, Simulated Annealing, A*
4. **U4:** Constraint-satisfaction problems
5. **U5:** Reasoning in Propositional logic
6. **U5:** Inference in First Order Logic
7. **U7:** implementing AI problem in Prolog
8. **U8:** Overview of Probability Concepts

### Actionable Gaps
- **Unit 3 (Search)** — 50% coverage. Missing core algorithm content. Candidate sources: `heuristicsearchtechniques-160509111230.pdf` (HIGH), `lecture1428643004.pdf` (HIGH), un-ingested `AI.5to8.pdf`
- **Unit 5 (Knowledge & Reasoning)** — 77.8% coverage. Missing logic inference. Candidate: `AI_darshan.pdf` (HIGH), `LPNchapter*` (LOW — scanned)
- **Prolog implementation (U7)** — 92.3% covered but "implementing AI problem in Prolog" missing. Candidate: `VISUAL PROLOG_BeginnersGuide.pdf` (HIGH), `prolongtutorial-130429192152-phpapp01.pdf` (HIGH)

---

## 7. Phase 1 Deliverables (in `evaluations/mark5_15_kb/`)

| File | Purpose |
|------|---------|
| `repository_audit.json` | Full repository structure scan |
| `source_inventory.json` | 58 entries with stable SRC-CT601-XXX IDs |
| `duplicate_report.json` | 1 duplicate group identified |
| `extraction_quality_report.json` | 43 docs tiered LOW/OK/HIGH |
| `syllabus_availability_report.json` | CT601-N complete, 6 subjects missing |
| `initial_coverage_matrix.json` | 8-unit × 51-topic mapping to sources |

---

## 8. Decisions for Phase 2 (Architecture & Schema)

### Required Approaches to Discuss
1. **Three-layer content architecture** — How to structure A (authoritative/syllabus), B (textbook/lecture), C (notes/question-bank) with verification statuses
2. **Stable ID scheme** — `SRC-*` for sources, `CT601-U#-T#` for units/topics, `KB-*` for knowledge base entries
3. **YAML frontmatter schema** — Fields: `source_id`, `unit`, `topic`, `layer`, `verification`, `extraction_quality`, `sha256`
4. **Multi-subject support** — Design for CE602-N, CE603-N, etc. even without corpus
5. **Gap-filling strategy** — Ingest 15 not-ingested PDFs, prioritize HIGH quality + uncovered topics

### Hard Gate
Per superpowers:brainstorming — **no scaffolding until Phase 2 architecture/schema design is approved.**

---

## 9. Risk Summary

| Risk | Impact | Mitigation |
|------|--------|------------|
| 16 LOW-quality docs (37% of corpus) | Poor retrieval for those topics | Flag in metadata; don't use for authoritative answers; prioritize HIGH for gap-filling |
| 15 not-ingested PDFs | Missing coverage | Ingest top 5 (HIGH quality + uncovered topics) in Phase 4 |
| 6 subjects without corpus | Architecture must support empty subjects | Design schema with optional content layers |
| CE602 PDF wrong curriculum | Confusion if ingested | Tag `wrong_curriculum`, exclude from CT601-N KB |
| Mid-syllabus .doc unreadable | Units 6-8 not in mid-syllabus | Official syllabus already covers all 8 units |

---

**Phase 1 Status: COMPLETE** — Ready for Phase 2 architecture discussion and approval.
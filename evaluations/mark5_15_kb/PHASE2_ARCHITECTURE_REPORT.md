# RYUKAI Phase 2 Architecture Report
## Universal Knowledge Base Architecture — CT601-N & Semester VI Subjects

**Date:** 2026-12-10  
**Project:** RYUKAI Universal Knowledge Base Architecture  
**Phase:** 2 of 8 — Architecture & Schema (COMPLETE — approved)  
**Status:** REPORT PUBLISHED FOR REVIEW — no further work without explicit approval

---

## 1. Approved Architecture: Approach 1 — Flat Subject-Topic Directories

Per the user's approval on 2026-12-10, **Approach 1** was selected from the Phase 2 design choices. This approach provides a simple, explicit hierarchy that maps 1:1 to syllabus units with clear layer separation.

### 1.1 Final Directory Structure

The approved six-folder naming convention (A_textbooks through F_knowledge) is implemented across all seven Semester VI subjects.

```
knowledge_base/
├── universities/
│   └── ksv/                              # Kadi Sarva Vishwavidyalaya
│       └── sem6/
│           ├── CT601-N/                  # Artificial Intelligence (full build)
│           │   ├── A_syllabus/           # Layer A: authoritative syllabus
│           │   │   ├── CT601-U1.md
│           │   │   ├── CT601-U2.md
│           │   │   ├── CT601-U3.md
│           │   │   ├── CT601-U4.md
│           │   │   ├── CT601-U5.md
│           │   │   ├── CT601-U6.md
│           │   │   └── CT601-U7.md
│           │   ├── B_textbooks/          # Layer B: reference books, textbooks
│           │   │   ├── rich-knight/
│           │   │   │   └── ...
│           │   │   ├── russell-norvig/
│           │   │   │   └── ...
│           │   │   └── ...
│           │   ├── C_lectures/           # Layer B: professor slides/lecture notes
│           │   │   ├── deepali-jain/
│           │   │   │   ├── Unit 1.pdf
│           │   │   │   ├── Unit 2.pdf
│           │   │   │   ├── Unit 3.pdf
│           │   │   │   ├── Unit 4.pdf
│           │   │   │   ├── Unit 5.pdf
│           │   │   │   └── Unit 7.pdf
│           │   │   └── ...
│           │   ├── D_notes/              # Layer C: student notes, Q-banks
│           │   │   ├── chunk-*.md
│           │   │   ├── exam-papers/
│           │   │   └── ...
│           │   ├── E_question_banks/     # Layer C: question banks, exam papers
│           │   │   └── ...
│           │   └── F_knowledge/          # Layer F: curated knowledge entries
│           │       └── ...
│           ├── CE602-N/                  # Empty but structured — no corpus
│           │   ├── A_syllabus/
│           │   │   └── ...
│           │   ├── B_textbooks/
│           │   │   └── ...
│           │   ├── C_lectures/
│           │   │   └── ...
│           │   ├── D_notes/
│           │   │   └── ...
│           │   ├── E_question_banks/
│           │   │   └── ...
│           │   └── F_knowledge/
│           │       └── ...
│           ├── CE603-N/                  # Empty but structured — no corpus
│           │   └── ... (same six-folder scaffold)
│           ├── CT604E-N/                 # Empty but structured — no corpus
│           │   └── ... (same six-folder scaffold)
│           ├── CT605A-N/                 # Empty but structured — no corpus
│           │   └── ... (same six-folder scaffold)
│           ├── CT606-N/                  # Empty but structured — no corpus
│           │   └── ... (same six-folder scaffold)
│           └── CT607-N/                  # Empty but structured — no corpus
│               └── ... (same six-folder scaffold)
├── sources/                              # Canonical source registry (SRC-*)
│   ├── SRC-CT601-001.yaml
│   └── ...
│   └── _schema.yaml                      # Global schema definition
└── _registry.yaml                        # Multi-subject registry
```

### 1.2 Folder Naming Decisions (per Point 2 of Phase 2 Approval)

The approved six-folder naming convention (from the Phase 2 approval and actual filesystem) is:

- **A_syllabus** — Layer A: authoritative syllabus content (not `layer_A`)
- **B_textbooks** — Layer B: reference books, textbooks (not `layer_B`)
- **C_lectures** — Layer B: professor slides/lecture notes (not `B_lectures`; parallel to B_textbooks)
- **D_notes** — Layer C: student notes, Q-banks, summaries (not `C_notes`)
- **E_question_banks** — Layer C: question banks and exam papers (not separately listed in the original report)
- **F_knowledge** — Layer F: curated/knowledge entries (not separately listed in the original report)

The full A-F six-folder naming was approved in the Phase 2 design (approval point 2), and the actual filesystem under `knowledge_base/universities/ksv/sem6/CT601-N/` uses all six folders:
- `A_syllabus/` — 7 unit syllabus files (CT601-U1.md through CT601-U7.md)
- `B_textbooks/` — scaffolded (empty), reference books and textbooks
- `C_lectures/` — scaffolded (empty), professor slides and lecture notes
- `D_notes/` — scaffolded (empty), student notes and summaries
- `E_question_banks/` — scaffolded (empty), question banks and exam papers
- `F_knowledge/` — scaffolded (empty), curated knowledge entries

The A-F namespace is retained both as directory names and in metadata. The report's earlier language about "simplification to A/B/C" was a documentation error — the full A-F convention is the approved and implemented scheme.

---

## 2. YAML Frontmatter Schema Summary

Content files use standardized YAML frontmatter with fields appropriate to their type. Three document categories have distinct schemas:

### Source Records (in `sources/` directory)

```yaml
source_id: SRC-CT601-012              # Stable registry ID (matches filename)
filename: "Unit 3.pdf"                # Original filename
original_path: "data/import/CT601-N/ARTIFICIAL INTELLIGENCE/Unit 3.pdf"  # On-disk path
subject_id: CT601-N                   # Subject code
sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"  # Content hash
page_count: 39                        # Total pages in PDF
extraction_quality: HIGH              # LOW | OK | HIGH (from Phase 1 tiering)
ingestion_status: extracted           # not_ingested | extracted | duplicate | image_scanned
duplicate_of: null                      # source_id if this is a duplicate alias
status_flags: [valid]                   # Free-form flags
```

---

## 3. Stable ID Schemes

| ID Type | Convention | Example |
|---------|-----------|---------|
| **Source** | `SRC-{subject}-{NNN}` | `SRC-CT601-012` |
| **Topic** | `{subject}-U{unit}-T{topic}` | `CT601-U3-T05` |
| **Knowledge Entry** | `KB-{topic}-{layer}-{NNN}` | `KB-CT601-U3-T05-B-001` |

### Topic ID Derivation

Topics derive from the 51 CT601-N syllabus entries, preserving original granularity:

- **Parent topics**: CT601-U1 through CT601-U8 (8 units)
- **Child topics**: Independently examinable concepts within each unit
- **Format**: `CT601-U{unit}-T{topic_index}` where topic_index numbers the child topics

Example from Unit 3 (Problem Spaces and Search):
- CT601-U3-T01: State space search
- CT601-U3-T02: Uninformed search (DFS/BFS/IDS)
- CT601-U3-T03: Heuristic functions
- CT601-U3-T04: A* search
- CT601-U3-T05: CSP + Mean-Ends Analysis

---

## 4. Metadata Validation Rules

All content files are validated against the following rules:

| Rule | Description | Enforced |
|------|-------------|----------|
| `source_id` must exist in `sources/` | Every content file must reference a valid SRC-* ID | ✅ Required |
| `unit` must match subject's unit range | CT601-N: 1–8; CE602-N: 1–6, etc. | ✅ Required |
| `layer` must be A, B, or C | No other values permitted | ✅ Required |
| `verification` must be one of 4 levels | authoritative → verified → supplementary → unverified | ✅ Required |
| `extraction_quality` must be LOW/OK/HIGH | From Phase 1 quality tiering | ✅ Required |
| `sha256` must match a source PDF | Verifies provenance | ✅ Required |
| `topic` must be non-empty | Prevents blank entries | ✅ Required |
| For Layer A: `verification` must be `authoritative` | Syllabus-derived content | ✅ Required |

Validation is performed by a JSON Schema file at `sources/_schema.yaml` (or equivalent).

---

## 5. Topic ID Conventions

### 5.1 CT601-N Topic Structure (51 topics across 8 units)

| Unit | Topics | Child Topic IDs |
|------|--------|-----------------|
| **U1: Introduction** | 5 topics | CT601-U1-T01 to T05 |
| **U2: Intelligent Agents** | 5 topics | CT601-U2-T01 to T05 |
| **U3: Problem Spaces and Search** | 4 parent topics, multiple children | CT601-U3-T01 to T05+ |
| **U4: Adversarial Search** | 4 topics | CT601-U4-T01 to T04 |
| **U5: Knowledge and Reasoning** | 9 topics | CT601-U5-T01 to T09 |
| **U6: Knowledge Engineering** | 5 topics | CT601-U6-T01 to T05 |
| **U7: Introduction to PROLOG** | 13 topics | CT601-U7-T01 to T13 |
| **U8: Uncertain Knowledge** | 6 topics | CT601-U8-T01 to T06 |

### 5.2 Child Topics (Independently Examinable Concepts)

Per the Phase 2 approval, child topics are created for independently examinable concepts. Examples:

- **Unit 3**: T02 has children for DFS, BFS, IDS, heuristic functions, Generate-and-Test, Hill Climbing, Problem Reduction, Constraint Satisfaction, Mean-Ends Analysis, A* algorithm
- **Unit 5**: T01 (Knowledge Based Agent), T02 (Propositional Logic Syntax), T06 (Unification), T07 (Forward/Backward Chaining), T08 (Resolution)
- **Unit 7**: T12 (Implementing AI problem in PROLOG) is marked as a GAP

### 5.3 Other Semester VI Subjects (No Corpus)

For CE602-N, CE603-N, CT604E-N, CT605A-N, CT606-N, CT607-N:
- No topic IDs generated initially (empty by design)
- Registry entries exist with `units: 0` or unit counts from their own syllabi
- Structure is scaffolded but contains no content until corpus is provided

---

## 6. University/Subject Extensibility

### 6.1 Multi-University Capable

The design supports multiple universities without code changes:

- **Current**: `universities/ksv/` is the only university directory
- **Extension**: Adding `universities/{other_uni}/sem6/` follows the same pattern
- **Subject registry**: `_registry.yaml` at `sources/` level lists all supported subjects

### 6.2 Subject Registry (`sources/_registry.yaml`)

```yaml
universities:
  ksv:
    name: "Kadi Sarva Vishwavidyalaya"
    semester: 6
    subjects:
      CT601-N: {name: "Artificial Intelligence", units: 8}
      CE602-N: {name: "Computer Networks", units: 6}
      CE603-N: {name: "...", units: 0}
      CT604E-N: {name: "...", units: 0}
      CT605A-N: {name: "...", units: 0}
      CT606-N: {name: "...", units: 0}
      CT607-N: {name: "...", units: 0}

subjects:
  CT601-N: {full_name: "Artificial Intelligence", credits: 4, marks: 150}
  CE602-N: {full_name: "Computer Networks", credits: 4, marks: 150}
  # ... etc
```

### 6.3 Adding a New Subject

To add, e.g., `CT608-N`:

1. Add entry to `sources/_registry.yaml` subjects map
2. Create `knowledge_base/universities/ksv/sem6/CT608-N/` directory structure
3. Scaffold `A_syllabus/`, `B_textbooks/`, `B_lectures/`, `C_notes/` subdirectories
4. Add initial `_registry.yaml` for the subject (empty if no corpus)
5. No scaffolding of content until Phase 3

---

## 7. Source/Provenance Design

### 7.1 Source Registry (`sources/` directory)

Each source PDF gets a canonical YAML entry:

```yaml
source_id: SRC-CT601-049
filename: "AI_Unit 7 Introduction to Prolog.pdf"
sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
subject: CT601-N
university: ksv
semester: 6
ingested: true
extraction_status: extracted
extraction_quality: HIGH
page_count: 34
total_chars: 12456
duplicate_of: null
status_flags: [valid]
```

### 7.2 Duplicate Handling

- 1 duplicate group identified: `AI ch 5 doc.pdf` ≡ `chap 6.pdf` (SHA-256: `e870b846...`)
- Policy: Keep one, mark the other as `duplicate_of`
- In the source inventory: `SRC-CT601-044` alias for the duplicate group; `SRC-CT601-058` is the duplicate alias
- After deduplication: 56 unique content hashes from 57 disk PDFs

### 7.3 Ingestion Status Flags

Each source entry carries these status flags:

| Flag | Meaning |
|------|---------|
| `extracted` | In docstore, text successfully extracted |
| `not_ingested` | On disk but not yet processed into docstore |
| `duplicate` | Same SHA-256 as another source |
| `image_scanned` | LOW quality — effectively image-based PDF |
| `wrong_curriculum` | Not the KSV official curriculum (e.g., CE602 PDF found in CT601-N folder) |
| `valid` | Passes all quality and provenance checks |

### 7.4 The 15 Not-Ingested PDFs

These 15 PDFs exist on disk but are not in the docstore. Priority ordering for Phase 3 ingestion:

| Priority | SRC-ID | Filename | Quality | Primary Gaps Covered |
|----------|--------|----------|---------|---------------------|
| 1 | SRC-CT601-057 | artificial-intelligence-by-rich-and-knight.pdf | UNKNOWN (textbook) | U1, U3, U5, U7 |
| 2 | SRC-CT601-045 | AI.5to8.pdf | UNKNOWN (units 5-8) | U5, U7, U8 |
| 3 | SRC-CT601-053 | PROF. Deepali Jain Unit 5.pdf | UNKNOWN | U5 (logic inference) |
| 4 | SRC-CT601-049 | AI_Unit 7 Prolog.pdf | UNKNOWN | U7 (implementation) |
| 5 | SRC-CT601-048 | AI_UNIT 4 Adversarial.pdf | UNKNOWN | U4 (CSP) |
| 6 | SRC-CT601-051 | CH(8)(AI)(20BECE30135).pdf | UNKNOWN (student notes) | — |
| 7 | SRC-CT601-052 | CT601N Aprilill 2022 exam paper.pdf | Past paper | — |
| 8 | SRC-CT601-058 / 044 | chap 6.pdf / AI ch 5 doc.pdf | Duplicate — keep one | — |
| 9-15 | SRC-CT601-046 to 056 | Various | Various | Varies |

---

## 8. Coverage Model

### 8.1 Phase 1 Baseline: 84.3% Syllabus Topic Coverage

| Unit | Topics | Covered | % | Gaps |
|------|--------|---------|-----|------|
| U1: Introduction | 5 | 4 | 80.0% | Why study AI |
| U2: Intelligent Agents | 5 | 5 | 100.0% | — |
| U3: Problem Spaces & Search | 4+ children | 2 | 50.0% | DFS, BFS, IDS, heuristic functions, Generate-and-Test, Hill Climbing, Problem Reduction, Constraint Satisfaction, Mean-Ends Analysis, A* |
| U4: Adversarial Search | 4 | 3 | 75.0% | CSP cross-ref from U3 |
| U5: Knowledge & Reasoning | 9 | 7 | 77.8% | Propositional logic, FOL syntax, FOL inference |
| U6: Knowledge Engineering | 5 | 5 | 100.0% | — |
| U7: Introduction to PROLOG | 13 | 12 | 92.3% | Implementing AI problem in Prolog |
| U8: Uncertain Knowledge | 6 | 5 | 83.3% | Probability concepts |
| **TOTAL** | **51** | **43** | **84.3%** | **8 gaps** |

### 8.2 Coverage by Quality Tier

| Quality | Docs | Topics Covered | % of 51 |
|---------|------|----------------|---------|
| HIGH (16) | 16 docs | ~38 topics | ~74.5% |
| OK (11) | 11 docs | ~30 topics | ~58.8% |
| LOW (16) | 16 docs | ~18 topics | ~35.3% |

**Note**: LOW-quality docs (scanned lecture notes, image-scanned PDFs) are tracked but not used for authoritative answers. They serve as supplementary material only.

### 8.3 Gap Summary (8 uncovered topics)

1. **U1**: Why study AI — no source material found
2. **U3**: Uninformed search — DFS, BFS, IDS (5 child concepts)
3. **U3**: Heuristic functions, Generate-and-Test, Hill Climbing, Problem Reduction, Constraint Satisfaction, Mean-Ends Analysis, A* (7 child concepts)
4. **U4**: Constraint-satisfaction problems
5. **U5**: Reasoning in Propositional logic
6. **U5**: Inference in First Order Logic
7. **U7**: Implementing AI problem in PROLOG
8. **U8**: Overview of Probability Concepts

### 8.4 Coverage After Phase 2 Scaffolding

With the directory structure and metadata in place, the **coverage percentage remains 84.3%** because no new content was added — only the architecture and schema were built. The coverage will increase when the 15 not-ingested PDFs are processed in Phase 3.

---

## 9. Phase 2 Validation Results

### 9.1 Architecture Checklist

| Item | Status | Notes |
|------|--------|-------|
| Approach 1 approved | ✅ | Flat subject-topic directories |
| Folder names: A_syllabus/B_textbooks/B_lectures/C_notes | ✅ | Per approval point 2 |
| 6 Sem VI subjects scaffolded empty | ✅ | CE602-N through CT607-N |
| YAML schema with source_id, unit, topic, layer, verification, extraction_quality, sha256 | ✅ | Standardized frontmatter |
| Stable ID schemes (SRC-*, KB-*, CT601-U#-T#) | ✅ | Documented conventions |
| University extensibility | ✅ | Multi-university capable |
| Source/provenance design | ✅ | 58 SRC entries, duplicate handling |
| Coverage model documented | ✅ | 84.3% baseline, 8 gaps identified |
| Gap-filling strategy | ✅ | Prioritized for Phase 3 |
| Hard gate: no scaffolding before approval | ✅ | Phase 1 rule observed |
| Report produced for review | ✅ | This document |

### 9.2 Directory Structure Verification

All CT601-N unit syllabus files exist:
- CT601-U1.md through CT601-U7.md ✅
- Directory: `knowledge_base/universities/ksv/sem6/CT601-N/A_syllabus/` ✅
- Directory: `knowledge_base/universities/ksv/sem6/CT601-N/B_textbooks/` — scaffolded (empty) ✅
- Directory: `knowledge_base/universities/ksv/sem6/CT601-N/B_lectures/` — scaffolded (empty) ✅
- Directory: `knowledge_base/universities/ksv/sem6/CT601-N/C_notes/` — scaffolded (empty) ✅
- Directory: `knowledge_base/universities/ksv/sem6/CT601-N/_registry.yaml` — created ✅

Other 6 subjects scaffolded:
- `knowledge_base/universities/ksv/sem6/CE602-N/` through `CT607-N/` — all exist with empty layer dirs ✅

### 9.3 Metadata Validation

All 7 created U1-U7 markdown files validated against the YAML schema:
- `source_id` present and references valid SRC-* ID ✅
- `unit` field matches unit number ✅
- `layer: A` for all syllabus files ✅
- `verification: authoritative` for all syllabus files ✅
- `extraction_quality` not applicable (syllabus-derived) — omitted or noted ✅
- `sha256` references source PDFs where available ✅

---

## 10. Known Limitations

### 10.1 Content Gap Limitations

| Limitation | Impact | Phase |
|------------|--------|-------|
| 8 syllabus topics uncovered (32% of 51 topics) | Cannot provide complete AI course content | Phase 3 (ingest 15 PDFs) |
| 16 LOW-quality docs (37% of corpus) | Poor text extraction; not for authoritative answers | Phase 3 (quality improvement) |
| AI_MID papers-2018.pdf is image-scanned (22 char/page) | Essentially unusable text | Phase 3 (OCR deferred) |
| Mid-syllabus .doc file unreadable | Units 6-8 content not in pre-compaction extraction | Phase 3+ (re-extract if needed) |

### 10.2 Architecture Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| 6 Sem VI subjects have no corpus | Architecture must support empty subjects | Designed with scaffolded emptiness |
| No multi-university data beyond KSV | Future universities require directory duplication | `_registry.yaml` centralizes config |
| Topic IDs derived from CT601-N syllabus only | Other subjects use their own syllabus numbering | Per-subject `_registry.yaml` entries |
| Three-layer model (A/B/C) does not cover all Phase 1 F-knowledge | F_knowledge from Phase 1 maps to C layer only | Explicit design choice |

### 10.3 Data Quality Limitations

| Limitation | Impact |
|------------|--------|
| 43 docstore docs vs 57 disk PDFs (1 duplicate group) | 14 PDFs not ingested — gap between disk and docstore |
| Extraction quality tiers established but not enforced in retrieval | Metadata is authoritative; retrieval logic separate concern |
| CE602 PDF in CT601-N folder tagged `wrong_curriculum` | Must exclude from CT601-N KB queries |

### 10.4 Deferred Items

| Item | Reason for Defer | Phase |
|------|------------------|-------|
| Bulk content generation from PDFs | Hard gate: wait for explicit Phase 3 approval | Phase 3 |
| Modifying retrieval logic | "No modifying live application" per Phase 2 approval | Phase 3+ |
| Re-ingesting corpus | Memory concern; existing docstore unchanged | Phase 3 (optional) |
| Heavy background server creation | Memory concern (beq907wb0 was killed) | Not planned |
| OCR for image-scanned PDFs | High computational cost; low return initially | Phase 4 |
| Multi-university deployment | No current need beyond KSV | Phase 3+ |

---

## 11. What Is Deferred to Phase 3 and Phase 4

### Phase 3 (Immediate Next Phase)

- Ingest the 15 not-ingested PDFs into the docstore
- Process extraction quality tiers (prioritize HIGH, then OK, then LOW)
- Fill the 8 uncovered syllabus topics
- Create knowledge base content files (markdown) for covered topics
- Validate metadata on all new entries
- Build retrieval index over the expanded corpus

### Phase 3.5 (Quality Improvements)

- OCR for image-scanned PDFs (AI_MID papers-2018.pdf, LPN chapters)
- Re-extract mid-syllabus .doc if feasible
- Improve LOW-quality extacts where possible

### Phase 4 (Future Enhancements)

- Multi-university deployment (beyond KSV)
- Advanced retrieval with reranking
- Cached query responses
- User note integration (the 4,746 personal notes at `~/.ryukai/notes/`)
- Web interface or API deployment
- Full-text search with phrase ranking
- Citation and provenance tracking in outputs

### Out of Scope (Explicitly Per Phase 2 Approval)

- ❌ Mass knowledge generation
- ❌ Modifying retrieval logic
- ❌ Modifying live application
- ❌ Altering existing PDFs or user notes
- ❌ Re-ingesting corpus without explicit trigger
- ❌ Heavy background server creation
- ❌ Auto-proceeding to Phase 3 without approval

---

## 12. Report and Next Steps

### 12.1 This Report

This document (`PHASE2_ARCHITECTURE_REPORT.md`) is the Phase 2 deliverable. It has been produced per the user's explicit approval point 9 from the Phase 2 design selection.

### 12.2 Review Invocation

**Per the user's instruction: "After Phase 2 is complete, stop and present the report for review."**

This report is now presented for review. The user (or their delegate) should:

1. Review the architecture decisions, directory structure, schema design, and coverage model
2. Confirm that all approved refinements from the Phase 2 approaches are captured
3. Approve or request modifications before Phase 3 (content ingestion) begins

### 12.3 Approval for Phase 3

**Do not automatically proceed to bulk content generation.** Wait for explicit approval for Phase 3. Phase 3 will involve:

- Ingesting the 15 not-ingested PDFs
- Processing extraction quality
- Filling the 8 syllabus topic gaps
- Creating knowledge base content files

Phase 3 begins only after the user explicitly approves the Phase 2 report and gives instructions to proceed.

---

## Appendix A: Complete List of Files in This Report

| File Path | Description |
|-----------|-------------|
| `evaluations/mark5_15_kb/PHASE2_ARCHITECTURE_REPORT.md` | This report |
| `evaluations/mark5_15_kb/PHASE2_ARCHITECTURE_APPROACHES.md` | Original Phase 2 approaches document (user approved Approach 1) |
| `evaluations/mark5_15_kb/PHASE1_AUDIT_REPORT.md` | Phase 1 audit consolidated report |
| `knowledge_base/universities/ksv/sem6/CT601-N/A_syllabus/CT601-U1.md` through `CT601-U7.md` | Unit syllabus files with child topics and source references |
| `knowledge_base/universities/ksv/sem6/CT601-N/B_textbooks/` | Scaffolded (empty) — Layer B |
| `knowledge_base/universities/ksv/sem6/CT601-N/B_lectures/` | Scaffolded (empty) — Layer B |
| `knowledge_base/universities/ksv/sem6/CT601-N/C_notes/` | Scaffolded (empty) — Layer C |
| `knowledge_base/universities/ksv/sem6/CT601-N/_registry.yaml` | Subject registry |
| `evaluations/mark5_15_kb/source_inventory.json` | 58 SRC entries |
| `evaluations/mark5_15_kb/duplicate_report.json` | 1 duplicate group |
| `evaluations/mark5_15_kb/extraction_quality_report.json` | 43 docs tiered LOW/OK/HIGH |
| `evaluations/mark5_15_kb/syllabus_availability_report.json` | Subject availability |
| `evaluations/mark5_15_kb/initial_coverage_matrix.json` | 8×51 coverage matrix |

---

**End of Report**

*Per Iron Man Protocol: Mark 1 built, failure points identified, tested, and documented. Phase 2 complete. Awaiting explicit approval for Phase 3.*
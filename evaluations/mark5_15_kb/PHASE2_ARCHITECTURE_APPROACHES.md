# Mark 5.15 Phase 2 — Architecture & Schema Design Approaches

**Date:** 2026-12-10  
**Project:** RYUKAI Universal Knowledge Base Architecture  
**Phase:** 2 of 8 — Architecture & Schema (HARD GATE: requires approval before scaffolding)  

---

## Context from Phase 1

- **Single subject with corpus:** CT601-N (Artificial Intelligence) — 43 ingested + 15 not-ingested PDFs
- **6 Sem VI subjects without corpus:** CE602-N, CE603-N, CT604E-N, CT605A-N, CT606-N, CT607-N
- **Extraction quality:** 16 LOW, 11 OK, 16 HIGH (37% LOW — mostly scanned lecture notes)
- **Coverage:** 84.3% of 51 syllabus topics; gaps in Search (U3), Logic Inference (U5), Prolog Implementation (U7)
- **Duplicates:** 1 group (AI ch 5 doc.pdf ≡ chap 6.pdf)

---

## Design Requirements (from 25-section spec)

1. **Multi-subject/university/semester/unit/topic/textbook/notes/question-bank support** — no redesign
2. **Three content layers:** A (authoritative/syllabus), B (textbook/lecture), C (notes/question-bank)
3. **Verification statuses:** `authoritative` → `verified` → `supplementary` → `unverified`
4. **Stable ID scheme:** `SRC-*` (sources), `KB-*` (knowledge entries), subject-unit-topic codes
5. **YAML frontmatter** on every content file
6. **Directory structure** under `knowledge_base/`

---

## Approach 1: Flat Subject-Topic Directories (Recommended)

### Structure
```
knowledge_base/
├── universities/
│   └── ksv/                          # Kadi Sarva Vishwavidyalaya
│       └── sem6/
│           ├── CT601-N/              # Artificial Intelligence
│           │   ├── syllabus/         # Layer A: official syllabus
│           │   │   ├── CT601-U1.md
│           │   │   ├── CT601-U2.md
│           │   │   └── ...
│           │   ├── textbooks/        # Layer B: reference books
│           │   │   ├── rich-knight/
│           │   │   ├── russell-norvig/
│           │   │   └── ...
│           │   ├── lectures/         # Layer B: professor slides/notes
│           │   │   ├── deepali-jain/
│           │   │   └── ...
│           │   ├── notes/            # Layer C: student notes, Q-banks
│           │   │   ├── chunk-*.md
│           │   │   └── exam-papers/
│           │   └── _registry.yaml    # Source registry for this subject
│           ├── CE602-N/              # Empty but structured
│           └── ...
├── sources/                          # Canonical source registry (SRC-*)
│   ├── SRC-CT601-001.yaml
│   └── ...
└── _schema.yaml                      # Global schema definition
```

### YAML Frontmatter (per content file)
```yaml
---
source_id: SRC-CT601-012              # Links to sources/
unit: 3
topic: "A* algorithm"
layer: B                              # A | B | C
verification: verified                # authoritative | verified | supplementary | unverified
extraction_quality: HIGH              # LOW | OK | HIGH
sha256: "abc123..."
page_range: "45-52"
tags: [search, informed, heuristic]
---
```

### Source Registry Entry (`sources/SRC-CT601-012.yaml`)
```yaml
source_id: SRC-CT601-012
filename: "Unit 3.pdf"
sha256: "abc123..."
subject: CT601-N
university: ksv
semester: 6
ingested: true
extraction_status: extracted
extraction_quality: HIGH
page_count: 39
total_chars: 65299
duplicate_of: null
status_flags: []
```

### Trade-offs
| Pros | Cons |
|------|------|
| Simple, explicit hierarchy | Deep nesting (4 levels to content) |
| Maps 1:1 to syllabus units | University/semester may be overkill if single-university |
| Easy to find "all Unit 3 content" | Adding new subject = new directory tree |
| Clear layer separation (A/B/C folders) | |

---

## Approach 2: Topic-Centric Flat Index (Alternative)

### Structure
```
knowledge_base/
├── entries/                          # All KB-* entries flat
│   ├── KB-CT601-U3-T05-ASTAR.md
│   ├── KB-CT601-U5-T03-FOL.md
│   └── ...
├── topics/                           # Topic index (CT601-U3-T05.yaml)
│   ├── CT601-U1-T01.yaml
│   └── ...
├── sources/                          # Same as Approach 1
└── _schema.yaml
```

### Topic Index Entry (`topics/CT601-U3-T05.yaml`)
```yaml
topic_id: CT601-U3-T05
unit: 3
title: "A* Algorithm"
syllabus_weight: 17
layer_entries:
  - layer: A
    entries: [KB-CT601-U3-T05-SYLLABUS]
    verification: authoritative
  - layer: B
    entries: [KB-CT601-U3-T05-RUSSELL, KB-CT601-U3-T05-LECTURE]
    verification: verified
  - layer: C
    entries: [KB-CT601-U3-T05-NOTES, KB-CT601-U3-T05-QBANK]
    verification: supplementary
```

### Trade-offs
| Pros | Cons |
|------|------|
| Direct topic → content mapping | More indirection (topic index + entries) |
| Easy multi-layer aggregation per topic | Harder to browse "all Unit 3" |
| Scales to many subjects | Requires topic index maintenance |
| Natural for retrieval (topic-centric) | |

---

## Approach 3: Hybrid — Subject Trees + Topic Index (Compromise)

### Structure
```
knowledge_base/
├── universities/
│   └── ksv/
│       └── sem6/
│           ├── CT601-N/
│           │   ├── A_syllabus/         # Layer A files
│           │   ├── B_textbooks/        # Layer B files
│           │   ├── B_lectures/         # Layer B files
│           │   ├── C_notes/            # Layer C files
│           │   ├── C_qbank/            # Layer C files
│           │   ├── _topic_index.yaml   # Maps unit/topic → file globs
│           │   └── _registry.yaml
│           └── CE602-N/                # Empty structure
├── sources/
└── _schema.yaml
```

### `_topic_index.yaml` per subject
```yaml
CT601-U3:
  title: "Problem Spaces and Search"
  weight: 17
  topics:
    - id: CT601-U3-T01
      title: "State space search"
      layers:
        A: ["A_syllabus/CT601-U3-T01.md"]
        B: ["B_textbooks/russell-norvig/ch3.md", "B_lectures/deepali-jain/unit3.md"]
        C: ["C_notes/chunk-*.md"]
    - id: CT601-U3-T02
      title: "Uninformed search"
      layers:
        A: ["A_syllabus/CT601-U3-T02.md"]
        B: ["B_textbooks/rich-knight/ch4.md"]
        C: []
```

### Trade-offs
| Pros | Cons |
|------|------|
| Browse by subject/unit AND topic index | Two structures to keep in sync |
| Layer folders explicit (A/B/C) | More files per subject |
| Works for empty subjects | Slightly complex |

---

## Schema Design (Common to All)

### Global `_schema.yaml`
```yaml
version: "1.0"
layers:
  A: {name: "authoritative", description: "Official syllabus, exam specs", verification: "authoritative"}
  B: {name: "textbook_lecture", description: "Reference books, professor materials", verification: "verified"}
  C: {name: "notes_qbank", description: "Student notes, question banks, summaries", verification: "supplementary"}

verification_levels:
  - authoritative
  - verified
  - supplementary
  - unverified

extraction_quality:
  - LOW
  - OK
  - HIGH

id_schemes:
  source: "SRC-{subject}-{NNN}"        # e.g., SRC-CT601-042
  topic: "{subject}-U{unit}-T{topic}"   # e.g., CT601-U3-T05
  entry: "KB-{topic}-{layer}-{NNN}"     # e.g., KB-CT601-U3-T05-B-001

subjects:
  CT601-N: {name: "Artificial Intelligence", semester: 6, credits: 4, units: 8}
  CE602-N: {name: "Computer Networks", semester: 6, credits: 4, units: 6}
  CE603-N: {name: "...", semester: 6, credits: 4, units: 0}
  CT604E-N: {name: "...", semester: 6, credits: 3, units: 0}
  CT605A-N: {name: "...", semester: 6, credits: 3, units: 0}
  CT606-N: {name: "...", semester: 6, credits: 2, units: 0}
  CT607-N: {name: "...", semester: 6, credits: 2, units: 0}
```

---

## Gap-Filling Strategy (Phase 4 Preview)

### Priority Ingestion (15 not-ingested PDFs)
| Priority | Source ID | Filename | Quality | Covers Gaps |
|----------|-----------|----------|---------|-------------|
| 1 | SRC-CT601-057 | artificial-intelligence-by-rich-and-knight.pdf | UNKNOWN (textbook) | U1, U3, U5, U7 |
| 2 | SRC-CT601-045 | AI.5to8.pdf | UNKNOWN (units 5-8) | U5, U7, U8 |
| 3 | SRC-CT601-053 | PROF. Deepali Jain Unit 5.pdf | UNKNOWN | U5 (logic inference) |
| 4 | SRC-CT601-049 | AI_Unit 7 Prolog.pdf | UNKNOWN | U7 (implementation) |
| 5 | SRC-CT601-048 | AI_UNIT 4 Adversarial.pdf | UNKNOWN | U4 (CSP) |

### Skip / Defer
- `AI ch 5 doc.pdf` / `chap 6.pdf` — duplicate, keep one
- `CE602 - AI.pdf` — wrong curriculum, tag only
- `AI_Mid papers-2018.pdf` — image scanned (22 char/p)
- `AI_Final.pdf`, `AI_Mid.pdf` — exam papers, low priority
- `CT601N April 2022 exam.pdf` — past paper
- `CH(8)(AI)(20BECE30135).pdf` — student notes, unknown quality

---

## Decision Required

**Pick one approach for Phase 2 scaffolding:**

| Approach | Best For | My Pick |
|----------|----------|---------|
| **1. Flat Subject-Topic** | Simplicity, explicit syllabus mapping, single-university | ✅ Recommended |
| 2. Topic-Centric Flat Index | Multi-subject retrieval, topic-first queries | |
| 3. Hybrid | Both browse and retrieve, more structure | |

### Questions for You
1. **University scope:** Is KSV the only university, or will others be added? (Affects whether `universities/ksv/` is needed)
2. **Layer folder names:** `A_syllabus`/`B_textbooks`/`C_notes` vs `layer_A`/`layer_B`/`layer_C`?
3. **Topic granularity:** Current syllabus has 51 topics. Some are compound (e.g., U3 "Informed: heuristic Functions, Generate and Test, Hill Climbing..."). Split into atomic topics or keep as-is?
4. **Empty subjects:** Create full directory tree for all 7 Sem VI subjects now, or only CT601-N and scaffold others on demand?

---

**Approval required before any `knowledge_base/` scaffolding begins.**  
Reply with your approach choice and answers to the 4 questions above.
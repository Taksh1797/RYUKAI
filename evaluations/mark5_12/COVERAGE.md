# Mark 5.12 Phase 2 — Syllabus Coverage Analysis (CT601-N)

Basis: the 4-page KSV syllabus `CT601-N Artificial Intelligence.pdf`
(sha `34db5d1f2eaf…`), which defines **8 units** + a 12-experiment lab.
Mapping below is from **first-page / filename source evidence**, not from
assumption. Each line says why the file was classed where it was.

Syllabus units (min-hours / weightage):
U1 Introduction (3/6) · U2 Intelligent Agents (3/6) · U3 Problem Spaces &
Search (8/17) · U4 Adversarial Search & Game Playing (5/10) ·
U5 Knowledge & Reasoning (12/25) · U6 Knowledge Engineering (3/6) ·
U7 Introduction to PROLOG (7/15) · U8 Uncertain Knowledge & Reasoning (7/15).

## Per-unit coverage (text-bearing PDFs only — scanned files contribute nothing)

**U1 Introduction** — COVERED
- `chapter-1-what-is-ai.pdf` (17 pp): "CHAPTER-1 WHAT IS AI?".
- `901470_Chap1.ppt` — ppt, unsupported.

**U2 Intelligent Agents** — COVERED
- `Unit 2.pdf` (10 pp): "Unit 2: Intelligent Agents — PEAS Representation…" (Prof. Pravina Parmar).
- `AI Unit-2.pdf` (8 pp): "Types of AI Agents — Simple Reflex…".
- `intelligent agent.pdf` (40 pp): "Chapter 2: Intelligent Agents".
- `LPNchapter1.pdf`/`…2` — these are *Learn Prolog Now*, **not** U2; see U7.

**U3 Problem Spaces & Search** — COVERED (deepest unit)
- `Unit 3.pdf` (39 pp): "Unit-3 Problem Spaces and Search".
- `Artificial intelligence Unit 3.pdf` (15 pp): hill-climbing state-space.
- `heuristicsearchtechniques-160509111230.pdf` (22 pp): "Heuristic Search Techniques".
- `lecture-21problemreductionsearchaostarsearch…pdf` (16 pp): "Problem Reduction / AO*".
- `LPNchapter3–5` — Prolog, see U7.

**U4 Adversarial Search & Game Playing** — COVERED
- `Unit 4.pdf` (21 pp): "Unit 4 Adversarial Search and Game Playing — Minimax, alpha-beta".
- `min ma, alpha beta.pdf` (6 pp): "Mini-Max Algorithm in AI".
- `chapter8.pdf` (28 pp): "Game Playing" (a different book's chapter 8; topic match).
- `AI_UNIT 4 Adversarial search…pdf` — scanned, no text.

**U5 Knowledge & Reasoning** — PARTIALLY COVERED (text)
- `AI CH 5.pdf` (39 pp, 44 k chars): knowledge/reasoning chapter (first page
  blank; content is a U5 chapter PDF — admitted as U5 reference, no OCR).
- `AI_Extra Remaining Topics .pdf` (52 pp): "UNIT 1 … Turing Test…" —
  actually spans U1/U5 revision questions.
- `PROF. Deepali Jain [AI] Unit 5 Knowledge and Reasoning.pdf` — 64 MB,
  scanned, no text.

**U6 Knowledge Engineering** — COVERED
- `Prof.Deepali Jain [AI] UNIT-6 Knowledge Engineering.pdf` (19 pp, 11.8 k chars): frames/ontology.
- `Ontology and RDF.pdf` (5 pp): "Ontology … Semantic web and RDF".
- `chap 6.pdf` / `AI ch 5 doc.pdf` — scanned, no text (and byte-identical pair).

**U7 Introduction to PROLOG** — COVERED (richest text)
- `AI fundamentals of Prolog by Prof. Deepali Jain.pdf` (63 pp).
- `LPNchapter1–12.pdf` (*Learn Prolog Now*, Blackburn/Bos): full Prolog
  course, chapters 1–12 (facts/unification, cut, negation, dynamic DB, files).
- `intro-prol.pdf` (22 pp), `prolongtutorial-…pdf` (62 pp),
  `VISUAL PROLOG_BeginnersGuide.pdf` (275 pp), `swi.pdf` (SwiProlog manual,
  7 pp — first page garbled by font encoding, remainder has text).
- `AI_Unit 7 Introduction to Prolog .pdf` — 76 MB, scanned, no text.

**U8 Uncertain Knowledge & Reasoning** — MISSING (no text evidence)
- No file's first page or filename evidences U8 topics (Uncertainty,
  Probability, Belief Networks, Fuzzy logic). Per spec, **not invented**:
  U8 is marked *missing text material*. The `CE602` syllabus (excluded,
  different code) mentions it only as a topic line.

## Cross-unit / reference material (admitted, labelled reference)

- `lecture1423725949.pdf` (159 pp) & `lecture1428643004.pdf` (213 pp):
  generic AI lecture notes (VSSUT BCS-404). Same subject, different course —
  admitted as **reference**, not claimed to cover a specific CT601-N unit.
- `All.pdf` (112 pp, 149 k chars): "Knowledge-Based Agent…" — multi-unit AI
  notes. Admitted as reference.
- `AI_darshan.pdf` (117 pp, 221 k chars): "What is AI?" + multi-unit;
  encrypted-class but readable; admitted only if the Phase-3 fix lands.
- `Artificial Intelligence Notes.pdf` (218 pp): broad unit notes; reference.
- `AI project.pdf` (4 pp): Python tic-tac-toe (code, not theory) —
  U4/game-playing adjacent; admitted, labelled project.

## Excluded (other-subject / reference-book / no-text / unsupported)

- `CE602 - Artificial Intelligence.pdf` — different subject code (CE602/IT602).
- `artificial-intelligence-by-rich-and-knight.pdf` (123 pp) — the
  *reference book* from the syllabus bibliography; scanned → no text.
- 15 scanned PDFs (incl. all 5 `PROF. Deepali Jain` unit PDFs, `AI_UNIT 4`,
  `AI_Unit 7`, `rich-and-knight`, exam papers) — no text, no OCR.
- `swipl-w32-723.exe` — never executed. `.zip` (4 ppsx), 2 JPEGs, `~$` locks —
  unsupported / junk.

## Lab (12 experiments) — coverage

Lab experiments (Prolog + BFS/DFS/A*/TSP in Prolog) are evidenced by:
`164_ai.docx.pdf` (Prolog practical 5, 20 pp), `pdf-110415085910…pdf`
(Visual Prolog lab, 4 pp), `practical list.docx` (unsupported .docx),
`AI_midsyllabus.doc` (unsupported .doc). Prolog lab text is available via
LPN chapters + VISUAL PROLOG guide; the search-algorithm lab code is NOT in
text form.

## Distinction required by spec

**Official syllabus coverage ≠ explanatory study content.** The syllabus PDF
itself is the *official* coverage statement. The unit notes / LPN / Prolog
guides are *explanatory* content. This report maps each explanatory file to
the syllabus unit it supports; it does not assert that presence of a file
means the syllabus topic is "taught" — only that relevant study material for
that topic exists and is text-extractable.

### Import set handed to Phase 4 (text-bearing, CT601-N-relevant, ≤10 MB, not encrypted)

43 files by audit §5. After excluding the 2 VSSUT reference dumps
(lecture1423725949, lecture1428643004) and the rich-and-knight book
(scanned, already out), the Phase-4 import list is the **43** (VSSUT dumps
are admitted as reference but flagged; they stay in unless relevance says
otherwise — decision recorded in Phase 4). `All.pdf` needs a raised cap;
`AI_darshan.pdf` needs the empty-password fix.

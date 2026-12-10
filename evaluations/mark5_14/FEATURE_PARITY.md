# Mark 5.14 — Feature Parity & Interaction Inventory

Audited from `web/app.js` (377 lines) + `web/index.html` before any React code
was written. Nothing in the new frontend may drop a row from this table.

## Capabilities

| # | Capability (vanilla) | Backend call | React location |
|---|---|---|---|
| 1 | View switch: study / documents / notes / about; active nav state (`aria-current`) | UI | `Sidebar` (React Router) + `AppShell` |
| 2 | Connection status: Connected / Server error / Disconnected | `GET /api/notes` | `Sidebar` status line |
| 3 | Subject info line: `CODE • Name — N documents` or no-docs / unreachable message | `GET /api/documents` | `StudyPage` header |
| 4 | Chat submit (question ≤500); user + assistant messages; source badge; note ref `#id8`; doc provenance block (subject • filename, p.X(–Y), section); excerpt; "Open source PDF" link | `POST /api/chat` | `StudyPage` + `ChatMessage` |
| 5 | Chat failure shown inline as an error message (old `alert()` → inline, capability preserved) | — | `ChatMessage` error variant |
| 6 | Documents: lazy load on first visit; summary `Name (CODE) • N documents • M missing`; rows: filename, `code • N pages`, available / PDF missing, Open PDF link only when `pdf_present` | `GET /api/documents` | `DocumentsPage` |
| 7 | Notes list (user notes only), title + tags | `GET /api/notes?source=user` | `NotesPage` |
| 8 | Notes search: debounced (150 ms), client-side title/tags substring filter | UI | `NotesPage` + `useDebounce` |
| 9 | Create note modal: title (≤100), content (≤5000), comma-separated tags (≤10 × ≤30 enforced server-side), close on Cancel / Esc / backdrop; server errors shown (old `alert()` → inline) | `POST /api/notes` | `NoteModal` |
| 10 | Click note → jump to Study view, show its content as an assistant message (source "Study Notes", note ref) | `GET /api/notes/{id}` | `NotesPage` → `/study` router state → `StudyPage` |
| 11 | About page: static, honest description of deterministic (non-generative) behavior | UI | `AboutPage` |
| 12 | HTML-escaping of all server/user data | — | React text rendering (no `dangerouslySetInnerHTML` anywhere) |

## Interaction inventory (every element that must work)

- Sidebar: 4 nav links (route switch + active state)
- Status line: dot + text (connected / disconnected / connecting)
- Study: question input (disabled while busy), Send button (disabled when empty/busy), message log (auto-scroll)
- Chat messages: source badge, note ref chip, doc-ref block (incl. "Open source PDF" link → `/pdf/{doc_id}`)
- Documents: "Open PDF" link per present document (→ `/pdf/{doc_id}`)
- Notes: search input (debounced), "Add Note" button, note items (click **and** Enter/Space — they are `<button>`s)
- Note modal: Title input, Content textarea, Tags input, Save Note (disabled + label "Saving…" while POST), Cancel button, Esc + backdrop close
- No `href="#"` anywhere; every link points at a real route or `/pdf/` endpoint.

## Deliberate deviations (none add capability, none remove one)

- `alert()` → inline `role="alert"` error text (accessibility improvement)
- View-note prepends the note as an assistant message, same content as vanilla
- Note items are native `<button>`s (keyboard parity kept, no manual keydown handler)

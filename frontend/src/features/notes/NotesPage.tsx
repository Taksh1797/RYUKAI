import { useEffect, useMemo, useState, type KeyboardEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { fetchNote, fetchUserNotes } from '../../services/api'
import { ROUTES } from '../../services/routes'
import type { NoteMeta, StudyNoteState } from '../../types/api'
import { useDebouncedValue } from '../../hooks/useDebouncedValue'
import { NoteModal } from './NoteModal'

type NotesState =
  | { kind: 'loading' }
  | { kind: 'ready'; notes: NoteMeta[] }
  | { kind: 'failed' }

export function NotesPage() {
  const [state, setState] = useState<NotesState>({ kind: 'loading' })
  const [query, setQuery] = useState('')
  const debounced = useDebouncedValue(query, 150)
  const [modalOpen, setModalOpen] = useState(false)
  const [reloadKey, setReloadKey] = useState(0)
  const navigate = useNavigate()

  useEffect(() => {
    let cancelled = false
    fetchUserNotes()
      .then((res) => {
        if (cancelled) return
        setState(res.ok ? { kind: 'ready', notes: res.data.notes } : { kind: 'failed' })
      })
      .catch(() => {
        if (!cancelled) setState({ kind: 'failed' })
      })
    return () => {
      cancelled = true
    }
  }, [reloadKey])

  const filtered = useMemo(() => {
    if (state.kind !== 'ready') return []
    const q = debounced.trim().toLowerCase()
    if (!q) return state.notes
    return state.notes.filter(
      (n) =>
        n.title.toLowerCase().includes(q) ||
        (n.tags ?? []).some((t) => t.toLowerCase().includes(q)),
    )
  }, [state, debounced])

  // Same behavior as the vanilla viewNote: fetch the note, jump to Study,
  // and show it as an assistant message. The Study page seeds from router state.
  const openNote = async (id: string) => {
    const res = await fetchNote(id)
    if (!res.ok) return
    const n = res.data
    const detail: StudyNoteState = { title: n.title, content: n.content, noteId: n.id }
    navigate(ROUTES.study, { state: { note: detail } })
  }

  return (
    <div className="page">
      <h1>My Notes</h1>
      <div className="notes-toolbar">
        <button className="btn btn-primary" onClick={() => setModalOpen(true)}>
          Add Note
        </button>
        <input
          type="text"
          className="notes-search"
          placeholder="Search notes..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search notes"
        />
      </div>

      {state.kind === 'loading' ? (
        <p className="page-summary">Loading notes...</p>
      ) : state.kind === 'failed' ? (
        <p className="page-summary">Could not load notes (server not reachable).</p>
      ) : filtered.length === 0 ? (
        <p className="empty-state" role="status">
          {debounced.trim()
            ? `No notes match "${debounced.trim()}".`
            : 'No notes yet. Click "Add Note" to create one.'}
        </p>
      ) : (
        <ul className="notes-list">
          {filtered.map((note) => (
            <li key={note.id} style={{ listStyle: 'none' }}>
              <NoteItem note={note} onOpen={openNote} />
            </li>
          ))}
        </ul>
      )}

      {modalOpen ? (
        <NoteModal
          onClose={() => setModalOpen(false)}
          onSaved={() => {
            setModalOpen(false)
            setReloadKey((k) => k + 1)
          }}
        />
      ) : null}
    </div>
  )
}

function NoteItem({ note, onOpen }: { note: NoteMeta; onOpen: (id: string) => void }) {
  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    // Native <button> activates on Enter/Space; only stop Space's default page scroll.
    if (e.key === ' ') e.preventDefault()
  }
  return (
    <button type="button" className="note-item" onClick={() => onOpen(note.id)} onKeyDown={onKeyDown}>
      <div className="note-item-title">{note.title}</div>
      {note.tags && note.tags.length > 0 ? (
        <div className="note-item-tags">
          {note.tags.map((t, i) => (
            <span key={`${t}-${i}`} className="note-tag">
              {t}
            </span>
          ))}
        </div>
      ) : null}
    </button>
  )
}

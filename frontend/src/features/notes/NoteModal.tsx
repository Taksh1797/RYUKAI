import { useEffect, useRef, useState, type FormEvent } from 'react'
import { createPortal } from 'react-dom'
import { createNote } from '../../services/api'

export function NoteModal({ onClose, onSaved }: { onClose: () => void; onSaved: () => void }) {
  const [title, setTitle] = useState('')
  const [content, setContent] = useState('')
  const [tags, setTags] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const titleRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    titleRef.current?.focus()
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    const parsedTags = tags
      .split(',')
      .map((t) => t.trim())
      .filter((t) => t.length > 0)
    if (!title.trim() || !content.trim()) return
    setSaving(true)
    setError(null)
    const res = await createNote({ title: title.trim(), content: content.trim(), tags: parsedTags })
    setSaving(false)
    if (res.ok) {
      onSaved()
    } else {
      setError(res.error ?? 'Failed to create note')
    }
  }

  return createPortal(
    <div
      className="modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div className="modal" role="dialog" aria-modal="true" aria-label="Add Study Note">
        <h2>Add Study Note</h2>
        <form onSubmit={submit} noValidate>
          <div className="form-group">
            <label htmlFor="note-title">
              Title <span className="required" aria-hidden="true">*</span>
            </label>
            <input
              id="note-title"
              ref={titleRef}
              type="text"
              maxLength={100}
              required
              value={title}
              onChange={(e) => setTitle(e.target.value)}
            />
          </div>
          <div className="form-group">
            <label htmlFor="note-content">
              Content <span className="required" aria-hidden="true">*</span>
            </label>
            <textarea
              id="note-content"
              maxLength={5000}
              rows={6}
              required
              value={content}
              onChange={(e) => setContent(e.target.value)}
            />
          </div>
          <div className="form-group">
            <label htmlFor="note-tags">Tags (comma-separated, max 10)</label>
            <input
              id="note-tags"
              type="text"
              maxLength={300}
              placeholder="e.g., python, loops, basics"
              value={tags}
              onChange={(e) => setTags(e.target.value)}
            />
          </div>
          {error ? (
            <p className="modal-error" role="alert">
              Error: {error}
            </p>
          ) : null}
          <div className="modal-actions">
            <button type="button" className="btn btn-secondary" onClick={onClose} disabled={saving}>
              Cancel
            </button>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              {saving ? 'Saving...' : 'Save Note'}
            </button>
          </div>
        </form>
      </div>
    </div>,
    document.body,
  )
}

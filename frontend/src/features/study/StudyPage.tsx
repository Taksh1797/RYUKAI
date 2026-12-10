import { useEffect, useRef, useState, type FormEvent } from 'react'
import { useLocation } from 'react-router-dom'
import { chat, fetchDocuments } from '../../services/api'
import type { StudyNoteState } from '../../types/api'
import { ChatMessage, type ChatMessageItem } from './ChatMessage'

type SubjectState =
  | { kind: 'loading' }
  | { kind: 'ready'; text: string }
  | { kind: 'unreachable' }

function subjectLine(total: number, code: string | null, name: string | null): string {
  if (total === 0) {
    return 'No documents imported yet — ask general questions or import material first.'
  }
  return `${code ?? ''} • ${name ?? ''} — ${total} document${total === 1 ? '' : 's'}`
}

export function StudyPage() {
  const location = useLocation()
  const [messages, setMessages] = useState<ChatMessageItem[]>([])
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [subject, setSubject] = useState<SubjectState>({ kind: 'loading' })
  const inputRef = useRef<HTMLInputElement>(null)
  const sentinelRef = useRef<HTMLDivElement>(null)
  const seededRef = useRef(false)

  useEffect(() => {
    fetchDocuments().then((res) => {
      if (res.ok) {
        setSubject({ kind: 'ready', text: subjectLine(res.data.total, res.data.subject_code, res.data.subject_name) })
      } else {
        setSubject({ kind: 'unreachable' })
      }
    }).catch(() => setSubject({ kind: 'unreachable' }))
  }, [])

  // A note opened from My Notes arrives as router state.
  useEffect(() => {
    if (seededRef.current) return
    const seed = (location.state as { note?: StudyNoteState } | null)?.note
    if (seed) {
      seededRef.current = true
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `**${seed.title}**\n\n${seed.content}`,
          source: 'Study Notes',
          noteId: seed.noteId,
        },
      ])
    }
  }, [location.state])

  useEffect(() => {
    sentinelRef.current?.scrollIntoView({ block: 'end', behavior: 'smooth' })
  }, [messages.length])

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    const q = question.trim()
    if (!q || busy) return

    setMessages((prev) => [...prev, { role: 'user', content: q }])
    setQuestion('')
    setBusy(true)
    try {
      const res = await chat(q)
      if (res.ok) {
        const d = res.data
        setMessages((prev) => [
          ...prev,
          {
            role: 'assistant',
            content: d.answer,
            source: d.source,
            noteId: d.note_id ?? undefined,
            doc: d.doc ?? undefined,
            excerpt: d.excerpt ?? undefined,
          },
        ])
      } else {
        setMessages((prev) => [
          ...prev,
          { role: 'assistant', content: `Error: ${res.error}`, source: 'error' },
        ])
      }
    } finally {
      setBusy(false)
      inputRef.current?.focus()
    }
  }

  return (
    <div className="page">
      <h1>AI Study</h1>
      <p className="subject-info" role="status">
        {subject.kind === 'loading' && 'Loading subject...'}
        {subject.kind === 'ready' && subject.text}
        {subject.kind === 'unreachable' && 'Could not load subject info (server not reachable).'}
      </p>

      <section className="messages" aria-label="Chat history" role="log" aria-live="polite">
        {messages.length === 0 ? (
          <p className="empty-state">Ask a question about your study material.</p>
        ) : (
          messages.map((m, i) => <ChatMessage key={i} message={m} />)
        )}
        <div ref={sentinelRef} aria-hidden="true" />
      </section>

      <form className="chat-form" onSubmit={handleSubmit}>
        <input
          ref={inputRef}
          type="text"
          className="question-input"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question..."
          maxLength={500}
          autoComplete="off"
          disabled={busy}
          aria-label="Question"
        />
        <button type="submit" className="send-btn" disabled={busy || !question.trim()}>
          {busy ? 'Working…' : 'Send'}
        </button>
      </form>
      <p className="input-hint">Press Enter to send • Max 500 characters</p>
    </div>
  )
}

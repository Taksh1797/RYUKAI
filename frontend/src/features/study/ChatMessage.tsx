import type { NoteDoc } from '../../types/api'

export interface AssistantSeed {
  title: string
  content: string
  noteId: string
}

export interface ChatMessageItem {
  role: 'user' | 'assistant'
  content: string
  source?: string
  noteId?: string
  doc?: NoteDoc
  excerpt?: string
}

function badgeClass(source: string | undefined): string {
  if (!source) return 'badge-unknown'
  return `badge-${source.toLowerCase().replace(/\s+/g, '-')}`
}

function pagesLabel(doc: NoteDoc): string {
  return doc.page_end !== doc.page_start
    ? `p.${doc.page_start}–${doc.page_end}`
    : `p.${doc.page_start}`
}

export function ChatMessage({ message }: { message: ChatMessageItem }) {
  if (message.role === 'user') {
    return (
      <div className="message user">
        <div className="message-header">
          <span className="who">You</span>
        </div>
        <div className="message-content">{message.content}</div>
      </div>
    )
  }

  const isError = message.source?.toLowerCase() === 'error'
  const source = message.source && !isError ? message.source : undefined
  const doc = message.doc

  return (
    <div className={`message${isError ? ' error' : ''}`}>
      <div className="message-header">
        <span className={`source-badge ${badgeClass(source)}`}>{source ?? 'Unknown'}</span>
        {message.noteId ? (
          <span className="note-ref" title="Note ID">
            #{message.noteId.slice(0, 8)}
          </span>
        ) : null}
        <span className="who">Assistant</span>
      </div>
      {doc ? (
        <div className="doc-ref">
          <span className="doc-file" title={doc.filename}>
            {doc.subject_code} • {doc.filename}
          </span>
          <span className="doc-pages">{pagesLabel(doc)}</span>
          {doc.section ? <span className="doc-section">{doc.section}</span> : null}
          {doc.doc_id ? (
            <a className="doc-open" href={`/pdf/${encodeURIComponent(doc.doc_id)}`}>
              Open source PDF
            </a>
          ) : null}
        </div>
      ) : null}
      {message.excerpt ? <div className="doc-excerpt">{message.excerpt}</div> : null}
      <div className="message-content">{message.content}</div>
    </div>
  )
}

import { useEffect, useState } from 'react'
import { fetchDocuments } from '../../services/api'
import type { DocumentsData } from '../../types/api'

type DocState =
  | { kind: 'loading' }
  | { kind: 'ready'; data: DocumentsData }
  | { kind: 'failed' }

function summary(data: DocumentsData): string {
  const docs = data.documents
  if (docs.length === 0) return ''
  const missing = docs.filter((d) => !d.pdf_present).length
  let text = `${docs.length} document${docs.length === 1 ? '' : 's'}`
  if (missing > 0) text += ` • ${missing} missing from disk`
  const first = docs[0]
  const prefix = first.subject_code || first.subject_name
    ? `${first.subject_name || 'Subject'} (${first.subject_code}) • `
    : ''
  return prefix + text
}

export function DocumentsPage() {
  const [state, setState] = useState<DocState>({ kind: 'loading' })

  useEffect(() => {
    let cancelled = false
    fetchDocuments().then((res) => {
      if (cancelled) return
      setState(res.ok ? { kind: 'ready', data: res.data } : { kind: 'failed' })
    }).catch(() => {
      if (!cancelled) setState({ kind: 'failed' })
    })
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="page">
      <h1>Documents</h1>
      {state.kind === 'loading' ? (
        <p className="page-summary">Loading documents...</p>
      ) : state.kind === 'failed' ? (
        <p className="page-summary">Could not load documents (server not reachable).</p>
      ) : (
        <>
          {state.data.documents.length > 0 ? (
            <p className="page-summary">{summary(state.data)}</p>
          ) : null}
          {state.data.documents.length === 0 ? (
            <p className="empty-state">No documents imported yet.</p>
          ) : (
            <ul className="documents-list">
              {state.data.documents.map((doc) => {
                const pages = doc.page_count ? `${doc.page_count} pages` : 'pages unknown'
                return (
                  <li key={doc.doc_id} className="document-item">
                    <div className="document-info">
                      <span className="document-file">{doc.filename || 'Unknown file'}</span>
                      <span className="document-meta">
                        {doc.subject_code ? `${doc.subject_code} • ` : ''}
                        {pages}
                      </span>
                    </div>
                    <div className="document-actions">
                      <span className={`doc-status ${doc.pdf_present ? 'ok' : 'missing'}`}>
                        {doc.pdf_present ? 'available' : 'PDF missing'}
                      </span>
                      {doc.pdf_present ? (
                        <a className="btn btn-secondary doc-open" href={`/pdf/${encodeURIComponent(doc.doc_id)}`}>
                          Open PDF
                        </a>
                      ) : null}
                    </div>
                  </li>
                )
              })}
            </ul>
          )}
        </>
      )}
    </div>
  )
}

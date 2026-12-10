export interface NoteMeta {
  id: string
  title: string
  tags: string[]
  created: string
}

export interface Note extends NoteMeta {
  content: string
}

export interface NoteDoc {
  doc_id: string
  filename: string
  subject_code: string
  page_start: number
  page_end: number
  section?: string
}

export interface NoteRow {
  id: string
  title: string
  content: string
  tags: string[]
  created: string
  score: number
  matched_terms: string[]
  doc?: NoteDoc
}

export interface ApiResponse<T> {
  ok: boolean
  status: number
  data: T
  error: string | null
}

export interface DocumentsData {
  documents: DocumentMeta[]
  total: number
  subject_code: string | null
  subject_name: string | null
}

export interface DocumentMeta {
  doc_id: string
  subject_code: string
  subject_name: string
  filename: string
  sha256: string
  page_count: number
  source: string
  pdf_present: boolean
}

export interface ChatResponse {
  route: string
  answer: string
  source: string
  note_id: string | null
  doc: NoteDoc | null
  excerpt: string | null
}

export interface CreateNotePayload {
  title: string
  content: string
  tags: string[]
}

export interface NotesListResponse {
  notes: NoteMeta[]
  total: number
}

export interface SearchResponse {
  results: NoteRow[]
  query: string
  total: number
}

/** A note opened from the My Notes list, injected into the Study view. */
export interface StudyNoteState {
  title: string
  content: string
  noteId: string
}

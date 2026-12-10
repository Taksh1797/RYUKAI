import type {
  ApiResponse,
  ChatResponse,
  CreateNotePayload,
  DocumentsData,
  Note,
  NoteMeta,
  NotesListResponse,
  SearchResponse,
} from '../types/api'

/**
 * Centralized typed client for the RYUKAI Python backend.
 * Base is same-origin ('' in prod, proxied in dev). No other code calls fetch.
 */
const BASE = ''

async function request<T>(path: string, init?: RequestInit): Promise<ApiResponse<T>> {
  let res: Response
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: init?.body ? { 'Content-Type': 'application/json', ...init.headers } : undefined,
    })
  } catch {
    return { ok: false, status: 0, data: null as unknown as T, error: 'Server not reachable' }
  }

  let body: unknown
  try {
    body = await res.json()
  } catch {
    return { ok: res.ok, status: res.status, data: null as unknown as T, error: res.ok ? null : 'Invalid response from server' }
  }

  if (!res.ok) {
    const err = (body as { error?: { message?: string; code?: string } } | null)?.error
    return {
      ok: false,
      status: res.status,
      data: null as unknown as T,
      error: err?.message ?? `Request failed (${res.status})`,
    }
  }
  return { ok: true, status: res.status, data: body as T, error: null }
}

export function checkConnection(): Promise<ApiResponse<NotesListResponse>> {
  return request<NotesListResponse>('/api/notes')
}

export function fetchUserNotes(): Promise<ApiResponse<NotesListResponse>> {
  return request<NotesListResponse>('/api/notes?source=user')
}

export function fetchNote(id: string): Promise<ApiResponse<Note>> {
  return request<Note>(`/api/notes/${encodeURIComponent(id)}`)
}

export function searchNotes(q: string): Promise<ApiResponse<SearchResponse>> {
  return request<SearchResponse>(`/api/notes/search?q=${encodeURIComponent(q)}`)
}

export function createNote(payload: CreateNotePayload): Promise<ApiResponse<NoteMeta>> {
  return request<NoteMeta>('/api/notes', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function fetchDocuments(): Promise<ApiResponse<DocumentsData>> {
  return request<DocumentsData>('/api/documents')
}

export function chat(question: string): Promise<ApiResponse<ChatResponse>> {
  return request<ChatResponse>('/api/chat', {
    method: 'POST',
    body: JSON.stringify({ question }),
  })
}

export type { Note }

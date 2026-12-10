import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { NotesPage } from './NotesPage'
import type { NoteMeta } from '../../types/api'
import * as api from '../../services/api'

vi.mock('../../services/api')

const NOTES: NoteMeta[] = [
  { id: 'n1', title: 'Loops in Python', tags: ['python', 'basics'], created: '2026-01-01T00:00:00Z' },
  { id: 'n2', title: 'TCP vs UDP', tags: ['networking'], created: '2026-01-02T00:00:00Z' },
]

function list(res: { notes: NoteMeta[]; total: number }) {
  return { ok: true, status: 200, data: res, error: null }
}

function renderPage() {
  return render(
    <MemoryRouter>
      <NotesPage />
    </MemoryRouter>,
  )
}

beforeEach(() => {
  vi.restoreAllMocks()
  vi.mocked(api.fetchUserNotes).mockResolvedValue(list({ notes: NOTES, total: 2 }))
})

describe('NotesPage', () => {
  it('lists the user notes and filters them by the debounced search', async () => {
    const user = userEvent.setup()
    renderPage()

    await screen.findByText('Loops in Python')
    expect(screen.getByText('TCP vs UDP')).toBeInTheDocument()

    await user.type(screen.getByLabelText('Search notes'), 'tcp')
    await waitFor(() => expect(screen.queryByText('Loops in Python')).not.toBeInTheDocument())
    expect(screen.getByText('TCP vs UDP')).toBeInTheDocument()
  })

  it('shows an empty message when no note matches the search', async () => {
    const user = userEvent.setup()
    renderPage()
    await screen.findByText('Loops in Python')

    await user.type(screen.getByLabelText('Search notes'), 'nothing-here')
    await waitFor(() =>
      expect(screen.getByText('No notes match "nothing-here".'))
        .toBeInTheDocument(),
    )
    expect(screen.queryByText('Loops in Python')).not.toBeInTheDocument()
  })

  it('creates a note through the modal and reloads the list', async () => {
    const user = userEvent.setup()
    renderPage()
    await screen.findByText('Loops in Python')

    vi.mocked(api.createNote).mockResolvedValue({
      ok: true,
      status: 201,
      data: { id: 'n3', title: 'New note', tags: ['new'], created: '2026-01-03T00:00:00Z' },
      error: null,
    })
    // Mount already listed the 2 notes; point every further fetch at the reloaded 3-note list.
    vi.mocked(api.fetchUserNotes).mockResolvedValue(
      list({ notes: [...NOTES, { id: 'n3', title: 'New note', tags: ['new'], created: '2026-01-03T00:00:00Z' }], total: 3 }),
    )

    await user.click(screen.getByRole('button', { name: 'Add Note' }))
    await user.type(screen.getByLabelText(/Title/), 'New note')
    await user.type(screen.getByLabelText(/Content/), 'Some content')
    await user.type(screen.getByLabelText(/Tags/), 'new')
    await user.click(screen.getByRole('button', { name: 'Save Note' }))

    await waitFor(() => expect(screen.getByText('New note')).toBeInTheDocument())
    expect(api.createNote).toHaveBeenCalledWith({ title: 'New note', content: 'Some content', tags: ['new'] })
  })

  it('shows the error message when the server rejects the note', async () => {
    const user = userEvent.setup()
    renderPage()
    await screen.findByText('Loops in Python')

    vi.mocked(api.createNote).mockResolvedValue({ ok: false, status: 500, data: null as unknown as NoteMeta, error: 'Server error' })

    await user.click(screen.getByRole('button', { name: 'Add Note' }))
    await user.type(screen.getByLabelText(/Title/), 'New note')
    await user.type(screen.getByLabelText(/Content/), 'Some content')
    await user.click(screen.getByRole('button', { name: 'Save Note' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Error: Server error')
  })
})

import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { StudyPage } from './StudyPage'
import * as api from '../../services/api'

vi.mock('../../services/api')

beforeEach(() => {
  vi.restoreAllMocks()
  window.HTMLElement.prototype.scrollIntoView = vi.fn()
  vi.mocked(api.fetchDocuments).mockResolvedValue({
    ok: true,
    status: 200,
    data: { total: 2, subject_code: 'CT601', subject_name: 'Computer Networks', documents: [] },
    error: null,
  })
})

describe('StudyPage', () => {
  it('shows the imported subject line and keeps Send disabled until a question is typed', async () => {
    render(
      <MemoryRouter>
        <StudyPage />
      </MemoryRouter>,
    )
    await waitFor(() =>
      expect(screen.getByRole('status').textContent).toContain('CT601'),
    )
    expect(screen.getByRole('status').textContent).toContain('2 documents')
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled()
  })

  it('sends a question and renders the cited answer with its source PDF link', async () => {
    vi.mocked(api.chat).mockResolvedValue({
      ok: true,
      status: 200,
      data: {
        route: 'knowledge',
        answer: 'A BPE tokenizer merges frequent token pairs.',
        source: 'Imported Documents',
        note_id: null,
        doc: {
          doc_id: 'doc-abc123',
          filename: 'ct601-l12.pdf',
          subject_code: 'CT601',
          page_start: 3,
          page_end: 4,
        },
        excerpt: null,
      },
      error: null,
    })

    render(
      <MemoryRouter>
        <StudyPage />
      </MemoryRouter>,
    )

    const input = screen.getByLabelText('Question')
    fireEvent.change(input, { target: { value: 'What is a BPE tokenizer?' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))

    expect(await screen.findByText('What is a BPE tokenizer?')).toBeInTheDocument()
    expect(await screen.findByText('A BPE tokenizer merges frequent token pairs.')).toBeInTheDocument()
    expect(await screen.findByText('CT601 • ct601-l12.pdf')).toBeInTheDocument()
    expect(screen.getByText('p.3–4')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Open source PDF' })).toHaveAttribute('href', '/pdf/doc-abc123')
    await waitFor(() => expect(api.chat).toHaveBeenCalledWith('What is a BPE tokenizer?'))
  })
})

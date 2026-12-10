import { useEffect, useState } from 'react'
import { checkConnection } from '../../services/api'

type Status = 'connecting' | 'connected' | 'error' | 'disconnected'

const LABELS: Record<Status, string> = {
  connecting: 'Connecting...',
  connected: 'Connected',
  error: 'Server error',
  disconnected: 'Disconnected',
}

/** Mirrors the vanilla sidebar check: GET /api/notes once on mount. */
export function StatusIndicator() {
  const [status, setStatus] = useState<Status>('connecting')

  useEffect(() => {
    let cancelled = false
    checkConnection().then((res) => {
      if (cancelled) return
      setStatus(res.status === 0 ? 'disconnected' : res.ok ? 'connected' : 'error')
    })
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <span className="status" role="status">
      <span className={`status-dot ${status}`} aria-hidden="true" />
      {LABELS[status]}
    </span>
  )
}

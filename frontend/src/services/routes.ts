/**
 * SPA routes the Python server knows about (src/study_assistant.py SPA_ROUTES).
 * Unknown paths must 404 on the server, so the router never invents routes.
 */
export const ROUTES = {
  home: '/',
  study: '/study',
  documents: '/documents',
  notes: '/notes',
  about: '/about',
} as const

export type RouteName = keyof typeof ROUTES

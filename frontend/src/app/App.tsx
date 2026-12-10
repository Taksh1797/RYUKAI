import { Link, Navigate, Route, Routes } from 'react-router-dom'
import { Sidebar } from '../components/navigation/Sidebar'
import { StatusIndicator } from '../components/feedback/StatusIndicator'
import { ROUTES } from '../services/routes'
import { StudyPage } from '../features/study/StudyPage'
import { DocumentsPage } from '../features/documents/DocumentsPage'
import { NotesPage } from '../features/notes/NotesPage'
import { AboutPage } from '../features/about/AboutPage'

export function App() {
  return (
    <div className="app-shell">
      <header className="app-header">
        <h1 className="app-title">
          RYUKAI <span>Study Desk</span>
        </h1>
        <StatusIndicator />
      </header>
      <Sidebar />
      <main className="app-main">
        <Routes>
          <Route path={ROUTES.home} element={<Navigate to={ROUTES.study} replace />} />
          <Route path={ROUTES.study} element={<StudyPage />} />
          <Route path={ROUTES.documents} element={<DocumentsPage />} />
          <Route path={ROUTES.notes} element={<NotesPage />} />
          <Route path={ROUTES.about} element={<AboutPage />} />
          <Route
            path="*"
            element={
              <p className="empty-state">
                Page not found. <Link to={ROUTES.study}>Back to AI Study</Link>.
              </p>
            }
          />
        </Routes>
      </main>
    </div>
  )
}

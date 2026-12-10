import { BookOpen, FileText, Info, StickyNote } from 'lucide-react'
import { NavLink } from 'react-router-dom'
import { ROUTES } from '../../services/routes'

const ITEMS = [
  { to: ROUTES.study, label: 'AI Study', Icon: BookOpen },
  { to: ROUTES.documents, label: 'Documents', Icon: FileText },
  { to: ROUTES.notes, label: 'My Notes', Icon: StickyNote },
  { to: ROUTES.about, label: 'About', Icon: Info },
]

export function Sidebar() {
  return (
    <nav className="app-nav" aria-label="Sections">
      {ITEMS.map(({ to, label, Icon }) => (
        <NavLink key={to} to={to} className="nav-link">
          <Icon size={17} aria-hidden="true" />
          {label}
        </NavLink>
      ))}
    </nav>
  )
}

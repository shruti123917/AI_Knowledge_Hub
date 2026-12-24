import { Bell, LogIn, LogOut, Menu, Moon, Search, Sun, User } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useAuth } from '../context/AuthContext'
import { useSystem } from '../context/SystemContext'
import { useTheme } from '../context/ThemeContext'

export function TopNav({ onOpenMobileMenu }) {
  const [query, setQuery] = useState('')
  const [notificationsOpen, setNotificationsOpen] = useState(false)
  const navigate = useNavigate()
  const { statusData, error } = useSystem()
  const { user, isAuthenticated, signOut } = useAuth()
  const { isDark, toggleTheme } = useTheme()

  const alerts = []
  if (error) {
    alerts.push({
      id: 'backend-offline',
      title: 'Backend unreachable',
      detail: error,
      tone: 'error',
    })
  } else if (statusData) {
    if (!statusData.integrations?.database_connected) {
      alerts.push({
        id: 'database-disconnected',
        title: 'PostgreSQL database not connected',
        detail: statusData.integrations?.database_status || 'Check DATABASE_URL in backend .env.',
        tone: 'warning',
      })
    }
    if (!statusData.integrations?.supabase_configured) {
      alerts.push({
        id: 'supabase-missing',
        title: 'Supabase Auth credentials pending',
        detail: 'Configure SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in backend .env.',
        tone: 'warning',
      })
    }
    const llmConfigured =
      statusData.integrations?.llm_configured ?? statusData.integrations?.openrouter_configured
    if (!llmConfigured) {
      alerts.push({
        id: 'llm-missing',
        title: 'LLM API credentials pending',
        detail:
          'Configure GROQ_API_KEY + GROQ_MODEL (primary) or OPENROUTER_API_KEY (fallback) in backend .env.',
        tone: 'warning',
      })
    }
  }

  function handleSearchSubmit(event) {
    event.preventDefault()
    const trimmed = query.trim()
    if (!trimmed) {
      navigate('/search')
      return
    }
    navigate(`/search?q=${encodeURIComponent(trimmed)}`)
  }

  return (
    <header className="sticky top-0 z-20 flex h-16 shrink-0 items-center justify-between gap-4 border-b border-slate-200 bg-[#F7F5F0] px-4 sm:px-6">
      <div className="flex flex-1 items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          className="rounded-lg p-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900 lg:hidden"
          aria-label="Open navigation"
        >
          <Menu className="h-5 w-5" />
        </button>

        <form onSubmit={handleSearchSubmit} className="relative w-full max-w-md">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search documents, concepts, or citations..."
            aria-label="Global search"
            className="w-full rounded-lg border border-slate-200 bg-[#FCFBF8] py-2 pl-9 pr-3 text-sm text-slate-900 placeholder-slate-400 transition-colors focus:border-indigo-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500/15"
          />
        </form>
      </div>

      <div className="flex items-center gap-2 sm:gap-3">
        <button
          type="button"
          onClick={toggleTheme}
          aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
          title={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
          className="rounded-lg border border-slate-200 bg-white p-2 text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900"
        >
          {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>

        <div className="relative">
          <button
            type="button"
            onClick={() => setNotificationsOpen((prev) => !prev)}
            className="relative rounded-lg border border-slate-200 bg-white p-2 text-slate-600 hover:bg-slate-50 hover:text-slate-900"
            aria-label="Notifications"
          >
            <Bell className="h-4 w-4" />
            {alerts.length > 0 && (
              <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-amber-500" />
            )}
          </button>

          {notificationsOpen && (
            <div className="absolute right-0 mt-2 w-80 rounded-xl border border-slate-200 bg-white p-3 shadow-lg">
              <div className="mb-2 flex items-center justify-between border-b border-slate-100 pb-2">
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  System Notifications
                </p>
                <span className="text-xs text-slate-400">{alerts.length} active</span>
              </div>
              {alerts.length === 0 ? (
                <p className="py-3 text-xs text-slate-600">
                  All configured services are healthy.
                </p>
              ) : (
                <ul className="space-y-2">
                  {alerts.map((alert) => (
                    <li
                      key={alert.id}
                      className="rounded-lg border border-slate-200 bg-slate-50 p-2.5"
                    >
                      <p className="text-xs font-semibold text-slate-900">{alert.title}</p>
                      <p className="mt-0.5 text-xs text-slate-600">{alert.detail}</p>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        {isAuthenticated ? (
          <div className="flex items-center gap-2">
            <div className="flex items-center gap-2.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5">
              <div className="flex h-7 w-7 items-center justify-center rounded-full bg-indigo-100 text-indigo-700">
                <User className="h-4 w-4" />
              </div>
              <div className="hidden max-w-[160px] text-left sm:block">
                <p className="truncate text-xs font-semibold leading-none text-slate-900">
                  {user?.email || 'Authenticated User'}
                </p>
                <p className="mt-0.5 text-[11px] leading-none text-emerald-600">Supabase Auth</p>
              </div>
            </div>
            <button
              type="button"
              onClick={signOut}
              title="Sign out"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50 hover:text-slate-900"
            >
              <LogOut className="h-3.5 w-3.5" />
              <span className="hidden md:inline">Sign Out</span>
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => navigate('/documents')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
          >
            <LogIn className="h-3.5 w-3.5" />
            <span>Sign In</span>
          </button>
        )}
      </div>
    </header>
  )
}

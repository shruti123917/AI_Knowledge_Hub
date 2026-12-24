import { BrainCircuit, X } from 'lucide-react'
import { NavLink } from 'react-router-dom'
import { useSystem } from '../context/SystemContext'
import { SIDEBAR_NAV_ITEMS } from '../utils/navigation'

export function Sidebar({ mobileOpen, onClose }) {
  const { statusData, loading, error } = useSystem()

  const backendLabel = loading
    ? 'Checking API...'
    : error
      ? 'API Disconnected'
      : `API Online · v${statusData?.version || '0.1.0'}`

  const dotClass = loading
    ? 'bg-amber-400'
    : error
      ? 'bg-rose-500'
      : 'bg-emerald-500'

  const sidebarContent = (
    <div className="flex h-full flex-col border-r border-slate-200 bg-[#F2EFE8]">
      <div className="flex h-16 items-center justify-between border-b border-slate-200 px-5">
        <NavLink to="/" onClick={onClose} className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-white">
            <BrainCircuit className="h-5 w-5" />
          </div>
          <div>
            <p className="font-serif text-base font-semibold leading-tight text-slate-900">AI Knowledge Hub</p>
            <p className="text-[11px] font-medium text-slate-500">Document &amp; Research Agent</p>
          </div>
        </NavLink>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900 lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4" aria-label="Primary navigation">
        {SIDEBAR_NAV_ITEMS.map((item) => {
          const Icon = item.icon
          return (
            <NavLink
              key={item.id}
              to={item.path}
              end={item.path === '/'}
              onClick={onClose}
              className={({ isActive }) =>
                `flex items-center justify-between rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-indigo-50 text-indigo-700'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`
              }
            >
              <span className="flex items-center gap-3">
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </span>
            </NavLink>
          )
        })}
      </nav>

      <div className="border-t border-slate-200 p-4">
        <div className="flex items-center gap-2.5 rounded-lg border border-slate-200 bg-[#FCFBF8] px-3 py-2">
          <span className={`h-2 w-2 shrink-0 rounded-full ${dotClass}`} />
          <span className="truncate text-xs font-medium text-slate-700">{backendLabel}</span>
        </div>
      </div>
    </div>
  )

  return (
    <>
      <aside className="hidden w-64 shrink-0 lg:block">{sidebarContent}</aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/30"
            onClick={onClose}
            aria-hidden="true"
          />
          <aside className="relative z-50 w-64 max-w-[80vw]">{sidebarContent}</aside>
        </div>
      )}
    </>
  )
}

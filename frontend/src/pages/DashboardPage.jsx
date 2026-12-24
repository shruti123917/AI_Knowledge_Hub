import {
  AlertCircle,
  BookMarked,
  CheckCircle2,
  Database,
  FileSearch,
  Files,
  FileText,
  FolderKanban,
  FolderOpen,
  MessageSquareText,
  Microscope,
  RefreshCw,
} from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { StatCard } from '../components/StatCard'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { useSystem } from '../context/SystemContext'
import { dashboardApi } from '../services/api'

const QUICK_ACTIONS = [
  {
    title: 'Manage Documents & Collections',
    description: 'Browse Supabase document metadata, filter by category, and organize collections.',
    to: '/documents',
    icon: Files,
  },
  {
    title: 'Ask AI Chat',
    description: 'Query your knowledge base with grounded source citations.',
    to: '/chat',
    icon: MessageSquareText,
  },
  {
    title: 'Smart Search',
    description: 'Run semantic and keyword search across indexed chunks.',
    to: '/search',
    icon: FileSearch,
  },
  {
    title: 'Research Intelligence',
    description: 'Extract methodologies, datasets, results, and paper comparisons.',
    to: '/research',
    icon: Microscope,
  },
]

const STATUS_BADGE_MAP = {
  completed: 'success',
  processed: 'success',
  processing: 'info',
  uploaded: 'neutral',
  pending: 'warning',
  failed: 'error',
}

export function DashboardPage() {
  const { statusData, loading: systemLoading, error: systemError, refresh: refreshSystem } = useSystem()
  const { accessToken, isAuthenticated, authLoading } = useAuth()

  const [summary, setSummary] = useState(null)
  const [summaryLoading, setSummaryLoading] = useState(false)
  const [summaryError, setSummaryError] = useState(null)

  const loadSummary = useCallback(async () => {
    if (!accessToken) {
      setSummary(null)
      return
    }
    setSummaryLoading(true)
    setSummaryError(null)
    try {
      const data = await dashboardApi.getSummary(accessToken)
      setSummary(data)
    } catch (err) {
      setSummaryError(err.message || 'Failed to load dashboard summary.')
    } finally {
      setSummaryLoading(false)
    }
  }, [accessToken])

  useEffect(() => {
    if (!authLoading && isAuthenticated) {
      loadSummary()
    } else if (!isAuthenticated) {
      setSummary(null)
      setSummaryError(null)
    }
  }, [authLoading, isAuthenticated, loadSummary])

  function handleRefreshAll() {
    refreshSystem()
    if (isAuthenticated) {
      loadSummary()
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Dashboard"
        description="Overview of your personal knowledge base, Supabase database status, and collections."
        actions={
          <button
            type="button"
            onClick={handleRefreshAll}
            disabled={systemLoading || summaryLoading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 shadow-sm hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw className={`h-4 w-4 ${systemLoading || summaryLoading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        }
      />

      {systemError ? (
        <div className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
          <div>
            <p className="font-semibold">FastAPI backend is not reachable</p>
            <p className="mt-0.5 text-rose-700">
              {systemError} Start the backend server on port 8000 and click Refresh.
            </p>
          </div>
        </div>
      ) : statusData ? (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-[#FCFBF8] px-4 py-3">
          <div className="flex items-center gap-2.5 text-sm">
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            <span className="font-medium text-slate-900">
              Backend connected ({statusData.app_name} v{statusData.version})
            </span>
            <StatusBadge variant="neutral">{statusData.environment}</StatusBadge>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge variant={statusData.integrations.database_connected ? 'success' : 'warning'}>
              <Database className="h-3 w-3" />
              PostgreSQL: {statusData.integrations.database_connected ? 'Connected' : 'Disconnected'}
            </StatusBadge>
            <StatusBadge variant={statusData.integrations.supabase_configured ? 'success' : 'warning'}>
              Supabase Auth: {statusData.integrations.supabase_configured ? 'Configured' : 'Pending'}
            </StatusBadge>
          </div>
        </div>
      ) : null}

      {!authLoading && !isAuthenticated ? (
        <AuthPromptCard
          title="Sign in to view your Dashboard metrics"
          subtitle="Connect with your Supabase account to fetch live document counts, collections, and recent activity."
        />
      ) : (
        <>
          {summaryError && (
            <div className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900">
              <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
              <div>
                <p className="font-semibold">Could not load dashboard metrics</p>
                <p className="mt-0.5 text-rose-700">{summaryError}</p>
              </div>
            </div>
          )}

          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              title="Total Documents"
              value={summaryLoading ? '…' : String(summary?.total_documents ?? 0)}
              subtitle="Stored in Supabase PostgreSQL"
              icon={Files}
              accent="indigo"
            />
            <StatCard
              title="Research Papers"
              value={summaryLoading ? '…' : String(summary?.research_papers_count ?? 0)}
              subtitle="Academic paper category"
              icon={BookMarked}
              accent="blue"
            />
            <StatCard
              title="Study Notes"
              value={summaryLoading ? '…' : String(summary?.notes_count ?? 0)}
              subtitle="Personal notes & revisions"
              icon={FileText}
              accent="slate"
            />
            <StatCard
              title="Collections"
              value={summaryLoading ? '…' : String(summary?.total_collections ?? 0)}
              subtitle="Organized topic folders"
              icon={FolderKanban}
              accent="emerald"
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-3">
            <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5 lg:col-span-2">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h2 className="font-serif text-lg font-semibold text-slate-900">Quick Actions</h2>
                  <p className="text-xs text-slate-500">Jump directly into a workspace module</p>
                </div>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                {QUICK_ACTIONS.map((action) => {
                  const Icon = action.icon
                  return (
                    <Link
                      key={action.title}
                      to={action.to}
                      className="group rounded-xl border border-slate-200 bg-slate-50/50 p-4 transition-colors hover:border-indigo-200 hover:bg-indigo-50/40"
                    >
                      <div className="flex items-center gap-3">
                        <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-white text-indigo-600 group-hover:border-indigo-200">
                          <Icon className="h-4 w-4" />
                        </div>
                        <h3 className="text-sm font-semibold text-slate-900">{action.title}</h3>
                      </div>
                      <p className="mt-2.5 text-xs leading-relaxed text-slate-600">
                        {action.description}
                      </p>
                    </Link>
                  )
                })}
              </div>

              <div className="mt-6 border-t border-slate-100 pt-5">
                <h3 className="text-sm font-semibold text-slate-900">Category Distribution</h3>
                {summaryLoading ? (
                  <p className="mt-2 text-xs text-slate-500">Loading categories...</p>
                ) : summary?.category_distribution?.length ? (
                  <div className="mt-3 grid gap-2 sm:grid-cols-2">
                    {summary.category_distribution.map((item) => (
                      <div
                        key={item.category}
                        className="flex items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs"
                      >
                        <span className="font-medium text-slate-700">{item.category}</span>
                        <span className="font-semibold text-slate-900">{item.count}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    No documents categorized yet.
                  </p>
                )}
              </div>
            </section>

            <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h2 className="font-serif text-lg font-semibold text-slate-900">Recent Documents</h2>
                  <p className="text-xs text-slate-500">Latest files in your Supabase library</p>
                </div>
                <Link to="/documents" className="text-xs font-medium text-indigo-600 hover:text-indigo-700">
                  View all
                </Link>
              </div>

              {summaryLoading ? (
                <div className="py-10 text-center text-sm text-slate-500">Loading documents...</div>
              ) : summary?.recent_documents?.length ? (
                <ul className="space-y-2.5">
                  {summary.recent_documents.map((doc) => (
                    <li
                      key={doc.id}
                      className="rounded-lg border border-slate-200 bg-slate-50/70 p-3"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <p className="truncate text-sm font-medium text-slate-900">{doc.title}</p>
                        <StatusBadge variant={STATUS_BADGE_MAP[doc.processing_status] || 'neutral'}>
                          {doc.processing_status}
                        </StatusBadge>
                      </div>
                      <div className="mt-1.5 flex items-center justify-between text-xs text-slate-500">
                        <span className="uppercase">{doc.file_type}</span>
                        <span>{new Date(doc.created_at).toLocaleDateString()}</span>
                      </div>
                    </li>
                  ))}
                </ul>
              ) : (
                <EmptyState
                  icon={FolderOpen}
                  title="No documents found"
                  description="Your Supabase documents table currently has no records for your account."
                />
              )}
            </section>
          </div>
        </>
      )}
    </div>
  )
}

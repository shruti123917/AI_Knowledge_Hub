import { RefreshCw, Server, ShieldCheck } from 'lucide-react'
import { PageHeader } from '../components/PageHeader'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { useSystem } from '../context/SystemContext'

export function SettingsPage() {
  const { statusData, loading, error, refresh } = useSystem()
  const { authConfigured, isAuthenticated, user } = useAuth()

  return (
    <div className="space-y-6">
      <PageHeader
        title="Settings"
        description="Runtime configuration, live PostgreSQL connectivity, and Supabase Auth status."
        actions={
          <button
            type="button"
            onClick={refresh}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 shadow-sm hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            Sync Backend Config
          </button>
        }
      />

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
          <div className="mb-4 flex items-center gap-2.5">
            <Server className="h-5 w-5 text-indigo-600" />
            <h2 className="font-serif text-lg font-semibold text-slate-900">Backend Configuration</h2>
          </div>

          {loading && !statusData ? (
            <p className="text-sm text-slate-500">Loading settings...</p>
          ) : statusData ? (
            <dl className="divide-y divide-slate-100 text-sm">
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Application</dt>
                <dd className="font-medium text-slate-900">{statusData.app_name}</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Version</dt>
                <dd className="font-medium text-slate-900">v{statusData.version}</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Environment</dt>
                <dd className="font-medium text-slate-900">{statusData.environment}</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">API Prefix</dt>
                <dd className="font-mono text-xs font-medium text-slate-900">
                  {statusData.api_prefix}
                </dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Max Upload Size</dt>
                <dd className="font-medium text-slate-900">{statusData.max_upload_size_mb} MB</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Allowed Extensions</dt>
                <dd className="font-mono text-xs text-slate-900">
                  {statusData.allowed_extensions.join(', ')}
                </dd>
              </div>
            </dl>
          ) : (
            <p className="text-sm text-slate-500">Backend configuration unavailable.</p>
          )}
        </section>

        <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
          <div className="mb-4 flex items-center gap-2.5">
            <ShieldCheck className="h-5 w-5 text-indigo-600" />
            <h2 className="font-serif text-lg font-semibold text-slate-900">Database &amp; AI Integrations</h2>
          </div>

          {statusData ? (
            <dl className="divide-y divide-slate-100 text-sm">
              <div className="flex items-center justify-between gap-4 py-2.5">
                <dt className="text-slate-500">PostgreSQL Database</dt>
                <dd className="flex items-center gap-2">
                  <StatusBadge
                    variant={
                      statusData.integrations.database_connected
                        ? 'success'
                        : statusData.integrations.database_configured
                          ? 'error'
                          : 'warning'
                    }
                  >
                    {statusData.integrations.database_connected
                      ? 'Connected'
                      : statusData.integrations.database_configured
                        ? 'Connection Failed'
                        : 'Not Configured'}
                  </StatusBadge>
                </dd>
              </div>
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-slate-500">Database Status</dt>
                <dd className="text-right text-xs text-slate-700">
                  {statusData.integrations.database_status}
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-slate-500">Backend Supabase Auth</dt>
                <dd>
                  <StatusBadge
                    variant={statusData.integrations.supabase_configured ? 'success' : 'warning'}
                  >
                    {statusData.integrations.supabase_configured ? 'Configured' : 'Not Configured'}
                  </StatusBadge>
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-slate-500">Frontend Auth Session</dt>
                <dd className="flex items-center gap-2">
                  <StatusBadge
                    variant={
                      isAuthenticated ? 'success' : authConfigured ? 'neutral' : 'warning'
                    }
                  >
                    {isAuthenticated
                      ? user?.email || 'Signed In'
                      : authConfigured
                        ? 'Signed Out'
                        : 'Client Keys Missing'}
                  </StatusBadge>
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-slate-500">Primary LLM Provider</dt>
                <dd className="flex items-center gap-2">
                  <span className="font-mono text-xs uppercase text-slate-700">
                    {statusData.integrations.llm_provider || 'groq'}
                  </span>
                  <StatusBadge
                    variant={
                      (statusData.integrations.llm_configured ??
                        statusData.integrations.openrouter_configured)
                        ? 'success'
                        : 'warning'
                    }
                  >
                    {(statusData.integrations.llm_configured ??
                      statusData.integrations.openrouter_configured)
                      ? 'Configured'
                      : 'Not Configured'}
                  </StatusBadge>
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-slate-500">Groq LLM API</dt>
                <dd className="flex items-center gap-2">
                  {statusData.integrations.llm_cooldown_active && (
                    <StatusBadge variant="warning">Cooldown</StatusBadge>
                  )}
                  <StatusBadge
                    variant={statusData.integrations.groq_configured ? 'success' : 'neutral'}
                  >
                    {statusData.integrations.groq_configured ? 'Configured' : 'Not Configured'}
                  </StatusBadge>
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-slate-500">OpenRouter Fallback API</dt>
                <dd>
                  <StatusBadge
                    variant={statusData.integrations.openrouter_configured ? 'success' : 'warning'}
                  >
                    {statusData.integrations.openrouter_configured ? 'Configured' : 'Not Configured'}
                  </StatusBadge>
                </dd>
              </div>
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-slate-500">Active LLM Model</dt>
                <dd className="truncate font-mono text-xs text-slate-900">
                  {statusData.integrations.llm_model || statusData.integrations.openrouter_model}
                </dd>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 py-2.5">
                <dt className="shrink-0 text-slate-500">Embedding Model</dt>
                <dd className="flex min-w-0 max-w-full items-center gap-2">
                  <span className="min-w-0 truncate font-mono text-xs text-slate-900">
                    {statusData.integrations.embedding_model}
                  </span>
                  <span className="shrink-0">
                    <StatusBadge
                      variant={statusData.integrations.embedding_model_loaded ? 'success' : 'neutral'}
                    >
                      {statusData.integrations.embedding_model_loaded ? 'Loaded' : 'Lazy'}
                    </StatusBadge>
                  </span>
                </dd>
              </div>
            </dl>
          ) : (
            <p className="text-sm text-slate-500">
              Start the backend server to inspect integration status.
            </p>
          )}
        </section>
      </div>
    </div>
  )
}

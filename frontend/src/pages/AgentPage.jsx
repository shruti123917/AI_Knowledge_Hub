import {
  AlertCircle,
  AlertTriangle,
  Bot,
  CheckCircle2,
  CheckSquare,
  ChevronDown,
  ChevronUp,
  Clock,
  FileText,
  Layers,
  ListChecks,
  Loader2,
  MessageSquarePlus,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Trash2,
  Wrench,
} from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { CitationList } from '../components/CitationList'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { agentApi, documentsApi } from '../services/api'

const DEFAULT_TIMELINE = [
  { stage: 'understanding', label: 'Understanding query', status: 'pending', detail: '' },
  { stage: 'planning', label: 'Planning research', status: 'pending', detail: '' },
  { stage: 'retrieving', label: 'Searching documents', status: 'pending', detail: '' },
  { stage: 'evaluating', label: 'Evaluating evidence', status: 'pending', detail: '' },
  { stage: 'refining', label: 'Refining research', status: 'pending', detail: '' },
  { stage: 'synthesizing', label: 'Generating report', status: 'pending', detail: '' },
  { stage: 'validating', label: 'Validating citations', status: 'pending', detail: '' },
]

const FOLLOWUP_PRESETS = [
  {
    label: 'Refine findings',
    query: 'Refine the previous findings with deeper supporting evidence and highlight any remaining gaps.',
    reportOnly: false,
  },
  {
    label: 'Compare evidence',
    query: 'Compare the evidence discovered across all referenced documents, noting agreements and contradictions.',
    reportOnly: false,
  },
  {
    label: 'Explain limitations',
    query: 'Provide a deeper explanation of the limitations, unsupported claims, and open research gaps.',
    reportOnly: false,
  },
  {
    label: 'New report from findings',
    query: 'Generate a refined, concise research report strictly synthesized from the previously collected evidence.',
    reportOnly: true,
  },
]

function sessionStatusVariant(statusValue) {
  if (statusValue === 'completed') return 'success'
  if (statusValue === 'insufficient_evidence') return 'warning'
  if (statusValue === 'failed') return 'danger'
  return 'neutral'
}

function complexityVariant(complexity) {
  if (complexity === 'complex') return 'warning'
  if (complexity === 'simple') return 'success'
  return 'neutral'
}

function agreementBadge(agreementType) {
  switch (agreementType) {
    case 'corroborated':
      return { variant: 'success', label: 'Multi-Doc Corroborated' }
    case 'contradictory':
      return { variant: 'danger', label: 'Contradictory' }
    case 'gap':
      return { variant: 'warning', label: 'Evidence Gap' }
    default:
      return { variant: 'neutral', label: 'Single Source' }
  }
}

function evidenceTypeBadge(evidenceType) {
  if (evidenceType === 'interpretation') return { variant: 'warning', label: 'Interpretation' }
  if (evidenceType === 'hypothesis') return { variant: 'neutral', label: 'Hypothesis' }
  return { variant: 'success', label: 'Fact' }
}

function toolStatusVariant(toolStatus) {
  if (toolStatus === 'success') return 'success'
  if (toolStatus === 'empty') return 'warning'
  if (toolStatus === 'error' || toolStatus === 'blocked') return 'danger'
  return 'neutral'
}

export function AgentPage() {
  const { accessToken, isAuthenticated, authLoading } = useAuth()

  const [documents, setDocuments] = useState([])
  const [selectedDocIds, setSelectedDocIds] = useState([])
  const [query, setQuery] = useState('')
  const [maxIterations, setMaxIterations] = useState(3)
  const [reusePreviousEvidence, setReusePreviousEvidence] = useState(true)

  const [sessions, setSessions] = useState([])
  const [activeSession, setActiveSession] = useState(null)
  const [selectedTurnIndex, setSelectedTurnIndex] = useState(0)

  const [loadingWorkspace, setLoadingWorkspace] = useState(false)
  const [loadingSession, setLoadingSession] = useState(false)
  const [running, setRunning] = useState(false)
  const [liveTimeline, setLiveTimeline] = useState(null)
  const [livePlan, setLivePlan] = useState(null)
  const [liveEvidenceCount, setLiveEvidenceCount] = useState(null)
  const [liveComplexity, setLiveComplexity] = useState(null)
  const [liveSubquestions, setLiveSubquestions] = useState([])
  const [liveToolCalls, setLiveToolCalls] = useState([])
  const [liveEvaluation, setLiveEvaluation] = useState(null)
  const [liveIteration, setLiveIteration] = useState(0)
  const [highlightedSource, setHighlightedSource] = useState(null)
  const [showToolLog, setShowToolLog] = useState(true)
  const [error, setError] = useState(null)

  const highlightTimerRef = useRef(null)
  const abortControllerRef = useRef(null)

  useEffect(() => {
    return () => {
      if (highlightTimerRef.current) clearTimeout(highlightTimerRef.current)
      if (abortControllerRef.current) abortControllerRef.current.abort()
    }
  }, [])

  function handleStopResearch() {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
  }

  const loadWorkspace = useCallback(async () => {
    if (!accessToken) return
    setLoadingWorkspace(true)
    setError(null)
    try {
      const [docsRes, sessionsRes] = await Promise.all([
        documentsApi.list({ limit: 100 }, accessToken),
        agentApi.listSessions(accessToken),
      ])
      const completed = (docsRes.items || []).filter((doc) =>
        ['completed', 'processed'].includes(doc.processing_status),
      )
      setDocuments(completed)
      setSessions(sessionsRes.items || [])
    } catch (err) {
      setError(err.message || 'Failed to load Research Agent workspace.')
    } finally {
      setLoadingWorkspace(false)
    }
  }, [accessToken])

  useEffect(() => {
    if (!authLoading && isAuthenticated) {
      loadWorkspace()
    }
  }, [authLoading, isAuthenticated, loadWorkspace])

  function resetLiveState() {
    setLiveTimeline(null)
    setLivePlan(null)
    setLiveEvidenceCount(null)
    setLiveComplexity(null)
    setLiveSubquestions([])
    setLiveToolCalls([])
    setLiveEvaluation(null)
    setLiveIteration(0)
  }

  function jumpToSource(sourceNumber) {
    if (!sourceNumber) return
    setHighlightedSource(sourceNumber)
    const el = document.getElementById(`evidence-source-${sourceNumber}`)
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
    if (highlightTimerRef.current) clearTimeout(highlightTimerRef.current)
    highlightTimerRef.current = setTimeout(() => setHighlightedSource(null), 2600)
  }

  function toggleDoc(docId) {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    )
  }

  function handleStartFreshSession() {
    setActiveSession(null)
    setSelectedTurnIndex(0)
    resetLiveState()
    setError(null)
  }

  async function handleSelectSession(sessionId) {
    if (!accessToken || running) return
    setLoadingSession(true)
    setError(null)
    try {
      const detail = await agentApi.getSession(sessionId, accessToken)
      setActiveSession(detail)
      setSelectedTurnIndex(Math.max(0, (detail.turns?.length || 1) - 1))
      setSelectedDocIds(detail.document_ids || [])
      resetLiveState()
    } catch (err) {
      setError(err.message || 'Failed to load research session details.')
    } finally {
      setLoadingSession(false)
    }
  }

  async function handleDeleteSession(event, sessionId) {
    event.stopPropagation()
    if (!accessToken || running) return
    setError(null)
    try {
      await agentApi.removeSession(sessionId, accessToken)
      setSessions((prev) => prev.filter((s) => s.session_id !== sessionId))
      if (activeSession?.session_id === sessionId) {
        handleStartFreshSession()
      }
    } catch (err) {
      setError(err.message || 'Failed to delete research session.')
    }
  }

  async function executeResearch(trimmedQuery, { reportOnly = false } = {}) {
    if (trimmedQuery.length < 3 || running || !accessToken) return

    setRunning(true)
    setError(null)
    setLiveTimeline(DEFAULT_TIMELINE)
    setLivePlan(null)
    setLiveEvidenceCount(null)
    setLiveComplexity(null)
    setLiveSubquestions([])
    setLiveToolCalls([])
    setLiveEvaluation(null)
    setLiveIteration(0)

    const isContinuation = Boolean(activeSession?.session_id)
    const scopePayload = isContinuation
      ? {
          query: trimmedQuery,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
          max_iterations: maxIterations,
          reuse_previous_evidence: reportOnly ? true : reusePreviousEvidence,
          report_only: reportOnly,
        }
      : {
          query: trimmedQuery,
          scope_type:
            selectedDocIds.length === 1
              ? 'document'
              : selectedDocIds.length > 1
                ? 'documents'
                : 'all',
          scope_id: selectedDocIds.length === 1 ? selectedDocIds[0] : null,
          document_ids: selectedDocIds,
          max_iterations: maxIterations,
        }

    const controller = new AbortController()
    abortControllerRef.current = controller
    let completedSession = null
    try {
      const callbacks = {
        signal: controller.signal,
        onProgress: (prog) => {
          if (prog.timeline) setLiveTimeline(prog.timeline)
          if (prog.plan) setLivePlan(prog.plan)
          if (prog.complexity) setLiveComplexity(prog.complexity)
          if (Array.isArray(prog.subquestions)) setLiveSubquestions(prog.subquestions)
          if (prog.evidence_count !== null && prog.evidence_count !== undefined) {
            setLiveEvidenceCount(prog.evidence_count)
          }
          if (Array.isArray(prog.tool_calls) && prog.tool_calls.length > 0) {
            setLiveToolCalls((prev) => [...prev, ...prog.tool_calls])
          }
          if (prog.evaluation) setLiveEvaluation(prog.evaluation)
          if (typeof prog.iteration_count === 'number') setLiveIteration(prog.iteration_count)
        },
        onComplete: (sessionData) => {
          completedSession = sessionData
        },
      }

      if (isContinuation) {
        await agentApi.streamContinueSession(activeSession.session_id, scopePayload, accessToken, callbacks)
      } else {
        await agentApi.streamResearch(scopePayload, accessToken, callbacks)
      }

      if (completedSession) {
        setActiveSession(completedSession)
        setSelectedTurnIndex(Math.max(0, (completedSession.turns?.length || 1) - 1))
        setQuery('')
        const refreshed = await agentApi.listSessions(accessToken)
        setSessions(refreshed.items || [])
      }
    } catch (err) {
      if (err?.name === 'AbortError') {
        setError('Research run stopped by user.')
      } else {
        setError(err.message || 'Research agent execution failed.')
      }
      try {
        const refreshed = await agentApi.listSessions(accessToken)
        setSessions(refreshed.items || [])
        if (activeSession?.session_id) {
          const updated = await agentApi.getSession(activeSession.session_id, accessToken)
          setActiveSession(updated)
          setSelectedTurnIndex(Math.max(0, (updated.turns?.length || 1) - 1))
        }
      } catch {
        // ignore secondary refresh failure
      }
    } finally {
      abortControllerRef.current = null
      setRunning(false)
      resetLiveState()
    }
  }

  function handleRunResearch(event) {
    event.preventDefault()
    executeResearch(query.trim())
  }

  if (!authLoading && !isAuthenticated) {
    return (
      <div className="space-y-6">
        <PageHeader
          eyebrow="LangGraph Agent"
          title="Intelligent Research Assistant"
          description="Sign in to run adaptive multi-step research, cross-document comparison, evidence evaluation, and cited synthesis."
        />
        <AuthPromptCard message="Sign in to launch multi-step LangGraph research workflows and view saved sessions." />
      </div>
    )
  }

  const turns = activeSession?.turns || []
  const activeTurn = turns[selectedTurnIndex] || turns[turns.length - 1] || null
  const displayTimeline = running
    ? liveTimeline || DEFAULT_TIMELINE
    : activeTurn?.timeline || DEFAULT_TIMELINE
  const displayPlan = running && livePlan ? livePlan : activeTurn?.plan || []
  const displayComplexity = running ? liveComplexity : activeTurn?.complexity || null
  const displaySubquestions = running ? liveSubquestions : activeTurn?.subquestions || []
  const displayToolCalls = running ? liveToolCalls : activeTurn?.tool_calls || []
  const displayEvaluation = running ? liveEvaluation : activeTurn?.evaluation_summary || null
  const displayEvidence = activeTurn?.evidence || []
  const displayReport = activeTurn?.report || null
  const displayMetrics = activeTurn?.metrics || null
  const activeTimelineStep = displayTimeline.find((s) => s.status === 'active')
  const completedStepsCount = displayTimeline.filter((s) => s.status === 'completed').length

  const comparativeDocs =
    displayReport?.comparative_analysis?.length > 0
      ? Array.from(
          new Set(
            displayReport.comparative_analysis.flatMap((row) =>
              Object.keys(row.comparisons || {}),
            ),
          ),
        )
      : []

  const contradictionsList =
    displayReport?.contradictions?.length > 0
      ? displayReport.contradictions
      : displayReport?.contradictions_and_limitations || []
  const researchGapsList =
    displayReport?.research_gaps?.length > 0
      ? displayReport.research_gaps
      : displayReport?.unavailable_information || []
  const limitationsList = displayReport?.limitations || []

  function renderTextWithCitations(text) {
    if (!text) return null
    const parts = String(text).split(/(\[Source\s+\d+\])/gi)
    return parts.map((part, idx) => {
      const match = part.match(/^\[Source\s+(\d+)\]$/i)
      if (!match) return <span key={idx}>{part}</span>
      const srcNum = Number(match[1])
      return (
        <button
          key={idx}
          type="button"
          onClick={() => jumpToSource(srcNum)}
          className="mx-0.5 inline-flex items-center rounded bg-indigo-50 px-1.5 py-0.5 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
          title={`Jump to Source ${srcNum}`}
        >
          [{srcNum}]
        </button>
      )
    })
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="LangGraph Research Assistant"
        title="Autonomous Research Agent"
        description="Adaptively plans simple to complex investigations, chooses from 7 approved tools, evaluates evidence sufficiency and contradictions, refines searches within budget, and validates every citation."
        actions={
          <div className="flex items-center gap-2">
            {activeSession && (
              <button
                type="button"
                onClick={handleStartFreshSession}
                disabled={running}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-[#FCFBF8] px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                <MessageSquarePlus className="h-3.5 w-3.5" />
                New Session
              </button>
            )}
            <button
              type="button"
              onClick={loadWorkspace}
              disabled={loadingWorkspace || running}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-[#FCFBF8] px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loadingWorkspace ? 'animate-spin' : ''}`} />
              Refresh
            </button>
          </div>
        }
      />

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <p>{error}</p>
        </div>
      )}

      <div className="grid gap-6 xl:grid-cols-12">
        {/* Left Sidebar: Document Scope & Session History */}
        <aside className="min-w-0 space-y-5 xl:col-span-4">
          <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-serif text-base font-semibold text-slate-900">
                Research Scope
              </h2>
              <span className="text-xs font-medium text-slate-500">
                {selectedDocIds.length === 0
                  ? `All (${documents.length})`
                  : `${selectedDocIds.length} selected`}
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Leave unchecked to search all processed documents, or pick specific papers to compare.
            </p>

            <div className="mt-3 max-h-52 space-y-1.5 overflow-y-auto pr-1">
              {loadingWorkspace ? (
                <div className="flex items-center gap-2 py-4 text-xs text-slate-500">
                  <Loader2 className="h-4 w-4 animate-spin" /> Loading documents...
                </div>
              ) : documents.length === 0 ? (
                <p className="rounded-lg border border-dashed border-slate-200 bg-white px-3 py-3 text-xs text-slate-500">
                  No processed documents yet. Upload documents on My Documents first.
                </p>
              ) : (
                documents.map((doc) => {
                  const checked = selectedDocIds.includes(doc.id)
                  return (
                    <button
                      key={doc.id}
                      type="button"
                      disabled={running}
                      onClick={() => toggleDoc(doc.id)}
                      className={`flex w-full items-start gap-2.5 rounded-lg border px-2.5 py-2 text-left text-xs transition-colors ${
                        checked
                          ? 'border-indigo-300 bg-indigo-50/70 text-slate-900'
                          : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      {checked ? (
                        <CheckSquare className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-600" />
                      ) : (
                        <Square className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
                      )}
                      <div className="min-w-0 flex-1">
                        <p className="truncate font-semibold">{doc.title}</p>
                        <p className="truncate text-[11px] text-slate-500">
                          {doc.original_filename}
                          {doc.total_pages ? ` · ${doc.total_pages}p` : ''}
                        </p>
                      </div>
                    </button>
                  )
                })
              )}
            </div>
          </section>

          <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="flex items-center gap-1.5 font-serif text-base font-semibold text-slate-900">
                <Clock className="h-4 w-4 text-indigo-600" />
                Session History ({sessions.length})
              </h2>
            </div>
            <div className="mt-3 max-h-80 space-y-2 overflow-y-auto pr-1">
              {sessions.length === 0 ? (
                <p className="rounded-lg border border-dashed border-slate-200 bg-white px-3 py-4 text-center text-xs text-slate-500">
                  No saved research sessions yet.
                </p>
              ) : (
                sessions.map((item) => {
                  const isActive = activeSession?.session_id === item.session_id
                  return (
                    <div
                      key={item.session_id}
                      onClick={() => handleSelectSession(item.session_id)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') handleSelectSession(item.session_id)
                      }}
                      className={`group flex cursor-pointer items-start justify-between gap-2 rounded-lg border p-2.5 transition-colors ${
                        isActive
                          ? 'border-indigo-400 bg-indigo-50/70'
                          : 'border-slate-200 bg-white hover:border-slate-300'
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-xs font-semibold text-slate-900">{item.title}</p>
                        <div className="mt-1 flex flex-wrap items-center gap-1.5">
                          <StatusBadge variant={sessionStatusVariant(item.status)}>
                            {item.status.replace('_', ' ')}
                          </StatusBadge>
                          <span className="text-[11px] text-slate-500">
                            {item.turns_count} {item.turns_count === 1 ? 'turn' : 'turns'}
                          </span>
                        </div>
                      </div>
                      <button
                        type="button"
                        aria-label="Delete research session"
                        onClick={(e) => handleDeleteSession(e, item.session_id)}
                        className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  )
                })
              )}
            </div>
          </section>
        </aside>

        {/* Main Research Workspace */}
        <div className="min-w-0 space-y-5 xl:col-span-8">
          {/* Input & Follow-Up Form */}
          <form
            onSubmit={handleRunResearch}
            className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Bot className="h-4 w-4 text-indigo-600" />
                <h2 className="font-serif text-base font-semibold text-slate-900">
                  {activeSession
                    ? `Continue Session: ${activeSession.title}`
                    : 'Start New Research Investigation'}
                </h2>
              </div>
              {activeSession && (
                <StatusBadge variant="neutral">{turns.length} previous turn(s)</StatusBadge>
              )}
            </div>

            <textarea
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              rows={3}
              disabled={running}
              placeholder={
                activeSession
                  ? 'Ask a follow-up question, refine findings, compare discovered evidence, or explain limitations...'
                  : 'Ask a simple lookup or a complex multi-document research question (e.g., "Compare methodologies, contradictions, and research gaps across my uploaded papers")...'
              }
              className="mt-3 w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-400 focus:outline-none disabled:opacity-60"
            />

            {/* Quick Follow-Up Presets for Active Sessions */}
            {activeSession && !running && (
              <div className="mt-2.5 flex flex-wrap gap-1.5">
                {FOLLOWUP_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() =>
                      preset.reportOnly
                        ? executeResearch(preset.query, { reportOnly: true })
                        : setQuery(preset.query)
                    }
                    className="rounded-full border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            )}

            <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
                <div className="flex items-center gap-2">
                  <label htmlFor="agent-max-iter" className="font-medium">
                    Max refinement loops:
                  </label>
                  <select
                    id="agent-max-iter"
                    value={maxIterations}
                    onChange={(e) => setMaxIterations(Number(e.target.value))}
                    disabled={running}
                    className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-800"
                  >
                    <option value={1}>1 pass</option>
                    <option value={2}>2 loops</option>
                    <option value={3}>3 loops (recommended)</option>
                    <option value={4}>4 loops</option>
                  </select>
                </div>

                {activeSession && (
                  <label className="inline-flex cursor-pointer items-center gap-1.5 font-medium">
                    <input
                      type="checkbox"
                      checked={reusePreviousEvidence}
                      onChange={(e) => setReusePreviousEvidence(e.target.checked)}
                      disabled={running}
                      className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                    />
                    Reuse previous evidence
                  </label>
                )}
              </div>

              <div className="flex items-center gap-2">
                {running && (
                  <button
                    type="button"
                    onClick={handleStopResearch}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2 text-sm font-semibold text-rose-700 hover:bg-rose-100"
                  >
                    <Square className="h-3.5 w-3.5" />
                    Stop
                  </button>
                )}
                <button
                  type="submit"
                  disabled={running || query.trim().length < 3}
                  className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {running ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Agent Researching...
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4" />
                      {activeSession ? 'Continue Research' : 'Start Research'}
                    </>
                  )}
                </button>
              </div>
            </div>
          </form>

          {/* Session Turn Switcher */}
          {turns.length > 1 && (
            <div className="flex flex-wrap items-center gap-2">
              {turns.map((t, idx) => (
                <button
                  key={`${t.turn_index}-${t.metrics?.execution_id || idx}`}
                  type="button"
                  onClick={() => setSelectedTurnIndex(idx)}
                  className={`max-w-full break-words rounded-lg border px-3 py-1.5 text-left text-xs font-semibold transition-colors ${
                    idx === selectedTurnIndex
                      ? 'border-indigo-500 bg-indigo-50 text-indigo-800'
                      : 'border-slate-200 bg-[#FCFBF8] text-slate-600 hover:bg-white'
                  }`}
                >
                  Turn {t.turn_index}
                  {t.mode === 'synthesize_existing' ? ' (Report)' : ''}: {t.query.slice(0, 32)}
                  {t.query.length > 32 ? '...' : ''}
                </button>
              ))}
            </div>
          )}

          {loadingSession ? (
            <div className="flex items-center justify-center rounded-xl border border-slate-200 bg-[#FCFBF8] py-12 text-sm text-slate-500">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Loading session...
            </div>
          ) : !running && !activeTurn ? (
            <EmptyState
              icon={Sparkles}
              title="Ready to investigate your knowledge base"
              description="Ask a focused question or a complex multi-document research prompt. The agent adapts its plan, selects approved tools, checks evidence and contradictions, and validates every citation."
            />
          ) : (
            <div className="space-y-5">
              {/* Real-Time SSE Execution Timeline */}
              <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
                      <Layers className="h-4 w-4 text-indigo-600" />
                      Execution Progress
                    </h3>
                    {running && activeTimelineStep && (
                      <p className="mt-0.5 text-xs font-medium text-indigo-700">
                        Current step: {activeTimelineStep.label}
                        {liveIteration > 0 ? ` · Iteration ${liveIteration}/${maxIterations}` : ''}
                      </p>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                    {displayComplexity && (
                      <StatusBadge variant={complexityVariant(displayComplexity)}>
                        {displayComplexity}
                      </StatusBadge>
                    )}
                    <span>{completedStepsCount}/{displayTimeline.length} steps</span>
                    {running && liveEvidenceCount !== null && (
                      <StatusBadge variant="neutral">{liveEvidenceCount} excerpts</StatusBadge>
                    )}
                    {!running && displayMetrics && (
                      <span>
                        · {displayMetrics.iteration_count} loop(s) · {displayMetrics.tool_calls_count} tool(s) · {(displayMetrics.duration_ms / 1000).toFixed(1)}s
                      </span>
                    )}
                  </div>
                </div>

                <div className="mt-4 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
                  {displayTimeline.map((stage) => {
                    const isCompleted = stage.status === 'completed'
                    const isActive = stage.status === 'active'
                    const isFailed = stage.status === 'failed'
                    const isSkipped = stage.status === 'skipped'
                    return (
                      <div
                        key={stage.stage}
                        className={`rounded-lg border p-2.5 text-xs ${
                          isCompleted
                            ? 'border-emerald-200 bg-emerald-50/60 text-emerald-950'
                            : isActive
                              ? 'border-indigo-300 bg-indigo-50 text-indigo-950'
                              : isFailed
                                ? 'border-rose-200 bg-rose-50 text-rose-900'
                                : 'border-slate-200 bg-white text-slate-500'
                        }`}
                      >
                        <div className="flex items-center gap-1.5 font-semibold">
                          {isCompleted && <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" />}
                          {isActive && <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-indigo-600" />}
                          {isFailed && <AlertCircle className="h-3.5 w-3.5 shrink-0 text-rose-600" />}
                          {!isCompleted && !isActive && !isFailed && (
                            <span
                              className={`h-2 w-2 shrink-0 rounded-full ${
                                isSkipped ? 'bg-slate-300' : 'bg-slate-200'
                              }`}
                            />
                          )}
                          <span className="truncate">{stage.label}</span>
                        </div>
                        {stage.detail && (
                          <p className="mt-1 truncate text-[11px] opacity-80">{stage.detail}</p>
                        )}
                      </div>
                    )
                  })}
                </div>

                {running && displayEvaluation && (
                  <div className="mt-3 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700">
                    <span className="font-semibold">Latest Evidence Check: </span>
                    {displayEvaluation.reasoning || (displayEvaluation.sufficient ? 'Evidence sufficient.' : 'Refining search for gaps.')}
                  </div>
                )}
              </section>

              {/* Adaptive Research Plan & Subquestions */}
              {(displayPlan.length > 0 || displaySubquestions.length > 0) && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
                      <ListChecks className="h-4 w-4 text-indigo-600" />
                      Research Plan
                    </h3>
                    {displayComplexity && (
                      <span className="text-[11px] font-medium capitalize text-slate-500">
                        Complexity: {displayComplexity}
                      </span>
                    )}
                  </div>

                  {displaySubquestions.length > 0 && (
                    <div className="mt-3 rounded-lg border border-slate-200 bg-white p-3">
                      <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                        Subquestions
                      </p>
                      <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                        {displaySubquestions.map((sq, idx) => (
                          <li key={idx}>{sq}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {displayPlan.length > 0 && (
                    <div className="mt-3 grid gap-2.5 sm:grid-cols-2">
                      {displayPlan.map((step) => (
                        <div
                          key={step.step_number}
                          className="min-w-0 rounded-lg border border-slate-200 bg-white p-3"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-slate-900">
                              {step.step_number}. {step.title}
                            </span>
                            <StatusBadge
                              variant={
                                step.status === 'completed'
                                  ? 'success'
                                  : step.status === 'partial'
                                    ? 'warning'
                                    : 'neutral'
                              }
                            >
                              {step.status}
                            </StatusBadge>
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-600">
                            {step.description}
                          </p>
                          <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px]">
                            <span className="font-medium text-indigo-700">
                              Tool: {step.tool_hint}
                            </span>
                            {step.search_query && (
                              <span className="min-w-0 max-w-full break-words text-slate-500">
                                Query: &ldquo;{step.search_query}&rdquo;
                              </span>
                            )}
                          </div>
                          {step.rationale && (
                            <p className="mt-1 text-[11px] italic text-slate-500">
                              {step.rationale}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              )}

              {/* Real Tool Execution Audit Log */}
              {displayToolCalls.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <button
                    type="button"
                    onClick={() => setShowToolLog((prev) => !prev)}
                    className="flex w-full items-center justify-between text-left"
                  >
                    <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
                      <Wrench className="h-4 w-4 text-indigo-600" />
                      Executed Tools ({displayToolCalls.length})
                    </h3>
                    {showToolLog ? (
                      <ChevronUp className="h-4 w-4 text-slate-400" />
                    ) : (
                      <ChevronDown className="h-4 w-4 text-slate-400" />
                    )}
                  </button>
                  {showToolLog && (
                    <div className="mt-3 space-y-2">
                      {displayToolCalls.map((tc, idx) => (
                        <div
                          key={`${tc.tool_name}-${idx}`}
                          className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="font-mono font-semibold text-slate-900">
                                {tc.tool_name}
                              </span>
                              <StatusBadge variant={toolStatusVariant(tc.status)}>
                                {tc.status}
                              </StatusBadge>
                              {tc.step_number && (
                                <span className="text-[11px] text-slate-500">
                                  Step {tc.step_number}
                                </span>
                              )}
                              {tc.iteration && (
                                <span className="text-[11px] text-slate-400">
                                  Pass {tc.iteration}
                                </span>
                              )}
                            </div>
                            <span className="text-[11px] text-slate-400">
                              {tc.result_count} result(s) · {tc.duration_ms}ms
                            </span>
                          </div>
                          {tc.summary && (
                            <p className="mt-1 text-slate-600">{tc.summary}</p>
                          )}
                          {tc.output_summary && (
                            <p className="mt-1 rounded bg-slate-50 px-2 py-1 text-[11px] text-slate-600">
                              {tc.output_summary}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              )}

              {/* Failed Turn Banner */}
              {!running && activeTurn?.error_message && (
                <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div>
                    <p className="font-semibold">Execution interrupted</p>
                    <p className="text-xs">{activeTurn.error_message}</p>
                  </div>
                </div>
              )}

              {/* Final Structured Research Report */}
              {!running && displayReport && (
                <section className="space-y-5 rounded-xl border border-slate-200 bg-[#FCFBF8] p-6">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-4">
                    <div>
                      <h3 className="font-serif text-xl font-semibold text-slate-900">
                        Research Report
                      </h3>
                      <p className="mt-0.5 text-xs text-slate-500">
                        Objective: {displayReport.research_objective}
                      </p>
                      {displayReport.coverage_note && (
                        <p
                          className={`mt-1 text-[11px] font-medium ${
                            displayReport.omitted_evidence_count > 0
                              ? 'text-amber-800'
                              : 'text-emerald-700'
                          }`}
                        >
                          {displayReport.coverage_note}
                        </p>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {displayReport.document_types?.length > 0 && (
                        <StatusBadge variant="neutral">
                          {displayReport.document_types[0].replace('_', ' ')}
                        </StatusBadge>
                      )}
                      <StatusBadge
                        variant={displayReport.evidence_sufficient ? 'success' : 'warning'}
                      >
                        {displayReport.evidence_sufficient
                          ? 'Evidence Verified'
                          : 'Insufficient Evidence'}
                      </StatusBadge>
                    </div>
                  </div>

                  {!displayReport.evidence_sufficient && (
                    <div className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                      <p>
                        Evidence in your uploaded documents did not cover all aspects of this query.
                        Unverified claims have been omitted or flagged instead of guessing.
                      </p>
                    </div>
                  )}

                  <div>
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Executive Summary
                    </h4>
                    <p className="mt-1.5 whitespace-pre-line text-sm leading-relaxed text-slate-800">
                      {renderTextWithCitations(displayReport.executive_summary)}
                    </p>
                  </div>

                  {displayReport.subquestions_addressed?.length > 0 && (
                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Subquestions Addressed
                      </h4>
                      <ul className="mt-1.5 list-disc space-y-1 pl-5 text-sm text-slate-700">
                        {displayReport.subquestions_addressed.map((sq, idx) => (
                          <li key={idx}>{sq}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div>
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Methodology
                    </h4>
                    <p className="mt-1.5 text-sm leading-relaxed text-slate-700">
                      {displayReport.research_methodology}
                    </p>
                  </div>

                  {displayReport.methods_and_details?.length > 0 && (
                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Methods &amp; Technical Details
                      </h4>
                      <ul className="mt-1.5 list-disc space-y-1 pl-5 text-sm text-slate-700">
                        {displayReport.methods_and_details.map((item, idx) => (
                          <li key={idx}>{renderTextWithCitations(item)}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {displayReport.major_findings?.length > 0 && (
                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Key Findings
                      </h4>
                      <div className="mt-2 space-y-2.5">
                        {displayReport.major_findings.map((item, idx) => {
                          const badge = agreementBadge(item.agreement_type)
                          const typeBadge = evidenceTypeBadge(item.evidence_type)
                          return (
                            <div
                              key={idx}
                              className={`rounded-lg border p-3.5 ${
                                item.is_supported === false
                                  ? 'border-amber-300 bg-amber-50/40'
                                  : 'border-slate-200 bg-white'
                              }`}
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <StatusBadge variant={badge.variant}>{badge.label}</StatusBadge>
                                  <StatusBadge variant={typeBadge.variant}>{typeBadge.label}</StatusBadge>
                                  {item.is_supported === false && (
                                    <StatusBadge variant="danger">Unverified</StatusBadge>
                                  )}
                                </div>
                                {item.supporting_sources?.length > 0 && (
                                  <div className="flex flex-wrap items-center gap-1">
                                    <span className="text-[11px] text-slate-500">Sources:</span>
                                    {item.supporting_sources.map((n) => (
                                      <button
                                        key={n}
                                        type="button"
                                        onClick={() => jumpToSource(n)}
                                        className="rounded bg-indigo-50 px-1.5 py-0.5 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
                                      >
                                        [{n}]
                                      </button>
                                    ))}
                                  </div>
                                )}
                              </div>
                              <p className="mt-2 text-sm leading-relaxed text-slate-800">
                                {renderTextWithCitations(item.finding)}
                              </p>
                              {item.document_titles?.length > 0 && (
                                <p className="mt-1 text-[11px] text-slate-500">
                                  Grounded in: {item.document_titles.join(', ')}
                                </p>
                              )}
                              {item.validation_note && (
                                <p className="mt-1 text-[11px] font-medium text-amber-800">
                                  Note: {item.validation_note}
                                </p>
                              )}
                            </div>
                          )
                        })}
                      </div>
                    </div>
                  )}

                  {(displayReport.facts_and_observations?.length > 0 ||
                    displayReport.interpretations?.length > 0) && (
                    <div className="grid gap-4 sm:grid-cols-2">
                      {displayReport.facts_and_observations?.length > 0 && (
                        <div className="rounded-lg border border-emerald-200 bg-emerald-50/40 p-3.5">
                          <h4 className="text-xs font-semibold uppercase tracking-wider text-emerald-800">
                            Facts & Direct Observations
                          </h4>
                          <ul className="mt-2 list-disc space-y-1 pl-4 text-xs leading-relaxed text-slate-800">
                            {displayReport.facts_and_observations.map((item, idx) => (
                              <li key={idx}>{renderTextWithCitations(item)}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {displayReport.interpretations?.length > 0 && (
                        <div className="rounded-lg border border-indigo-200 bg-indigo-50/40 p-3.5">
                          <h4 className="text-xs font-semibold uppercase tracking-wider text-indigo-800">
                            Analytical Interpretations
                          </h4>
                          <ul className="mt-2 list-disc space-y-1 pl-4 text-xs leading-relaxed text-slate-800">
                            {displayReport.interpretations.map((item, idx) => (
                              <li key={idx}>{renderTextWithCitations(item)}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}

                  {displayReport.comparative_analysis?.length > 0 && comparativeDocs.length > 0 && (
                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Comparative Analysis
                      </h4>
                      <div className="mt-2 overflow-x-auto rounded-lg border border-slate-200 bg-white">
                        <table className="min-w-full divide-y divide-slate-200 text-xs">
                          <thead className="bg-slate-50">
                            <tr>
                              <th className="px-3 py-2 text-left font-semibold text-slate-700">
                                Dimension
                              </th>
                              {comparativeDocs.map((docName) => (
                                <th
                                  key={docName}
                                  className="px-3 py-2 text-left font-semibold text-slate-700"
                                >
                                  {docName}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {displayReport.comparative_analysis.map((row, idx) => (
                              <tr key={idx}>
                                <td className="px-3 py-2 font-semibold text-slate-900">
                                  {row.dimension}
                                </td>
                                {comparativeDocs.map((docName) => (
                                  <td key={docName} className="px-3 py-2 text-slate-700">
                                    {renderTextWithCitations(row.comparisons?.[docName] || 'Not mentioned')}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {displayReport.supporting_evidence?.length > 0 && (
                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Supporting Evidence Highlights
                      </h4>
                      <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
                        {displayReport.supporting_evidence.map((line, idx) => (
                          <li key={idx}>{renderTextWithCitations(line)}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {(contradictionsList.length > 0 ||
                    researchGapsList.length > 0 ||
                    limitationsList.length > 0) && (
                    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                      {contradictionsList.length > 0 && (
                        <div className="rounded-lg border border-rose-200 bg-rose-50/40 p-3.5">
                          <h4 className="text-xs font-semibold uppercase tracking-wider text-rose-800">
                            Contradictions
                          </h4>
                          <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-800">
                            {contradictionsList.map((item, idx) => (
                              <li key={idx}>{renderTextWithCitations(item)}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {researchGapsList.length > 0 && (
                        <div className="rounded-lg border border-amber-200 bg-amber-50/50 p-3.5">
                          <h4 className="text-xs font-semibold uppercase tracking-wider text-amber-800">
                            Research Gaps
                          </h4>
                          <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-amber-900">
                            {researchGapsList.map((item, idx) => (
                              <li key={idx}>{renderTextWithCitations(item)}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {limitationsList.length > 0 && (
                        <div className="rounded-lg border border-slate-200 bg-white p-3.5">
                          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                            Limitations
                          </h4>
                          <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-700">
                            {limitationsList.map((item, idx) => (
                              <li key={idx}>{renderTextWithCitations(item)}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}

                  {displayReport.research_opportunities?.length > 0 && (
                    <div className="rounded-lg border border-teal-200 bg-teal-50/40 p-3.5">
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-teal-800">
                        Research Opportunities
                      </h4>
                      <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-800">
                        {displayReport.research_opportunities.map((item, idx) => (
                          <li key={idx}>{renderTextWithCitations(item)}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {displayReport.unsupported_claims_removed?.length > 0 && (
                    <div className="rounded-lg border border-amber-200 bg-amber-50/60 p-3.5 text-xs text-amber-900">
                      <p className="font-semibold">
                        Unsupported Claims Flagged ({displayReport.unsupported_claims_removed.length})
                      </p>
                      <ul className="mt-1 list-disc space-y-0.5 pl-4">
                        {displayReport.unsupported_claims_removed.map((claim, idx) => (
                          <li key={idx}>{claim}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div className="rounded-lg border border-slate-200 bg-white p-4">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Conclusion
                    </h4>
                    <p className="mt-1.5 text-sm leading-relaxed text-slate-800">
                      {renderTextWithCitations(displayReport.conclusion)}
                    </p>
                  </div>
                </section>
              )}

              {/* Sources & Evidence Panel (Citation Target) */}
              {!running && displayEvidence.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
                    <Search className="h-4 w-4 text-indigo-600" />
                    Sources & Evidence Panel ({displayEvidence.length})
                  </h3>
                  <div className="mt-3 grid gap-3 sm:grid-cols-2">
                    {displayEvidence.map((item) => {
                      const isHighlighted = highlightedSource === item.source_number
                      return (
                        <div
                          key={item.chunk_id}
                          id={`evidence-source-${item.source_number}`}
                          className={`min-w-0 rounded-lg border p-3 transition-all ${
                            isHighlighted
                              ? 'border-indigo-500 bg-indigo-50/80 ring-2 ring-indigo-300'
                              : 'border-slate-200 bg-white'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="inline-flex min-w-0 items-center gap-1.5 text-xs font-semibold text-slate-900">
                              <span className="shrink-0 rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-700">
                                Source {item.source_number}
                              </span>
                              <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                              <span className="truncate">{item.document_title || item.filename}</span>
                            </span>
                            {item.page_number !== null && item.page_number !== undefined && (
                              <StatusBadge variant="neutral">Page {item.page_number}</StatusBadge>
                            )}
                          </div>
                          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                            {item.excerpt}
                          </p>
                          <div className="mt-2 flex items-center justify-between text-[11px] text-slate-400">
                            <span>Tool: {item.tool_used}</span>
                            {item.step_number && <span>Supports Step {item.step_number}</span>}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </section>
              )}

              {/* Validated Citations */}
              {!running && displayReport?.validated_citations?.length > 0 && (
                <CitationList
                  citations={displayReport.validated_citations}
                  title="Validated Report Citations"
                />
              )}

              {/* Observability Footer */}
              {!running && displayMetrics && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-[#FCFBF8] px-4 py-2.5 text-[11px] text-slate-500">
                  <span>
                    Execution ID: {displayMetrics.execution_id}
                    {displayMetrics.model_used ? ` · Model: ${displayMetrics.model_used}` : ''}
                  </span>
                  <span>
                    Nodes: {displayMetrics.nodes_executed.join(' -> ')}
                    {displayReport?.rejected_citations_count > 0
                      ? ` · Rejected ${displayReport.rejected_citations_count} invalid citation(s)`
                      : ''}
                  </span>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

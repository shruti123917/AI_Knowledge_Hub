import { AlertCircle, AlertTriangle, CheckSquare, FileText, Lightbulb, Loader2, Microscope, ShieldAlert, Sparkles, Square, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { CitationList } from '../components/CitationList'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { documentsApi, researchApi } from '../services/api'

function SourceJumpButtons({ numbers = [], onJump }) {
  if (!numbers || numbers.length === 0) return null
  return (
    <span className="inline-flex flex-wrap items-center gap-1">
      {numbers.map((num) => (
        <button
          key={num}
          type="button"
          onClick={() => onJump(num)}
          className="rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-700 hover:bg-indigo-200"
        >
          S{num}
        </button>
      ))}
    </span>
  )
}

export function ResearchPage() {
  const { accessToken, isAuthenticated, authLoading } = useAuth()

  const [documents, setDocuments] = useState([])
  const [selectedDocIds, setSelectedDocIds] = useState([])
  const [focus, setFocus] = useState('')
  const [savedReports, setSavedReports] = useState([])
  const [activeReport, setActiveReport] = useState(null)
  const [highlightedSource, setHighlightedSource] = useState(null)

  const [loadingList, setLoadingList] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [error, setError] = useState(null)

  const highlightTimerRef = useRef(null)
  useEffect(() => {
    return () => {
      if (highlightTimerRef.current) clearTimeout(highlightTimerRef.current)
    }
  }, [])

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

  const loadData = useCallback(async () => {
    if (!accessToken) return
    setLoadingList(true)
    setError(null)
    try {
      const [docsRes, reportsRes] = await Promise.all([
        documentsApi.list({ limit: 100 }, accessToken),
        researchApi.list(accessToken),
      ])
      const completed = (docsRes.items || []).filter((d) =>
        ['completed', 'processed'].includes(d.processing_status),
      )
      setDocuments(completed)
      setSavedReports(reportsRes || [])
      if (reportsRes?.length > 0) {
        setActiveReport((prev) => prev || reportsRes[0])
      }
    } catch (err) {
      if (err?.name !== 'AbortError') {
        setError(err.message || 'Failed to load Research Intelligence workspace.')
      }
    } finally {
      setLoadingList(false)
    }
  }, [accessToken])

  useEffect(() => {
    if (!authLoading && isAuthenticated) {
      loadData()
    }
  }, [authLoading, isAuthenticated, loadData])

  function toggleDoc(docId) {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    )
  }

  async function handleAnalyze(event) {
    event.preventDefault()
    if (selectedDocIds.length === 0 || analyzing) return
    setAnalyzing(true)
    setError(null)
    try {
      const report = await researchApi.analyze(
        {
          document_ids: selectedDocIds,
          focus: focus.trim() || null,
        },
        accessToken,
      )
      setActiveReport(report)
      setSavedReports((prev) => [report, ...prev.filter((r) => r.id !== report.id)])
    } catch (err) {
      setError(err.message || 'Research analysis failed.')
    } finally {
      setAnalyzing(false)
    }
  }

  async function handleDelete(event, reportId) {
    event.stopPropagation()
    setError(null)
    try {
      await researchApi.remove(reportId, accessToken)
      const next = savedReports.filter((r) => r.id !== reportId)
      setSavedReports(next)
      if (activeReport?.id === reportId) {
        setActiveReport(next[0] || null)
      }
    } catch (err) {
      setError(err.message || 'Failed to delete research report.')
    }
  }

  if (!authLoading && !isAuthenticated) {
    return (
      <div className="space-y-6">
        <PageHeader
          title="Research Intelligence"
          description="Extract grounded findings, methodologies, entities, concept relationships, and supported research gaps."
        />
        <AuthPromptCard />
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Intelligence"
        description="Analyze one or multiple documents to produce structured, source-cited research reports."
      />

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-4">
        <aside className="min-w-0 space-y-5 lg:col-span-1">
          <form
            onSubmit={handleAnalyze}
            className="space-y-3.5 rounded-xl border border-slate-200 bg-[#FCFBF8] p-4"
          >
            <h2 className="font-serif text-base font-semibold text-slate-900">
              Select Documents
            </h2>

            {loadingList ? (
              <p className="text-xs text-slate-500">Loading documents...</p>
            ) : documents.length === 0 ? (
              <p className="text-xs text-slate-500">No processed documents available.</p>
            ) : (
              <ul className="max-h-52 space-y-1.5 overflow-y-auto pr-1">
                {documents.map((doc) => {
                  const checked = selectedDocIds.includes(doc.id)
                  return (
                    <li key={doc.id}>
                      <button
                        type="button"
                        onClick={() => toggleDoc(doc.id)}
                        className={`flex w-full items-center gap-2 rounded-lg border px-2.5 py-2 text-left text-xs ${
                          checked
                            ? 'border-indigo-300 bg-indigo-50 text-indigo-800'
                            : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        {checked ? (
                          <CheckSquare className="h-3.5 w-3.5 shrink-0 text-indigo-600" />
                        ) : (
                          <Square className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                        )}
                        <span className="truncate font-medium">{doc.title}</span>
                      </button>
                    </li>
                  )
                })}
              </ul>
            )}

            <div>
              <label className="block text-xs font-medium text-slate-700">
                Research Focus (optional)
              </label>
              <input
                type="text"
                value={focus}
                disabled={analyzing}
                onChange={(e) => setFocus(e.target.value)}
                placeholder="e.g. retrieval latency, evaluation"
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={analyzing || selectedDocIds.length === 0}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              {analyzing ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {analyzing ? 'Analyzing...' : 'Generate Research Report'}
            </button>
          </form>

          <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-4">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="font-serif text-base font-semibold text-slate-900">Saved Reports</h2>
              <span className="text-xs text-slate-500">{savedReports.length}</span>
            </div>
            {savedReports.length === 0 ? (
              <p className="text-xs text-slate-500">No research reports yet.</p>
            ) : (
              <ul className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
                {savedReports.map((item) => (
                  <li key={item.id}>
                    <div
                      role="button"
                      tabIndex={0}
                      onClick={() => setActiveReport(item)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') setActiveReport(item)
                      }}
                      className={`group flex cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs ${
                        activeReport?.id === item.id
                          ? 'bg-indigo-100/70 font-medium text-indigo-800'
                          : 'text-slate-700 hover:bg-slate-100'
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate">{item.document_titles.join(', ')}</p>
                        <p className="text-[10px] text-slate-500">
                          {new Date(item.created_at).toLocaleDateString()}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={(e) => handleDelete(e, item.id)}
                        aria-label="Delete research report"
                        className="rounded p-1 text-slate-400 hover:text-rose-600"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </aside>

        <section className="min-w-0 space-y-5 lg:col-span-3">
          {analyzing ? (
            <div className="flex items-center justify-center gap-2 rounded-xl border border-slate-200 bg-[#FCFBF8] py-20 text-sm text-slate-600">
              <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
              Extracting grounded research intelligence...
            </div>
          ) : !activeReport ? (
            <EmptyState
              icon={Microscope}
              title="Analyze research documents"
              description="Select one or multiple processed documents on the left to extract methodologies, findings, named entities, concept links, and explicit research gaps."
            />
          ) : (
            <div className="space-y-5">
              <div className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0">
                    <h2 className="break-all font-serif text-xl font-semibold text-slate-900">
                      {activeReport.document_titles.join(' + ')}
                    </h2>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                      <span>Model: {activeReport.model_used}</span>
                      {activeReport.document_types?.length > 0 && (
                        <StatusBadge variant="neutral">
                          {activeReport.document_types[0].replace('_', ' ')}
                        </StatusBadge>
                      )}
                    </div>
                  </div>
                  {activeReport.coverage && (
                    <StatusBadge variant={activeReport.coverage.is_partial ? 'warning' : 'success'}>
                      Coverage: {activeReport.coverage.coverage_pct}% (
                      {activeReport.coverage.analyzed_chunks}/{activeReport.coverage.total_chunks})
                    </StatusBadge>
                  )}
                </div>

                {activeReport.validation_warnings?.length > 0 && (
                  <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-900">
                    <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <ul className="list-disc space-y-0.5 pl-4">
                      {activeReport.validation_warnings.map((w, idx) => (
                        <li key={idx}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <p className="mt-3 text-sm leading-relaxed text-slate-800">
                  {activeReport.executive_overview}
                </p>

                {activeReport.important_concepts?.length > 0 && (
                  <div className="mt-4 flex flex-wrap gap-2">
                    {activeReport.important_concepts.map((concept, idx) => (
                      <StatusBadge key={idx} variant="info">
                        {concept}
                      </StatusBadge>
                    ))}
                  </div>
                )}
              </div>

              {activeReport.key_findings?.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Directly Stated Findings
                  </h3>
                  <div className="mt-3 space-y-3">
                    {activeReport.key_findings.map((item, idx) => (
                      <div
                        key={idx}
                        className={`rounded-lg border p-3.5 ${
                          item.is_source_verified === false
                            ? 'border-amber-300 bg-amber-50/40'
                            : 'border-slate-200 bg-white'
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="inline-flex flex-wrap items-center gap-1.5 text-xs font-semibold text-slate-700">
                            <FileText className="h-3.5 w-3.5 text-indigo-600" />
                            <span>{item.filename || item.document_title || 'Source unverified'}</span>
                            <StatusBadge variant="success">Direct Fact</StatusBadge>
                            {item.confidence && (
                              <StatusBadge variant="neutral">{item.confidence} confidence</StatusBadge>
                            )}
                            {item.is_source_verified === false && (
                              <StatusBadge variant="warning">Unverified source</StatusBadge>
                            )}
                          </span>
                          <div className="flex flex-wrap items-center gap-1.5">
                            {item.source_number && (
                              <SourceJumpButtons numbers={[item.source_number]} onJump={jumpToSource} />
                            )}
                            {item.page_number !== null && item.page_number !== undefined && (
                              <StatusBadge variant="neutral">Page {item.page_number}</StatusBadge>
                            )}
                          </div>
                        </div>
                        <p className="mt-1.5 text-sm font-medium text-slate-900">{item.finding}</p>
                        {item.excerpt && (
                          <p className="mt-1.5 border-l-2 border-indigo-200 pl-2.5 text-xs italic text-slate-600">
                            {item.excerpt}
                          </p>
                        )}
                      </div>
                    ))}
                  </div>
                </section>
              )}

              {activeReport.inferences?.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
                    <Lightbulb className="h-4 w-4 text-amber-600" />
                    Evidence-Based Inferences
                  </h3>
                  <div className="mt-3 space-y-2.5">
                    {activeReport.inferences.map((item, idx) => (
                      <div key={idx} className="rounded-lg border border-slate-200 bg-white p-3.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <StatusBadge variant="warning">Inference</StatusBadge>
                            {item.is_source_verified === false && (
                              <StatusBadge variant="danger">Unverified source</StatusBadge>
                            )}
                          </div>
                          <div className="flex items-center gap-1.5">
                            {item.source_number && (
                              <SourceJumpButtons numbers={[item.source_number]} onJump={jumpToSource} />
                            )}
                            {item.page_number !== null && item.page_number !== undefined && (
                              <StatusBadge variant="neutral">Page {item.page_number}</StatusBadge>
                            )}
                          </div>
                        </div>
                        <p className="mt-1.5 text-sm text-slate-800">{item.finding}</p>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              {activeReport.contradictions?.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
                    <AlertTriangle className="h-4 w-4 text-amber-600" />
                    Cross-Document Contradictions
                  </h3>
                  <div className="mt-3 space-y-2.5">
                    {activeReport.contradictions.map((c, idx) => (
                      <div key={idx} className="rounded-lg border border-amber-200 bg-amber-50/50 p-3.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <p className="text-xs font-semibold text-slate-900">{c.point}</p>
                          <SourceJumpButtons numbers={c.source_numbers} onJump={jumpToSource} />
                        </div>
                        <p className="mt-1 text-xs leading-relaxed text-slate-700">{c.details}</p>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              <div className="grid gap-5 md:grid-cols-2">
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Methodologies
                  </h3>
                  {activeReport.methodologies?.length ? (
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                      {activeReport.methodologies.map((m, idx) => (
                        <li key={idx}>{m}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-xs text-slate-500">
                      No explicit methodologies reported in selected excerpts.
                    </p>
                  )}
                </section>

                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Results &amp; Conclusions
                  </h3>
                  {activeReport.results_and_conclusions?.length ? (
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                      {activeReport.results_and_conclusions.map((r, idx) => (
                        <li key={idx}>{r}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-xs text-slate-500">
                      No explicit results reported in selected excerpts.
                    </p>
                  )}
                </section>
              </div>

              <div className="grid gap-5 md:grid-cols-2">
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Main Arguments &amp; Common Themes
                  </h3>
                  {activeReport.main_arguments?.length > 0 && (
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                      {activeReport.main_arguments.map((arg, idx) => (
                        <li key={idx}>{arg}</li>
                      ))}
                    </ul>
                  )}
                  {activeReport.common_themes?.length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {activeReport.common_themes.map((theme, idx) => (
                        <StatusBadge key={idx} variant="neutral">
                          {theme}
                        </StatusBadge>
                      ))}
                    </div>
                  )}
                </section>

                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Source-Supported Research Gaps
                  </h3>
                  {activeReport.supported_research_gaps?.length ? (
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                      {activeReport.supported_research_gaps.map((gap, idx) => (
                        <li key={idx}>{gap}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-xs text-slate-500">
                      No explicit research gaps or limitations reported in the selected sources.
                    </p>
                  )}
                </section>
              </div>

              <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                <h3 className="font-serif text-base font-semibold text-slate-900">
                  Named Entities Mentioned in Sources
                </h3>
                <dl className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
                  <div className="rounded-lg border border-slate-200 bg-white p-3">
                    <dt className="font-semibold text-slate-900">Authors</dt>
                    <dd className="mt-1 text-slate-600">
                      {activeReport.named_entities?.authors?.length
                        ? activeReport.named_entities.authors.join(', ')
                        : 'Not reported in sources'}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white p-3">
                    <dt className="font-semibold text-slate-900">Models / Algorithms</dt>
                    <dd className="mt-1 text-slate-600">
                      {activeReport.named_entities?.models_or_algorithms?.length
                        ? activeReport.named_entities.models_or_algorithms.join(', ')
                        : 'Not reported in sources'}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white p-3">
                    <dt className="font-semibold text-slate-900">Datasets</dt>
                    <dd className="mt-1 text-slate-600">
                      {activeReport.named_entities?.datasets?.length
                        ? activeReport.named_entities.datasets.join(', ')
                        : 'Not reported in sources'}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white p-3">
                    <dt className="font-semibold text-slate-900">Organizations / Tools</dt>
                    <dd className="mt-1 text-slate-600">
                      {activeReport.named_entities?.organizations_or_tools?.length
                        ? activeReport.named_entities.organizations_or_tools.join(', ')
                        : 'Not reported in sources'}
                    </dd>
                  </div>
                </dl>
              </section>

              {(activeReport.unanswered_questions?.length > 0 ||
                activeReport.research_opportunities?.length > 0) && (
                <div className="grid gap-5 md:grid-cols-2">
                  {activeReport.unanswered_questions?.length > 0 && (
                    <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                      <h3 className="font-serif text-base font-semibold text-slate-900">
                        Unanswered Questions
                      </h3>
                      <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                        {activeReport.unanswered_questions.map((q, idx) => (
                          <li key={idx}>{q}</li>
                        ))}
                      </ul>
                    </section>
                  )}

                  {activeReport.research_opportunities?.length > 0 && (
                    <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                      <h3 className="font-serif text-base font-semibold text-slate-900">
                        Suggested Research Opportunities
                      </h3>
                      <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                        {activeReport.research_opportunities.map((opp, idx) => (
                          <li key={idx}>{opp}</li>
                        ))}
                      </ul>
                    </section>
                  )}
                </div>
              )}

              {activeReport.concept_relationships?.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Concept, Method &amp; Finding Relationships
                  </h3>
                  <ul className="mt-3 space-y-2">
                    {activeReport.concept_relationships.map((rel, idx) => (
                      <li key={idx} className="rounded-lg border border-slate-200 bg-white p-3 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <p className="font-semibold text-slate-900">
                            {rel.source_concept} → <span className="text-indigo-700">{rel.relationship}</span> →{' '}
                            {rel.target_concept}
                          </p>
                          <SourceJumpButtons numbers={rel.source_numbers} onJump={jumpToSource} />
                        </div>
                        <p className="mt-1 text-slate-600">{rel.evidence}</p>
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              <CitationList
                citations={activeReport.citations}
                highlightedSource={highlightedSource}
              />
            </div>
          )}
        </section>
      </div>
    </div>
  )
}

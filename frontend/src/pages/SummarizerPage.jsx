import { AlertCircle, BookOpen, CheckSquare, Loader2, ShieldAlert, Sparkles, Square, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { CitationList } from '../components/CitationList'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { documentsApi, summarizerApi } from '../services/api'

function formatDocType(raw) {
  if (raw === 'research_paper') return 'Research Paper'
  if (raw === 'technical_doc') return 'Technical Doc'
  return 'General Doc'
}

function InlineSourceButtons({ text, citations = [], onJump }) {
  const validSet = new Set((citations || []).map((c) => c.source_number))
  const parts = String(text || '').split(/(\[Source\s+\d+\])/gi)
  return parts.map((part, idx) => {
    const match = part.match(/^\[Source\s+(\d+)\]$/i)
    if (match) {
      const num = Number(match[1])
      if (validSet.has(num)) {
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onJump(num)}
            className="mx-0.5 inline-flex items-center rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-700 hover:bg-indigo-200"
          >
            S{num}
          </button>
        )
      }
    }
    return part
  })
}

export function SummarizerPage() {
  const { accessToken, isAuthenticated, authLoading } = useAuth()

  const [documents, setDocuments] = useState([])
  const [selectedDocIds, setSelectedDocIds] = useState([])
  const [summaryType, setSummaryType] = useState('detailed')
  const [savedSummaries, setSavedSummaries] = useState([])
  const [activeSummary, setActiveSummary] = useState(null)
  const [highlightedSource, setHighlightedSource] = useState(null)

  const [loadingList, setLoadingList] = useState(false)
  const [generating, setGenerating] = useState(false)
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
      const [docsRes, summariesRes] = await Promise.all([
        documentsApi.list({ limit: 100 }, accessToken),
        summarizerApi.list(accessToken),
      ])
      const completed = (docsRes.items || []).filter((d) =>
        ['completed', 'processed'].includes(d.processing_status),
      )
      setDocuments(completed)
      setSavedSummaries(summariesRes || [])
      if (summariesRes?.length > 0) {
        setActiveSummary((prev) => prev || summariesRes[0])
      }
    } catch (err) {
      if (err?.name !== 'AbortError') {
        setError(err.message || 'Failed to load summarizer workspace.')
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

  async function handleGenerate(event) {
    event.preventDefault()
    if (selectedDocIds.length === 0 || generating) return
    setGenerating(true)
    setError(null)
    try {
      const created =
        selectedDocIds.length === 1
          ? await summarizerApi.summarizeSingle(selectedDocIds[0], summaryType, accessToken)
          : await summarizerApi.summarizeMultiple(selectedDocIds, summaryType, accessToken)
      setActiveSummary(created)
      setSavedSummaries((prev) => [created, ...prev.filter((s) => s.id !== created.id)])
    } catch (err) {
      setError(err.message || 'Failed to generate summary.')
    } finally {
      setGenerating(false)
    }
  }

  async function handleDelete(event, summaryId) {
    event.stopPropagation()
    setError(null)
    try {
      await summarizerApi.remove(summaryId, accessToken)
      const next = savedSummaries.filter((s) => s.id !== summaryId)
      setSavedSummaries(next)
      if (activeSummary?.id === summaryId) {
        setActiveSummary(next[0] || null)
      }
    } catch (err) {
      setError(err.message || 'Failed to delete summary.')
    }
  }

  if (!authLoading && !isAuthenticated) {
    return (
      <div className="space-y-6">
        <PageHeader
          title="AI Summarizer"
          description="Generate structured short, detailed, and section-wise summaries with citations."
        />
        <AuthPromptCard />
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="AI Summarizer"
        description="Generate structured short, detailed, and section-wise summaries across one or multiple documents."
      />

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-4">
        {/* Left Controls & Saved History */}
        <aside className="space-y-5 lg:col-span-1">
          <form
            onSubmit={handleGenerate}
            className="space-y-4 rounded-xl border border-slate-200 bg-[#FCFBF8] p-4"
          >
            <div>
              <h2 className="font-serif text-base font-semibold text-slate-900">
                Select Documents
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Choose one or multiple processed files
              </p>
            </div>

            {loadingList ? (
              <p className="text-xs text-slate-500">Loading documents...</p>
            ) : documents.length === 0 ? (
              <p className="text-xs text-slate-500">
                No processed documents available. Upload documents first.
              </p>
            ) : (
              <ul className="max-h-52 space-y-1.5 overflow-y-auto pr-1">
                {documents.map((doc) => {
                  const checked = selectedDocIds.includes(doc.id)
                  return (
                    <li key={doc.id}>
                      <button
                        type="button"
                        onClick={() => toggleDoc(doc.id)}
                        className={`flex w-full items-center gap-2 rounded-lg border px-2.5 py-2 text-left text-xs transition-colors ${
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
              <label className="block text-xs font-medium text-slate-700">Summary Style</label>
              <select
                value={summaryType}
                onChange={(e) => setSummaryType(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              >
                <option value="short">Short Summary</option>
                <option value="detailed">Detailed Summary</option>
                <option value="section_wise">Section-wise Summary</option>
              </select>
            </div>

            <button
              type="submit"
              disabled={generating || selectedDocIds.length === 0}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              {generating ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {generating ? 'Summarizing...' : 'Generate Summary'}
            </button>
          </form>

          <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-4">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="font-serif text-base font-semibold text-slate-900">Saved Summaries</h2>
              <span className="text-xs text-slate-500">{savedSummaries.length}</span>
            </div>
            {savedSummaries.length === 0 ? (
              <p className="text-xs text-slate-500">No summaries generated yet.</p>
            ) : (
              <ul className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
                {savedSummaries.map((item) => (
                  <li key={item.id}>
                    <div
                      role="button"
                      tabIndex={0}
                      onClick={() => setActiveSummary(item)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') setActiveSummary(item)
                      }}
                      className={`group flex cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs ${
                        activeSummary?.id === item.id
                          ? 'bg-indigo-100/70 font-medium text-indigo-800'
                          : 'text-slate-700 hover:bg-slate-100'
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate">{item.document_titles.join(', ')}</p>
                        <p className="text-[10px] capitalize text-slate-500">
                          {item.summary_type.replace('_', ' ')} ·{' '}
                          {new Date(item.created_at).toLocaleDateString()}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={(e) => handleDelete(e, item.id)}
                        aria-label="Delete summary"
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

        {/* Summary Output View */}
        <section className="space-y-5 lg:col-span-3">
          {generating ? (
            <div className="flex items-center justify-center gap-2 rounded-xl border border-slate-200 bg-[#FCFBF8] py-20 text-sm text-slate-600">
              <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
              Processing document chunks and generating structured summary...
            </div>
          ) : !activeSummary ? (
            <EmptyState
              icon={BookOpen}
              title="Select documents to summarize"
              description="Choose one or more processed documents on the left and pick Short, Detailed, or Section-wise mode."
            />
          ) : (
            <div className="space-y-5">
              <div className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-200 pb-3">
                  <div className="min-w-0">
                    <h2 className="break-words font-serif text-xl font-semibold text-slate-900">
                      {activeSummary.document_titles.join(' + ')}
                    </h2>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                      <span>
                        {activeSummary.hierarchical_batches_used} chunk batch(es) processed ·{' '}
                        {activeSummary.model_used}
                      </span>
                      {activeSummary.document_types?.length > 0 && (
                        <StatusBadge variant="neutral">
                          {formatDocType(activeSummary.document_types[0])}
                        </StatusBadge>
                      )}
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {activeSummary.coverage && (
                      <StatusBadge variant={activeSummary.coverage.is_partial ? 'warning' : 'success'}>
                        Coverage: {activeSummary.coverage.coverage_pct}% (
                        {activeSummary.coverage.analyzed_chunks}/{activeSummary.coverage.total_chunks})
                      </StatusBadge>
                    )}
                    <StatusBadge variant="info">
                      {activeSummary.summary_type.replace('_', ' ')}
                    </StatusBadge>
                  </div>
                </div>

                {activeSummary.coverage?.is_partial && (
                  <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-900">
                    <p className="font-semibold">Partial Document Coverage</p>
                    <p className="mt-0.5">
                      Analyzed {activeSummary.coverage.analyzed_chunks} of{' '}
                      {activeSummary.coverage.total_chunks} chunks (
                      {activeSummary.coverage.coverage_pct}%).
                      {activeSummary.coverage.omitted_pages?.length > 0
                        ? ` Omitted pages: ${activeSummary.coverage.omitted_pages.join(', ')}.`
                        : ''}
                      {' '}This summary reflects only the analyzed excerpts, not the entire document.
                    </p>
                  </div>
                )}

                {activeSummary.validation_warnings?.length > 0 && !activeSummary.coverage?.is_partial && (
                  <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-900">
                    <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <ul className="list-disc space-y-0.5 pl-4">
                      {activeSummary.validation_warnings.map((w, idx) => (
                        <li key={idx}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="mt-4 space-y-4">
                  <div>
                    <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Document Overview
                    </h3>
                    <p className="mt-1.5 text-sm leading-relaxed text-slate-800">
                      <InlineSourceButtons
                        text={activeSummary.overview}
                        citations={activeSummary.citations}
                        onJump={jumpToSource}
                      />
                    </p>
                  </div>

                  {activeSummary.background && (
                    <div>
                      <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                        Background &amp; Problem Context
                      </h3>
                      <p className="mt-1.5 text-sm leading-relaxed text-slate-700">
                        <InlineSourceButtons
                          text={activeSummary.background}
                          citations={activeSummary.citations}
                          onJump={jumpToSource}
                        />
                      </p>
                    </div>
                  )}

                  {activeSummary.main_topics?.length > 0 && (
                    <div>
                      <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                        Main Topics
                      </h3>
                      <div className="mt-2 flex flex-wrap gap-2">
                        {activeSummary.main_topics.map((topic, idx) => (
                          <StatusBadge key={idx} variant="neutral">
                            {topic}
                          </StatusBadge>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {activeSummary.methodology_and_details?.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Methodology &amp; Technical Details
                  </h3>
                  <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                    {activeSummary.methodology_and_details.map((item, idx) => (
                      <li key={idx}>
                        <InlineSourceButtons
                          text={item}
                          citations={activeSummary.citations}
                          onJump={jumpToSource}
                        />
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              {activeSummary.section_summaries?.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Section-wise Breakdown
                  </h3>
                  <div className="mt-3 space-y-3">
                    {activeSummary.section_summaries.map((sec, idx) => (
                      <div
                        key={idx}
                        className="rounded-lg border border-slate-200 bg-white p-3.5"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <p className="text-sm font-semibold text-slate-900">
                              {sec.section_heading || sec.section_title}
                            </p>
                            {sec.page_range && (
                              <StatusBadge variant="neutral">{sec.page_range}</StatusBadge>
                            )}
                          </div>
                          {sec.source_numbers?.length > 0 && (
                            <div className="flex flex-wrap items-center gap-1">
                              {sec.source_numbers.map((num) => (
                                <button
                                  key={num}
                                  type="button"
                                  onClick={() => jumpToSource(num)}
                                  className="rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-700 hover:bg-indigo-200"
                                >
                                  S{num}
                                </button>
                              ))}
                            </div>
                          )}
                        </div>
                        <p className="mt-1.5 text-sm leading-relaxed text-slate-700">
                          <InlineSourceButtons
                            text={sec.summary}
                            citations={activeSummary.citations}
                            onJump={jumpToSource}
                          />
                        </p>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              <div className="grid gap-5 md:grid-cols-2">
                {activeSummary.important_points?.length > 0 && (
                  <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                    <h3 className="font-serif text-base font-semibold text-slate-900">
                      Important Points
                    </h3>
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                      {activeSummary.important_points.map((pt, idx) => (
                        <li key={idx}>
                          <InlineSourceButtons
                            text={pt}
                            citations={activeSummary.citations}
                            onJump={jumpToSource}
                          />
                        </li>
                      ))}
                    </ul>
                  </section>
                )}

                {activeSummary.important_findings?.length > 0 && (
                  <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                    <h3 className="font-serif text-base font-semibold text-slate-900">
                      Important Findings &amp; Results
                    </h3>
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                      {activeSummary.important_findings.map((f, idx) => (
                        <li key={idx}>
                          <InlineSourceButtons
                            text={f}
                            citations={activeSummary.citations}
                            onJump={jumpToSource}
                          />
                        </li>
                      ))}
                    </ul>
                  </section>
                )}
              </div>

              {activeSummary.examples?.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Key Examples &amp; Case Studies
                  </h3>
                  <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                    {activeSummary.examples.map((ex, idx) => (
                      <li key={idx}>
                        <InlineSourceButtons
                          text={ex}
                          citations={activeSummary.citations}
                          onJump={jumpToSource}
                        />
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              {(activeSummary.limitations?.length > 0 || activeSummary.assumptions?.length > 0) && (
                <div className="grid gap-5 md:grid-cols-2">
                  {activeSummary.limitations?.length > 0 && (
                    <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                      <h3 className="font-serif text-base font-semibold text-slate-900">
                        Limitations
                      </h3>
                      <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                        {activeSummary.limitations.map((lim, idx) => (
                          <li key={idx}>
                            <InlineSourceButtons
                              text={lim}
                              citations={activeSummary.citations}
                              onJump={jumpToSource}
                            />
                          </li>
                        ))}
                      </ul>
                    </section>
                  )}

                  {activeSummary.assumptions?.length > 0 && (
                    <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                      <h3 className="font-serif text-base font-semibold text-slate-900">
                        Assumptions
                      </h3>
                      <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                        {activeSummary.assumptions.map((a, idx) => (
                          <li key={idx}>
                            <InlineSourceButtons
                              text={a}
                              citations={activeSummary.citations}
                              onJump={jumpToSource}
                            />
                          </li>
                        ))}
                      </ul>
                    </section>
                  )}
                </div>
              )}

              {activeSummary.key_terminology?.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Key Terminology
                  </h3>
                  <dl className="mt-3 grid gap-3 sm:grid-cols-2">
                    {activeSummary.key_terminology.map((item, idx) => (
                      <div key={idx} className="rounded-lg border border-slate-200 bg-white p-3">
                        <dt className="text-xs font-semibold text-slate-900">{item.term}</dt>
                        <dd className="mt-1 text-xs leading-relaxed text-slate-600">
                          {item.definition}
                        </dd>
                      </div>
                    ))}
                  </dl>
                </section>
              )}

              <div className="grid gap-5 md:grid-cols-2">
                {activeSummary.key_takeaways?.length > 0 && (
                  <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                    <h3 className="font-serif text-base font-semibold text-slate-900">
                      Key Takeaways
                    </h3>
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                      {activeSummary.key_takeaways.map((t, idx) => (
                        <li key={idx}>{t}</li>
                      ))}
                    </ul>
                  </section>
                )}

                {activeSummary.conclusions?.length > 0 && (
                  <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                    <h3 className="font-serif text-base font-semibold text-slate-900">
                      Conclusions
                    </h3>
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                      {activeSummary.conclusions.map((c, idx) => (
                        <li key={idx}>{c}</li>
                      ))}
                    </ul>
                  </section>
                )}
              </div>

              <CitationList
                citations={activeSummary.citations}
                highlightedSource={highlightedSource}
              />
            </div>
          )}
        </section>
      </div>
    </div>
  )
}

import {
  AlertCircle,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  GitCompare,
  Layers,
  Loader2,
  Scale,
  ShieldAlert,
  Trash2,
} from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { CitationList } from '../components/CitationList'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { comparisonApi, documentsApi } from '../services/api'

function formatDocType(raw) {
  if (raw === 'research_paper') return 'Research Paper'
  if (raw === 'technical_doc') return 'Technical Doc'
  return 'General Doc'
}

function SourceButtons({ numbers = [], label = null, tone = 'indigo', onJump }) {
  if (!numbers || numbers.length === 0) return null
  const toneClass =
    tone === 'teal'
      ? 'bg-teal-100 text-teal-800 hover:bg-teal-200'
      : 'bg-indigo-100 text-indigo-700 hover:bg-indigo-200'
  return (
    <span className="inline-flex flex-wrap items-center gap-1">
      {label && <span className="text-[10px] font-medium text-slate-500">{label}:</span>}
      {numbers.map((num) => (
        <button
          key={`${label || 'src'}-${num}`}
          type="button"
          onClick={() => onJump(num)}
          className={`rounded px-1.5 py-0.5 text-[10px] font-bold transition-colors ${toneClass}`}
        >
          S{num}
        </button>
      ))}
    </span>
  )
}

function DimensionComparisonTable({ title, icon: Icon, rows = [], docATitle, docBTitle, onJump }) {
  if (!rows || rows.length === 0) return null
  return (
    <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
      <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
        {Icon && <Icon className="h-4 w-4 text-indigo-600" />}
        {title}
      </h3>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[640px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
              <th className="px-3 py-2.5 font-semibold">Dimension</th>
              <th className="px-3 py-2.5 font-semibold">{docATitle}</th>
              <th className="px-3 py-2.5 font-semibold">{docBTitle}</th>
              <th className="px-3 py-2.5 font-semibold">Key Difference</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 bg-white">
            {rows.map((row, idx) => (
              <tr key={idx} className="align-top">
                <td className="px-3 py-3 font-semibold text-slate-900">{row.dimension}</td>
                <td className="px-3 py-3 text-slate-700">
                  <p className="leading-relaxed">{row.document_a}</p>
                  {row.source_numbers_a?.length > 0 && (
                    <div className="mt-1.5">
                      <SourceButtons numbers={row.source_numbers_a} tone="indigo" onJump={onJump} />
                    </div>
                  )}
                </td>
                <td className="px-3 py-3 text-slate-700">
                  <p className="leading-relaxed">{row.document_b}</p>
                  {row.source_numbers_b?.length > 0 && (
                    <div className="mt-1.5">
                      <SourceButtons numbers={row.source_numbers_b} tone="teal" onJump={onJump} />
                    </div>
                  )}
                </td>
                <td className="px-3 py-3 leading-relaxed text-slate-600">
                  {row.key_difference || '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

export function ComparePage() {
  const { accessToken, isAuthenticated, authLoading } = useAuth()

  const [documents, setDocuments] = useState([])
  const [docAId, setDocAId] = useState('')
  const [docBId, setDocBId] = useState('')
  const [focus, setFocus] = useState('')
  const [savedComparisons, setSavedComparisons] = useState([])
  const [activeReport, setActiveReport] = useState(null)
  const [highlightedSource, setHighlightedSource] = useState(null)

  const [loadingList, setLoadingList] = useState(false)
  const [comparing, setComparing] = useState(false)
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
      const [docsRes, compRes] = await Promise.all([
        documentsApi.list({ limit: 100 }, accessToken),
        comparisonApi.list(accessToken),
      ])
      const completed = (docsRes.items || []).filter((d) =>
        ['completed', 'processed'].includes(d.processing_status),
      )
      setDocuments(completed)
      setSavedComparisons(compRes || [])
      if (compRes?.length > 0) {
        setActiveReport((prev) => prev || compRes[0])
      }
    } catch (err) {
      if (err?.name !== 'AbortError') {
        setError(err.message || 'Failed to load document comparison workspace.')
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

  async function handleCompare(event) {
    event.preventDefault()
    if (!docAId || !docBId || docAId === docBId || comparing) {
      setError('Please select two distinct processed documents.')
      return
    }
    setComparing(true)
    setError(null)
    try {
      const report = await comparisonApi.compare(
        {
          document_ids: [docAId, docBId],
          focus: focus.trim() || null,
        },
        accessToken,
      )
      setActiveReport(report)
      setSavedComparisons((prev) => [report, ...prev.filter((r) => r.id !== report.id)])
    } catch (err) {
      setError(err.message || 'Document comparison failed.')
    } finally {
      setComparing(false)
    }
  }

  async function handleDelete(event, comparisonId) {
    event.stopPropagation()
    setError(null)
    try {
      await comparisonApi.remove(comparisonId, accessToken)
      const next = savedComparisons.filter((c) => c.id !== comparisonId)
      setSavedComparisons(next)
      if (activeReport?.id === comparisonId) {
        setActiveReport(next[0] || null)
      }
    } catch (err) {
      setError(err.message || 'Failed to delete comparison report.')
    }
  }

  if (!authLoading && !isAuthenticated) {
    return (
      <div className="space-y-6">
        <PageHeader
          title="Compare Documents"
          description="Extract and compare actual content, methodologies, metrics, contradictions, and gaps across two documents."
        />
        <AuthPromptCard />
      </div>
    )
  }

  const docATitle = activeReport?.document_titles?.[0] || 'Document A'
  const docBTitle = activeReport?.document_titles?.[1] || 'Document B'
  const coverage = activeReport?.coverage
  const sw = activeReport?.strengths_and_weaknesses
  const hasSW =
    sw &&
    (sw.document_a_strengths?.length ||
      sw.document_a_weaknesses?.length ||
      sw.document_b_strengths?.length ||
      sw.document_b_weaknesses?.length)

  return (
    <div className="space-y-6">
      <PageHeader
        title="Compare Documents"
        description="Content-grounded two-stage comparison analyzing methodology, findings, metrics, contradictions, and gaps with strict source citations."
      />

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-4">
        <aside className="space-y-5 lg:col-span-1">
          <form
            onSubmit={handleCompare}
            className="space-y-3.5 rounded-xl border border-slate-200 bg-[#FCFBF8] p-4"
          >
            <h2 className="font-serif text-base font-semibold text-slate-900">Select Two Files</h2>

            <div>
              <label className="block text-xs font-medium text-slate-700">Document A</label>
              <select
                value={docAId}
                disabled={loadingList || comparing}
                onChange={(e) => setDocAId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              >
                <option value="">Choose first document...</option>
                {documents.map((doc) => (
                  <option key={doc.id} value={doc.id}>
                    {doc.title}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700">Document B</label>
              <select
                value={docBId}
                disabled={loadingList || comparing}
                onChange={(e) => setDocBId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              >
                <option value="">Choose second document...</option>
                {documents.map((doc) => (
                  <option key={doc.id} value={doc.id}>
                    {doc.title}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700">
                Comparison Focus (optional)
              </label>
              <input
                type="text"
                value={focus}
                disabled={comparing}
                onChange={(e) => setFocus(e.target.value)}
                placeholder="e.g. evaluation metrics, methodology"
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={comparing || !docAId || !docBId || docAId === docBId}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              {comparing ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <GitCompare className="h-4 w-4" />
              )}
              {comparing ? 'Analyzing & Comparing...' : 'Compare Documents'}
            </button>
          </form>

          <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-4">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="font-serif text-base font-semibold text-slate-900">
                Saved Comparisons
              </h2>
              <span className="text-xs text-slate-500">{savedComparisons.length}</span>
            </div>
            {savedComparisons.length === 0 ? (
              <p className="text-xs text-slate-500">No comparisons yet.</p>
            ) : (
              <ul className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
                {savedComparisons.map((item) => (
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
                        <p className="truncate">{item.document_titles.join(' vs ')}</p>
                        <p className="text-[10px] text-slate-500">
                          {new Date(item.created_at).toLocaleDateString()}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={(e) => handleDelete(e, item.id)}
                        aria-label="Delete comparison"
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
          {comparing ? (
            <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-slate-200 bg-[#FCFBF8] py-20 text-center text-sm text-slate-600">
              <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
              <p>Extracting structured evidence from both documents and comparing findings...</p>
              <p className="text-xs text-slate-400">
                Stage A profiles each document independently before Stage B comparative reasoning.
              </p>
            </div>
          ) : !activeReport ? (
            <EmptyState
              icon={GitCompare}
              title="Compare two documents"
              description="Select two processed documents on the left to extract their content profiles and generate a deep side-by-side comparison."
            />
          ) : (
            <div className="space-y-5">
              {/* Executive Overview + Coverage & Doc-Type Disclosure */}
              <div className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0">
                    <h2 className="break-words font-serif text-xl font-semibold text-slate-900">
                      {docATitle} <span className="text-slate-400">vs</span> {docBTitle}
                    </h2>
                    <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                      {activeReport.document_types?.length === 2 && (
                        <>
                          <StatusBadge variant="info">
                            A: {formatDocType(activeReport.document_types[0])}
                          </StatusBadge>
                          <StatusBadge variant="neutral">
                            B: {formatDocType(activeReport.document_types[1])}
                          </StatusBadge>
                        </>
                      )}
                      {activeReport.focus && (
                        <StatusBadge variant="neutral">Focus: {activeReport.focus}</StatusBadge>
                      )}
                      <span>Model: {activeReport.model_used}</span>
                    </div>
                  </div>
                  {coverage && (
                    <StatusBadge variant={coverage.is_partial ? 'warning' : 'success'}>
                      Coverage: {coverage.coverage_pct}% ({coverage.analyzed_chunks}/
                      {coverage.total_chunks} chunks)
                    </StatusBadge>
                  )}
                </div>

                {coverage?.per_document?.length > 0 && (
                  <div className="mt-3 grid gap-2 sm:grid-cols-2">
                    {coverage.per_document.map((docCov, idx) => (
                      <div
                        key={docCov.document_id}
                        className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-[11px] text-slate-600"
                      >
                        <p className="truncate font-semibold text-slate-800">
                          {idx === 0 ? 'Document A' : 'Document B'}: {docCov.title}
                        </p>
                        <p className="mt-0.5">
                          {docCov.analyzed_chunks}/{docCov.total_chunks} chunks ({docCov.coverage_pct}%)
                          {docCov.analyzed_pages?.length > 0
                            ? ` · Pages analyzed: ${docCov.analyzed_pages.join(', ')}`
                            : ''}
                          {docCov.omitted_pages?.length > 0
                            ? ` · Omitted pages: ${docCov.omitted_pages.join(', ')}`
                            : ''}
                        </p>
                      </div>
                    ))}
                  </div>
                )}

                {activeReport.validation_warnings?.length > 0 && (
                  <div className="mt-3 space-y-1 rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-900">
                    <p className="flex items-center gap-1.5 font-semibold">
                      <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
                      Evidence &amp; Coverage Notes
                    </p>
                    <ul className="list-disc space-y-0.5 pl-5">
                      {activeReport.validation_warnings.map((w, idx) => (
                        <li key={idx}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="mt-4">
                  <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Executive Summary
                  </h3>
                  <p className="mt-1.5 text-sm leading-relaxed text-slate-800">
                    {activeReport.overview}
                  </p>
                </div>
              </div>

              {/* Detailed Side-by-Side Comparison Matrix */}
              <DimensionComparisonTable
                title="Detailed Side-by-Side Comparison"
                icon={Scale}
                rows={activeReport.side_by_side}
                docATitle={docATitle}
                docBTitle={docBTitle}
                onJump={jumpToSource}
              />

              {/* Similarities & Differences */}
              <div className="grid gap-5 md:grid-cols-2">
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                    Major Similarities
                  </h3>
                  {activeReport.similarities?.length ? (
                    <ul className="mt-3 space-y-2.5">
                      {activeReport.similarities.map((item, idx) => (
                        <li key={idx} className="rounded-lg border border-slate-200 bg-white p-3">
                          <div className="flex flex-wrap items-center justify-between gap-1.5">
                            <p className="text-xs font-semibold text-slate-900">{item.point}</p>
                            {item.category && (
                              <StatusBadge variant="neutral">{item.category}</StatusBadge>
                            )}
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-600">
                            {item.details}
                          </p>
                          {item.significance && (
                            <p className="mt-1 text-[11px] italic text-slate-500">
                              Why it matters: {item.significance}
                            </p>
                          )}
                          {(item.source_numbers_a?.length > 0 ||
                            item.source_numbers_b?.length > 0 ||
                            item.source_numbers?.length > 0) && (
                            <div className="mt-2 flex flex-wrap gap-2">
                              {item.source_numbers_a?.length > 0 ||
                              item.source_numbers_b?.length > 0 ? (
                                <>
                                  <SourceButtons
                                    numbers={item.source_numbers_a}
                                    label="Doc A"
                                    tone="indigo"
                                    onJump={jumpToSource}
                                  />
                                  <SourceButtons
                                    numbers={item.source_numbers_b}
                                    label="Doc B"
                                    tone="teal"
                                    onJump={jumpToSource}
                                  />
                                </>
                              ) : (
                                <SourceButtons
                                  numbers={item.source_numbers}
                                  tone="indigo"
                                  onJump={jumpToSource}
                                />
                              )}
                            </div>
                          )}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-xs text-slate-500">No strong similarities identified.</p>
                  )}
                </section>

                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
                    <GitCompare className="h-4 w-4 text-indigo-600" />
                    Important Differences
                  </h3>
                  {activeReport.differences?.length ? (
                    <ul className="mt-3 space-y-2.5">
                      {activeReport.differences.map((item, idx) => (
                        <li key={idx} className="rounded-lg border border-slate-200 bg-white p-3">
                          <div className="flex flex-wrap items-center justify-between gap-1.5">
                            <p className="text-xs font-semibold text-slate-900">{item.point}</p>
                            {item.category && (
                              <StatusBadge variant="info">{item.category}</StatusBadge>
                            )}
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-600">
                            {item.details}
                          </p>
                          {item.significance && (
                            <p className="mt-1 text-[11px] italic text-slate-500">
                              Significance: {item.significance}
                            </p>
                          )}
                          {(item.source_numbers_a?.length > 0 ||
                            item.source_numbers_b?.length > 0 ||
                            item.source_numbers?.length > 0) && (
                            <div className="mt-2 flex flex-wrap gap-2">
                              {item.source_numbers_a?.length > 0 ||
                              item.source_numbers_b?.length > 0 ? (
                                <>
                                  <SourceButtons
                                    numbers={item.source_numbers_a}
                                    label="Doc A"
                                    tone="indigo"
                                    onJump={jumpToSource}
                                  />
                                  <SourceButtons
                                    numbers={item.source_numbers_b}
                                    label="Doc B"
                                    tone="teal"
                                    onJump={jumpToSource}
                                  />
                                </>
                              ) : (
                                <SourceButtons
                                  numbers={item.source_numbers}
                                  tone="indigo"
                                  onJump={jumpToSource}
                                />
                              )}
                            </div>
                          )}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-xs text-slate-500">No major differences noted.</p>
                  )}
                </section>
              </div>

              {/* Methodology & Technical Comparison */}
              <DimensionComparisonTable
                title="Methodology & Technical Comparison"
                icon={Layers}
                rows={activeReport.methodology_comparison}
                docATitle={docATitle}
                docBTitle={docBTitle}
                onJump={jumpToSource}
              />

              {/* Results & Metrics Comparison */}
              <DimensionComparisonTable
                title="Results & Metrics Comparison"
                icon={BarChart3}
                rows={activeReport.results_metrics_comparison}
                docATitle={docATitle}
                docBTitle={docBTitle}
                onJump={jumpToSource}
              />

              {/* Contradictions (Two-sided Verified) */}
              <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
                  <AlertTriangle className="h-4 w-4 text-amber-600" />
                  Contradictions &amp; Conflicting Findings
                </h3>
                {activeReport.conflicting_information?.length ? (
                  <ul className="mt-3 space-y-2.5">
                    {activeReport.conflicting_information.map((item, idx) => (
                      <li
                        key={idx}
                        className="rounded-lg border border-amber-200 bg-amber-50/50 p-3"
                      >
                        <p className="text-xs font-semibold text-slate-900">{item.point}</p>
                        <p className="mt-1 text-xs leading-relaxed text-slate-700">
                          {item.details}
                        </p>
                        {item.significance && (
                          <p className="mt-1 text-[11px] italic text-amber-900/80">
                            Impact: {item.significance}
                          </p>
                        )}
                        <div className="mt-2 flex flex-wrap gap-2">
                          <SourceButtons
                            numbers={item.source_numbers_a}
                            label="Doc A"
                            tone="indigo"
                            onJump={jumpToSource}
                          />
                          <SourceButtons
                            numbers={item.source_numbers_b}
                            label="Doc B"
                            tone="teal"
                            onJump={jumpToSource}
                          />
                        </div>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-2 text-xs text-slate-600">
                    No verified two-sided factual or methodological contradictions were found in the analyzed excerpts.
                  </p>
                )}
              </section>

              {/* Strengths & Weaknesses */}
              {hasSW && (
                <div className="grid gap-5 md:grid-cols-2">
                  <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                    <h3 className="font-serif text-base font-semibold text-slate-900">
                      Strengths &amp; Limitations — {docATitle}
                    </h3>
                    {sw.document_a_strengths?.length > 0 && (
                      <div className="mt-3">
                        <p className="text-[11px] font-semibold uppercase tracking-wide text-emerald-700">
                          Strengths
                        </p>
                        <ul className="mt-1 list-disc space-y-1 pl-5 text-xs text-slate-700">
                          {sw.document_a_strengths.map((s, idx) => (
                            <li key={idx}>{s}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {sw.document_a_weaknesses?.length > 0 && (
                      <div className="mt-3">
                        <p className="text-[11px] font-semibold uppercase tracking-wide text-amber-700">
                          Limitations / Weaknesses
                        </p>
                        <ul className="mt-1 list-disc space-y-1 pl-5 text-xs text-slate-700">
                          {sw.document_a_weaknesses.map((w, idx) => (
                            <li key={idx}>{w}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </section>

                  <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                    <h3 className="font-serif text-base font-semibold text-slate-900">
                      Strengths &amp; Limitations — {docBTitle}
                    </h3>
                    {sw.document_b_strengths?.length > 0 && (
                      <div className="mt-3">
                        <p className="text-[11px] font-semibold uppercase tracking-wide text-emerald-700">
                          Strengths
                        </p>
                        <ul className="mt-1 list-disc space-y-1 pl-5 text-xs text-slate-700">
                          {sw.document_b_strengths.map((s, idx) => (
                            <li key={idx}>{s}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {sw.document_b_weaknesses?.length > 0 && (
                      <div className="mt-3">
                        <p className="text-[11px] font-semibold uppercase tracking-wide text-amber-700">
                          Limitations / Weaknesses
                        </p>
                        <ul className="mt-1 list-disc space-y-1 pl-5 text-xs text-slate-700">
                          {sw.document_b_weaknesses.map((w, idx) => (
                            <li key={idx}>{w}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </section>
                </div>
              )}

              {/* Missing Information & Research Gaps */}
              <div className="grid gap-5 md:grid-cols-2">
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Missing in {docATitle}
                  </h3>
                  {activeReport.missing_information?.missing_in_first?.length ? (
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-xs text-slate-700">
                      {activeReport.missing_information.missing_in_first.map((m, idx) => (
                        <li key={idx}>{m}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-xs text-slate-500">None reported.</p>
                  )}
                </section>

                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Missing in {docBTitle}
                  </h3>
                  {activeReport.missing_information?.missing_in_second?.length ? (
                    <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-xs text-slate-700">
                      {activeReport.missing_information.missing_in_second.map((m, idx) => (
                        <li key={idx}>{m}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-xs text-slate-500">None reported.</p>
                  )}
                </section>
              </div>

              {activeReport.missing_information?.research_gaps?.length > 0 && (
                <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Research &amp; Evidence Gaps
                  </h3>
                  <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-xs text-slate-700">
                    {activeReport.missing_information.research_gaps.map((g, idx) => (
                      <li key={idx}>{g}</li>
                    ))}
                  </ul>
                </section>
              )}

              {/* Important Observations & Overall Synthesis */}
              <section className="space-y-3 rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
                {activeReport.important_observations?.length > 0 && (
                  <div>
                    <h3 className="font-serif text-base font-semibold text-slate-900">
                      Important Observations
                    </h3>
                    <ul className="mt-2 list-disc space-y-1.5 pl-5 text-sm text-slate-700">
                      {activeReport.important_observations.map((obs, idx) => (
                        <li key={idx}>{obs}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div>
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    Evidence-Backed Overall Synthesis
                  </h3>
                  <p className="mt-1.5 text-sm leading-relaxed text-slate-800">
                    {activeReport.final_summary}
                  </p>
                </div>
              </section>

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

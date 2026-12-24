import {
  AlertCircle,
  CheckCircle2,
  CheckSquare,
  ChevronLeft,
  ChevronRight,
  GraduationCap,
  Loader2,
  RotateCw,
  Sparkles,
  Square,
  Trash2,
  XCircle,
} from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { documentsApi, studyApi } from '../services/api'

export function StudyPage() {
  const { accessToken, isAuthenticated, authLoading } = useAuth()

  const [documents, setDocuments] = useState([])
  const [selectedDocIds, setSelectedDocIds] = useState([])
  const [materialType, setMaterialType] = useState('mcq')
  const [difficulty, setDifficulty] = useState('medium')
  const [count, setCount] = useState(5)

  const [savedMaterials, setSavedMaterials] = useState([])
  const [activeMaterial, setActiveMaterial] = useState(null)

  // Quiz / Practice mode state
  const [selectedAnswers, setSelectedAnswers] = useState({})
  const [gradeResult, setGradeResult] = useState(null)
  const [grading, setGrading] = useState(false)

  // Flashcard state
  const [cardIndex, setCardIndex] = useState(0)
  const [cardFlipped, setCardFlipped] = useState(false)
  const [savingFlashcard, setSavingFlashcard] = useState(false)

  // Important questions state
  const [revealedAnswers, setRevealedAnswers] = useState({})

  const [loadingList, setLoadingList] = useState(false)
  const [generating, setGenerating] = useState(false)
  const [error, setError] = useState(null)

  const loadData = useCallback(async () => {
    if (!accessToken) return
    setLoadingList(true)
    setError(null)
    try {
      const [docsRes, materialsRes] = await Promise.all([
        documentsApi.list({ limit: 100 }, accessToken),
        studyApi.list(accessToken),
      ])
      const completed = (docsRes.items || []).filter((d) =>
        ['completed', 'processed'].includes(d.processing_status),
      )
      setDocuments(completed)
      setSavedMaterials(materialsRes || [])
      if (materialsRes?.length > 0) {
        setActiveMaterial((prev) => prev || materialsRes[0])
      }
    } catch (err) {
      if (err?.name !== 'AbortError') {
        setError(err.message || 'Failed to load Study Mode workspace.')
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

  function selectMaterial(item) {
    setActiveMaterial(item)
    setSelectedAnswers({})
    setGradeResult(null)
    setCardIndex(0)
    setCardFlipped(false)
    setRevealedAnswers({})
  }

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
      const created = await studyApi.generate(
        {
          document_ids: selectedDocIds,
          material_type: materialType,
          difficulty,
          count: Number(count),
        },
        accessToken,
      )
      selectMaterial(created)
      setSavedMaterials((prev) => [created, ...prev.filter((m) => m.id !== created.id)])
    } catch (err) {
      setError(err.message || 'Failed to generate study material.')
    } finally {
      setGenerating(false)
    }
  }

  async function handleGradeQuiz() {
    if (!activeMaterial || grading) return
    setGrading(true)
    setError(null)
    try {
      const res = await studyApi.grade(
        {
          material_id: activeMaterial.id,
          answers: selectedAnswers,
        },
        accessToken,
      )
      setGradeResult(res)
      const updated = {
        ...activeMaterial,
        last_score: {
          correct_count: res.correct_count,
          total_questions: res.total_questions,
          score_percentage: res.score_percentage,
        },
      }
      setActiveMaterial(updated)
      setSavedMaterials((prev) => prev.map((m) => (m.id === updated.id ? updated : m)))
    } catch (err) {
      setError(err.message || 'Failed to grade quiz.')
    } finally {
      setGrading(false)
    }
  }

  async function handleMarkFlashcard(cardId, nextStatus) {
    if (!activeMaterial || savingFlashcard) return
    setSavingFlashcard(true)
    setError(null)
    try {
      const updated = await studyApi.updateFlashcards(
        activeMaterial.id,
        { [cardId]: nextStatus },
        accessToken,
      )
      setActiveMaterial(updated)
      setSavedMaterials((prev) => prev.map((m) => (m.id === updated.id ? updated : m)))
    } catch (err) {
      setError(err.message || 'Failed to update flashcard progress.')
    } finally {
      setSavingFlashcard(false)
    }
  }

  async function handleDelete(event, materialId) {
    event.stopPropagation()
    setError(null)
    try {
      await studyApi.remove(materialId, accessToken)
      const next = savedMaterials.filter((m) => m.id !== materialId)
      setSavedMaterials(next)
      if (activeMaterial?.id === materialId) {
        selectMaterial(next[0] || null)
      }
    } catch (err) {
      setError(err.message || 'Failed to delete study material.')
    }
  }

  if (!authLoading && !isAuthenticated) {
    return (
      <div className="space-y-6">
        <PageHeader
          title="Study Mode"
          description="Generate interactive MCQs, flashcards, important questions, and practice quizzes."
        />
        <AuthPromptCard />
      </div>
    )
  }

  const activeFlashcards = activeMaterial?.flashcards || []
  const currentCard = activeFlashcards[cardIndex] || null

  return (
    <div className="space-y-6">
      <PageHeader
        title="Study Mode"
        description="Transform uploaded documents into grounded MCQs, flashcards, exam questions, and graded quizzes."
      />

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-4">
        {/* Left Controls */}
        <aside className="space-y-5 lg:col-span-1">
          <form
            onSubmit={handleGenerate}
            className="space-y-3.5 rounded-xl border border-slate-200 bg-[#FCFBF8] p-4"
          >
            <h2 className="font-serif text-base font-semibold text-slate-900">Study Generator</h2>

            {loadingList ? (
              <p className="text-xs text-slate-500">Loading documents...</p>
            ) : documents.length === 0 ? (
              <p className="text-xs text-slate-500">No processed documents available.</p>
            ) : (
              <ul className="max-h-44 space-y-1.5 overflow-y-auto pr-1">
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
              <label className="block text-xs font-medium text-slate-700">Study Mode</label>
              <select
                value={materialType}
                onChange={(e) => setMaterialType(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              >
                <option value="mcq">Multiple Choice (MCQ)</option>
                <option value="quiz">Practice Quiz</option>
                <option value="flashcard">Flashcards</option>
                <option value="important_questions">Important Questions</option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-xs font-medium text-slate-700">Difficulty</label>
                <select
                  value={difficulty}
                  onChange={(e) => setDifficulty(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
                >
                  <option value="easy">Easy</option>
                  <option value="medium">Medium</option>
                  <option value="hard">Hard</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">Items</label>
                <select
                  value={count}
                  onChange={(e) => setCount(Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
                >
                  <option value={3}>3</option>
                  <option value={5}>5</option>
                  <option value={8}>8</option>
                  <option value={10}>10</option>
                </select>
              </div>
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
              {generating ? 'Generating...' : 'Generate Study Set'}
            </button>
          </form>

          <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-4">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="font-serif text-base font-semibold text-slate-900">Saved Sets</h2>
              <span className="text-xs text-slate-500">{savedMaterials.length}</span>
            </div>
            {savedMaterials.length === 0 ? (
              <p className="text-xs text-slate-500">No study sets generated yet.</p>
            ) : (
              <ul className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
                {savedMaterials.map((item) => (
                  <li key={item.id}>
                    <div
                      role="button"
                      tabIndex={0}
                      onClick={() => selectMaterial(item)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') selectMaterial(item)
                      }}
                      className={`group flex cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs ${
                        activeMaterial?.id === item.id
                          ? 'bg-indigo-100/70 font-medium text-indigo-800'
                          : 'text-slate-700 hover:bg-slate-100'
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate">{item.document_titles.join(', ')}</p>
                        <p className="text-[10px] capitalize text-slate-500">
                          {item.material_type.replace('_', ' ')} · {item.difficulty}
                          {item.last_score ? ` · ${item.last_score.score_percentage}%` : ''}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={(e) => handleDelete(e, item.id)}
                        aria-label="Delete study set"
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

        {/* Interactive Study Workspace */}
        <section className="space-y-5 lg:col-span-3">
          {generating ? (
            <div className="flex items-center justify-center gap-2 rounded-xl border border-slate-200 bg-[#FCFBF8] py-20 text-sm text-slate-600">
              <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
              Generating grounded study materials...
            </div>
          ) : !activeMaterial ? (
            <EmptyState
              icon={GraduationCap}
              title="Ready to study"
              description="Select one or more processed documents on the left to generate MCQs, interactive flashcards, important questions, or a practice quiz."
            />
          ) : (
            <div className="space-y-5">
              <div className="space-y-3 rounded-xl border border-slate-200 bg-[#FCFBF8] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="font-serif text-lg font-semibold text-slate-900">
                      {activeMaterial.document_titles.join(' + ')}
                    </h2>
                    <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs capitalize text-slate-500">
                      <span>
                        {activeMaterial.material_type.replace('_', ' ')} · Difficulty:{' '}
                        {activeMaterial.difficulty}
                      </span>
                      {activeMaterial.document_types?.length > 0 && (
                        <StatusBadge variant="neutral">
                          {activeMaterial.document_types[0].replace('_', ' ')}
                        </StatusBadge>
                      )}
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {activeMaterial.coverage && (
                      <StatusBadge variant={activeMaterial.coverage.is_partial ? 'warning' : 'success'}>
                        Coverage: {activeMaterial.coverage.coverage_pct}% (
                        {activeMaterial.coverage.analyzed_chunks}/{activeMaterial.coverage.total_chunks})
                      </StatusBadge>
                    )}
                    {activeMaterial.last_score && (
                      <StatusBadge variant="success">
                        Last Score: {activeMaterial.last_score.correct_count}/
                        {activeMaterial.last_score.total_questions} (
                        {activeMaterial.last_score.score_percentage}%)
                      </StatusBadge>
                    )}
                  </div>
                </div>

                {activeMaterial.validation_warnings?.length > 0 && (
                  <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-2.5 text-xs text-amber-900">
                    <ul className="list-disc space-y-0.5 pl-4">
                      {activeMaterial.validation_warnings.map((w, idx) => (
                        <li key={idx}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>

              {/* 1. MCQ / Practice Quiz */}
              {(activeMaterial.material_type === 'mcq' ||
                activeMaterial.material_type === 'quiz') && (
                <div className="space-y-4">
                  {gradeResult && (
                    <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-4">
                      <p className="font-serif text-lg font-semibold text-slate-900">
                        Score: {gradeResult.correct_count} / {gradeResult.total_questions} (
                        {gradeResult.score_percentage}%)
                      </p>
                      <p className="mt-1 text-xs text-slate-700">
                        {gradeResult.performance_summary}
                      </p>
                    </div>
                  )}

                  {activeMaterial.mcqs.map((q, qIdx) => {
                    const graded = gradeResult?.results?.find((r) => r.question_id === q.id)
                    return (
                      <article
                        key={q.id}
                        className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5"
                      >
                        <div className="flex items-start justify-between gap-3">
                          <div className="space-y-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              {q.cognitive_level && (
                                <StatusBadge variant="info">
                                  {q.cognitive_level}
                                </StatusBadge>
                              )}
                              {q.topic && (
                                <StatusBadge variant="neutral">{q.topic}</StatusBadge>
                              )}
                              {q.is_source_verified === false && (
                                <StatusBadge variant="warning">Unverified source</StatusBadge>
                              )}
                            </div>
                            <p className="text-sm font-semibold text-slate-900">
                              {qIdx + 1}. {q.question}
                            </p>
                          </div>
                          {q.page_number !== null && q.page_number !== undefined && (
                            <span className="shrink-0 whitespace-nowrap">
                              <StatusBadge variant="neutral">Page {q.page_number}</StatusBadge>
                            </span>
                          )}
                        </div>

                        <div className="mt-3 space-y-2">
                          {q.options.map((opt, optIdx) => {
                            const isSelected = selectedAnswers[q.id] === optIdx
                            let optionTone = 'border-slate-200 bg-white text-slate-800 hover:bg-slate-50'
                            if (graded) {
                              if (optIdx === graded.correct_index) {
                                optionTone = 'border-emerald-300 bg-emerald-50 text-emerald-900'
                              } else if (isSelected && !graded.is_correct) {
                                optionTone = 'border-rose-300 bg-rose-50 text-rose-900'
                              }
                            } else if (isSelected) {
                              optionTone = 'border-indigo-400 bg-indigo-50 text-indigo-900'
                            }

                            return (
                              <button
                                key={optIdx}
                                type="button"
                                disabled={Boolean(gradeResult)}
                                onClick={() =>
                                  setSelectedAnswers((prev) => ({ ...prev, [q.id]: optIdx }))
                                }
                                className={`flex w-full items-center justify-between rounded-lg border px-3.5 py-2.5 text-left text-xs font-medium transition-colors ${optionTone}`}
                              >
                                <span>
                                  {String.fromCharCode(65 + optIdx)}. {opt}
                                </span>
                                {graded && optIdx === graded.correct_index && (
                                  <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                                )}
                                {graded && isSelected && !graded.is_correct && (
                                  <XCircle className="h-4 w-4 text-rose-600" />
                                )}
                              </button>
                            )
                          })}
                        </div>

                        {graded && (
                          <div className="mt-3 rounded-lg border border-slate-200 bg-white p-3 text-xs text-slate-700">
                            <p className="font-semibold text-slate-900">Explanation:</p>
                            <p className="mt-0.5">{graded.explanation}</p>
                            {q.excerpt && (
                              <p className="mt-2 border-l-2 border-indigo-200 pl-2.5 italic text-slate-600">
                                {q.excerpt}
                              </p>
                            )}
                            {q.source_document ? (
                              <p className="mt-1.5 text-[11px] text-slate-500">
                                Source{q.source_number ? ` ${q.source_number}` : ''}: {q.source_document}
                                {q.page_number ? ` · Page ${q.page_number}` : ''}
                              </p>
                            ) : (
                              <p className="mt-1.5 text-[11px] text-amber-700">
                                Source reference could not be verified against the analyzed excerpts.
                              </p>
                            )}
                          </div>
                        )}
                      </article>
                    )
                  })}

                  <div className="flex items-center justify-end gap-3">
                    {gradeResult ? (
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedAnswers({})
                          setGradeResult(null)
                        }}
                        className="rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        Retake Quiz
                      </button>
                    ) : (
                      <button
                        type="button"
                        disabled={grading || Object.keys(selectedAnswers).length === 0}
                        onClick={handleGradeQuiz}
                        className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {grading ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
                        Submit &amp; Grade Quiz
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* 2. Interactive Flashcards */}
              {activeMaterial.material_type === 'flashcard' && currentCard && (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
                    <span className="flex flex-wrap items-center gap-2">
                      <span>
                        Card {cardIndex + 1} of {activeFlashcards.length} · Topic: {currentCard.topic}
                      </span>
                      {currentCard.cognitive_level && (
                        <StatusBadge variant="info">{currentCard.cognitive_level}</StatusBadge>
                      )}
                      {currentCard.is_source_verified === false && (
                        <StatusBadge variant="warning">Unverified source</StatusBadge>
                      )}
                    </span>
                    <StatusBadge
                      variant={
                        currentCard.status === 'known'
                          ? 'success'
                          : currentCard.status === 'needs_revision'
                            ? 'warning'
                            : 'neutral'
                      }
                    >
                      {currentCard.status.replace('_', ' ')}
                    </StatusBadge>
                  </div>

                  <button
                    type="button"
                    onClick={() => setCardFlipped((prev) => !prev)}
                    className="flex min-h-[240px] w-full flex-col items-center justify-center rounded-xl border border-slate-200 bg-[#FCFBF8] p-8 text-center transition-colors hover:border-indigo-300"
                  >
                    <span className="mb-3 inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-indigo-600">
                      <RotateCw className="h-3.5 w-3.5" />
                      {cardFlipped ? 'Answer (click to flip)' : 'Question (click to reveal answer)'}
                    </span>
                    <p className="max-w-xl font-serif text-xl font-semibold leading-relaxed text-slate-900">
                      {cardFlipped ? currentCard.back : currentCard.front}
                    </p>
                    {cardFlipped && currentCard.excerpt && (
                      <p className="mt-4 max-w-xl border-l-2 border-indigo-200 pl-3 text-left text-xs italic text-slate-600">
                        {currentCard.excerpt}
                      </p>
                    )}
                    {cardFlipped && (
                      currentCard.source_document ? (
                        <p className="mt-2 text-xs text-slate-500">
                          Source{currentCard.source_number ? ` ${currentCard.source_number}` : ''}: {currentCard.source_document}
                          {currentCard.page_number ? ` · Page ${currentCard.page_number}` : ''}
                        </p>
                      ) : (
                        <p className="mt-2 text-xs text-amber-700">
                          Source reference could not be verified.
                        </p>
                      )
                    )}
                  </button>

                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={cardIndex === 0}
                        onClick={() => {
                          setCardIndex((prev) => Math.max(0, prev - 1))
                          setCardFlipped(false)
                        }}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                      >
                        <ChevronLeft className="h-4 w-4" />
                        Previous
                      </button>
                      <button
                        type="button"
                        disabled={cardIndex >= activeFlashcards.length - 1}
                        onClick={() => {
                          setCardIndex((prev) => Math.min(activeFlashcards.length - 1, prev + 1))
                          setCardFlipped(false)
                        }}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                      >
                        Next
                        <ChevronRight className="h-4 w-4" />
                      </button>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={savingFlashcard}
                        onClick={() => handleMarkFlashcard(currentCard.id, 'needs_revision')}
                        className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-800 hover:bg-amber-100"
                      >
                        Needs Revision
                      </button>
                      <button
                        type="button"
                        disabled={savingFlashcard}
                        onClick={() => handleMarkFlashcard(currentCard.id, 'known')}
                        className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Mark as Known
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* 3. Important Questions */}
              {activeMaterial.material_type === 'important_questions' && (
                <div className="space-y-3">
                  {activeMaterial.important_questions.map((item, idx) => {
                    const isOpen = Boolean(revealedAnswers[item.id])
                    return (
                      <article
                        key={item.id}
                        className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5"
                      >
                        <div className="flex items-start justify-between gap-3">
                          <div className="space-y-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <StatusBadge variant="neutral">
                                {item.question_type.replace('_', ' ')}
                              </StatusBadge>
                              {item.cognitive_level && (
                                <StatusBadge variant="info">{item.cognitive_level}</StatusBadge>
                              )}
                              {item.topic && (
                                <StatusBadge variant="neutral">{item.topic}</StatusBadge>
                              )}
                              {item.is_source_verified === false && (
                                <StatusBadge variant="warning">Unverified source</StatusBadge>
                              )}
                            </div>
                            <p className="text-sm font-semibold text-slate-900">
                              {idx + 1}. {item.question}
                            </p>
                          </div>
                          {item.page_number !== null && item.page_number !== undefined && (
                            <StatusBadge variant="info">Page {item.page_number}</StatusBadge>
                          )}
                        </div>

                        <button
                          type="button"
                          onClick={() =>
                            setRevealedAnswers((prev) => ({ ...prev, [item.id]: !isOpen }))
                          }
                          className="mt-3 text-xs font-semibold text-indigo-600 hover:text-indigo-700"
                        >
                          {isOpen ? 'Hide Suggested Answer' : 'Show Suggested Answer'}
                        </button>

                        {isOpen && (
                          <div className="mt-3 rounded-lg border border-slate-200 bg-white p-3.5 text-sm leading-relaxed text-slate-800">
                            <p>{item.suggested_answer}</p>
                            {item.excerpt && (
                              <p className="mt-2 border-l-2 border-indigo-200 pl-2.5 text-xs italic text-slate-600">
                                {item.excerpt}
                              </p>
                            )}
                            {item.source_document ? (
                              <p className="mt-2 text-xs text-slate-500">
                                Source{item.source_number ? ` ${item.source_number}` : ''}: {item.source_document}
                                {item.page_number ? ` · Page ${item.page_number}` : ''}
                              </p>
                            ) : (
                              <p className="mt-2 text-xs text-amber-700">
                                Source reference could not be verified.
                              </p>
                            )}
                          </div>
                        )}
                      </article>
                    )
                  })}
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  )
}

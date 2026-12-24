import {
  AlertCircle,
  BookOpenCheck,
  ExternalLink,
  FileText,
  Info,
  Loader2,
  MessageSquarePlus,
  MessageSquareText,
  Send,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { PageHeader } from '../components/PageHeader'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { chatApi, collectionsApi, documentsApi } from '../services/api'

const SUGGESTED_QUESTIONS = [
  'Explain the main ideas in my documents in simple words.',
  'What key concepts or definitions are covered?',
  'Summarize the most important takeaways as bullet points.',
  'Hi! What can you help me with?',
]

function renderInlineFormatting(text, citationMap = null, onCitationClick = null) {
  const parts = String(text).split(/(\*\*[^*]+\*\*|`[^`]+`|\[Source\s+\d+\])/gi)
  return parts.map((part, idx) => {
    const srcMatch = part.match(/^\[Source\s+(\d+)\]$/i)
    if (srcMatch && citationMap) {
      const num = Number(srcMatch[1])
      const cit = citationMap.get(num)
      if (cit && onCitationClick) {
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onCitationClick(cit)}
            className="mx-0.5 inline-flex items-center rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-700 transition-colors hover:bg-indigo-200"
            title={`${cit.filename}${cit.page_number ? ` · Page ${cit.page_number}` : ''}`}
          >
            Source {num}
          </button>
        )
      }
    }
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-slate-900">
          {part.slice(2, -2)}
        </strong>
      )
    }
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={idx}
          className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-800"
        >
          {part.slice(1, -1)}
        </code>
      )
    }
    return part
  })
}

function FormattedMessage({ content, citations = [], onCitationClick = null }) {
  const citationMap = new Map((citations || []).map((c) => [c.source_number, c]))
  const blocks = String(content || '')
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean)

  return (
    <div className="space-y-2.5 text-sm leading-relaxed">
      {blocks.map((block, bIdx) => {
        const lines = block.split('\n').map((l) => l.trim()).filter(Boolean)
        const isBulletList = lines.length > 0 && lines.every((l) => /^[-*•]\s+/.test(l))
        const isOrderedList = lines.length > 0 && lines.every((l) => /^\d+[.)]\s+/.test(l))

        if (isBulletList) {
          return (
            <ul key={bIdx} className="list-disc space-y-1 pl-5">
              {lines.map((line, lIdx) => (
                <li key={lIdx}>
                  {renderInlineFormatting(line.replace(/^[-*•]\s+/, ''), citationMap, onCitationClick)}
                </li>
              ))}
            </ul>
          )
        }

        if (isOrderedList) {
          return (
            <ol key={bIdx} className="list-decimal space-y-1 pl-5">
              {lines.map((line, lIdx) => (
                <li key={lIdx}>
                  {renderInlineFormatting(line.replace(/^\d+[.)]\s+/, ''), citationMap, onCitationClick)}
                </li>
              ))}
            </ol>
          )
        }

        return (
          <p key={bIdx} className="whitespace-pre-wrap">
            {renderInlineFormatting(block, citationMap, onCitationClick)}
          </p>
        )
      })}
    </div>
  )
}

export function ChatPage() {
  const { accessToken, isAuthenticated, authLoading } = useAuth()

  // Sessions & scope state
  const [sessions, setSessions] = useState([])
  const [sessionsLoading, setSessionsLoading] = useState(false)
  const [activeSessionId, setActiveSessionId] = useState(null)
  const [messages, setMessages] = useState([])
  const [messagesLoading, setMessagesLoading] = useState(false)

  // Scope options
  const [documents, setDocuments] = useState([])
  const [collections, setCollections] = useState([])
  const [scopeType, setScopeType] = useState('all')
  const [scopeId, setScopeId] = useState('')

  // Composer & response state
  const [question, setQuestion] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState(null)
  const [selectedCitation, setSelectedCitation] = useState(null)

  const messagesEndRef = useRef(null)

  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [])

  useEffect(() => {
    scrollToBottom()
  }, [messages, sending, scrollToBottom])

  useEffect(() => {
    if (!selectedCitation) return undefined
    const handleEsc = (event) => {
      if (event.key === 'Escape') {
        setSelectedCitation(null)
      }
    }
    window.addEventListener('keydown', handleEsc)
    return () => window.removeEventListener('keydown', handleEsc)
  }, [selectedCitation])

  const loadSidebarData = useCallback(async () => {
    if (!accessToken) return
    setSessionsLoading(true)
    try {
      const [sessRes, docsRes, colsRes] = await Promise.all([
        chatApi.listSessions(accessToken),
        documentsApi.list({ limit: 100 }, accessToken),
        collectionsApi.list(accessToken),
      ])
      setSessions(sessRes.items || [])
      setDocuments((docsRes.items || []).filter((d) => ['completed', 'processed'].includes(d.processing_status)))
      setCollections(colsRes.items || [])
    } catch (err) {
      if (err?.name !== 'AbortError') {
        setError(err.message || 'Failed to load chat workspace data.')
      }
    } finally {
      setSessionsLoading(false)
    }
  }, [accessToken])

  useEffect(() => {
    if (!authLoading && isAuthenticated) {
      loadSidebarData()
    }
  }, [authLoading, isAuthenticated, loadSidebarData])

  async function handleSelectSession(sessionId) {
    setActiveSessionId(sessionId)
    setMessagesLoading(true)
    setError(null)
    try {
      const detail = await chatApi.getSession(sessionId, accessToken)
      setMessages(detail.messages || [])
      setScopeType(detail.session.scope_type || 'all')
      setScopeId(detail.session.scope_id || '')
    } catch (err) {
      setError(err.message || 'Failed to load conversation history.')
    } finally {
      setMessagesLoading(false)
    }
  }

  function handleStartNewChat() {
    setActiveSessionId(null)
    setMessages([])
    setError(null)
  }

  async function handleDeleteSession(event, sessionId) {
    event.stopPropagation()
    setError(null)
    try {
      await chatApi.deleteSession(sessionId, accessToken)
      if (activeSessionId === sessionId) {
        handleStartNewChat()
      }
      await loadSidebarData()
    } catch (err) {
      setError(err.message || 'Failed to delete chat session.')
    }
  }

  async function submitQuestion(textToSend) {
    const trimmed = textToSend.trim()
    if (!trimmed || sending) return

    if ((scopeType === 'document' || scopeType === 'collection') && !scopeId) {
      setError(`Please select a ${scopeType} before asking a question.`)
      return
    }

    setError(null)
    setSending(true)
    setQuestion('')

    const optimisticUserMsg = {
      id: `temp-${Date.now()}`,
      role: 'user',
      content: trimmed,
      citations: [],
      created_at: new Date().toISOString(),
    }
    setMessages((prev) => [...prev, optimisticUserMsg])

    try {
      const res = await chatApi.ask(
        {
          question: trimmed,
          session_id: activeSessionId,
          scope_type: scopeType,
          scope_id: scopeType === 'all' ? null : scopeId,
        },
        accessToken,
      )

      setActiveSessionId(res.session_id)
      const assistantMsg = {
        id: res.assistant_message_id,
        role: 'assistant',
        content: res.answer,
        citations: res.citations || [],
        no_relevant_documents: res.no_relevant_documents,
        query_intent: res.query_intent,
        rejected_citations_count: res.rejected_citations_count || 0,
        coverage_note: res.coverage_note,
        model_used: res.model_used,
        retrieval_counts: res.retrieval_counts,
        created_at: new Date().toISOString(),
      }

      setMessages((prev) => [
        ...prev.filter((m) => m.id !== optimisticUserMsg.id),
        { ...optimisticUserMsg, id: res.user_message_id },
        assistantMsg,
      ])

      const sessRes = await chatApi.listSessions(accessToken)
      setSessions(sessRes.items || [])
    } catch (err) {
      setMessages((prev) => prev.filter((m) => m.id !== optimisticUserMsg.id))
      setQuestion(trimmed)
      setError(err.message || 'Failed to generate a response.')
    } finally {
      setSending(false)
    }
  }

  function handleFormSubmit(event) {
    event.preventDefault()
    submitQuestion(question)
  }

  function handleKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      submitQuestion(question)
    }
  }

  if (!authLoading && !isAuthenticated) {
    return (
      <div className="space-y-6">
        <PageHeader
          title="AI Chat"
          description="Ask questions grounded in your uploaded documents with verifiable source citations."
        />
        <AuthPromptCard />
      </div>
    )
  }

  return (
    <div className="space-y-5">
      <PageHeader
        title="AI Chat"
        description="Ask grounded questions across your library using hybrid semantic + keyword retrieval."
        actions={
          <button
            type="button"
            onClick={handleStartNewChat}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
          >
            <MessageSquarePlus className="h-4 w-4" />
            New Conversation
          </button>
        }
      />

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-4">
        {/* Left Sidebar: Scope & Chat History */}
        <aside className="flex min-w-0 flex-col gap-4 overflow-hidden rounded-xl border border-slate-200 bg-[#FCFBF8] p-4 lg:col-span-1">
          <div className="space-y-2.5">
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
              Knowledge Scope
            </label>
            <select
              value={scopeType}
              onChange={(e) => {
                setScopeType(e.target.value)
                setScopeId('')
              }}
              aria-label="Knowledge scope type"
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-900 focus:border-indigo-500 focus:bg-white focus:outline-none"
            >
              <option value="all">All Processed Documents</option>
              <option value="document">Single Document</option>
              <option value="collection">Specific Collection</option>
            </select>

            {scopeType === 'document' && (
              <select
                value={scopeId}
                onChange={(e) => setScopeId(e.target.value)}
                aria-label="Select document scope"
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:bg-white focus:outline-none"
              >
                <option value="">Select a document...</option>
                {documents.map((doc) => (
                  <option key={doc.id} value={doc.id}>
                    {doc.title}
                  </option>
                ))}
              </select>
            )}

            {scopeType === 'collection' && (
              <select
                value={scopeId}
                onChange={(e) => setScopeId(e.target.value)}
                aria-label="Select collection scope"
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:bg-white focus:outline-none"
              >
                <option value="">Select a collection...</option>
                {collections.map((col) => (
                  <option key={col.id} value={col.id}>
                    {col.name} ({col.document_count})
                  </option>
                ))}
              </select>
            )}
          </div>

          <div className="border-t border-slate-200 pt-3">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="font-serif text-base font-semibold text-slate-900">History</h2>
              <span className="text-xs text-slate-500">{sessions.length}</span>
            </div>

            {sessionsLoading ? (
              <p className="py-4 text-xs text-slate-500">Loading conversations...</p>
            ) : sessions.length === 0 ? (
              <p className="py-4 text-xs text-slate-500">
                No saved conversations yet. Ask a question to start one.
              </p>
            ) : (
              <ul className="max-h-[380px] space-y-1 overflow-y-auto pr-1">
                {sessions.map((sess) => (
                  <li key={sess.id}>
                    <div
                      onClick={() => handleSelectSession(sess.id)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') handleSelectSession(sess.id)
                      }}
                      className={`group flex cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs transition-colors ${
                        activeSessionId === sess.id
                          ? 'bg-indigo-100/70 font-medium text-indigo-800'
                          : 'text-slate-700 hover:bg-slate-100'
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate">{sess.title}</p>
                        <p className="mt-0.5 text-[10px] text-slate-400">
                          {new Date(sess.updated_at).toLocaleDateString()}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={(e) => handleDeleteSession(e, sess.id)}
                        aria-label={`Delete conversation ${sess.title}`}
                        className="rounded p-1 text-slate-400 opacity-70 hover:bg-white hover:text-rose-600 group-hover:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </aside>

        {/* Main Chat Panel */}
        <section className="flex h-[640px] flex-col rounded-xl border border-slate-200 bg-[#FCFBF8] lg:col-span-3">
          {/* Message Stream */}
          <div className="flex-1 overflow-y-auto p-5">
            {messagesLoading ? (
              <div className="flex h-full items-center justify-center gap-2 text-sm text-slate-500">
                <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
                Loading conversation...
              </div>
            ) : messages.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center text-center">
                <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl border border-indigo-200 bg-indigo-50 text-indigo-600">
                  <MessageSquareText className="h-5 w-5" />
                </div>
                <h2 className="font-serif text-xl font-semibold text-slate-900">
                  Chat or ask about your documents
                </h2>
                <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-600">
                  {documents.length === 0
                    ? 'Chat normally about any topic, or upload documents in My Documents to get source-cited answers.'
                    : `Chat naturally on any topic, or ask questions across ${documents.length} processed document(s) with citations.`}
                </p>

                <div className="mt-6 grid w-full max-w-xl gap-2 sm:grid-cols-2">
                  {SUGGESTED_QUESTIONS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      disabled={sending}
                      onClick={() => submitQuestion(prompt)}
                      className="flex items-start gap-2 rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-left text-xs text-slate-700 transition-colors hover:border-indigo-300 hover:bg-indigo-50/50 disabled:opacity-50"
                    >
                      <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-600" />
                      <span>{prompt}</span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="space-y-5">
                {messages.map((msg) => {
                  const isUser = msg.role === 'user'
                  const citations = msg.citations || []
                  const isNoDocs = Boolean(msg.no_relevant_documents) || (msg.role === 'assistant' && citations.length === 0 && msg.content.includes('could not find relevant information'))

                  return (
                    <div
                      key={msg.id}
                      className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}
                    >
                      <div
                        className={`max-w-[85%] rounded-xl px-4 py-3 text-sm leading-relaxed ${
                          isUser
                            ? 'bg-indigo-600 text-white'
                            : 'border border-slate-200 bg-white text-slate-900'
                        }`}
                      >
                        {!isUser && isNoDocs && (
                          <div className="mb-2.5 flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 text-xs text-amber-800">
                            <Info className="h-3.5 w-3.5 shrink-0" />
                            <span>Answered from general knowledge (not found in your selected documents).</span>
                          </div>
                        )}

                        {isUser ? (
                          <p className="whitespace-pre-wrap">{msg.content}</p>
                        ) : (
                          <FormattedMessage
                            content={msg.content}
                            citations={citations}
                            onCitationClick={(cit) => setSelectedCitation(cit)}
                          />
                        )}

                        {!isUser && (msg.model_used || msg.coverage_note || msg.query_intent || msg.rejected_citations_count > 0) && (
                          <div className="mt-2.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 border-t border-slate-100 pt-2 text-[11px] text-slate-500">
                            {msg.query_intent && msg.query_intent !== 'conversational' && (
                              <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium capitalize text-slate-600">
                                {msg.query_intent.replace('_', ' ')}
                              </span>
                            )}
                            {msg.coverage_note && <span>{msg.coverage_note}</span>}
                            {msg.rejected_citations_count > 0 && (
                              <span className="rounded bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                                {msg.rejected_citations_count} invalid citation(s) removed
                              </span>
                            )}
                            {msg.model_used && <span className="text-slate-400">Model: {msg.model_used}</span>}
                          </div>
                        )}
                      </div>

                      {!isUser && citations.length > 0 && (
                        <div className="mt-2.5 w-full max-w-[90%] space-y-2">
                          <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                            <BookOpenCheck className="h-3.5 w-3.5 text-indigo-600" />
                            Sources ({citations.length})
                          </p>
                          <div className="grid gap-2 sm:grid-cols-2">
                            {citations.map((cit) => (
                              <button
                                key={cit.chunk_id}
                                type="button"
                                onClick={() => setSelectedCitation(cit)}
                                className="flex flex-col rounded-lg border border-slate-200 bg-slate-50/80 p-3 text-left transition-colors hover:border-indigo-300 hover:bg-indigo-50/40"
                              >
                                <div className="flex w-full items-center justify-between gap-2">
                                  <span className="inline-flex items-center gap-1.5 truncate text-xs font-semibold text-slate-900">
                                    <span className="rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-700">
                                      Source {cit.source_number}
                                    </span>
                                    <span className="truncate">{cit.filename}</span>
                                  </span>
                                  {cit.page_number !== null && cit.page_number !== undefined && (
                                    <StatusBadge variant="neutral">p. {cit.page_number}</StatusBadge>
                                  )}
                                </div>
                                <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-slate-600">
                                  {cit.excerpt}
                                </p>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  )
                })}

                {sending && (
                  <div className="flex items-start">
                    <div className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs font-medium text-slate-600">
                      <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
                      Searching document chunks and generating grounded answer...
                    </div>
                  </div>
                )}

                <div ref={messagesEndRef} />
              </div>
            )}
          </div>

          {/* Input Composer */}
          <form onSubmit={handleFormSubmit} className="border-t border-slate-200 bg-slate-50/60 p-4">
            <div className="flex items-end gap-2.5">
              <textarea
                rows={2}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={handleKeyDown}
                disabled={sending}
                placeholder="Ask a question about your uploaded documents..."
                aria-label="Ask a question"
                className="flex-1 resize-none rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/15 disabled:opacity-60"
              />
              <button
                type="submit"
                disabled={sending || !question.trim()}
                className="inline-flex h-11 items-center gap-2 rounded-xl bg-indigo-600 px-4 text-xs font-semibold text-white transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Send className="h-4 w-4" />
                Send
              </button>
            </div>
          </form>
        </section>
      </div>

      {/* Clickable Citation Detail Modal */}
      {selectedCitation && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
          <div className="w-full max-w-lg rounded-xl border border-slate-200 bg-[#FCFBF8] p-6 shadow-xl">
            <div className="flex items-start justify-between gap-3 border-b border-slate-200 pb-4">
              <div>
                <div className="flex items-center gap-2">
                  <StatusBadge variant="info">Source {selectedCitation.source_number}</StatusBadge>
                  {selectedCitation.page_number !== null &&
                    selectedCitation.page_number !== undefined && (
                      <StatusBadge variant="neutral">
                        Page {selectedCitation.page_number}
                      </StatusBadge>
                    )}
                </div>
                <h3 className="mt-2 font-serif text-lg font-semibold text-slate-900">
                  {selectedCitation.document_title}
                </h3>
                <p className="mt-0.5 flex items-center gap-1.5 text-xs text-slate-500">
                  <FileText className="h-3.5 w-3.5" />
                  {selectedCitation.filename} · Chunk #{selectedCitation.chunk_index}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSelectedCitation(null)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                aria-label="Close source citation"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="mt-4 space-y-3">
              <div className="rounded-lg border border-slate-200 bg-white p-3.5 text-sm leading-relaxed text-slate-800">
                {selectedCitation.excerpt}
              </div>

              <dl className="grid grid-cols-2 gap-3 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
                <div>
                  <dt className="text-slate-500">Matched By</dt>
                  <dd className="mt-0.5 font-medium capitalize text-slate-900">
                    {(selectedCitation.matched_by || []).join(' + ') || 'hybrid'}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Similarity / Hybrid</dt>
                  <dd className="mt-0.5 font-mono text-slate-900">
                    {selectedCitation.similarity_score !== null &&
                    selectedCitation.similarity_score !== undefined
                      ? `${(selectedCitation.similarity_score * 100).toFixed(1)}%`
                      : '—'}{' '}
                    / {selectedCitation.hybrid_score.toFixed(4)}
                  </dd>
                </div>
                <div className="col-span-2">
                  <dt className="text-slate-500">Document ID</dt>
                  <dd className="mt-0.5 truncate font-mono text-[11px] text-slate-700">
                    {selectedCitation.document_id}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="mt-5 flex items-center justify-between">
              <Link
                to="/documents"
                onClick={() => setSelectedCitation(null)}
                className="inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-600 hover:text-indigo-700"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                Open in My Documents
              </Link>
              <button
                type="button"
                onClick={() => setSelectedCitation(null)}
                className="rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

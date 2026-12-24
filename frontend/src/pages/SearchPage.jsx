import { AlertCircle, FileSearch, FileText, Loader2, Search } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { searchApi } from '../services/api'

export function SearchPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const initialQuery = searchParams.get('q') || ''
  const { accessToken, isAuthenticated, authLoading } = useAuth()

  const [query, setQuery] = useState(initialQuery)
  const [mode, setMode] = useState('hybrid')
  const [results, setResults] = useState([])
  const [searchedQuery, setSearchedQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const runSearch = useCallback(
    async (text, searchMode) => {
      const trimmed = text.trim()
      if (!trimmed || !accessToken) return
      setLoading(true)
      setError(null)
      try {
        const res = await searchApi.query(
          { query: trimmed, mode: searchMode, top_k: 8, scope_type: 'all' },
          accessToken,
        )
        setResults(res.results || [])
        setSearchedQuery(trimmed)
      } catch (err) {
        setError(err.message || 'Search failed.')
      } finally {
        setLoading(false)
      }
    },
    [accessToken],
  )

  useEffect(() => {
    setQuery(initialQuery)
    if (!authLoading && isAuthenticated && initialQuery.trim()) {
      runSearch(initialQuery, mode)
    }
  }, [initialQuery, authLoading, isAuthenticated, mode, runSearch])

  function handleSubmit(event) {
    event.preventDefault()
    const trimmed = query.trim()
    if (!trimmed) return
    setSearchParams({ q: trimmed })
    runSearch(trimmed, mode)
  }

  if (!authLoading && !isAuthenticated) {
    return (
      <div className="space-y-6">
        <PageHeader
          title="Smart Search"
          description="Natural-language semantic search and PostgreSQL keyword retrieval across all document chunks."
        />
        <AuthPromptCard />
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Smart Search"
        description="Search across your uploaded documents using semantic vector similarity, keyword matching, or hybrid RRF."
      />

      <form
        onSubmit={handleSubmit}
        className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-[#FCFBF8] p-4 sm:flex-row"
      >
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search concepts, definitions, findings, or exact keywords..."
            className="w-full rounded-lg border border-slate-200 bg-white py-2.5 pl-9 pr-3 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <select
          value={mode}
          onChange={(e) => setMode(e.target.value)}
          aria-label="Retrieval mode"
          className="rounded-lg border border-slate-200 bg-white px-3 py-2.5 text-xs font-medium text-slate-900 focus:border-indigo-500 focus:outline-none"
        >
          <option value="hybrid">Hybrid (RRF)</option>
          <option value="semantic">Semantic (pgvector)</option>
          <option value="keyword">Keyword (search_tsv)</option>
        </select>

        <button
          type="submit"
          disabled={loading || !query.trim()}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
        >
          {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
          Search
        </button>
      </form>

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <div className="flex items-center justify-center gap-2 py-14 text-sm text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
          Searching indexed document chunks...
        </div>
      ) : !searchedQuery ? (
        <EmptyState
          icon={FileSearch}
          title="Search across your knowledge base"
          description="Enter a natural-language question or technical term above to retrieve ranked document excerpts with page citations."
        />
      ) : results.length === 0 ? (
        <EmptyState
          icon={FileSearch}
          title={`No matching excerpts for "${searchedQuery}"`}
          description="Try switching to Hybrid mode, rephrasing your query, or uploading more processed documents."
        />
      ) : (
        <div className="space-y-3">
          <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Found {results.length} matching chunk(s) for &ldquo;{searchedQuery}&rdquo;
          </p>
          {results.map((item) => (
            <article
              key={item.chunk_id}
              className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <FileText className="h-4 w-4 text-indigo-600" />
                  <h3 className="font-serif text-base font-semibold text-slate-900">
                    {item.document_title}
                  </h3>
                  <span className="text-xs text-slate-500">({item.filename})</span>
                </div>
                <div className="flex items-center gap-1.5">
                  {item.page_number !== null && item.page_number !== undefined && (
                    <StatusBadge variant="neutral">Page {item.page_number}</StatusBadge>
                  )}
                  {(item.matched_by || []).map((tag) => (
                    <StatusBadge key={tag} variant="info">
                      {tag}
                    </StatusBadge>
                  ))}
                  {item.semantic_score !== null && item.semantic_score !== undefined && (
                    <StatusBadge variant="success">
                      {(item.semantic_score * 100).toFixed(1)}%
                    </StatusBadge>
                  )}
                </div>
              </div>
              <p className="mt-2.5 text-sm leading-relaxed text-slate-700">{item.content}</p>
            </article>
          ))}
        </div>
      )}
    </div>
  )
}

import { BookOpenCheck, FileText } from 'lucide-react'
import { StatusBadge } from './StatusBadge'

export function CitationList({ citations = [], title = 'Source Citations', highlightedSource = null }) {
  if (!citations || citations.length === 0) return null

  return (
    <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
      <h3 className="flex items-center gap-2 font-serif text-base font-semibold text-slate-900">
        <BookOpenCheck className="h-4 w-4 text-indigo-600" />
        {title} ({citations.length})
      </h3>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        {citations.map((cit) => {
          const isHighlighted = highlightedSource === cit.source_number
          return (
            <div
              key={`${cit.chunk_id}-${cit.source_number}`}
              id={`evidence-source-${cit.source_number}`}
              className={`min-w-0 rounded-lg border p-3 transition-colors ${
                isHighlighted
                  ? 'border-indigo-500 bg-indigo-50/70 ring-2 ring-indigo-500/30'
                  : 'border-slate-200 bg-white'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex min-w-0 items-center gap-1.5 text-xs font-semibold text-slate-900">
                  <span className="shrink-0 rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-700">
                    Source {cit.source_number}
                  </span>
                  <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                  <span className="min-w-0 truncate">{cit.filename}</span>
                </span>
                {cit.page_number !== null && cit.page_number !== undefined && (
                  <span className="shrink-0">
                    <StatusBadge variant="neutral">Page {cit.page_number}</StatusBadge>
                  </span>
                )}
              </div>
              <p className="mt-1.5 break-words text-xs leading-relaxed text-slate-600">{cit.excerpt}</p>
            </div>
          )
        })}
      </div>
    </section>
  )
}

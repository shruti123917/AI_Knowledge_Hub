import {
  AlertCircle,
  CheckCircle2,
  Eye,
  FileText,
  Folder,
  FolderPlus,
  Pencil,
  RefreshCw,
  RotateCcw,
  Search,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { AuthPromptCard } from '../components/AuthPromptCard'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { StatusBadge } from '../components/StatusBadge'
import { useAuth } from '../context/AuthContext'
import { useSystem } from '../context/SystemContext'
import { collectionsApi, documentsApi } from '../services/api'

const STATUS_BADGE_MAP = {
  completed: 'success',
  processed: 'success',
  processing: 'info',
  uploaded: 'neutral',
  pending: 'warning',
  failed: 'error',
}

const DEFAULT_ALLOWED_EXTENSIONS = ['.pdf', '.docx', '.pptx', '.txt']

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function DocumentsPage() {
  const { accessToken, isAuthenticated, authLoading } = useAuth()
  const { statusData } = useSystem()

  const allowedExtensions = statusData?.allowed_extensions || DEFAULT_ALLOWED_EXTENSIONS
  const maxUploadMb = statusData?.max_upload_size_mb || 25
  const maxUploadBytes = maxUploadMb * 1024 * 1024

  // Collections state
  const [collections, setCollections] = useState([])
  const [collectionsLoading, setCollectionsLoading] = useState(false)
  const [selectedCollectionId, setSelectedCollectionId] = useState('')
  const [newCollectionName, setNewCollectionName] = useState('')
  const [newCollectionDesc, setNewCollectionDesc] = useState('')
  const [showNewCollectionForm, setShowNewCollectionForm] = useState(false)
  const [editingCollection, setEditingCollection] = useState(null)
  const [collectionSaving, setCollectionSaving] = useState(false)

  // Upload state
  const fileInputRef = useRef(null)
  const [isDragging, setIsDragging] = useState(false)
  const [queuedFiles, setQueuedFiles] = useState([])
  const [uploadCategory, setUploadCategory] = useState('')
  const [uploadCollectionId, setUploadCollectionId] = useState('')
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(null)

  // Documents state
  const [documents, setDocuments] = useState([])
  const [totalDocuments, setTotalDocuments] = useState(0)
  const [docsLoading, setDocsLoading] = useState(false)
  const [searchTerm, setSearchTerm] = useState('')
  const [categoryFilter, setCategoryFilter] = useState('')
  const [fileTypeFilter, setFileTypeFilter] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [retryingId, setRetryingId] = useState(null)

  // Selected document detail / edit modal state
  const [selectedDoc, setSelectedDoc] = useState(null)
  const [docForm, setDocForm] = useState({ title: '', category: '', collection_id: '' })
  const [docSaving, setDocSaving] = useState(false)

  // Feedback messages
  const [error, setError] = useState(null)
  const [successMsg, setSuccessMsg] = useState(null)

  const loadCollections = useCallback(async () => {
    if (!accessToken) return
    setCollectionsLoading(true)
    try {
      const data = await collectionsApi.list(accessToken)
      setCollections(data.items || [])
    } catch (err) {
      setError(err.message || 'Failed to load collections.')
    } finally {
      setCollectionsLoading(false)
    }
  }, [accessToken])

  const loadDocuments = useCallback(async () => {
    if (!accessToken) return
    setDocsLoading(true)
    try {
      const data = await documentsApi.list(
        {
          search: searchTerm,
          category: categoryFilter,
          collection_id: selectedCollectionId,
          file_type: fileTypeFilter,
          status: statusFilter,
        },
        accessToken,
      )
      setDocuments(data.items || [])
      setTotalDocuments(data.total ?? 0)
    } catch (err) {
      setError(err.message || 'Failed to load documents.')
    } finally {
      setDocsLoading(false)
    }
  }, [accessToken, searchTerm, categoryFilter, selectedCollectionId, fileTypeFilter, statusFilter])

  useEffect(() => {
    if (!authLoading && isAuthenticated) {
      loadCollections()
    }
  }, [authLoading, isAuthenticated, loadCollections])

  useEffect(() => {
    if (!authLoading && isAuthenticated) {
      loadDocuments()
    }
  }, [authLoading, isAuthenticated, loadDocuments])

  function showSuccess(message) {
    setSuccessMsg(message)
    setTimeout(() => setSuccessMsg(null), 5000)
  }

  function validateAndQueueFiles(fileList) {
    setError(null)
    const incoming = Array.from(fileList || [])
    if (incoming.length === 0) return

    const valid = []
    const rejected = []

    for (const file of incoming) {
      const dotIndex = file.name.lastIndexOf('.')
      const ext = dotIndex >= 0 ? file.name.slice(dotIndex).toLowerCase() : ''

      if (!allowedExtensions.includes(ext)) {
        rejected.push(`${file.name}: unsupported format (${ext || 'unknown'}).`)
        continue
      }
      if (file.size === 0) {
        rejected.push(`${file.name}: file is empty (0 bytes).`)
        continue
      }
      if (file.size > maxUploadBytes) {
        rejected.push(`${file.name}: exceeds ${maxUploadMb} MB limit.`)
        continue
      }
      valid.push(file)
    }

    if (rejected.length > 0) {
      setError(rejected.join(' '))
    }

    if (valid.length > 0) {
      setQueuedFiles((prev) => {
        const existingKeys = new Set(prev.map((f) => `${f.name}:${f.size}:${f.lastModified}`))
        const deduped = valid.filter((f) => !existingKeys.has(`${f.name}:${f.size}:${f.lastModified}`))
        return [...prev, ...deduped]
      })
    }
  }

  async function handleUploadFiles() {
    if (queuedFiles.length === 0 || uploading) return
    setUploading(true)
    setError(null)
    setSuccessMsg(null)
    setUploadProgress({ percent: 0, phase: 'uploading' })

    const formData = new FormData()
    queuedFiles.forEach((file) => {
      formData.append('files', file)
    })
    if (uploadCollectionId) {
      formData.append('collection_id', uploadCollectionId)
    }
    if (uploadCategory.trim()) {
      formData.append('category', uploadCategory.trim())
    }

    try {
      const result = await documentsApi.upload(formData, accessToken, (progress) => {
        setUploadProgress({
          percent: progress.percent,
          phase: progress.percent >= 100 ? 'processing' : 'uploading',
        })
      })

      setQueuedFiles([])
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }

      await Promise.all([loadDocuments(), loadCollections()])

      const nonCompletedItems = (result?.items || []).filter(
        (item) => item.processing_status !== 'completed',
      )
      if (nonCompletedItems.length > 0) {
        setError(
          nonCompletedItems
            .map(
              (item) =>
                `${item.filename} (${item.processing_status}): ${
                  item.error_message || 'Processing did not complete.'
                }`,
            )
            .join(' | ') + ' Use Retry on the document row without re-uploading.',
        )
      }
      if ((result?.completed_count || 0) > 0 && nonCompletedItems.length === 0) {
        showSuccess(
          `Uploaded and processed ${result.completed_count} of ${result.total_uploaded} document(s).`,
        )
      } else if ((result?.completed_count || 0) > 0) {
        showSuccess(
          `Processed ${result.completed_count} of ${result.total_uploaded} document(s); ${nonCompletedItems.length} failed.`,
        )
      }
    } catch (err) {
      setError(err.message || 'Document upload failed.')
    } finally {
      setUploading(false)
      setUploadProgress(null)
    }
  }

  async function handleRetryDocument(doc) {
    setRetryingId(doc.id)
    setError(null)
    try {
      const updated = await documentsApi.retry(doc.id, accessToken)
      if (selectedDoc?.id === doc.id) {
        setSelectedDoc(updated)
      }
      await loadDocuments()
      if (updated.processing_status === 'completed') {
        showSuccess(`Reprocessed "${updated.title}" (${updated.chunk_count} chunks).`)
      } else {
        setError(updated.error_message || `Retry failed for "${updated.title}".`)
      }
    } catch (err) {
      setError(err.message || 'Retry request failed.')
    } finally {
      setRetryingId(null)
    }
  }

  async function handleCreateCollection(event) {
    event.preventDefault()
    if (!newCollectionName.trim()) return
    setCollectionSaving(true)
    setError(null)
    try {
      await collectionsApi.create(
        {
          name: newCollectionName.trim(),
          description: newCollectionDesc.trim() || null,
        },
        accessToken,
      )
      setNewCollectionName('')
      setNewCollectionDesc('')
      setShowNewCollectionForm(false)
      await loadCollections()
      showSuccess('Collection created.')
    } catch (err) {
      setError(err.message || 'Failed to create collection.')
    } finally {
      setCollectionSaving(false)
    }
  }

  async function handleSaveCollectionEdit(event) {
    event.preventDefault()
    if (!editingCollection || !editingCollection.name.trim()) return
    setCollectionSaving(true)
    setError(null)
    try {
      await collectionsApi.update(
        editingCollection.id,
        {
          name: editingCollection.name.trim(),
          description: editingCollection.description?.trim() || null,
        },
        accessToken,
      )
      setEditingCollection(null)
      await Promise.all([loadCollections(), loadDocuments()])
      showSuccess('Collection updated.')
    } catch (err) {
      setError(err.message || 'Failed to update collection.')
    } finally {
      setCollectionSaving(false)
    }
  }

  async function handleDeleteCollection(collection) {
    if (!window.confirm(`Delete collection "${collection.name}"? Documents will remain in your library.`)) {
      return
    }
    setError(null)
    try {
      await collectionsApi.remove(collection.id, accessToken)
      if (selectedCollectionId === collection.id) {
        setSelectedCollectionId('')
      }
      await Promise.all([loadCollections(), loadDocuments()])
      showSuccess(`Collection "${collection.name}" deleted.`)
    } catch (err) {
      setError(err.message || 'Failed to delete collection.')
    }
  }

  async function handleOpenDocument(docId) {
    setError(null)
    try {
      const detail = await documentsApi.get(docId, accessToken)
      setSelectedDoc(detail)
      setDocForm({
        title: detail.title || '',
        category: detail.category || '',
        collection_id: detail.collection_id || '',
      })
    } catch (err) {
      setError(err.message || 'Failed to load document details.')
    }
  }

  async function handleUpdateDocument(event) {
    event.preventDefault()
    if (!selectedDoc || !docForm.title.trim()) return
    setDocSaving(true)
    setError(null)
    try {
      const updated = await documentsApi.update(
        selectedDoc.id,
        {
          title: docForm.title.trim(),
          category: docForm.category.trim() || null,
          collection_id: docForm.collection_id || null,
        },
        accessToken,
      )
      setSelectedDoc(updated)
      await Promise.all([loadDocuments(), loadCollections()])
      showSuccess('Document metadata updated.')
    } catch (err) {
      setError(err.message || 'Failed to update document.')
    } finally {
      setDocSaving(false)
    }
  }

  async function handleDeleteDocument(doc) {
    if (!window.confirm(`Delete "${doc.title}", its chunks, and its stored file?`)) {
      return
    }
    setError(null)
    try {
      await documentsApi.remove(doc.id, accessToken)
      if (selectedDoc?.id === doc.id) {
        setSelectedDoc(null)
      }
      await Promise.all([loadDocuments(), loadCollections()])
      showSuccess(`Deleted "${doc.title}".`)
    } catch (err) {
      setError(err.message || 'Failed to delete document.')
    }
  }

  if (!authLoading && !isAuthenticated) {
    return (
      <div className="space-y-6">
        <PageHeader
          title="My Documents"
          description="Upload, extract, embed, and organize documents in your private Supabase library."
        />
        <AuthPromptCard />
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="My Documents"
        description="Upload PDF, DOCX, PPTX, or TXT files for extraction, chunking, and 384-d pgvector embedding."
        actions={
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowNewCollectionForm((prev) => !prev)}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 shadow-sm hover:bg-slate-50"
            >
              <FolderPlus className="h-4 w-4 text-indigo-600" />
              New Collection
            </button>
            <button
              type="button"
              onClick={() => {
                loadCollections()
                loadDocuments()
              }}
              disabled={docsLoading || collectionsLoading}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 shadow-sm hover:bg-slate-50 disabled:opacity-60"
            >
              <RefreshCw className={`h-4 w-4 ${docsLoading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
          </div>
        }
      />

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      {successMsg && (
        <div className="flex items-start gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50 p-3.5 text-sm text-emerald-800">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
          <span>{successMsg}</span>
        </div>
      )}

      {/* Upload Dropzone Card */}
      <section className="rounded-xl border border-slate-200 bg-[#FCFBF8] p-5">
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setIsDragging(true)
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault()
            setIsDragging(false)
            validateAndQueueFiles(e.dataTransfer.files)
          }}
          className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors ${
            isDragging
              ? 'border-indigo-500 bg-indigo-50/50'
              : 'border-slate-300 bg-slate-50/60 hover:border-slate-400'
          }`}
        >
          <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl border border-indigo-100 bg-indigo-50 text-indigo-600">
            <UploadCloud className="h-5 w-5" />
          </div>
          <p className="text-sm font-semibold text-slate-900">
            Drag and drop documents here, or browse your computer
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Supported formats: <span className="font-mono">{allowedExtensions.join(', ')}</span> · Max{' '}
            {maxUploadMb} MB per file
          </p>

          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept={allowedExtensions.join(',')}
            onChange={(e) => validateAndQueueFiles(e.target.files)}
            className="hidden"
          />

          <button
            type="button"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
            className="mt-4 inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:bg-slate-50 disabled:opacity-50"
          >
            Browse Files
          </button>
        </div>

        {queuedFiles.length > 0 && (
          <div className="mt-4 space-y-4 rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                Ready to upload ({queuedFiles.length})
              </p>
              <button
                type="button"
                disabled={uploading}
                onClick={() => setQueuedFiles([])}
                className="text-xs font-medium text-slate-500 hover:text-slate-800 disabled:opacity-50"
              >
                Clear queue
              </button>
            </div>

            <ul className="space-y-2">
              {queuedFiles.map((file, idx) => (
                <li
                  key={`${file.name}-${file.size}-${idx}`}
                  className="flex items-center justify-between rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs"
                >
                  <div className="min-w-0">
                    <p className="truncate font-medium text-slate-900">{file.name}</p>
                    <p className="text-slate-500">{formatBytes(file.size)}</p>
                  </div>
                  <button
                    type="button"
                    disabled={uploading}
                    onClick={() =>
                      setQueuedFiles((prev) => prev.filter((_, itemIdx) => itemIdx !== idx))
                    }
                    className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700 disabled:opacity-50"
                    aria-label={`Remove ${file.name}`}
                  >
                    <X className="h-4 w-4" />
                  </button>
                </li>
              ))}
            </ul>

            <div className="grid gap-3 sm:grid-cols-3">
              <input
                type="text"
                disabled={uploading}
                value={uploadCategory}
                onChange={(e) => setUploadCategory(e.target.value)}
                placeholder="Category (e.g. Research Paper, Study Notes)"
                className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />

              <select
                disabled={uploading}
                value={uploadCollectionId}
                onChange={(e) => setUploadCollectionId(e.target.value)}
                aria-label="Target collection"
                className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              >
                <option value="">No collection</option>
                {collections.map((col) => (
                  <option key={col.id} value={col.id}>
                    {col.name}
                  </option>
                ))}
              </select>

              <button
                type="button"
                disabled={uploading}
                onClick={handleUploadFiles}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <UploadCloud className="h-4 w-4" />
                {uploading ? 'Uploading & Processing...' : `Upload ${queuedFiles.length} File(s)`}
              </button>
            </div>

            {uploadProgress && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs text-slate-600">
                  <span>
                    {uploadProgress.phase === 'processing'
                      ? 'File transmitted. Extracting text, chunking, and generating embeddings...'
                      : `Uploading payload (${uploadProgress.percent}%)`}
                  </span>
                  <span className="font-mono font-medium">{uploadProgress.percent}%</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    className="h-full bg-indigo-600 transition-all"
                    style={{ width: `${uploadProgress.percent}%` }}
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      <div className="grid gap-6 lg:grid-cols-4">
        {/* Collections Sidebar Panel */}
        <aside className="min-w-0 space-y-4 rounded-xl border border-slate-200 bg-[#FCFBF8] p-4 lg:col-span-1">
          <div className="flex items-center justify-between">
            <h2 className="font-serif text-base font-semibold text-slate-900">Collections</h2>
            <span className="text-xs text-slate-500">{collections.length}</span>
          </div>

          {showNewCollectionForm && (
            <form onSubmit={handleCreateCollection} className="space-y-2.5 rounded-lg border border-slate-200 bg-slate-50 p-3">
              <input
                type="text"
                required
                value={newCollectionName}
                onChange={(e) => setNewCollectionName(e.target.value)}
                placeholder="Collection name"
                className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
              <textarea
                rows={2}
                value={newCollectionDesc}
                onChange={(e) => setNewCollectionDesc(e.target.value)}
                placeholder="Description (optional)"
                className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowNewCollectionForm(false)}
                  className="rounded-md px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-200"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={collectionSaving}
                  className="rounded-md bg-indigo-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  {collectionSaving ? 'Saving...' : 'Create'}
                </button>
              </div>
            </form>
          )}

          {editingCollection && (
            <form onSubmit={handleSaveCollectionEdit} className="space-y-2.5 rounded-lg border border-indigo-200 bg-indigo-50/40 p-3">
              <p className="text-xs font-semibold text-indigo-900">Edit Collection</p>
              <input
                type="text"
                required
                value={editingCollection.name}
                onChange={(e) =>
                  setEditingCollection((prev) => ({ ...prev, name: e.target.value }))
                }
                className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
              <textarea
                rows={2}
                value={editingCollection.description || ''}
                onChange={(e) =>
                  setEditingCollection((prev) => ({ ...prev, description: e.target.value }))
                }
                placeholder="Description"
                className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setEditingCollection(null)}
                  className="rounded-md px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-200"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={collectionSaving}
                  className="rounded-md bg-indigo-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  Save
                </button>
              </div>
            </form>
          )}

          <div className="space-y-1">
            <button
              type="button"
              onClick={() => setSelectedCollectionId('')}
              className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-xs font-medium transition-colors ${
                selectedCollectionId === ''
                  ? 'bg-indigo-50 text-indigo-700'
                  : 'text-slate-700 hover:bg-slate-100'
              }`}
            >
              <span className="flex items-center gap-2">
                <Folder className="h-3.5 w-3.5" />
                All Documents
              </span>
            </button>

            {collectionsLoading ? (
              <p className="px-3 py-2 text-xs text-slate-500">Loading collections...</p>
            ) : collections.length === 0 ? (
              <p className="px-3 py-2 text-xs text-slate-500">
                No collections yet. Create one to organize your documents.
              </p>
            ) : (
              collections.map((col) => (
                <div
                  key={col.id}
                  className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs transition-colors ${
                    selectedCollectionId === col.id
                      ? 'bg-indigo-50 text-indigo-700'
                      : 'text-slate-700 hover:bg-slate-100'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => setSelectedCollectionId(col.id)}
                    className="flex min-w-0 flex-1 items-center gap-2 text-left font-medium"
                  >
                    <Folder className="h-3.5 w-3.5 shrink-0" />
                    <span className="truncate">{col.name}</span>
                  </button>
                  <div className="ml-2 flex items-center gap-1">
                    <span className="rounded bg-slate-200/70 px-1.5 py-0.5 text-[11px] font-medium text-slate-700">
                      {col.document_count}
                    </span>
                    <button
                      type="button"
                      onClick={() => setEditingCollection(col)}
                      aria-label={`Edit ${col.name}`}
                      className="rounded p-1 text-slate-400 hover:bg-white hover:text-slate-700"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteCollection(col)}
                      aria-label={`Delete ${col.name}`}
                      className="rounded p-1 text-slate-400 hover:bg-white hover:text-rose-600"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </aside>

        {/* Documents Table & Filters */}
        <section className="min-w-0 space-y-4 lg:col-span-3">
          <div className="grid gap-3 rounded-xl border border-slate-200 bg-[#FCFBF8] p-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="relative sm:col-span-2 lg:col-span-1">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="search"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search title or filename..."
                className="w-full rounded-lg border border-slate-200 bg-slate-50 py-2 pl-9 pr-3 text-xs text-slate-900 focus:border-indigo-500 focus:bg-white focus:outline-none"
              />
            </div>

            <input
              type="text"
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              placeholder="Filter by category..."
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:bg-white focus:outline-none"
            />

            <select
              value={fileTypeFilter}
              onChange={(e) => setFileTypeFilter(e.target.value)}
              aria-label="Filter by file type"
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:bg-white focus:outline-none"
            >
              <option value="">All File Types</option>
              <option value="pdf">PDF</option>
              <option value="docx">DOCX</option>
              <option value="pptx">PPTX</option>
              <option value="txt">TXT</option>
            </select>

            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              aria-label="Filter by processing status"
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:border-indigo-500 focus:bg-white focus:outline-none"
            >
              <option value="">All Statuses</option>
              <option value="uploaded">Uploaded</option>
              <option value="processing">Processing</option>
              <option value="completed">Completed</option>
              <option value="failed">Failed</option>
            </select>
          </div>

          <div className="overflow-hidden rounded-xl border border-slate-200 bg-[#FCFBF8]">
            <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Documents ({totalDocuments})
              </p>
            </div>

            {docsLoading ? (
              <div className="py-14 text-center text-sm text-slate-500">Loading documents from Supabase...</div>
            ) : documents.length === 0 ? (
              <div className="p-4">
                <EmptyState
                  icon={FileText}
                  title="No documents yet"
                  description="Upload a PDF, DOCX, PPTX, or TXT file above to extract text, generate chunks, and index embeddings."
                />
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
                  <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="px-4 py-3">Document</th>
                      <th className="px-4 py-3">Type</th>
                      <th className="px-4 py-3">Category</th>
                      <th className="px-4 py-3">Chunks</th>
                      <th className="px-4 py-3">Status</th>
                      <th className="px-4 py-3">Uploaded</th>
                      <th className="px-4 py-3 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {documents.map((doc) => (
                      <tr key={doc.id} className="hover:bg-slate-50/70">
                        <td className="px-4 py-3">
                          <p className="font-medium text-slate-900">{doc.title}</p>
                          <p className="text-xs text-slate-500">
                            {doc.original_filename || '—'} · {formatBytes(doc.file_size_bytes)}
                            {doc.total_pages ? ` · ${doc.total_pages} pages` : ''}
                          </p>
                          {doc.error_message && doc.processing_status === 'failed' && (
                            <p className="mt-1 max-w-md truncate text-xs text-rose-600" title={doc.error_message}>
                              {doc.error_message}
                            </p>
                          )}
                        </td>
                        <td className="px-4 py-3 font-mono text-xs uppercase text-slate-700">
                          {doc.file_type}
                        </td>
                        <td className="px-4 py-3 text-xs text-slate-700">
                          {doc.category || 'Uncategorized'}
                          {doc.collection_name ? (
                            <span className="block text-[11px] text-slate-400">{doc.collection_name}</span>
                          ) : null}
                        </td>
                        <td className="px-4 py-3 text-xs font-medium text-slate-700">
                          {doc.chunk_count ?? 0}
                        </td>
                        <td className="px-4 py-3">
                          <StatusBadge variant={STATUS_BADGE_MAP[doc.processing_status] || 'neutral'}>
                            {doc.processing_status}
                          </StatusBadge>
                        </td>
                        <td className="px-4 py-3 text-xs text-slate-500">
                          {new Date(doc.created_at).toLocaleDateString()}
                        </td>
                        <td className="px-4 py-3 text-right">
                          <div className="inline-flex items-center gap-1">
                            {(doc.processing_status === 'failed' || doc.processing_status === 'uploaded') && (
                              <button
                                type="button"
                                disabled={retryingId === doc.id}
                                onClick={() => handleRetryDocument(doc)}
                                title="Retry processing without re-uploading"
                                className="inline-flex items-center gap-1 rounded-lg border border-amber-200 bg-amber-50 px-2 py-1 text-xs font-medium text-amber-700 hover:bg-amber-100 disabled:opacity-50"
                              >
                                <RotateCcw
                                  className={`h-3.5 w-3.5 ${retryingId === doc.id ? 'animate-spin' : ''}`}
                                />
                                Retry
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => handleOpenDocument(doc.id)}
                              title="Inspect or edit metadata"
                              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-indigo-600"
                            >
                              <Eye className="h-4 w-4" />
                            </button>
                            <button
                              type="button"
                              onClick={() => handleDeleteDocument(doc)}
                              title="Delete document"
                              className="rounded-lg p-1.5 text-slate-500 hover:bg-rose-50 hover:text-rose-600"
                            >
                              <Trash2 className="h-4 w-4" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Document Details & Metadata Edit Modal */}
      {selectedDoc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
          <div className="w-full max-w-lg rounded-xl border border-slate-200 bg-white p-6 shadow-xl">
            <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-4">
              <div>
                <h3 className="text-base font-semibold text-slate-900">Document Details</h3>
                <p className="mt-0.5 font-mono text-[11px] text-slate-500">{selectedDoc.id}</p>
              </div>
              <button
                type="button"
                onClick={() => setSelectedDoc(null)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                aria-label="Close document details"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <dl className="mt-4 grid grid-cols-2 gap-3 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
              <div>
                <dt className="text-slate-500">File Type</dt>
                <dd className="mt-0.5 font-mono font-medium uppercase text-slate-900">
                  {selectedDoc.file_type}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">Status</dt>
                <dd className="mt-0.5">
                  <StatusBadge variant={STATUS_BADGE_MAP[selectedDoc.processing_status] || 'neutral'}>
                    {selectedDoc.processing_status}
                  </StatusBadge>
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">Original Filename</dt>
                <dd className="mt-0.5 truncate font-medium text-slate-900">
                  {selectedDoc.original_filename || '—'}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">Pages / Chunks / Size</dt>
                <dd className="mt-0.5 font-medium text-slate-900">
                  {selectedDoc.total_pages ?? '—'} pages · {selectedDoc.chunk_count ?? 0} chunks ·{' '}
                  {formatBytes(selectedDoc.file_size_bytes)}
                </dd>
              </div>
            </dl>

            {selectedDoc.error_message && (
              <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                {selectedDoc.error_message}
              </div>
            )}

            <form onSubmit={handleUpdateDocument} className="mt-4 space-y-3.5">
              <div>
                <label className="block text-xs font-medium text-slate-700">Title</label>
                <input
                  type="text"
                  required
                  value={docForm.title}
                  onChange={(e) => setDocForm((prev) => ({ ...prev, title: e.target.value }))}
                  className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
                />
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-xs font-medium text-slate-700">Category</label>
                  <input
                    type="text"
                    value={docForm.category}
                    onChange={(e) => setDocForm((prev) => ({ ...prev, category: e.target.value }))}
                    placeholder="e.g. Research Paper, Study Notes"
                    className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-700">Collection</label>
                  <select
                    value={docForm.collection_id}
                    onChange={(e) =>
                      setDocForm((prev) => ({ ...prev, collection_id: e.target.value }))
                    }
                    className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none"
                  >
                    <option value="">None</option>
                    {collections.map((col) => (
                      <option key={col.id} value={col.id}>
                        {col.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="flex items-center justify-between gap-2.5 pt-2">
                <button
                  type="button"
                  disabled={retryingId === selectedDoc.id}
                  onClick={() => handleRetryDocument(selectedDoc)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  <RotateCcw className={`h-3.5 w-3.5 ${retryingId === selectedDoc.id ? 'animate-spin' : ''}`} />
                  Reprocess Document
                </button>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setSelectedDoc(null)}
                    className="rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    Close
                  </button>
                  <button
                    type="submit"
                    disabled={docSaving}
                    className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    {docSaving ? 'Saving...' : 'Save Metadata'}
                  </button>
                </div>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}

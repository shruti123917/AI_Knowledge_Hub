const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api/v1'

export class ApiError extends Error {
  constructor(message, status, payload = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.payload = payload
  }
}

async function request(path, options = {}) {
  const { token, headers = {}, ...restOptions } = options
  const url = `${API_BASE_URL}${path}`
  const response = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...headers,
    },
    ...restOptions,
  })

  const contentType = response.headers.get('content-type') || ''
  const data = contentType.includes('application/json') ? await response.json() : await response.text()

  if (!response.ok) {
    let message = typeof data === 'object' && data?.detail ? String(data.detail) : `Request failed (${response.status})`
    if (response.status === 429 && !/rate limit|quota|daily/i.test(message)) {
      message = 'Too many requests in a short window. Please wait a moment and retry.'
    } else if (response.status === 504 && !/timed out/i.test(message)) {
      message = 'The request timed out waiting for the AI service. Please try again.'
    } else if (response.status === 502 && /traceback|exception/i.test(message)) {
      message = 'The AI service is temporarily unavailable. Please try again.'
    }
    throw new ApiError(message, response.status, data)
  }

  return data
}

function buildQueryString(params = {}) {
  const searchParams = new URLSearchParams()
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && String(value).trim() !== '') {
      searchParams.set(key, String(value))
    }
  })
  const query = searchParams.toString()
  return query ? `?${query}` : ''
}

export const systemApi = {
  getHealth: () => request('/health'),
  getStatus: () => request('/system/status'),
}

export const dashboardApi = {
  getSummary: (token) => request('/dashboard/summary', { token }),
}

export const collectionsApi = {
  list: (token) => request('/collections', { token }),
  create: (payload, token) =>
    request('/collections', {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
  update: (id, payload, token) =>
    request(`/collections/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
      token,
    }),
  remove: (id, token) =>
    request(`/collections/${id}`, {
      method: 'DELETE',
      token,
    }),
}

export const documentsApi = {
  list: (params, token) => request(`/documents${buildQueryString(params)}`, { token }),
  get: (id, token) => request(`/documents/${id}`, { token }),
  update: (id, payload, token) =>
    request(`/documents/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
      token,
    }),
  remove: (id, token) =>
    request(`/documents/${id}`, {
      method: 'DELETE',
      token,
    }),
  retry: (id, token) =>
    request(`/documents/${id}/retry`, {
      method: 'POST',
      token,
    }),
  upload: (formData, token, onProgress) =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `${API_BASE_URL}/documents/upload`)
      if (token) {
        xhr.setRequestHeader('Authorization', `Bearer ${token}`)
      }

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && typeof onProgress === 'function') {
          const percent = Math.round((event.loaded / event.total) * 100)
          onProgress({ loaded: event.loaded, total: event.total, percent })
        }
      }

      xhr.onload = () => {
        let parsed = null
        try {
          parsed = xhr.responseText ? JSON.parse(xhr.responseText) : null
        } catch {
          parsed = null
        }

        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed)
          return
        }

        const detail =
          (parsed && typeof parsed === 'object' && parsed.detail) ||
          `Upload failed (${xhr.status})`
        reject(new ApiError(detail, xhr.status, parsed))
      }

      xhr.onerror = () => {
        reject(new ApiError('Network error occurred during file upload.', 0))
      }

      xhr.send(formData)
    }),
}

export const searchApi = {
  query: (payload, token) =>
    request('/search', {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
}

export const chatApi = {
  ask: (payload, token) =>
    request('/chat/ask', {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
  listSessions: (token) => request('/chat/sessions', { token }),
  createSession: (payload, token) =>
    request('/chat/sessions', {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
  getSession: (sessionId, token) => request(`/chat/sessions/${sessionId}`, { token }),
  deleteSession: (sessionId, token) =>
    request(`/chat/sessions/${sessionId}`, {
      method: 'DELETE',
      token,
    }),
}

export const summarizerApi = {
  summarizeSingle: (documentId, summaryType, token) =>
    request(`/documents/${documentId}/summarize`, {
      method: 'POST',
      body: JSON.stringify({ summary_type: summaryType }),
      token,
    }),
  summarizeMultiple: (documentIds, summaryType, token) =>
    request('/documents/summarize', {
      method: 'POST',
      body: JSON.stringify({ document_ids: documentIds, summary_type: summaryType }),
      token,
    }),
  list: (token) => request('/documents/summaries', { token }),
  remove: (summaryId, token) =>
    request(`/documents/summaries/${summaryId}`, {
      method: 'DELETE',
      token,
    }),
}

export const comparisonApi = {
  compare: (payload, token) =>
    request('/documents/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
  list: (token) => request('/documents/comparisons', { token }),
  remove: (comparisonId, token) =>
    request(`/documents/comparisons/${comparisonId}`, {
      method: 'DELETE',
      token,
    }),
}

export const studyApi = {
  generate: (payload, token) =>
    request('/study/generate', {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
  grade: (payload, token) =>
    request('/study/grade', {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
  list: (token) => request('/study/materials', { token }),
  updateFlashcards: (materialId, statuses, token) =>
    request(`/study/materials/${materialId}/flashcards`, {
      method: 'PATCH',
      body: JSON.stringify({ statuses }),
      token,
    }),
  remove: (materialId, token) =>
    request(`/study/materials/${materialId}`, {
      method: 'DELETE',
      token,
    }),
}

export const researchApi = {
  analyze: (payload, token) =>
    request('/research/analyze', {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
  list: (token) => request('/research/reports', { token }),
  remove: (reportId, token) =>
    request(`/research/reports/${reportId}`, {
      method: 'DELETE',
      token,
    }),
}

async function consumeSsePost(path, payload, token, { onProgress, onComplete, onError, signal } = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(payload),
  })

  if (!response.ok) {
    const contentType = response.headers.get('content-type') || ''
    const data = contentType.includes('application/json') ? await response.json() : await response.text()
    const message = typeof data === 'object' && data?.detail ? data.detail : `Request failed (${response.status})`
    throw new ApiError(message, response.status, data)
  }

  if (!response.body) {
    throw new ApiError('Streaming response body unavailable.', 500)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let completedPayload = null

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    const frames = buffer.split('\n\n')
    buffer = frames.pop() || ''

    for (const frame of frames) {
      if (!frame.trim()) continue
      let eventType = 'message'
      let dataLine = ''
      for (const line of frame.split('\n')) {
        if (line.startsWith('event:')) {
          eventType = line.slice(6).trim()
        } else if (line.startsWith('data:')) {
          dataLine += line.slice(5).trim()
        }
      }
      if (!dataLine) continue
      const parsed = JSON.parse(dataLine)
      if (eventType === 'progress') {
        onProgress?.(parsed)
      } else if (eventType === 'complete') {
        completedPayload = parsed
        onComplete?.(parsed)
      } else if (eventType === 'error') {
        const err = new ApiError(parsed.detail || 'Research agent failed.', parsed.status_code || 500, parsed)
        onError?.(err)
        throw err
      }
    }
  }

  return completedPayload
}

export const agentApi = {
  startResearch: (payload, token) =>
    request('/agent/research', {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
  streamResearch: (payload, token, callbacks) =>
    consumeSsePost('/agent/research/stream', payload, token, callbacks),
  listSessions: (token) => request('/agent/sessions', { token }),
  getSession: (sessionId, token) => request(`/agent/sessions/${sessionId}`, { token }),
  getStatus: (sessionId, token) => request(`/agent/sessions/${sessionId}/status`, { token }),
  continueSession: (sessionId, payload, token) =>
    request(`/agent/sessions/${sessionId}/continue`, {
      method: 'POST',
      body: JSON.stringify(payload),
      token,
    }),
  streamContinueSession: (sessionId, payload, token, callbacks) =>
    consumeSsePost(`/agent/sessions/${sessionId}/continue/stream`, payload, token, callbacks),
  removeSession: (sessionId, token) =>
    request(`/agent/sessions/${sessionId}`, {
      method: 'DELETE',
      token,
    }),
}

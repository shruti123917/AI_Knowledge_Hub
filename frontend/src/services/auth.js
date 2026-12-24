const SUPABASE_URL = (import.meta.env.VITE_SUPABASE_URL || '').trim().replace(/\/+$/, '')
const SUPABASE_ANON_KEY = (import.meta.env.VITE_SUPABASE_ANON_KEY || '').trim()
const SESSION_STORAGE_KEY = 'ai_knowledge_hub_supabase_session'

export function isSupabaseAuthConfigured() {
  return Boolean(SUPABASE_URL && SUPABASE_ANON_KEY)
}

function readStoredSession() {
  try {
    const raw = localStorage.getItem(SESSION_STORAGE_KEY)
    return raw ? JSON.parse(raw) : null
  } catch {
    return null
  }
}

function writeStoredSession(session) {
  if (!session) {
    localStorage.removeItem(SESSION_STORAGE_KEY)
    return
  }
  localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(session))
}

function normalizeSession(data) {
  const expiresIn = Number(data.expires_in || 3600)
  return {
    access_token: data.access_token,
    refresh_token: data.refresh_token,
    expires_at: Math.floor(Date.now() / 1000) + expiresIn,
    user: data.user || null,
  }
}

async function authRequest(path, options = {}) {
  if (!isSupabaseAuthConfigured()) {
    throw new Error(
      'Supabase Auth is not configured in the frontend. Set VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY in frontend/.env.',
    )
  }

  const response = await fetch(`${SUPABASE_URL}${path}`, {
    ...options,
    headers: {
      apikey: SUPABASE_ANON_KEY,
      'Content-Type': 'application/json',
      ...options.headers,
    },
  })

  const contentType = response.headers.get('content-type') || ''
  const data = contentType.includes('application/json') ? await response.json() : {}

  if (!response.ok) {
    const message =
      data.error_description || data.msg || data.message || `Authentication failed (${response.status})`
    throw new Error(message)
  }

  return data
}

export const supabaseAuth = {
  async signInWithPassword(email, password) {
    const data = await authRequest('/auth/v1/token?grant_type=password', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    })
    const session = normalizeSession(data)
    writeStoredSession(session)
    return session
  },

  async signUpWithPassword(email, password) {
    const data = await authRequest('/auth/v1/signup', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    })

    if (data.access_token) {
      const session = normalizeSession(data)
      writeStoredSession(session)
      return { session, confirmationRequired: false }
    }

    return { session: null, confirmationRequired: true }
  },

  async refreshSession(refreshToken) {
    const data = await authRequest('/auth/v1/token?grant_type=refresh_token', {
      method: 'POST',
      body: JSON.stringify({ refresh_token: refreshToken }),
    })
    const session = normalizeSession(data)
    writeStoredSession(session)
    return session
  },

  async restoreValidSession() {
    const stored = readStoredSession()
    if (!stored || !stored.access_token) {
      return null
    }

    const nowSec = Math.floor(Date.now() / 1000)
    if (stored.expires_at && stored.expires_at - 60 > nowSec) {
      return stored
    }

    if (stored.refresh_token && isSupabaseAuthConfigured()) {
      try {
        return await this.refreshSession(stored.refresh_token)
      } catch {
        writeStoredSession(null)
        return null
      }
    }

    writeStoredSession(null)
    return null
  },

  async signOut(accessToken) {
    try {
      if (accessToken && isSupabaseAuthConfigured()) {
        await fetch(`${SUPABASE_URL}/auth/v1/logout`, {
          method: 'POST',
          headers: {
            apikey: SUPABASE_ANON_KEY,
            Authorization: `Bearer ${accessToken}`,
          },
        })
      }
    } finally {
      writeStoredSession(null)
    }
  },
}

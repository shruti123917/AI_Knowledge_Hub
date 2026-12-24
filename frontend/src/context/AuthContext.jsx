import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { isSupabaseAuthConfigured, supabaseAuth } from '../services/auth'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [session, setSession] = useState(null)
  const [authLoading, setAuthLoading] = useState(true)
  const authConfigured = isSupabaseAuthConfigured()

  useEffect(() => {
    let active = true
    async function init() {
      try {
        const restored = await supabaseAuth.restoreValidSession()
        if (active) {
          setSession(restored)
        }
      } finally {
        if (active) {
          setAuthLoading(false)
        }
      }
    }
    init()
    return () => {
      active = false
    }
  }, [])

  const signIn = useCallback(async (email, password) => {
    const nextSession = await supabaseAuth.signInWithPassword(email, password)
    setSession(nextSession)
    return nextSession
  }, [])

  const signUp = useCallback(async (email, password) => {
    const result = await supabaseAuth.signUpWithPassword(email, password)
    if (result.session) {
      setSession(result.session)
    }
    return result
  }, [])

  const signOut = useCallback(async () => {
    await supabaseAuth.signOut(session?.access_token)
    setSession(null)
  }, [session?.access_token])

  const value = {
    session,
    user: session?.user || null,
    accessToken: session?.access_token || null,
    isAuthenticated: Boolean(session?.access_token),
    authConfigured,
    authLoading,
    signIn,
    signUp,
    signOut,
  }

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const ctx = useContext(AuthContext)
  if (!ctx) {
    throw new Error('useAuth must be used inside an AuthProvider')
  }
  return ctx
}

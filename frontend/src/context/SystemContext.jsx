import { createContext, useContext } from 'react'
import { useSystemStatus } from '../hooks/useSystemStatus'

const SystemContext = createContext(null)

export function SystemProvider({ children }) {
  const systemState = useSystemStatus()
  return <SystemContext.Provider value={systemState}>{children}</SystemContext.Provider>
}

export function useSystem() {
  const ctx = useContext(SystemContext)
  if (!ctx) {
    throw new Error('useSystem must be used inside a SystemProvider')
  }
  return ctx
}

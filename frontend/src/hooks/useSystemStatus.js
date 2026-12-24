import { useCallback, useEffect, useState } from 'react'
import { systemApi } from '../services/api'

export function useSystemStatus() {
  const [statusData, setStatusData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const refresh = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await systemApi.getStatus()
      setStatusData(data)
    } catch (err) {
      setError(err.message || 'Unable to reach FastAPI backend.')
      setStatusData(null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  return { statusData, loading, error, refresh }
}

import { useEffect, useRef, useState, useCallback } from 'react'
import { API_BASE_URL } from '@/api/generated'
import { getToken } from '@/src/lib/auth/tokenStorage'

type MessageHandler = (data: unknown) => void

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null
}

export function useWebSocket(sessionId: string | null) {
  const wsRef = useRef<WebSocket | null>(null)
  const activeRef = useRef(false)
  const generationRef = useRef(0)
  const [connected, setConnected] = useState(false)
  const handlersRef = useRef<Map<string, MessageHandler[]>>(new Map())
  const pingTimerRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const retryRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const retryCountRef = useRef(0)
  const wsBaseUrl = API_BASE_URL.replace(/^http/, 'ws')

  const connect = useCallback((generation: number) => {
    if (!activeRef.current || generation !== generationRef.current || !sessionId) return
    const current = wsRef.current
    if (current && (current.readyState === WebSocket.OPEN || current.readyState === WebSocket.CONNECTING)) return

    const openSocket = async () => {
      const token = await getToken()
      if (!activeRef.current || generation !== generationRef.current || !token) return
      const url = wsBaseUrl + '/platform-service/ws/cs/' + encodeURIComponent(sessionId)
        + '?token=' + encodeURIComponent(token)
      const ws = new WebSocket(url)
      wsRef.current = ws

      ws.onopen = () => {
        if (!activeRef.current || generation !== generationRef.current || wsRef.current !== ws) return
        setConnected(true)
        retryCountRef.current = 0
        ws.send(JSON.stringify({ type: 'REGISTER_CUSTOMER' }))
        if (pingTimerRef.current) clearInterval(pingTimerRef.current)
        pingTimerRef.current = setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'PING' }))
        }, 30000)
      }

      ws.onmessage = (event) => {
        if (!activeRef.current || generation !== generationRef.current
          || wsRef.current !== ws || typeof event.data !== 'string') return
        try {
          const data = asRecord(JSON.parse(event.data))
          if (!data || typeof data.type !== 'string') return
          handlersRef.current.get(data.type)?.forEach(handler => handler(data))
        } catch {
          return
        }
      }

      ws.onclose = () => {
        if (wsRef.current !== ws) return
        wsRef.current = null
        setConnected(false)
        if (pingTimerRef.current) {
          clearInterval(pingTimerRef.current)
          pingTimerRef.current = null
        }
        if (!activeRef.current || generation !== generationRef.current) return
        const delay = Math.min(1000 * Math.pow(2, retryCountRef.current), 30000)
        retryCountRef.current++
        retryRef.current = setTimeout(() => {
          retryRef.current = null
          connect(generation)
        }, delay)
      }

      ws.onerror = () => {
        if (wsRef.current === ws) ws.close()
      }
    }

    void openSocket()
  }, [sessionId, wsBaseUrl])

  useEffect(() => {
    const generation = ++generationRef.current
    activeRef.current = true
    retryCountRef.current = 0
    setConnected(false)
    connect(generation)
    return () => {
      activeRef.current = false
      generationRef.current++
      if (retryRef.current) {
        clearTimeout(retryRef.current)
        retryRef.current = null
      }
      if (pingTimerRef.current) {
        clearInterval(pingTimerRef.current)
        pingTimerRef.current = null
      }
      const socket = wsRef.current
      wsRef.current = null
      socket?.close()
    }
  }, [connect])

  const send = useCallback((data: Record<string, unknown>) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(data))
    }
  }, [])

  const on = useCallback((type: string, handler: MessageHandler) => {
    const handlers = handlersRef.current.get(type) || []
    handlers.push(handler)
    handlersRef.current.set(type, handlers)
    return () => {
      const current = handlersRef.current.get(type) || []
      handlersRef.current.set(type, current.filter(item => item !== handler))
    }
  }, [])

  return { connected, send, on }
}

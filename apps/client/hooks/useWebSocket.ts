import { useEffect, useMemo, useRef, useState, useCallback } from 'react'
import { API_BASE_URL } from '@/api/generated'
import {
  cleanupSocket,
  openSocket,
  type MessageHandler,
  type WebSocketState,
} from './webSocketLifecycle'

function useSocketState() {
  const [connected, setConnected] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)
  const activeRef = useRef(false)
  const generationRef = useRef(0)
  const handlersRef = useRef(new Map<string, MessageHandler[]>())
  const pingTimerRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const retryRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const retryCountRef = useRef(0)
  const state = useMemo<WebSocketState>(() => ({
    wsRef,
    activeRef,
    generationRef,
    setConnected,
    handlersRef,
    pingTimerRef,
    retryRef,
    retryCountRef,
  }), [setConnected])
  return { state, connected }
}

function useSocketConnection(sessionId: string | null, wsBaseUrl: string, state: WebSocketState) {
  const connect = useCallback((generation: number) => {
    if (!sessionId || !state.activeRef.current || generation !== state.generationRef.current) return
    void openSocket(sessionId, wsBaseUrl, generation, state, connect)
  }, [sessionId, wsBaseUrl, state])

  useEffect(() => {
    const generation = ++state.generationRef.current
    state.activeRef.current = true
    state.retryCountRef.current = 0
    state.setConnected(false)
    connect(generation)
    return () => cleanupSocket(state)
  }, [connect, state])
}

function useSocketSender(state: WebSocketState) {
  return useCallback((data: Record<string, unknown>) => {
    if (state.wsRef.current?.readyState === WebSocket.OPEN) {
      state.wsRef.current.send(JSON.stringify(data))
    }
  }, [state])
}

function useSocketListeners(state: WebSocketState) {
  return useCallback((type: string, handler: MessageHandler) => {
    const handlers = state.handlersRef.current.get(type) || []
    handlers.push(handler)
    state.handlersRef.current.set(type, handlers)
    return () => {
      const current = state.handlersRef.current.get(type) || []
      state.handlersRef.current.set(type, current.filter(item => item !== handler))
    }
  }, [state])
}

export function useWebSocket(sessionId: string | null) {
  const { state, connected } = useSocketState()
  const wsBaseUrl = API_BASE_URL.replace(/^http/, 'ws')
  useSocketConnection(sessionId, wsBaseUrl, state)
  const send = useSocketSender(state)
  const on = useSocketListeners(state)
  return { connected, send, on }
}

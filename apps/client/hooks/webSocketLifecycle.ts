import type { Dispatch, MutableRefObject, SetStateAction } from 'react'
import { getToken } from '@/src/lib/auth/tokenStorage'

export type MessageHandler = (data: unknown) => void

export type WebSocketState = {
  wsRef: MutableRefObject<WebSocket | null>
  activeRef: MutableRefObject<boolean>
  generationRef: MutableRefObject<number>
  setConnected: Dispatch<SetStateAction<boolean>>
  handlersRef: MutableRefObject<Map<string, MessageHandler[]>>
  pingTimerRef: MutableRefObject<ReturnType<typeof setInterval> | null>
  retryRef: MutableRefObject<ReturnType<typeof setTimeout> | null>
  retryCountRef: MutableRefObject<number>
}

function isCurrent(state: WebSocketState, generation: number, socket?: WebSocket) {
  return state.activeRef.current
    && generation === state.generationRef.current
    && (!socket || state.wsRef.current === socket)
}

function clearPingTimer(state: WebSocketState) {
  if (!state.pingTimerRef.current) return
  clearInterval(state.pingTimerRef.current)
  state.pingTimerRef.current = null
}

function scheduleReconnect(state: WebSocketState, generation: number, connect: (generation: number) => void) {
  if (!isCurrent(state, generation) || state.retryRef.current) return
  const delay = Math.min(1000 * Math.pow(2, state.retryCountRef.current), 30000)
  state.retryCountRef.current++
  state.retryRef.current = setTimeout(() => {
    state.retryRef.current = null
    connect(generation)
  }, delay)
}

function handleSocketOpen(state: WebSocketState, socket: WebSocket, generation: number) {
  if (!isCurrent(state, generation, socket)) return socket.close()
  state.setConnected(true)
  state.retryCountRef.current = 0
  try {
    socket.send(JSON.stringify({ type: 'REGISTER_CUSTOMER' }))
  } catch {
    socket.close()
    return
  }
  clearPingTimer(state)
  state.pingTimerRef.current = setInterval(() => {
    if (socket.readyState !== WebSocket.OPEN) return
    try {
      socket.send(JSON.stringify({ type: 'PING' }))
    } catch {
      socket.close()
    }
  }, 30000)
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null
}

function parseMessageData(value: string) {
  try {
    return asRecord(JSON.parse(value))
  } catch {
    return null
  }
}

function dispatchMessage(state: WebSocketState, data: Record<string, unknown>) {
  if (typeof data.type !== 'string') return
  state.handlersRef.current.get(data.type)?.forEach(handler => handler(data))
}

function handleSocketMessage(state: WebSocketState, socket: WebSocket, generation: number, event: MessageEvent) {
  if (!isCurrent(state, generation, socket) || typeof event.data !== 'string') return
  const data = parseMessageData(event.data)
  if (data) dispatchMessage(state, data)
}

function handleSocketClose(
  state: WebSocketState,
  socket: WebSocket,
  generation: number,
  connect: (generation: number) => void
) {
  if (state.wsRef.current !== socket) return
  state.wsRef.current = null
  state.setConnected(false)
  clearPingTimer(state)
  scheduleReconnect(state, generation, connect)
}

function bindSocketEvents(
  state: WebSocketState,
  socket: WebSocket,
  generation: number,
  connect: (generation: number) => void
) {
  socket.onopen = () => handleSocketOpen(state, socket, generation)
  socket.onmessage = event => handleSocketMessage(state, socket, generation, event)
  socket.onclose = () => handleSocketClose(state, socket, generation, connect)
  socket.onerror = () => {
    if (state.wsRef.current === socket) socket.close()
  }
}

export async function openSocket(
  sessionId: string,
  wsBaseUrl: string,
  generation: number,
  state: WebSocketState,
  connect: (generation: number) => void
) {
  let token: string | null
  try {
    token = await getToken()
  } catch {
    if (isCurrent(state, generation)) scheduleReconnect(state, generation, connect)
    return
  }
  if (!isCurrent(state, generation) || !token) return
  const url = wsBaseUrl + '/platform-service/ws/cs/' + encodeURIComponent(sessionId)
    + '?token=' + encodeURIComponent(token)
  const socket = new WebSocket(url)
  state.wsRef.current = socket
  bindSocketEvents(state, socket, generation, connect)
}

export function cleanupSocket(state: WebSocketState) {
  state.activeRef.current = false
  state.generationRef.current++
  if (state.retryRef.current) clearTimeout(state.retryRef.current)
  state.retryRef.current = null
  clearPingTimer(state)
  const socket = state.wsRef.current
  state.wsRef.current = null
  state.setConnected(false)
  socket?.close()
}

import { defineStore } from 'pinia'
import { ref } from 'vue'

export const useCsStore = defineStore('cs', () => {
  const wsConnected = ref(false)
  const ws = ref<WebSocket | null>(null)
  let heartbeatTimer: ReturnType<typeof setInterval> | null = null
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null
  let activeAgentId: number | null = null
  let activeToken: string | null = null
  let socketAgentId: number | null = null
  let active = false

  function buildWsUrl(agentId: number, token: string) {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = import.meta.env.VITE_WS_HOST || window.location.hostname
    const port = import.meta.env.VITE_WS_PORT || '10081'
    return `${protocol}//${host}:${port}/platform-service/ws/cs/agent-${agentId}?token=${encodeURIComponent(token)}`
  }

  function clearHeartbeat() {
    if (!heartbeatTimer) return
    clearInterval(heartbeatTimer)
    heartbeatTimer = null
  }

  function clearReconnect() {
    if (!reconnectTimer) return
    clearTimeout(reconnectTimer)
    reconnectTimer = null
  }

  function scheduleReconnect(agentId: number) {
    if (!active || activeAgentId !== agentId || reconnectTimer) return
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null
      if (active && activeAgentId === agentId && activeToken) connect(agentId, activeToken)
    }, 3000)
  }

  function startHeartbeat(socket: WebSocket) {
    clearHeartbeat()
    heartbeatTimer = setInterval(() => {
      if (ws.value !== socket || socket.readyState !== WebSocket.OPEN) {
        clearHeartbeat()
        return
      }
      try {
        socket.send(JSON.stringify({ type: 'PING' }))
      } catch {
        socket.close()
      }
    }, 30000)
  }

  function bindSocketEvents(socket: WebSocket, agentId: number) {
    socket.onopen = () => {
      if (!active || activeAgentId !== agentId || ws.value !== socket) {
        socket.close()
        return
      }
      wsConnected.value = true
      socket.send(JSON.stringify({ type: 'REGISTER_AGENT', agentId }))
      startHeartbeat(socket)
    }
    socket.onclose = () => {
      if (ws.value !== socket) return
      clearHeartbeat()
      ws.value = null
      socketAgentId = null
      wsConnected.value = false
      scheduleReconnect(agentId)
    }
    socket.onerror = () => {
      if (ws.value === socket) wsConnected.value = false
    }
  }

  function connect(agentId: number, token: string) {
    if (!Number.isSafeInteger(agentId) || agentId <= 0) {
      throw new Error('agentId must be a positive safe integer')
    }
    if (!token.trim()) throw new Error('Authentication token is required')
    active = true
    activeAgentId = agentId
    activeToken = token
    if (socketAgentId === agentId && ws.value
      && [WebSocket.CONNECTING, WebSocket.OPEN].includes(ws.value.readyState)) return
    clearReconnect()
    clearHeartbeat()
    const previousSocket = ws.value
    ws.value = null
    socketAgentId = null
    previousSocket?.close()
    const socket = new WebSocket(buildWsUrl(agentId, token))
    ws.value = socket
    socketAgentId = agentId
    bindSocketEvents(socket, agentId)
  }

  function disconnect() {
    active = false
    activeAgentId = null
    activeToken = null
    clearReconnect()
    clearHeartbeat()
    const socket = ws.value
    ws.value = null
    socketAgentId = null
    wsConnected.value = false
    socket?.close()
  }

  function sendMessage(sessionId: string, msgType: string, content: string) {
    if (!sessionId.trim() || !msgType.trim() || !content.trim()) return
    if (ws.value?.readyState !== WebSocket.OPEN) return
    ws.value.send(JSON.stringify({ type: 'SEND_MESSAGE', sessionId, msgType, content }))
  }

  return { wsConnected, connect, disconnect, sendMessage }
})

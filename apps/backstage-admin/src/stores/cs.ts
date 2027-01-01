import { defineStore } from 'pinia'
import { ref, shallowRef } from 'vue'

class CsSocketClient {
  wsConnected = ref(false)
  ws = shallowRef<WebSocket | null>(null)
  heartbeatTimer: ReturnType<typeof setInterval> | null = null
  reconnectTimer: ReturnType<typeof setTimeout> | null = null
  activeAgentId: number | null = null
  activeToken: string | null = null
  socketAgentId: number | null = null
  socketToken: string | null = null
  active = false

  buildWsUrl(agentId: number, token: string) {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = import.meta.env.VITE_WS_HOST || window.location.hostname
    const port = import.meta.env.VITE_WS_PORT || '10081'
    return `${protocol}//${host}:${port}/platform-service/ws/cs/agent-${agentId}?token=${encodeURIComponent(token)}`
  }

  clearHeartbeat() {
    if (!this.heartbeatTimer) return
    clearInterval(this.heartbeatTimer)
    this.heartbeatTimer = null
  }

  clearReconnect() {
    if (!this.reconnectTimer) return
    clearTimeout(this.reconnectTimer)
    this.reconnectTimer = null
  }

  scheduleReconnect(agentId: number) {
    if (!this.active || this.activeAgentId !== agentId || this.reconnectTimer) return
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null
      if (this.active && this.activeAgentId === agentId && this.activeToken) this.connect(agentId, this.activeToken)
    }, 3000)
  }

  startHeartbeat(socket: WebSocket) {
    this.clearHeartbeat()
    this.heartbeatTimer = setInterval(() => {
      if (this.ws.value !== socket || socket.readyState !== WebSocket.OPEN) {
        this.clearHeartbeat()
        return
      }
      try {
        socket.send(JSON.stringify({ type: 'PING' }))
      } catch {
        socket.close()
      }
    }, 30000)
  }

  handleSocketOpen(socket: WebSocket, agentId: number) {
    if (!this.active || this.activeAgentId !== agentId || this.ws.value !== socket) {
      socket.close()
      return
    }
    this.wsConnected.value = true
    socket.send(JSON.stringify({ type: 'REGISTER_AGENT', agentId }))
    this.startHeartbeat(socket)
  }

  handleSocketClose(socket: WebSocket, agentId: number) {
    if (this.ws.value !== socket) return
    this.clearHeartbeat()
    this.ws.value = null
    this.socketAgentId = null
    this.socketToken = null
    this.wsConnected.value = false
    this.scheduleReconnect(agentId)
  }

  handleSocketError(socket: WebSocket) {
    if (this.ws.value === socket) this.wsConnected.value = false
  }

  bindSocketEvents(socket: WebSocket, agentId: number) {
    socket.onopen = () => this.handleSocketOpen(socket, agentId)
    socket.onclose = () => this.handleSocketClose(socket, agentId)
    socket.onerror = () => this.handleSocketError(socket)
  }

  isCurrentSocket(agentId: number, token: string) {
    return this.socketAgentId === agentId && this.socketToken === token && this.ws.value !== null
      && ([WebSocket.CONNECTING, WebSocket.OPEN] as number[]).includes(this.ws.value.readyState)
  }

  replaceSocket(agentId: number, token: string) {
    this.clearReconnect()
    this.clearHeartbeat()
    const previousSocket = this.ws.value
    this.ws.value = null
    this.socketAgentId = null
    this.socketToken = null
    this.wsConnected.value = false
    previousSocket?.close()
    const socket = new WebSocket(this.buildWsUrl(agentId, token))
    this.ws.value = socket
    this.socketAgentId = agentId
    this.socketToken = token
    this.bindSocketEvents(socket, agentId)
  }

  connect(agentId: number, token: string) {
    if (!Number.isSafeInteger(agentId) || agentId <= 0) throw new Error('agentId must be a positive safe integer')
    if (!token.trim()) throw new Error('Authentication token is required')
    this.active = true
    this.activeAgentId = agentId
    this.activeToken = token
    if (this.isCurrentSocket(agentId, token)) return
    this.replaceSocket(agentId, token)
  }

  disconnect() {
    this.active = false
    this.activeAgentId = null
    this.activeToken = null
    this.clearReconnect()
    this.clearHeartbeat()
    const socket = this.ws.value
    this.ws.value = null
    this.socketAgentId = null
    this.socketToken = null
    this.wsConnected.value = false
    socket?.close()
  }
}

export const useCsStore = defineStore('cs', () => {
  const client = new CsSocketClient()
  return {
    wsConnected: client.wsConnected,
    connect: (agentId: number, token: string) => client.connect(agentId, token),
    disconnect: () => client.disconnect(),
  }
})

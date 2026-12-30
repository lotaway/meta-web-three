import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { useCsStore } from '@/stores/cs'

class MockWebSocket {
  static CONNECTING = 0
  static OPEN = 1
  static instances: MockWebSocket[] = []

  readyState = MockWebSocket.CONNECTING
  onopen: (() => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  sent: string[] = []
  closed = false

  constructor(readonly url: string) {
    MockWebSocket.instances.push(this)
  }

  send(message: string) {
    this.sent.push(message)
  }

  close() {
    this.closed = true
    this.readyState = 3
    this.onclose?.()
  }

  open() {
    this.readyState = MockWebSocket.OPEN
    this.onopen?.()
  }

  serverClose() {
    this.readyState = 3
    this.onclose?.()
  }
}

describe('customer service websocket store', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.stubEnv('VITE_WS_HOST', '')
    vi.stubEnv('VITE_WS_PORT', '')
    vi.stubGlobal('window', { location: { protocol: 'https:', hostname: 'admin.example.com' } })
    vi.stubGlobal('WebSocket', MockWebSocket)
    MockWebSocket.instances = []
    setActivePinia(createPinia())
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
    vi.unstubAllEnvs()
  })

  it('connects with the current token and sends registration and heartbeat messages', () => {
    const store = useCsStore()
    store.connect(7, 'jwt / token')
    const socket = MockWebSocket.instances[0]

    expect(socket.url).toBe('wss://admin.example.com:10081/platform-service/ws/cs/agent-7?token=jwt%20%2F%20token')
    socket.open()

    expect(store.wsConnected).toBe(true)
    expect(socket.sent).toEqual([JSON.stringify({ type: 'REGISTER_AGENT', agentId: 7 })])

    vi.advanceTimersByTime(30000)

    expect(socket.sent).toHaveLength(2)
    expect(socket.sent[1]).toBe(JSON.stringify({ type: 'PING' }))
    store.disconnect()
  })


  it('reuses an active socket when agent and token are unchanged', () => {
    const store = useCsStore()
    store.connect(7, 'jwt-token')
    const socket = MockWebSocket.instances[0]

    store.connect(7, 'jwt-token')

    expect(MockWebSocket.instances).toHaveLength(1)
    expect(socket.closed).toBe(false)
  })

  it('replaces an active socket when the authentication token changes', () => {
    const store = useCsStore()
    store.connect(7, 'old-token')
    const previous = MockWebSocket.instances[0]
    previous.open()

    store.connect(7, 'new-token')

    expect(previous.closed).toBe(true)
    expect(MockWebSocket.instances).toHaveLength(2)
    expect(MockWebSocket.instances[1].url).toContain('token=new-token')
    expect(store.wsConnected).toBe(false)
  })

  it('reconnects after an unexpected close while the session remains active', () => {
    const store = useCsStore()
    store.connect(7, 'jwt-token')
    MockWebSocket.instances[0].serverClose()

    vi.advanceTimersByTime(3000)

    expect(MockWebSocket.instances).toHaveLength(2)
    expect(MockWebSocket.instances[1].url).toContain('token=jwt-token')
  })

  it('does not reconnect after an explicit disconnect', () => {
    const store = useCsStore()
    store.connect(7, 'jwt-token')
    const socket = MockWebSocket.instances[0]

    store.disconnect()
    vi.advanceTimersByTime(3000)

    expect(socket.closed).toBe(true)
    expect(store.wsConnected).toBe(false)
    expect(MockWebSocket.instances).toHaveLength(1)
  })

  it('rejects invalid agent identifiers and empty tokens', () => {
    const store = useCsStore()

    expect(() => store.connect(0, 'jwt-token')).toThrow('agentId must be a positive safe integer')
    expect(() => store.connect(7, '  ')).toThrow('Authentication token is required')
    expect(MockWebSocket.instances).toHaveLength(0)
  })
})

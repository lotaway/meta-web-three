import { onBeforeUnmount, onMounted, ref, watch, type Ref } from 'vue'
import { useUserStore } from '@/stores/user'
import type { Alert, DigitalTwinDevice, ProductionLine, StatsSummary, Workshop } from '@/apis/digitalTwin'
import {
  applyAlertCreated,
  applyDeviceRegistered,
  applyWorkshopCreated,
  applyProductionLineCreated,
  applyAlertAcknowledged,
  applyAlertResolved,
  applyDevicePositionUpdated,
  applyDeviceStatusChanged,
  applyProductionOutput,
  DigitalTwinEventType,
  isStaleEvent,
  nextDedupState,
  type DigitalTwinEvent,
  type EventDedupState,
  type AlertAcknowledgedData,
  type AlertCreatedData,
  type AlertResolvedData,
  type DevicePositionUpdatedData,
  type DeviceRegisteredData,
  type ProductionLineCreatedData,
  type WorkshopCreatedData,
  type DeviceStatusChangedData,
  type ProductionOutputData,
} from '@/utils/digitalTwinEvents'

function buildWsUrl(token: string): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const host = import.meta.env.VITE_WS_HOST || window.location.hostname
  const port = import.meta.env.VITE_WS_PORT || '10081'
  return `${protocol}//${host}:${port}/factory-service/ws/digital-twin?token=${encodeURIComponent(token)}`
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isStatsSummary(value: unknown): value is StatsSummary {
  return isRecord(value)
    && typeof value.onlineDeviceCount === 'number'
    && typeof value.activeAlertCount === 'number'
    && typeof value.averageEfficiency === 'number'
}

function isDigitalTwinEvent(value: unknown): value is DigitalTwinEvent<Record<string, unknown>> {
  if (!isRecord(value) || !isRecord(value.data)) return false
  return Object.values(DigitalTwinEventType).some(eventType => eventType === value.type)
    && typeof value.data.eventId === 'string'
    && value.data.eventType === value.type
    && typeof value.data.timestamp === 'number'
    && Number.isFinite(value.data.timestamp)
}

function isDeviceRegisteredEvent(event: DigitalTwinEvent<Record<string, unknown>>): event is DigitalTwinEvent<DeviceRegisteredData> {
  const data = event.data
  return event.type === DigitalTwinEventType.DEVICE_REGISTERED
    && typeof data.id === 'number'
    && ['deviceCode', 'deviceName', 'deviceType', 'workshopId', 'productionLineId', 'status', 'lastHeartbeat', 'source', 'createdAt', 'updatedAt'].every(key => typeof data[key] === 'string')
    && ['positionX', 'positionY', 'positionZ', 'rotation', 'efficiency'].every(key => typeof data[key] === 'number')
    && (data.source === 'REAL' || data.source === 'DEMO')
}

function isWorkshopCreatedEvent(event: DigitalTwinEvent<Record<string, unknown>>): event is DigitalTwinEvent<WorkshopCreatedData> {
  return event.type === DigitalTwinEventType.WORKSHOP_CREATED
    && typeof event.data.id === 'number'
    && typeof event.data.workshopCode === 'string'
    && typeof event.data.workshopName === 'string'
    && typeof event.data.description === 'string'
    && typeof event.data.createdAt === 'string'
}

function isProductionLineCreatedEvent(event: DigitalTwinEvent<Record<string, unknown>>): event is DigitalTwinEvent<ProductionLineCreatedData> {
  return event.type === DigitalTwinEventType.PRODUCTION_LINE_CREATED
    && typeof event.data.id === 'number'
    && typeof event.data.lineCode === 'string'
    && typeof event.data.lineName === 'string'
    && typeof event.data.workshopId === 'string'
    && typeof event.data.capacity === 'number'
    && typeof event.data.createdAt === 'string'
}

function isDeviceStatusChangedEvent(event: DigitalTwinEvent<Record<string, unknown>>): event is DigitalTwinEvent<DeviceStatusChangedData> {
  return event.type === DigitalTwinEventType.DEVICE_STATUS_CHANGED
    && typeof event.data.deviceCode === 'string'
    && typeof event.data.status === 'string'
    && (event.data.stats === undefined || isStatsSummary(event.data.stats))
}

function isDevicePositionUpdatedEvent(event: DigitalTwinEvent<Record<string, unknown>>): event is DigitalTwinEvent<DevicePositionUpdatedData> {
  const position = event.data.position
  return event.type === DigitalTwinEventType.DEVICE_POSITION_UPDATED
    && typeof event.data.deviceCode === 'string'
    && isRecord(position)
    && typeof position.x === 'number'
    && typeof position.y === 'number'
    && typeof position.z === 'number'
    && (event.data.rotation === undefined || event.data.rotation === null || typeof event.data.rotation === 'number')
}

function isAlertAcknowledgedEvent(event: DigitalTwinEvent<Record<string, unknown>>): event is DigitalTwinEvent<AlertAcknowledgedData> {
  return event.type === DigitalTwinEventType.ALERT_ACKNOWLEDGED
    && typeof event.data.id === 'number'
    && typeof event.data.status === 'string'
    && typeof event.data.acknowledgedBy === 'string'
    && typeof event.data.acknowledgedAt === 'string'
    && (event.data.stats === undefined || isStatsSummary(event.data.stats))
}

function isAlertResolvedEvent(event: DigitalTwinEvent<Record<string, unknown>>): event is DigitalTwinEvent<AlertResolvedData> {
  return event.type === DigitalTwinEventType.ALERT_RESOLVED
    && typeof event.data.id === 'number'
    && typeof event.data.status === 'string'
    && (event.data.stats === undefined || isStatsSummary(event.data.stats))
}

function isAlertCreatedEvent(event: DigitalTwinEvent<Record<string, unknown>>): event is DigitalTwinEvent<AlertCreatedData> {
  const data = event.data
  return event.type === DigitalTwinEventType.ALERT_CREATED
    && typeof data.alertId === 'number'
    && ['alertCode', 'deviceCode', 'workshopId', 'level', 'type', 'title', 'description', 'status', 'occurredAt', 'createdAt'].every(key => typeof data[key] === 'string')
    && (data.stats === undefined || isStatsSummary(data.stats))
}

function isProductionOutputEvent(event: DigitalTwinEvent<Record<string, unknown>>): event is DigitalTwinEvent<ProductionOutputData> {
  const data = event.data
  return event.type === DigitalTwinEventType.PRODUCTION_OUTPUT_UPDATED
    && typeof data.lineCode === 'string'
    && typeof data.output === 'number'
    && isStatsSummary(data.stats)
}

export function useDigitalTwinEvents(
  devices: Ref<DigitalTwinDevice[]>,
  workshops: Ref<Workshop[]>,
  lines: Ref<ProductionLine[]>,
  alerts: Ref<Alert[]>,
  stats: Ref<StatsSummary>,
) {
  const userStore = useUserStore()
  const connected = ref(false)
  let socket: WebSocket | null = null
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null
  let active = true
  let dedup: EventDedupState = { lastTimestamp: 0, seenIds: [] }

  function applyDeviceEvent(event: DigitalTwinEvent<Record<string, unknown>>) {
    switch (event.type) {
      case DigitalTwinEventType.DEVICE_REGISTERED:
        if (isDeviceRegisteredEvent(event)) devices.value = applyDeviceRegistered(event, devices.value)
        return
      case DigitalTwinEventType.DEVICE_STATUS_CHANGED:
        if (isDeviceStatusChangedEvent(event)) devices.value = applyDeviceStatusChanged(event, devices.value)
        return
      case DigitalTwinEventType.DEVICE_POSITION_UPDATED:
        if (isDevicePositionUpdatedEvent(event)) devices.value = applyDevicePositionUpdated(event, devices.value)
        return
    }
  }

  function applyEntityEvent(event: DigitalTwinEvent<Record<string, unknown>>) {
    if (isWorkshopCreatedEvent(event)) workshops.value = applyWorkshopCreated(event, workshops.value)
    if (isProductionLineCreatedEvent(event)) lines.value = applyProductionLineCreated(event, lines.value)
  }

  function applyAlertEvent(event: DigitalTwinEvent<Record<string, unknown>>) {
    switch (event.type) {
      case DigitalTwinEventType.ALERT_ACKNOWLEDGED:
        if (isAlertAcknowledgedEvent(event)) alerts.value = applyAlertAcknowledged(event, alerts.value)
        break
      case DigitalTwinEventType.ALERT_RESOLVED:
        if (isAlertResolvedEvent(event)) alerts.value = applyAlertResolved(event, alerts.value)
        break
      case DigitalTwinEventType.ALERT_CREATED:
        if (isAlertCreatedEvent(event)) alerts.value = applyAlertCreated(event, alerts.value)
        break
    }
  }

  function applyEventStats(event: DigitalTwinEvent<Record<string, unknown>>) {
    if (isProductionOutputEvent(event)) {
      stats.value = applyProductionOutput(event, stats.value)
      return
    }
    if ('stats' in event.data && isStatsSummary(event.data.stats)) stats.value = event.data.stats
  }

  function handleMessage(raw: string) {
    let parsed: unknown
    try {
      parsed = JSON.parse(raw)
    } catch {
      return
    }
    if (!isDigitalTwinEvent(parsed) || isStaleEvent(parsed, dedup)) return
    dedup = nextDedupState(parsed, dedup)
    applyDeviceEvent(parsed)
    applyEntityEvent(parsed)
    applyAlertEvent(parsed)
    applyEventStats(parsed)
  }

  function scheduleReconnect() {
    if (!active || reconnectTimer) return
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null
      connect()
    }, 3000)
  }

  function connect() {
    if (!active || socket?.readyState === WebSocket.OPEN || socket?.readyState === WebSocket.CONNECTING) return
    const token = userStore.userInfo.token
    if (!token) return

    let currentSocket: WebSocket
    try {
      currentSocket = new WebSocket(buildWsUrl(token))
    } catch (error: unknown) {
      console.error('Failed to create digital twin WebSocket:', error)
      scheduleReconnect()
      return
    }
    socket = currentSocket
    currentSocket.onopen = () => {
      if (socket === currentSocket) connected.value = true
    }
    currentSocket.onmessage = (msg) => {
      if (socket === currentSocket) handleMessage(String(msg.data))
    }
    currentSocket.onclose = () => {
      if (socket !== currentSocket) return
      socket = null
      connected.value = false
      scheduleReconnect()
    }
    currentSocket.onerror = () => currentSocket.close()
  }

  function disconnect() {
    active = false
    if (reconnectTimer) clearTimeout(reconnectTimer)
    reconnectTimer = null
    const currentSocket = socket
    socket = null
    connected.value = false
    currentSocket?.close()
  }

  watch(() => userStore.userInfo.token, token => {
    if (reconnectTimer) clearTimeout(reconnectTimer)
    reconnectTimer = null
    const previousSocket = socket
    socket = null
    connected.value = false
    previousSocket?.close()
    if (token && active) connect()
  })

  onMounted(connect)
  onBeforeUnmount(disconnect)

  return { connected, disconnect }
}

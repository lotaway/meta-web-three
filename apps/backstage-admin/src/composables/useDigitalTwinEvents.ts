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

interface DigitalTwinEventTargets {
  devices: Ref<DigitalTwinDevice[]>
  workshops: Ref<Workshop[]>
  lines: Ref<ProductionLine[]>
  alerts: Ref<Alert[]>
  stats: Ref<StatsSummary>
}

function applyDeviceEvent(event: DigitalTwinEvent<Record<string, unknown>>, devices: Ref<DigitalTwinDevice[]>) {
  if (event.type === DigitalTwinEventType.DEVICE_REGISTERED && isDeviceRegisteredEvent(event)) devices.value = applyDeviceRegistered(event, devices.value)
  if (event.type === DigitalTwinEventType.DEVICE_STATUS_CHANGED && isDeviceStatusChangedEvent(event)) devices.value = applyDeviceStatusChanged(event, devices.value)
  if (event.type === DigitalTwinEventType.DEVICE_POSITION_UPDATED && isDevicePositionUpdatedEvent(event)) devices.value = applyDevicePositionUpdated(event, devices.value)
}

function applyEntityEvent(event: DigitalTwinEvent<Record<string, unknown>>, targets: Pick<DigitalTwinEventTargets, 'workshops' | 'lines'>) {
  if (isWorkshopCreatedEvent(event)) targets.workshops.value = applyWorkshopCreated(event, targets.workshops.value)
  if (isProductionLineCreatedEvent(event)) targets.lines.value = applyProductionLineCreated(event, targets.lines.value)
}

function applyAlertEvent(event: DigitalTwinEvent<Record<string, unknown>>, alerts: Ref<Alert[]>) {
  if (event.type === DigitalTwinEventType.ALERT_ACKNOWLEDGED && isAlertAcknowledgedEvent(event)) {
    alerts.value = applyAlertAcknowledged(event, alerts.value)
    return
  }
  if (event.type === DigitalTwinEventType.ALERT_RESOLVED && isAlertResolvedEvent(event)) {
    alerts.value = applyAlertResolved(event, alerts.value)
    return
  }
  if (event.type === DigitalTwinEventType.ALERT_CREATED && isAlertCreatedEvent(event)) {
    alerts.value = applyAlertCreated(event, alerts.value)
  }
}

function applyEventStats(event: DigitalTwinEvent<Record<string, unknown>>, stats: Ref<StatsSummary>) {
  if (isProductionOutputEvent(event)) {
    stats.value = applyProductionOutput(event, stats.value)
    return
  }
  if ('stats' in event.data && isStatsSummary(event.data.stats)) stats.value = event.data.stats
}

function createEventMessageHandler(targets: DigitalTwinEventTargets) {
  let dedup: EventDedupState = { lastTimestamp: 0, seenIds: [] }
  return (raw: string) => {
    let parsed: unknown
    try {
      parsed = JSON.parse(raw)
    } catch {
      return
    }
    if (!isDigitalTwinEvent(parsed) || isStaleEvent(parsed, dedup)) return
    dedup = nextDedupState(parsed, dedup)
    applyDeviceEvent(parsed, targets.devices)
    applyEntityEvent(parsed, targets)
    applyAlertEvent(parsed, targets.alerts)
    applyEventStats(parsed, targets.stats)
  }
}

class DigitalTwinSocketController {
  readonly connected = ref(false)
  private socket: WebSocket | null = null
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null
  private active = true

  constructor(
    private readonly userStore: ReturnType<typeof useUserStore>,
    private readonly handleMessage: (raw: string) => void
  ) {}

  private scheduleReconnect() {
    if (!this.active || this.reconnectTimer) return
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null
      this.connect()
    }, 3000)
  }

  private bindSocketEvents(socket: WebSocket) {
    socket.onopen = () => {
      if (this.socket === socket) this.connected.value = true
    }
    socket.onmessage = message => {
      if (this.socket === socket) this.handleMessage(String(message.data))
    }
    socket.onclose = () => {
      if (this.socket !== socket) return
      this.socket = null
      this.connected.value = false
      this.scheduleReconnect()
    }
    socket.onerror = () => socket.close()
  }

  connect() {
    if (!this.active || this.socket?.readyState === WebSocket.OPEN || this.socket?.readyState === WebSocket.CONNECTING) return
    const token = this.userStore.userInfo.token
    if (!token) return
    try {
      const socket = new WebSocket(buildWsUrl(token))
      this.socket = socket
      this.bindSocketEvents(socket)
    } catch (error: unknown) {
      console.error('Failed to create digital twin WebSocket:', error)
      this.scheduleReconnect()
    }
  }

  updateToken(token: string) {
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer)
    this.reconnectTimer = null
    const previousSocket = this.socket
    this.socket = null
    this.connected.value = false
    previousSocket?.close()
    if (token && this.active) this.connect()
  }

  disconnect() {
    this.active = false
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer)
    this.reconnectTimer = null
    const currentSocket = this.socket
    this.socket = null
    this.connected.value = false
    currentSocket?.close()
  }
}

export function useDigitalTwinEvents(
  devices: Ref<DigitalTwinDevice[]>,
  workshops: Ref<Workshop[]>,
  lines: Ref<ProductionLine[]>,
  alerts: Ref<Alert[]>,
  stats: Ref<StatsSummary>
) {
  const userStore = useUserStore()
  const handleMessage = createEventMessageHandler({ devices, workshops, lines, alerts, stats })
  const controller = new DigitalTwinSocketController(userStore, handleMessage)
  watch(() => userStore.userInfo.token, token => controller.updateToken(token))
  onMounted(() => controller.connect())
  onBeforeUnmount(() => controller.disconnect())
  return { connected: controller.connected, disconnect: () => controller.disconnect() }
}
